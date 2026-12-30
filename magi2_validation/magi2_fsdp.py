"""Two-rank MAGI-2 Tiny FSDP2 / DCP exercise, independent of full model weights.

From the VeOmni root with the test package available on PYTHONPATH:
  torchrun --standalone --nproc-per-node=2 magi2_fsdp.py
  torchrun --standalone --nproc-per-node=2 magi2_fsdp.py --distinct --checkpointing
  torchrun --standalone --nproc-per-node=2 magi2_fsdp.py --bf16
  torchrun --standalone --nproc-per-node=2 magi2_fsdp.py --native-bf16
The default uses NCCL or HCCL. Pass --cpu explicitly for local Gloo validation.
"""

import argparse
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

from tests.models.tiny_configs import tiny_magi2_config
from veomni.arguments import OpsImplementationConfig
from veomni.arguments.arguments_types import AcceleratorConfig, MixedPrecisionConfig
from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer
from veomni.distributed.parallel_state import clear_parallel_state, init_parallel_state_from_config, use_parallel_state
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models import build_foundation_model
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device


def log(label, **values):
    detail = " ".join(f"{k}={v}" for k, v in values.items())
    print(f"[MAGI2 rank={dist.get_rank()}] {label} {detail}", flush=True)


def build(device, args, dtype="float32"):
    model = build_foundation_model(
        tiny_magi2_config(),
        torch_dtype=dtype,
        init_device=device,
        ops_implementation=OpsImplementationConfig(
            attn_implementation="flash_attention_2" if args.fa else "eager",
            rms_norm_implementation="torch_npu" if args.fa else "eager",
        ),
    )
    if not args.train_experts:
        model.freeze_routed_experts()
    return model.train()


def adam(model):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, eps=1e-5, weight_decay=0.01, foreach=False
    )


def sharded(args, folder, resume=False):
    model = build("meta", args, "bfloat16" if args.native_bf16 else "float32")
    assert all(p.is_meta for p in model.parameters())
    model = build_parallelize_model(
        model,
        init_device="meta",
        weights_path=None if resume else str(folder),
        should_skip_hf_weight_load=resume,
        mixed_precision=MixedPrecisionConfig(enable=args.bf16, cast_forward_inputs=not args.no_input_cast),
        # Separate the native BF16 banks and projections, and the FP32 router inside the experts.
        # This tests numerical fidelity, not a throughput-friendly or FP32 master-weight policy.
        basic_modules=["GroupedLinear", "Magi2Experts", "Magi2Router"] if args.native_bf16 else None,
        enable_gradient_checkpointing=args.checkpointing,
        enable_reentrant=False,
        enable_reshard_after_forward=True,
    )
    assert isinstance(model, FSDPModule) and all(isinstance(m, FSDPModule) for m in model.block.layers)
    for name, param in model.named_parameters():
        assert isinstance(param, DTensor) and not param.is_meta, name
        assert param.placements == (Shard(0),) and param.to_local().numel() * 2 == param.numel(), name
    return model, adam(model)


def sample(step, index, device):
    rng = torch.Generator().manual_seed(177 + 17 * step + index)

    def randn(rows, cols):
        return torch.randn(rows, cols, generator=rng).to(device)

    return dict(
        x=randn(7, 8).requires_grad_(),
        text=randn(3, 12).requires_grad_(),
        coords=torch.tensor([[i, i / 3, 0, 1, 3, 1, 4, 3, 1, 2] for i in range(7)], device=device),
        modality=torch.tensor([2, 0, 1, 0, 2, 0, 2], device=device),
        time_features=randn(7, 8),
        valid=6,
        modality_sizes=(3, 1, 3),
        training_target=randn(7, 8),
        loss_mask=torch.tensor([1, 1, 1, 1, 1, 0, 0], device=device),
    )


def cpu(tensor):
    tensor = tensor.detach()
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return tensor.cpu().clone()


def snapshot(model, optimizer):
    result = {f"model/{name}": cpu(value) for name, value in model.state_dict().items()}
    for name, param in model.named_parameters():
        for key, value in optimizer.state.get(param, {}).items():
            result[f"adam/{name}/{key}"] = cpu(value)
    return result


def compare(label, actual, expected, strict=True, atol=2e-5, rtol=1e-4):
    assert actual.keys() == expected.keys(), (label, actual.keys() ^ expected.keys())
    assert all(actual[k].shape == v.shape for k, v in expected.items()), label
    a, b = (torch.cat([d[k].float().flatten() for k in sorted(d)]) for d in (actual, expected))
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), label
    delta = a - b
    log(
        label,
        tensors=len(actual),
        abs_max=delta.abs().max().item(),
        rel_l2=(delta.norm() / b.norm().clamp_min(1e-20)).item(),
    )
    if strict:
        for key in actual:
            torch.testing.assert_close(
                actual[key], expected[key], atol=atol, rtol=rtol, msg=lambda m, name=key: f"{label} {name}: {m}"
            )


def ref_shards(model, gradients=False):
    if gradients:
        return {
            k: cpu(p.grad.chunk(2, dim=0)[dist.get_rank()]) for k, p in model.named_parameters() if p.requires_grad
        }
    buffers = dict(model.named_buffers())
    return {
        f"model/{k}": cpu(t if k in buffers else t.chunk(2, dim=0)[dist.get_rank()])
        for k, t in model.state_dict().items()
    }


def backward(model, optimizer, args, step, device, serial=False):
    optimizer.zero_grad(set_to_none=True)
    # With rank-distinct data the dense reference averages the two losses.
    # Input gradients stay local, so undo this factor for the reference input only.
    index = dist.get_rank() if args.distinct else 0
    indices = [0, 1] if serial and args.distinct else [index]
    local = {}
    for i in indices:
        data = sample(step, i, device)
        out = model(**data)
        loss = sum(out.loss.values())
        (loss / len(indices)).backward()
        if i == index:
            local = {name: cpu(t) for name, t in out.loss.items()}
            local["prediction"] = cpu(out.predictions[0])
            for key in ("x", "text"):
                local[f"input_grad/{key}"] = cpu(data[key].grad) * len(indices)
                assert local[f"input_grad/{key}"].norm() > 0
    if serial:
        grads = ref_shards(model, gradients=True)
    else:
        grads = {k: cpu(p.grad) for k, p in model.named_parameters() if p.requires_grad}
    for key, param in model.named_parameters():
        if key.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
            assert param.requires_grad == args.train_experts and (param.grad is not None) == args.train_experts, key
    assert all(torch.isfinite(t).all() for t in [*grads.values(), *local.values()])
    assert sum(t.norm() for t in grads.values()) > 0
    return local, grads


def observe_precision(model, trace):
    def record(name):
        def hook(module, inputs):
            trace[name] = f"{inputs[0].dtype}/{module.weight.dtype}"

        return hook

    model.pre_adapter.video_embedder.register_forward_pre_hook(record("embed"))
    model.block.layers[0].attention.linear_qkv.register_forward_pre_hook(record("qkv"))
    model.block.layers[1].mlp.moe_mlp.router.register_forward_pre_hook(record("router"))
    model.post_adapter.final_linear_audio.register_forward_pre_hook(record("head"))
    model.pre_adapter.rope.register_forward_pre_hook(lambda _, inputs: trace.update(coords=str(inputs[0].dtype)))


def run(args, device):
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    folder = Path(args.output or (Path(tempfile.gettempdir()) / f"magi2-fsdp-{os.environ['MASTER_PORT']}"))
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(73)
        seed = build("cpu", args)
        seed.block.layers[1].mlp.moe_mlp.router.expert_bias.normal_(std=0.02)
        save_file(seed.state_dict(), folder / "model.safetensors")
    dist.barrier()
    log("START", backend=dist.get_backend(), device=device, torch=torch.__version__, folder=folder, options=vars(args))
    ref = build("cpu", args, "bfloat16" if args.bf16 or args.native_bf16 else "float32")
    ref.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    ref.to(device)
    ref_opt = adam(ref)
    model, opt = sharded(args, folder)
    original = snapshot(model, opt)
    if not args.bf16:
        compare("INITIAL_SHARDS", original, ref_shards(ref), atol=0, rtol=0)
    trace, ref_trace = {}, {}
    observe_precision(model, trace)
    observe_precision(ref, ref_trace)
    log(
        "SHARDS", parameters=len(list(model.parameters())), frozen=sum(not p.requires_grad for p in model.parameters())
    )
    for step in (1, 2):
        if step == 1 or not args.bf16:
            expected, gradients = backward(ref, ref_opt, args, step, device, serial=True)
        observed, grads = backward(model, opt, args, step, device)
        log("STEP", step=step, loss=(observed["mse_video"] + observed["mse_audio"]).item())
        if step == 1:
            log("PRECISION_input/weight", serial=ref_trace, fsdp=trace)
        if step == 1 or not args.bf16:
            compare(f"STEP{step}_FORWARD_INPUT_GRAD", observed, expected, strict=not args.bf16)
            compare(f"STEP{step}_PARAM_GRAD", grads, gradients, strict=not args.bf16)
        if not args.bf16:
            ref_opt.step()
        opt.step()
        updated = snapshot(model, opt)
        weights = {k: v for k, v in updated.items() if k.startswith("model/")}
        if not args.bf16:
            compare(f"STEP{step}_UPDATED", weights, ref_shards(ref), atol=2e-5, rtol=1e-4)
        if step == 1:
            qkv = "model/block.layers.0.attention.linear_qkv.weight"
            maximum = (updated[qkv] - original[qkv]).abs().max().item()
            assert maximum > 0 and all(torch.isfinite(t).all() for t in updated.values())
            assert any(k.endswith("exp_avg") and t.norm() > 0 for k, t in updated.items())
            if not args.train_experts:
                for k in weights:
                    if k.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                        assert torch.equal(original[k], updated[k]), k
            log("ADAMW_UPDATE", max_delta=maximum)
            path = str(folder / "step1")
            extra = {"step": step, "rank": rank}
            DistributedCheckpointer.save(path, {"model": model, "optimizer": opt, "extra_state": extra})
            dist.barrier()
            log("DCP_SAVED", path=path)
            resumed, resumed_opt = sharded(args, folder, resume=True)
            target = {"model": resumed, "optimizer": resumed_opt, "extra_state": {}}
            DistributedCheckpointer.load(path, target)
            assert target["extra_state"] == extra
            compare("DCP_RESTORED", snapshot(resumed, resumed_opt), updated, atol=0, rtol=0)
        else:
            replay, replay_grads = backward(resumed, resumed_opt, args, step, device)
            compare("REPLAY_FORWARD_INPUT_GRAD", replay, observed)
            compare("REPLAY_PARAM_GRAD", replay_grads, grads)
            resumed_opt.step()
            compare("REPLAY_ADAMW", snapshot(resumed, resumed_opt), updated)
    dist.barrier()
    label = "diagnostic_only" if args.bf16 else ("native_bf16" if args.native_bf16 else "fp32")
    log("PASS", replay=True, serial_parity=label, backend=dist.get_backend())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="New directory shared by both ranks, must not already exist")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cpu-store", help="File rendezvous URI for local Gloo testing without libuv")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true", help="Measure mixed precision drift, assert only DCP replay")
    precision.add_argument(
        "--native-bf16", action="store_true", help="Keep native per-module dtypes, no FP32 master copy"
    )
    parser.add_argument("--no-input-cast", action="store_true")
    parser.add_argument("--train-experts", action="store_true")
    parser.add_argument("--distinct", action="store_true", help="One different sample per rank vs serial mean")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--fa", action="store_true", help="Ascend BF16 attention with trainable sinks")
    args = parser.parse_args()
    if args.fa and (not args.native_bf16 or args.cpu or get_device_type() != "npu"):
        parser.error("--fa requires Ascend and --native-bf16")
    torch.set_num_threads(1)
    kind = "cpu" if args.cpu else get_device_type()
    if not args.cpu and kind not in ("cuda", "npu"):
        parser.error("This check requires two accelerators or --cpu")
    assert get_device_type() == kind, (get_device_type(), kind)
    device = torch.device("cpu") if args.cpu else torch.device(kind, int(os.environ["LOCAL_RANK"]))
    if not args.cpu:
        get_torch_device().set_device(device)
    kwargs = {}
    if args.cpu and args.cpu_store:
        kwargs.update(
            init_method=args.cpu_store, rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"])
        )
    dist.init_process_group("gloo" if args.cpu else get_dist_comm_backend(), timeout=timedelta(minutes=4), **kwargs)
    try:
        config = AcceleratorConfig(dp_shard_size=2, dp_replicate_size=1)
        state = init_parallel_state_from_config(config, name="tiny-magi2")
        assert state.dp_mode == "fsdp2" and state.fsdp_size == 2
        with use_parallel_state(state):
            run(args, device)
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    main()
