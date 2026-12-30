"""Two-rank MAGI-2 EP2 + FSDP2 check with a synthetic checkpoint and a serial reference."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor, Shard


BANKS = {f"block.layers.1.mlp.moe_mlp.{name}" for name in ("W_gate_up", "W_down")}


def build(args, device):
    from tests.models.tiny_configs import tiny_magi2_config
    from veomni.arguments import OpsImplementationConfig
    from veomni.models import build_foundation_model

    cfg = tiny_magi2_config()
    if args.full_routing:
        cfg.moe_config.num_heads = 16
        cfg.moe_config.num_experts = 256
        cfg.moe_config.top_k = 8
        cfg.moe_config.split_merge_intermediate_size = 256
    return build_foundation_model(
        cfg,
        torch_dtype="float32" if args.dtype == "fp32" else "bfloat16",
        init_device=device,
        ops_implementation=OpsImplementationConfig(attn_implementation="eager", rms_norm_implementation="eager"),
    ).train()


def sample(rank, device):
    rng = torch.Generator().manual_seed(817 + rank)
    rows = [0, 1, 2, 4, 5, 6] if rank else list(range(7))

    def randn(n, width):
        return torch.randn(n, width, generator=rng)

    return dict(
        x=randn(7, 8)[rows].to(device).requires_grad_(),
        text=randn(3, 12).to(device).requires_grad_(),
        coords=torch.tensor([[i, i / 2, 0, 1, 3, 1, 4, 3, 1, 2] for i in rows], device=device),
        modality=torch.tensor([2, 0, 1, 0, 2, 0, 2])[rows].to(device),
        modality_sizes=(3 - rank, 1, 3),
        time_features=randn(7, 8)[rows].to(device),
        valid=len(rows) - 1,
        training_target=randn(7, 8)[rows].to(device),
        loss_mask=torch.tensor([1, 1, 1, 1, 1, 0, 1])[rows].to(device),
    )


def full(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def canonical(name):
    return name.replace(".mlp.router.", ".mlp.moe_mlp.router.")


def check(args, state, device, folder, ref, frozen):
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.utils.save_safetensor_utils import get_model_save_state

    rank = state.ep_rank
    ref.zero_grad(set_to_none=True)
    for key, param in ref.named_parameters():
        param.requires_grad_(not frozen or key not in BANKS)
    model = build(args, "meta")
    if frozen:
        model.freeze_routed_experts()
    model = build_parallelize_model(
        model,
        init_device="meta",
        weights_path=folder,
        extra_parallel_stream_load=True,
        mixed_precision=MixedPrecisionConfig(enable=False),
        basic_modules=["GroupedLinear"] if args.dtype == "bf16" else [],
        enable_gradient_checkpointing=args.checkpointing,
        enable_reentrant=False,
    )
    assert {k for k, spec in model._fqn2spec_info.items() if isinstance(spec.placement, Shard)} == BANKS
    layer = model.block.layers[1].mlp
    router = layer.router.weight
    assert router.dtype == torch.float32 and router.device_mesh.size() == 2
    assert layer.moe_mlp.W_gate_up.device_mesh.size() == 1

    def local(key, tensor):
        return tensor.chunk(2, dim=0)[rank] if key in BANKS else tensor

    weights = ref.state_dict()
    assert set(map(canonical, model.state_dict())) == set(weights)
    for name, value in model.state_dict().items():
        expected = local(name, weights[canonical(name)])
        torch.testing.assert_close(full(value).cpu(), expected.cpu(), atol=0, rtol=0, msg=name)
    if args.check_export:
        saved = get_model_save_state(model, dict.fromkeys(weights, 1), parallel_state=state)
        assert set(saved) == set(weights)
        for name, value in saved.items():
            torch.testing.assert_close(full(value).cpu(), weights[name].bfloat16().cpu(), atol=0, rtol=0, msg=name)

    samples = [sample(r, device) for r in range(2)]
    outputs = [ref(**s) for s in samples]
    sum(sum(out.loss.values()) for out in outputs).backward()
    batch = sample(rank, device)
    out = model(**batch)
    sum(out.loss.values()).backward()
    tolerance = dict(atol=2e-5, rtol=1e-4) if args.dtype == "fp32" else dict(atol=0.002, rtol=0.03)
    errors = {}

    def compare(name, actual, expected):
        a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
        errors[name] = (a - b).abs().max().item()
        torch.testing.assert_close(a, b, msg=lambda msg: f"{name}: {msg}", **tolerance)

    compare("prediction", out.predictions[0], outputs[rank].predictions[0])
    for key, loss in out.loss.items():
        compare(key, loss, outputs[rank].loss[key])
    for key in ("x", "text"):
        compare("d_" + key, batch[key].grad, samples[rank][key].grad)
        assert batch[key].grad.float().cpu().norm() > 0
    targets = dict(ref.named_parameters())
    for name, param in model.named_parameters():
        target = targets[canonical(name)]
        assert param.requires_grad == target.requires_grad
        if frozen and name in BANKS:
            assert param.grad is None and target.grad is None
        else:
            # FSDP averages parameter gradients across ranks. Input gradients stay per sample.
            compare(name, full(param.grad), local(name, target.grad) / 2)
    assert full(router.grad).float().cpu().norm() > 0
    before = full(router.detach()).cpu().clone()
    torch.optim.SGD(model.parameters(), lr=0.01, foreach=False).step()
    assert not torch.equal(before, full(router.detach()).cpu())
    worst = max(errors, key=errors.get)
    print(f"rank={rank} frozen={frozen} keys={len(weights)} max_abs={errors[worst]:.6g} worst={worst}", flush=True)


def run(args, device, url="env://"):
    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state

    rank = int(os.environ["LOCAL_RANK"])
    torch.manual_seed(481)
    ref = build(args, "cpu")
    assert ref.get_parallel_plan() is None
    ref.block.layers[1].mlp.moe_mlp.router.expert_bias.uniform_(-0.15, 0.15)
    dist.init_process_group(args.backend, init_method=url, rank=rank, world_size=2)
    try:
        state = _init_parallel_state(dp_size=2, dp_shard_size=2, device_type=device.type, extra_parallel_sizes=(2,))
        assert state.ep_rank == rank and args.backend in dist.get_backend_config(state.ep_group).lower()
        ref.to(device)
        for value in ref.state_dict().values():
            dist.broadcast(value, src=0, group=state.ep_group)
        with tempfile.TemporaryDirectory() as folder:
            save_file({k: t.cpu() for k, t in ref.state_dict().items()}, Path(folder) / "model.safetensors")
            for frozen in (True, False):
                check(args, state, device, folder, ref, frozen)
                dist.barrier(group=state.ep_group)
        print(
            f"PASS rank={rank} backend={args.backend} dtype={args.dtype} experts={4096 if args.full_routing else 8}",
            flush=True,
        )
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nccl", "hccl"), required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--full-routing", action="store_true")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--check-export", action="store_true")
    args = parser.parse_args()
    if os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
        parser.error("Use torchrun --standalone --nproc-per-node=2")
    index = int(os.environ["LOCAL_RANK"])
    if args.backend == "hccl":
        import torch_npu  # noqa: F401

        torch.npu.set_device(index)
        run(args, torch.device("npu", index))
    else:
        torch.cuda.set_device(index)
        run(args, torch.device("cuda", index))
