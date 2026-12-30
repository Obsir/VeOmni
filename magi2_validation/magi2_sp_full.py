"""MAGI-2 whole-model SP proof of concept, outside the built-in model flags.

From the VeOmni root containing tiny_ref.pt:
  torchrun --standalone --nproc-per-node=2 magi2_sp_full.py --strategy both
  torchrun --standalone --nproc-per-node=2 magi2_sp_full.py --strategy both --backend torch_npu
  python magi2_sp_full.py --cpu --strategy both

Both serial and parallel runs use the same device and backend. Only a rank's
local tokens pass through either transformer block in the parallel run.
"""

import argparse
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F


sys.path.insert(0, str(Path.cwd()))


class Exchange:
    """Preserve MAGI-2's local pre/post attention operations and its actual attention backend."""

    def __init__(self, op, state, valid):
        self.op, self.state, self.valid = op, state, valid

    def __call__(self, q, k, v, sinks):
        from veomni.distributed.context_parallel import all_gather_kv
        from veomni.distributed.sequence_parallel import gather_heads_scatter_seq, gather_seq_scatter_heads

        state, valid = self.state, self.valid
        if state.ulysses_enabled:
            group = state.ulysses_group
            # Q and KV have different head counts. Preserve head-to-KV ownership.
            q, k, v = (gather_seq_scatter_heads(t, seq_dim=0, head_dim=1, group=group) for t in (q, k, v))
            owned = sinks.chunk(state.ulysses_size)[state.ulysses_rank]
            out = self.op(q[:valid], k[:valid], v[:valid], owned)
            out = F.pad(out, (0, 0, 0, 0, 0, q.size(0) - valid))
            return gather_heads_scatter_seq(out, head_dim=1, seq_dim=0, group=group)

        # Replicate KV along the token axis. Keep local Q even on padding-only
        # ranks so those ranks participate in the gather's reverse collective.
        kv = all_gather_kv(torch.stack([k, v]).transpose(1, 2).contiguous(), group=state.cp_group)
        keys, values = kv.transpose(1, 2)[:, :valid].unbind(0)
        out = self.op(q, keys, values, sinks)
        invalid = torch.arange(q.size(0), device=q.device) + state.cp_rank * q.size(0) >= valid
        return out.masked_fill(invalid[:, None, None], 0)


def prepare(bundle, device, valid, state):
    from veomni.distributed.sequence_parallel import slice_input_tensor

    host = bundle["inputs"]
    ids = host["modality"]
    n = len(ids)
    mask = (torch.arange(n) < valid) & (torch.arange(n) != 7)
    data = {k: v.detach().to(device).clone() for k, v in host.items() if torch.is_tensor(v)}
    data.update(
        training_target=torch.linspace(-1, 1, host["x"].numel()).view_as(host["x"]).to(device),
        loss_mask=mask.to(device),
    )
    leaves = {key: data[key].requires_grad_() for key in ("x", "text")}
    if state:
        group = state.sp_group
        # Slice in original sequence order. Stable modality grouping is local to each slice.
        local = (n + state.sp_size - 1) // state.sp_size
        offset = state.sp_rank * local
        text_start = int((ids[:offset] == 2).sum())
        ids = slice_input_tensor(ids, 0, group=group)
        for key in ("x", "coords", "time_features", "modality", "training_target", "loss_mask"):
            data[key] = slice_input_tensor(data[key], 0, group=group)
        data["text"] = data["text"].narrow(0, text_start, int((ids == 2).sum()))
        # Pass every local row to Exchange. It alone applies the global prefix.
        # The MSE mask independently removes both original and alignment padding.
        valid = local
    data.update(valid=valid, modality_sizes=tuple(torch.bincount(ids, minlength=3).tolist()))
    return data, leaves


def forward_backward(model, bundle, device, valid, state=None):
    from veomni.distributed.sequence_parallel import reduce_sequence_parallel_loss

    data, leaves = prepare(bundle, device, valid, state)
    rows = data["x"].size(0)
    inv = data["modality"].argsort(stable=True).argsort()
    activations, hooks = {}, []
    for i, block in enumerate(model.block.layers):

        def capture(_, inputs, output, index=i):
            assert inputs[0].size(0) == rows
            activations[f"block{index}"] = output.detach()[inv]

        hooks.append(block.register_forward_hook(capture))
        if hasattr(block.mlp, "moe_mlp"):

            def capture_router(_, inputs, output):
                activations["topk"] = output[0].detach()[inv]

            hooks.append(block.mlp.moe_mlp.router.register_forward_hook(capture_router))
    out = model(**data)
    activations["prediction"] = out.predictions[0].detach()
    losses = dict(out.loss)
    if state:
        for index, key in enumerate(("mse_video", "mse_audio")):
            count = ((data["modality"] == index) & data["loss_mask"]).float().sum()
            losses[key] = reduce_sequence_parallel_loss(losses[key], count, group=state.sp_group)
    sum(losses.values()).backward()
    for hook in hooks:
        hook.remove()

    variables = {k: p for k, p in model.named_parameters() if p.requires_grad}
    variables.update(leaves)
    assert all(v.grad is not None for v in variables.values())
    if state and state.ulysses_enabled:
        for block in model.block.layers:
            unowned = block.attention.sinks.grad.chunk(2)[1 - state.sp_rank]
            assert not unowned.detach().cpu().count_nonzero()
    # VeOmni ReduceLoss scales each contribution by SP size for DP's average.
    # Explicit SUM / SP mirrors that average without requiring a DP wrapper.
    flat = torch.cat([v.grad.detach().float().flatten() for v in variables.values()])
    if state:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=state.sp_group)
        flat.div_(state.sp_size)
    gradients = dict(zip(variables, flat.cpu().split([v.numel() for v in variables.values()]), strict=True))
    record = {key: t.cpu() for key, t in activations.items()}
    return record, torch.stack([v.detach() for v in losses.values()]).cpu(), gradients


def rel(x, y):
    x, y = x.float(), y.float()
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return float((x - y).norm() / y.norm().clamp_min(1e-12))


def compare(ref, test, valid, state, args):
    serial, baseline, expected = ref
    shard, losses, grads = test
    local = len(shard["prediction"])
    offset = state.sp_rank * local
    used = max(0, min(valid - offset, local))
    assert grads.keys() == expected.keys()
    # Check each rank's complete output slice, including original padding rows.
    out = {}
    for key in ("block0", "block1", "prediction"):
        target = serial[key][offset : offset + local]
        out[key] = rel(shard[key][: len(target)], target)
    route = (serial["topk"][offset : offset + used].sort(-1).values != shard["topk"][:used].sort(-1).values).any(-1)
    keys = [
        k
        for k in grads
        if k.endswith((".sinks", "router.weight", "W_gate_up", "W_down", "linear_qkv.weight")) or k in ("x", "text")
    ]
    selected = {k: rel(grads[k], expected[k]) for k in keys}
    all_grad = rel(torch.cat(list(grads.values())), torch.cat(list(expected.values())))
    max_abs = max(float((grads[k] - expected[k]).abs().max()) for k in grads)
    label = f"{'SP' if state.ulysses_enabled else 'CP'}2 rank={state.sp_rank} dtype={args.dtype} backend={args.backend} valid={valid}"
    print(
        label,
        "local_rows",
        local,
        "local_valid",
        used,
        "MSE",
        losses.tolist(),
        "ref",
        baseline.tolist(),
        "topk_changed",
        int(route.sum()),
        "output_rel_l2",
        out,
        "all_grad_rel_l2",
        all_grad,
        "grad_abs_max",
        max_abs,
        flush=True,
    )
    print(label, "grad_rel_l2", selected, flush=True)
    assert not route.any() and all(grads[k].norm() > 0 for k in keys)
    if args.dtype == "float32":
        torch.testing.assert_close(losses, baseline, atol=2e-5, rtol=1e-4)
        for key in grads:
            torch.testing.assert_close(grads[key], expected[key], atol=2e-5, rtol=1e-4, msg=key)
        assert max(out.values()) < 1e-4 and all_grad < 1e-4
    else:
        assert rel(losses, baseline) < 0.03 and max(out.values()) < 0.03
        assert all_grad < 0.05 and max(selected.values()) < 0.10
    print("PASS", label, "grad_tensors", len(grads), flush=True)


def worker(rank, args, store=None):
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    init = {}
    if args.cpu:
        device = torch.device("cpu")
        init = dict(init_method=store, world_size=2, rank=rank)
    else:
        import torch_npu

        device = torch.device("npu", rank)
        torch.npu.set_device(device)
        print("NPU", rank, torch_npu.__version__, torch.npu.get_device_name(rank), flush=True)
    dist.init_process_group("gloo" if args.cpu else "hccl", timeout=timedelta(minutes=3), **init)
    from tests.models.tiny_configs import tiny_magi2_config
    from veomni.arguments import OpsImplementationConfig
    from veomni.arguments.arguments_types import AcceleratorConfig
    from veomni.distributed.parallel_state import (
        clear_parallel_state,
        init_parallel_state_from_config,
        use_parallel_state,
    )
    from veomni.models import build_foundation_model

    try:
        bundle = torch.load(args.fixture, map_location="cpu", weights_only=True)
        base = init_parallel_state_from_config(AcceleratorConfig(), name="reference")

        def build():
            # Construct under a non-SP state. Native SP/CP registration remains disabled.
            with use_parallel_state(base):
                model = build_foundation_model(
                    tiny_magi2_config(),
                    init_device=device.type,
                    torch_dtype=args.dtype,
                    ops_implementation=OpsImplementationConfig(
                        attn_implementation="flash_attention_2" if args.backend == "torch_npu" else "eager",
                        rms_norm_implementation="eager",
                    ),
                )
            model.load_state_dict(bundle["state_dict"], strict=True)
            if args.freeze:
                model.freeze_routed_experts()
            return model.train()

        strategies = ("ulysses", "cp") if args.strategy == "both" else (args.strategy,)
        states = {
            s: init_parallel_state_from_config(
                AcceleratorConfig(ulysses_size=2) if s == "ulysses" else AcceleratorConfig(cp_size=2), name=s
            )
            for s in strategies
        }
        cases = [bundle["inputs"]["valid"]]
        if args.padding_case:
            cases.append(4)
        for valid in cases:
            with use_parallel_state(base):
                ref = forward_backward(build(), bundle, device, valid)
            for state in states.values():
                local = build()
                for block in local.block.layers:
                    op = block.attention.veomni_attn
                    assert op.impl == args.backend
                    block.attention.veomni_attn = Exchange(op, state, valid)
                with use_parallel_state(state):
                    test = forward_backward(local, bundle, device, valid, state)
                    compare(ref, test, valid, state, args)
                dist.barrier()
        if rank == 0:
            print("COMPLETE", torch.__version__, dist.get_backend(), flush=True)
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", default="tiny_ref.pt")
    p.add_argument("--strategy", choices=("ulysses", "cp", "both"), default="ulysses")
    p.add_argument("--backend", choices=("eager", "torch_npu"), default="eager")
    p.add_argument("--dtype", choices=("float32", "bfloat16"))
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--padding-case", action="store_true", help="Also run with no valid rows on rank 1")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    args.dtype = args.dtype or ("float32" if args.backend == "eager" else "bfloat16")
    if args.backend == "torch_npu" and (args.cpu or args.dtype != "bfloat16"):
        p.error("torch_npu requires Ascend and --dtype bfloat16")
    if args.cpu:
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            mp.spawn(worker, args=(args, (Path(directory) / "store").as_uri()), nprocs=2)
    else:
        if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 2:
            p.error("Run torchrun --standalone --nproc-per-node=2")
        worker(int(os.environ["LOCAL_RANK"]), args)
