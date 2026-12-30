"""Single-device BF16 trajectories and optional exact same-weight replay.

One synthetic sample per step. Run CUDA first, then pass its output via
--teacher to the NPU run. Replay and forced-route diagnostics never step
the optimizer. No remote access or distributed setup is performed.
"""

import argparse
import hashlib
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F


STEPS = 20
OPTIM = dict(lr=1e-4, eps=1e-5, weight_decay=0.01, foreach=False, fused=False)
VERSION = 1


def make_data(inputs):
    """Deterministic host-generated features. Preserve geometry and modality order."""
    data, hashes = [], []
    assert inputs["valid"] == 8 and inputs["modality"].tolist() == [2, 0, 1, 0, 2, 1, 2, 0, 2]
    for step in range(STEPS):
        rng = Random(901703 + step)

        def draw(ref, rng=rng):
            return torch.tensor([2 * rng.random() - 1 for _ in range(ref.numel())], dtype=torch.float32).reshape_as(
                ref
            )

        item = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in inputs.items()}
        for name in ("x", "text", "time_features"):
            t = item[name]
            item[name] = t.float() + 0.5 * draw(t)
        item["training_target"] = draw(item["x"])
        item["loss_mask"] = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0, 0])
        item["modality_sizes"] = (3, 2, 4)
        data.append(item)
        digest = hashlib.sha256()
        for name, value in sorted(item.items()):
            digest.update(name.encode())
            if torch.is_tensor(value):
                digest.update(bytes(value.contiguous().view(torch.uint8).flatten().tolist()))
            else:
                digest.update(repr(value).encode())
        hashes.append(digest.hexdigest())
    assert len(set(hashes)) == STEPS
    return data, hashes


def metric(a, b):
    def flat(t):
        if isinstance(t, dict):
            return torch.cat([t[k].reshape(-1).double() for k in sorted(t)])
        return t.reshape(-1).double()

    if isinstance(a, dict):
        assert a.keys() == b.keys()
    a, b = flat(a), flat(b)
    err = a - b
    return dict(
        rel=float(err.norm() / a.norm().clamp_min(1e-12)),
        max=float(err.abs().max()),
        cos=float(torch.cosine_similarity(a, b, dim=0)),
        norm_ref=float(a.norm()),
        norm_test=float(b.norm()),
    )


def capture(params, grad=False):
    result = {}
    for name, p in params.items():
        value = p.grad if grad else p
        assert value is not None, name
        result[name] = value.detach().to("cpu", copy=True)
        assert result[name].isfinite().all(), name
    return result


@torch.no_grad()
def restore(params, snapshot):
    assert params.keys() == snapshot.keys()
    for key, p in params.items():
        assert p.dtype == snapshot[key].dtype and p.shape == snapshot[key].shape
        p.copy_(snapshot[key])


def one_step(model, params, batch, device, force_ids=None):
    """Return the pre-update signal and exact native-dtype gradients."""
    model.zero_grad(set_to_none=True)
    args = {k: v.to(device, copy=True) if torch.is_tensor(v) else v for k, v in batch.items()}
    for name in ("x", "text"):
        args[name].requires_grad_(True)
    perm = batch["modality"].argsort(stable=True)
    inv = perm.argsort()
    signals = {}

    def record(router, xs, out):
        ids, _ = out
        x = xs[0]
        heads = ids.shape[1]
        # Compare assignments in ORIGINAL sequence order, not modality-sorted order.
        signals["routes"] = ids.detach().cpu()[inv]
        with torch.no_grad():
            # Recompute the router boundary on CPU from the actual module input.
            w = router.weight.detach().cpu().float().reshape(heads, router.num_experts, -1)
            raw = torch.einsum("thd,hed->the", x.detach().cpu().float(), w).sigmoid()
            ranked = raw + router.expert_bias.detach().cpu().reshape(heads, router.num_experts)
            sorted_scores = ranked.sort(descending=True).values
            k = router.top_k
            signals["gap"] = (sorted_scores[..., k - 1] - sorted_scores[..., k])[inv]
        if force_ids is None:
            return None
        # Diagnostic only. Keep local sigmoid scores and their gradients, replace
        # discrete head-major expert IDs, then renormalize over those choices.
        fixed = force_ids[perm].to(device)
        local = fixed.remainder(router.num_experts)
        weights = router.weight.float().view(heads, router.num_experts, -1)
        scores = torch.einsum("thd,hed->the", x.float(), weights).sigmoid()
        selected = scores.gather(-1, local)
        signals["routes"] = force_ids
        return fixed, F.normalize(selected, p=1, dim=-1) * router.route_scale

    handle = model.block.layers[1].mlp.moe_mlp.router.register_forward_hook(record)
    try:
        output = model(**args)
        loss = sum(output.loss.values())
        loss.backward()
    finally:
        handle.remove()
    signals.update(
        loss=loss.item(),
        audio=output.loss["mse_audio"].item(),
        video=output.loss["mse_video"].item(),
        pred=output.predictions[0].detach().float().cpu(),
        dx=torch.cat([args[k].grad.detach().cpu().float().flatten() for k in ("x", "text")]),
    )
    assert torch.isfinite(loss) and signals["pred"].isfinite().all() and signals["dx"].isfinite().all()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    return signals, capture(params, grad=True)


def mismatches(a, b):
    """Ignore order within top-k, but distinguish order-only changes separately."""
    return (a["routes"].sort(-1).values != b["routes"].sort(-1).values).any(-1)


def run_case(bundle, data, device, backend, frozen, teacher):
    from tests.models.tiny_configs import tiny_magi2_config
    from veomni.arguments import OpsImplementationConfig
    from veomni.models import build_foundation_model

    attention = "flash_attention_2" if backend == "fa" else "eager"
    model = build_foundation_model(
        tiny_magi2_config(),
        torch_dtype="bfloat16",
        init_device=device,
        ops_implementation=OpsImplementationConfig(attn_implementation=attention, rms_norm_implementation="eager"),
    )
    model.load_state_dict(bundle["state_dict"], strict=True)
    expected = "torch_npu" if backend == "fa" else "eager"
    assert all(layer.attention.veomni_attn.impl == expected for layer in model.block.layers)
    if frozen:
        model.freeze_routed_experts()
    model.train()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(list(params.values()), **OPTIM)
    case = dict(states=[capture(params)], steps=[], grads=[])
    for i, sample in enumerate(data):
        sig, grad = one_step(model, params, sample, device)
        optimizer.step()
        case["steps"].append(sig)
        case["grads"].append(grad)
        case["states"].append(capture(params))
        print(f"TRAIN {backend} frozen={frozen} step={i + 1} loss={sig['loss']:.8f}", flush=True)
    assert any(not torch.equal(case["states"][0][k], v) for k, v in case["states"][-1].items())
    if teacher is None:
        return case

    torch.testing.assert_close(case["states"][0], teacher["states"][0], atol=0, rtol=0)
    # Counterfactuals run after the entire free trajectory, on the same model.
    # No optimizer state is copied, updated or required for these forward/backward calls.
    case.update(replay=[], forced_free={}, forced_replay={})
    for i, sample in enumerate(data):
        ref = teacher["steps"][i]
        restore(params, teacher["states"][i])
        same, grad = one_step(model, params, sample, device)
        same["grad_metric"] = metric(teacher["grads"][i], grad)
        case["replay"].append(same)
        for label, signal, state in (
            ("free", case["steps"][i], case["states"][i]),
            ("replay", same, teacher["states"][i]),
        ):
            if mismatches(ref, signal)[: sample["valid"]].any():
                restore(params, state)
                forced, grad = one_step(model, params, sample, device, ref["routes"])
                forced["grad_metric"] = metric(teacher["grads"][i], grad)
                case["forced_" + label][i] = forced
    print(
        "REPLAY",
        backend,
        "frozen",
        frozen,
        "forced free/replay",
        len(case["forced_free"]),
        len(case["forced_replay"]),
        flush=True,
    )
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cuda", "npu", "cpu"])
    parser.add_argument("--bundle", type=Path, default=Path("tiny_ref.pt"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--backend", choices=["eager", "fa", "both"])
    args = parser.parse_args()
    out = args.out or Path(f"multi-{args.device}.pt")
    if out.resolve() == args.bundle.resolve() or (args.teacher and out.resolve() == args.teacher.resolve()):
        parser.error("Output must be distinct from input files")
    backend = args.backend or ("both" if args.device == "npu" else "eager")
    if args.device != "npu" and backend != "eager":
        parser.error("FA requires NPU")
    if args.device == "npu":
        import torch_npu

        torch.npu.set_device(args.index)
        print("torch_npu", torch_npu.__version__, flush=True)
    if args.device == "cuda":
        torch.cuda.set_device(args.index)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_num_threads(1)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    data, digests = make_data(bundle["inputs"])
    mask = data[0]["loss_mask"].bool() & (data[0]["modality"] != 2)
    manifest = dict(
        version=VERSION,
        steps=STEPS,
        hash=hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        samples=digests,
        optim=OPTIM,
        valid=data[0]["valid"],
        active=mask.tolist(),
    )
    trace = dict(manifest=manifest, device=args.device, torch=str(torch.__version__), cases={})
    print("ENV", args.device, torch.__version__, manifest["hash"], flush=True)
    if args.teacher:
        teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)
        assert teacher["manifest"] == manifest, "Sample, optimizer or checkpoint mismatch"
        trace["teacher_hash"] = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    for frozen in (True, False):
        suffix = "fr" if frozen else "tr"
        for impl in ("eager", "fa") if backend == "both" else [backend]:
            source = teacher["cases"]["eager-" + suffix] if args.teacher else None
            trace["cases"][impl + "-" + suffix] = run_case(bundle, data, args.device, impl, frozen, source)
            torch.save(trace, out)
    print("COMPLETE", out, out.stat().st_size, list(trace["cases"]), flush=True)


if __name__ == "__main__":
    main()
