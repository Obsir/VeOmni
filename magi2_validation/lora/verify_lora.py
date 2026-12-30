"""Single-rank BF16 MAGI-2 LoRA training and adapter round trip.

Apply the LoRA experiment patch to a separate checkout before running. The native meta
checkpoint loader stages the tiny base and adapter on CPU before device transfer.
No real model weights, accelerator collectives or external data are needed.
"""

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file


TARGETS = [
    "attention.linear_qkv",
    "attention.linear_proj",
    "pre_adapter.video_embedder",
    "pre_adapter.audio_embedder",
    "pre_adapter.text_embedder",
    "post_adapter.final_linear_video",
    "post_adapter.final_linear_audio",
]


def build(backend, init, head_dim):
    from tests.models.tiny_configs import tiny_magi2_config
    from veomni.arguments import OpsImplementationConfig
    from veomni.models import build_foundation_model

    config = tiny_magi2_config()
    config.head_dim = head_dim
    impl = "flash_attention_2" if backend == "torch_npu" else "eager"
    model = build_foundation_model(
        config,
        torch_dtype="bfloat16",
        init_device=init,
        ops_implementation=OpsImplementationConfig(attn_implementation=impl, rms_norm_implementation="eager"),
    )
    assert all(layer.attention.veomni_attn.impl == backend for layer in model.block.layers), "Unexpected fallback"
    return model


def batch(device):
    data = {
        "x": torch.randn(9, 8),
        "text": torch.randn(3, 12),
        "coords": torch.tensor([[i, i / 2, 0, 1, 3, 1, 4, 3, 1, 2] for i in range(9)]),
        "modality": torch.tensor([2, 0, 1, 0, 2, 0, 1, 0, 2]),
        "time_features": torch.randn(9, 8),
        "training_target": torch.randn(9, 8),
        "loss_mask": torch.tensor([1, 1, 1, 1, 1, 0, 1, 1, 0]),
    }
    return dict({key: t.to(device) for key, t in data.items()}, valid=8, modality_sizes=(4, 2, 3))


def check(backend, device, head_dim, directory):
    from veomni.lora import VeOmniLoraModel
    from veomni.lora.state_dict import get_lora_state_dict, load_adapter_state_dict
    from veomni.models import load_model_weights
    from veomni.models.model_runtime import VeOmniModelRuntime

    torch.manual_seed(2026)
    base_path = directory / backend
    base_path.mkdir()
    adapter = str(base_path / "adapter")
    base = build(backend, "cpu", head_dim)
    for layer in base.block.layers:
        with torch.no_grad():
            layer.attention.sinks.copy_(torch.linspace(-1.7, 2.5, 4))
    save_file(base.state_dict(), str(base_path / "model.safetensors"))
    inputs = batch(device)
    base.to(device)
    with torch.no_grad():
        reference = base(**inputs).predictions[0].cpu()

    # Exercise the native runtime's LoRA setup without constructing a distributed trainer.
    runtime = VeOmniModelRuntime.__new__(VeOmniModelRuntime)
    runtime.args = SimpleNamespace(lora_config=dict(rank=4, alpha=8, lora_modules=TARGETS, bias="none"))
    runtime.model = build(backend, "meta", head_dim)
    runtime._setup_lora()
    model = runtime.model
    load_model_weights(model, str(base_path), init_device="cpu", is_peft_model=True)
    model.to(device).train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
    assert len(model.base_model.wrapped_dense) == 9 and not model.base_model.wrapped_moe
    assert len(params) == 18 and all(".lora_A." in n or ".lora_B." in n for n in params)
    assert sum(t.numel() for t in frozen.values()) == sum(p.numel() for p in base.parameters())
    assert all(p.device.type == device.type for p in model.parameters())
    assert all(p.dtype == torch.bfloat16 for n, p in params.items() if ".attention." in n)
    assert all(not p.detach().cpu().count_nonzero() for n, p in params.items() if ".lora_B." in n)
    with torch.no_grad():
        zero = model(**inputs).predictions[0].cpu()
    print(
        f"{backend} Hq/Hkv/D=4/2/{head_dim} zero_max_abs={(zero - reference).abs().max().item()} "
        f"targets=9 trainable={sum(p.numel() for p in params.values())} frozen={sum(t.numel() for t in frozen.values())}",
        flush=True,
    )
    torch.testing.assert_close(zero, reference, atol=1e-5, rtol=1e-5)

    optimizer = torch.optim.AdamW(params.values(), lr=0.002, weight_decay=0, foreach=False)
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        before = {k: p.detach().cpu().clone() for k, p in params.items()}
        loss = sum(model(**inputs).loss.values())
        assert torch.isfinite(loss.detach().cpu())
        loss.backward()
        assert all(p.grad is None for k, p in model.named_parameters() if k in frozen)
        assert all(p.grad is not None and p.grad.cpu().isfinite().all() for p in params.values())
        optimizer.step()
        changed = [k for k, p in params.items() if not torch.equal(before[k], p.detach().cpu())]
        counts = [sum(key in k for k in changed) for key in (".lora_A.", ".lora_B.")]
        print(f"{backend} step={step} loss={loss.item()} changed(A/B)={counts}", flush=True)
        assert counts == [9 if step == 2 else 0, 9], changed
        assert all(torch.equal(p.detach().cpu(), frozen[k]) for k, p in model.named_parameters() if k in frozen)

    with torch.no_grad():
        final = model(**inputs).predictions[0].cpu()
    assert torch.isfinite(final).all() and not torch.equal(final, zero)
    model.save_pretrained(adapter)
    disk = load_adapter_state_dict(adapter)
    assert len(disk) == 18 and all(".lora_A." in k or ".lora_B." in k for k in disk)
    live = {k: p.detach().cpu() for k, p in get_lora_state_dict(model).items()}
    torch.testing.assert_close(disk, live, atol=0, rtol=0)
    restored = VeOmniLoraModel.from_pretrained(build(backend, "meta", head_dim), adapter)
    load_model_weights(restored, str(base_path), init_device="cpu", is_peft_model=True, adapter_path=adapter)
    complete = {k: p.detach().cpu() for k, p in model.state_dict().items()}
    torch.testing.assert_close(restored.state_dict(), complete, atol=0, rtol=0)
    restored.to(device).train()
    with torch.no_grad():
        reload = restored(**inputs).predictions[0].cpu()
    torch.testing.assert_close(reload, final, atol=1e-5, rtol=1e-5)
    print(
        f"PASS {backend} frozen_unchanged=True adapter_tensors={len(disk)} state_equal=True "
        f"prediction_change={(final - zero).abs().max().item()} reload_max_abs={(reload - final).abs().max().item()}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["npu", "cpu"], default="npu")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--head-dim", type=int, choices=[16, 128], default=16)
    parser.add_argument("--backend", choices=["eager", "torch_npu", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "npu":
        import torch_npu

        torch.npu.set_device(args.index)
        device = torch.device("npu", args.index)
        print("NPU", torch_npu.__version__, torch.npu.get_device_name(args.index), flush=True)
    else:
        if args.backend != "eager":
            parser.error("Use --backend eager on CPU")
        device = torch.device("cpu")
    print("PyTorch", torch.__version__, "device", device, flush=True)
    with tempfile.TemporaryDirectory(prefix="magi2_lora_") as directory:
        for backend in ("eager", "torch_npu") if args.backend == "both" else (args.backend,):
            check(backend, device, args.head_dim, Path(directory))


if __name__ == "__main__":
    main()
