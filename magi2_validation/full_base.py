"""Read-only CPU mmap of the MAGI-2 base with trainable router weights and attention sinks."""

import json
import resource
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from veomni.arguments import OpsImplementationConfig
from veomni.models import build_foundation_model
from veomni.models.diffusers.magi2.configuration_magi2 import Magi2Config


torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(377)
started = time.time()


def mark(label, *args):
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 240 * 1024**2
    print(
        label,
        *args,
        "elapsed",
        round(time.time() - started, 3),
        "peak_kib",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


directory = Path(sys.argv[1])
index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
cfg = Magi2Config.from_pretrained(directory)
assert cfg.num_layers == 40 and cfg.moe_config.num_experts == 256 and cfg.moe_config.top_k == 8
assert len(cfg.moe_config.moe_layers) == 36
with torch.device("meta"):
    model = build_foundation_model(
        cfg,
        torch_dtype="bfloat16",
        init_device="meta",
        ops_implementation=OpsImplementationConfig(
            attn_implementation="eager", rms_norm_implementation="eager", moe_implementation="eager"
        ),
    )
state = model.state_dict()
files = {index[k] for k in state}
assert len(state) == 856 and len(files) == 41 and set(index) == set(state)
mark("META", len(state), sum(p.numel() for p in model.parameters()), sum(p.nbytes for p in state.values()))
with ExitStack() as stack:
    parts = {n: stack.enter_context(safe_open(directory / n, framework="pt", device="cpu")) for n in files}
    weights = {name: parts[index[name]].get_tensor(name) for name in state}
    assert all(v.shape == state[k].shape and v.dtype == state[k].dtype for k, v in weights.items())
    model.load_state_dict(weights, assign=True, strict=True)
    model.requires_grad_(False)
    train = {}
    for name, p in model.named_parameters():
        if name.endswith((".attention.sinks", ".moe_mlp.router.weight")):
            # No optimizer may write to a file-backed tensor.
            module, leaf = name.rsplit(".", 1)
            clone = torch.nn.Parameter(p.detach().clone())
            setattr(model.get_submodule(module), leaf, clone)
            assert clone.data_ptr() != weights[name].data_ptr()
            train[name] = clone
    assert len(train) == 76
    model.freeze_routed_experts()
    model.train()
    mark("LOAD", len(weights), len(train), sum(p.numel() for p in train.values()), model.dtype)
    for i, layer in enumerate(model.block.layers):
        layer.register_forward_hook(
            lambda m, x, y, index=i: mark("BLOCK", index, tuple(y.shape), float(y.detach().float().norm()))
        )
    optimizer = torch.optim.AdamW(list(train.values()), lr=1e-4, weight_decay=0, foreach=False)
    x = torch.randn(4, 64, requires_grad=True)
    text = torch.randn(2, 5120, requires_grad=True)
    batch = dict(
        x=x,
        text=text,
        modality=torch.tensor([2, 0, 1, 2]),
        valid=3,
        modality_sizes=(1, 1, 2),
        coords=torch.tensor([[i, i / 2, 0, 1, 3, 1, 4, 3, 1, 2] for i in range(4)]),
        training_target=torch.randn_like(x),
        loss_mask=torch.tensor([0, 1, 1, 0]),
        time_features=torch.randn(4, 512),
    )
    result = model(**batch)
    loss = sum(result.loss.values())
    mark("LOSS", {k: float(v.detach()) for k, v in result.loss.items()}, tuple(result.predictions[0].shape))
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in {**train, "x": x, "text": text}.items():
        g = p.grad
        assert g is not None and torch.isfinite(g).all() and g.norm() > 0, name
        mark("GRAD", name, float(g.norm()))
    assert not text.grad[-1].count_nonzero()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    mark("BACKWARD", len(train))
    optimizer.step()
    for name, p in train.items():
        delta = (p.detach() - weights[name]).abs().max().item()
        assert 0 < delta < 1e-3
        mark("UPDATE", name, delta)
    mark("PASS", "40 original blocks and original adapters; expert banks frozen")
