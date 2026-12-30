"""Create the seeded MAGI-2 Tiny BF16 checkpoint and synthetic three-modality inputs on CPU."""

import argparse
import tempfile
from pathlib import Path

import torch

from tests.models.tiny_configs import tiny_magi2_config
from veomni.arguments import OpsImplementationConfig
from veomni.models import build_foundation_model


def make_fixture():
    torch.set_num_threads(1)
    torch.manual_seed(937)
    config = tiny_magi2_config()
    with tempfile.TemporaryDirectory() as directory:
        config.save_pretrained(directory)
        model = build_foundation_model(
            directory,
            torch_dtype="bfloat16",
            init_device="cpu",
            ops_implementation=OpsImplementationConfig(attn_implementation="eager", rms_norm_implementation="eager"),
        )
    inputs = dict(
        x=torch.randn(9, 8),
        text=torch.randn(4, 12),
        coords=torch.tensor([[i / 2, i, 0, 1, 3, 1, 4, 3, 1, 2] for i in range(9)]),
        time_features=torch.randn(9, 8),
        modality=torch.tensor([2, 0, 1, 0, 2, 1, 2, 0, 2]),
        valid=8,
    )
    with torch.no_grad():
        for layer in model.block.layers:
            layer.attention.sinks.copy_(torch.linspace(-2.5, 3.5, 4))
        model.block.layers[1].mlp.moe_mlp.router.expert_bias.copy_(torch.linspace(-0.25, 0.25, 8))

    activations = {}

    def capture(name):
        def save(_, args, output):
            activations[name] = output.detach().flatten(1).clone()

        return save

    for name, module in model.named_modules():
        if name in {
            "pre_adapter.rope",
            "post_adapter",
            "block.layers.0",
            "block.layers.1",
            "block.layers.1.mlp.moe_mlp",
        } or name.endswith((".attention", ".mlp")):
            module.register_forward_hook(capture(name))
    prediction = model(**inputs).predictions[0].detach()
    keys = (
        "num_layers",
        "hidden_size",
        "head_dim",
        "num_heads_q",
        "num_heads_kv",
        "video_in_channels",
        "audio_in_channels",
        "text_in_channels",
        "intermediate_size",
        "mm_layers",
        "use_multimodal_rope",
        "mhc_config",
        "moe_config",
    )
    schema = {key: value for key, value in config.to_dict().items() if key in keys}
    return dict(
        config=schema,
        state_dict=model.state_dict(),
        inputs=inputs,
        predictions=prediction,
        activations=activations,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tiny_ref.pt"))
    parser.add_argument(
        "--check-against",
        type=Path,
        help="Compare all inputs and state entries with a prior fixture",
    )
    args = parser.parse_args()
    if args.check_against and args.out.resolve() == args.check_against.resolve():
        parser.error("Choose an output path distinct from the comparison fixture.")
    bundle = make_fixture()
    if args.check_against:
        previous = torch.load(args.check_against, map_location="cpu", weights_only=True)
        for name in ("state_dict", "inputs"):
            torch.testing.assert_close(bundle[name], previous[name], rtol=0, atol=0)
            print(f"MATCH {name} entries={len(bundle[name])}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)
    print(f"Saved {args.out} with PyTorch {torch.__version__}")


if __name__ == "__main__":
    main()
