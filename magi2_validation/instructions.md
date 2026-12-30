# MAGI-2 Tiny parity check

Run from the VeOmni repository root with its test dependencies installed. Use PyTorch 2.10 and Transformers 5.27. The two-layer fixture contains synthetic video, audio and text features. No pretrained weights are required.

## Prepare the fixture once on CPU

```sh
export PYTHONPATH="$PWD"
python -B magi2_validation/make_fixture.py --out tiny_ref.pt
```

Keep the same `tiny_ref.pt` file for all runs. The reference archive generated on PyTorch 2.10.0+cpu has SHA-256 `a7b183a2281c975c10bdc38abe029d6ce34260446b16f1905e47567134761bb3`. Serialization can vary across versions and filenames. To compare tensors against an existing fixture, pass `--check-against original.pt` and choose a different output path.

## Compare 20 training steps

Use one allocated device per process. On each host set `PYTHONPATH` to the repository root. Run CUDA first. Copy the original fixture and CUDA trace unchanged to the Ascend host before starting the NPU run. Use `--index` to select a visible device.

```sh
python -B magi2_validation/train_multi.py cuda --out multi-cuda.pt
python -B magi2_validation/train_multi.py npu --teacher multi-cuda.pt --out multi-npu.pt
```

The NPU run tests eager and fused sink attention. Use `--backend eager` if the fused kernel is unavailable. For a CPU-only check, use `cpu` in both commands with distinct filenames and pass the first trace as the second run's teacher.

## Regenerate the report on CPU

```sh
python -B magi2_validation/report_multi.py multi-cuda.pt multi-npu.pt --out multi-report.json
```

The report also writes `multi-report.csv`. `fr` freezes both routed expert banks and `tr` trains every parameter. `free` compares independent AdamW trajectories. `replay` compares gradients at the reference weights before each update. For a changed top-k set, an extra diagnostic fixes the expert IDs and recomputes local scores without updating the optimizer. `active_flips` counts changed token-head pairs on supervised rows. These synthetic measurements do not establish convergence.
