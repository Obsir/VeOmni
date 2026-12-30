# MAGI-2 EP2 validation

`model.diff` targets VeOmni `2c5e548`. It adds EP2 for the two expert banks and keeps the router on the regular FSDP mesh. The model uses PyTorch grouped matrix multiplication and VeOmni's eager token dispatch. The serial path retains the top-k slot gather from the base revision.

Use a clean Linux checkout with the VeOmni test dependencies and two devices on one host. Run from the repository root. Apply the patch once.

```bash
EP=magi2_validation/ep
git apply --check "$EP/model.diff"
git apply "$EP/model.diff"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
torchrun --standalone --nproc-per-node=2 "$EP/verify_ep2.py" --backend nccl --dtype fp32
torchrun --standalone --nproc-per-node=2 "$EP/verify_ep2.py" --backend nccl --dtype bf16 --full-routing --checkpointing --check-export
```

For Ascend, use `--backend hccl` with the matching PyTorch and torch_npu environment. Both ranks must print `PASS`.

The script generates a Tiny safetensors checkpoint locally and compares EP2 plus FSDP2 against serial execution on two different audio, video and text samples. It checks local weight slices, predictions, losses, input and parameter gradients, and one router update with frozen and trainable experts. Native BF16 groups linear projections separately from FP32 modules.

`--full-routing` uses 16 heads, 256 experts per head and top-8 routing while keeping the other dimensions small. No 482B weights are needed. `--check-export` verifies the in-memory HF save state, including the original router keys and VeOmni's BF16 export conversion. DCP retains EP2 runtime names. Cross-topology DCP resume and full-length memory use remain unverified.
