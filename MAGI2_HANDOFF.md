# MAGI-2 482B 在 VeOmni 的交接

开发基线请用 [codex/magi2-npu-fa](https://github.com/Obsir/VeOmni/tree/codex/magi2-npu-fa) 的 [2c5e548](https://github.com/Obsir/VeOmni/commit/2c5e5482bd44213981733ed02acbbe1eea3fe1fe)。本分支只保存交接材料。提交上游请使用[四笔代码改动](https://github.com/ByteDance-Seed/VeOmni/compare/main...Obsir:VeOmni:codex/magi2-npu-fa)，避免混入本页和实验脚本。[第一版交接](https://github.com/Obsir/VeOmni/blob/70a59e394ae991a6b9d41421491938638bb82098/MAGI2_HANDOFF.md)对应较早的两笔提交。

## 在新环境继续

```bash
git clone --branch codex/magi2-npu-fa https://github.com/Obsir/VeOmni.git VeOmni-magi2
cd VeOmni-magi2
git rev-parse HEAD
git fetch origin codex/magi2-handoff
git archive FETCH_HEAD magi2_validation | tar -x
export PYTHONPATH="$PWD"
python -m pytest -q tests/models/diffusers/test_magi2.py
python -m pytest -q tests/models/base/test_auto_registry.py -k magi2 -rs
python -B magi2_validation/make_fixture.py --out tiny_ref.pt
```

按上游文档安装对应后端的训练与测试依赖，包括 diffusers。测试组合为 PyTorch 2.10、Transformers 5.27.0，昇腾使用 CANN 9.3.0 和支持 sink 反传的 torch_npu。Tiny 可离线生成。勿提交验证目录、样本或权重。

## 代码分支支持范围

- 通过 `Magi2Config.from_pretrained` 显式读取缺少 model_type 的[官方 482B 基座](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c)，用 `build_foundation_model` 构建。输入包括预计算的音视频特征、紧凑文本、坐标、时间特征和有效长度。可按模态计算带掩码损失。完整调用见 `test_magi2_joint_training`。
- CPU 和 CUDA 显式选择 eager 注意力。昇腾 BF16 可选 `attn_implementation="flash_attention_2"`，经 VeomniOp 注册的 bidirectional_sink 调用既有 `npu_fusion_attention_v2`。eager 保留[参考实现](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L123-L135)先计算注意力输出再按 sink 缩放的顺序。
- 路由采用 16 头 × 256 专家，每头 Top-8。保持 `moe_implementation="eager"`，使用 PyTorch grouped_mm，避免直接调用受组数限制的原生 GMM。2c5e548 保留各 Top-K 分支，修复 BF16 反传小梯度丢失，CPU、A100、昇腾均通过针对性用例。
- 已有激活重计算和路由专家冻结。首版要求每个进程处理完整序列和本地专家。并行实验及 LoRA 在下方单列，尚无完整数据管线、训练配方或 482B 加速器训练结论。

## 真实权重

只使用已有合法访问权限的权重，遵守[模型许可](https://huggingface.co/sand-ai/MAGI-2/blob/main/LICENSE)。两个脚本按索引将只读底座映射至内存，克隆需要更新的参数，均使用一条合成样本、3 个有效 token 和 1 个 padding。请先确认 Linux 主机内存与设备余量。

```bash
python -B magi2_validation/full_base.py "$MAGI2_BASE"
python -B magi2_validation/partial_npu.py "$MAGI2_BASE" eager
```

| 环境 | 实测 |
| --- | --- |
| CPU，完整 40 层 | 41 个分片、856 项张量，482,259,313,024 个参数。40 组 sink 与 36 个 router 共 75,500,032 个可训练参数，AdamW 一步全部更新，输入梯度有限且非零。视频与音频 MSE 分别为 1.751622、2.865445。进程峰值 RSS 约 125.4 GiB。 |
| 单张 Ascend 910_9382 | 真实前三层及输入输出适配器，58 项张量、15,885,838,416 个参数，eager 路径完成 3 组 sink 和 1 个 router 的反传更新，峰值已分配约 29.9 GiB。 |

## 训练精度和分布式验证

按[精度说明](magi2_validation/instructions.md)用同一份 Tiny 权重、样本和优化器比较 20 步。以下跨设备数据记录于 f348690。新版本在 A100 复跑，轨迹内 3,604 个张量与原结果逐项相等。新版本的昇腾 20 步尚待复测。

| A100 eager 对昇腾 FA，BF16 独立训练 | 平均梯度相对 L2 | 最大梯度相对 L2 | 末步累计更新相对 L2 |
| --- | ---: | ---: | ---: |
| 冻结专家 | 2.03% | 3.97% | 4.74% |
| 训练专家 | 2.44% | 10.83% | 4.95% |

训练专家时，第 14 步监督行 Top-K 集合发生变化，固定路由后该步误差降到 1.47%。另一次冻结专家、逐步使用 A100 权重的回放中，梯度偏差最高达 37.09%。应分别看权重、路由和算子误差，尚不能据此判断长期收敛。

```bash
torchrun --standalone --nproc-per-node=2 magi2_validation/magi2_fsdp.py --native-bf16 --distinct --train-experts --checkpointing
# Ascend only
torchrun --standalone --nproc-per-node=2 magi2_validation/magi2_fsdp.py --native-bf16 --distinct --train-experts --checkpointing --fa
torchrun --standalone --nproc-per-node=2 magi2_validation/magi2_sp_full.py --strategy both --backend torch_npu --padding-case
```

- FSDP2 与 DCP 在双 A100、双昇腾分别验证。原生 BF16 对不同精度模块分开包装，恢复后下一步梯度和 AdamW 状态可复现。默认混合精度策略会提前转换浮点输入，可能让 256 和 257 这样的坐标在 BF16 下相同。需要另行验证 FP32 坐标保护。
- SP 脚本对实例单独接通信并手工归并梯度。Ulysses2 和 all_gather_kv CP2 覆盖双昇腾和整段 padding，未接入正式开关，也未联合 FSDP2 验证。
- [EP2 实验](magi2_validation/ep/README.md)在单独检出中使用。缩小通道维度、保留全部 4096 专家，双 A100 与双昇腾通过 eager 路径、冻结与训练专家、重计算和反向。HF 导出键已对照，跨拓扑恢复尚待验证。
- LoRA 独立补丁在 CPU 上完成 29 项回归。早期版本在昇腾 eager 和 FA 下验证了适配器更新和重载。最新补丁仍需在昇腾复测，并验证 FSDP2 下的保存与恢复。

```bash
# Run in a separate clean checkout at 2c5e548 with magi2_validation extracted.
L=magi2_validation/lora
git apply --check "$L/magi2_lora.patch" "$L/magi2_lora_tests.patch"
git apply "$L/magi2_lora.patch" "$L/magi2_lora_tests.patch"
python -B "$L/verify_lora.py" --device cpu --backend eager --head-dim 128
```
