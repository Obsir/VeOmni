# MAGI-2 482B 在 VeOmni 的开发交接

这份文档保留在 [交接分支](https://github.com/Obsir/VeOmni/tree/codex/magi2-handoff)。继续开发请检出 [代码分支](https://github.com/Obsir/VeOmni/tree/codex/magi2-482b)。提交上游时只从代码分支选取变更。

## 换环境后先跑一次 Tiny

```bash
git clone --branch codex/magi2-482b https://github.com/Obsir/VeOmni.git VeOmni-magi2
cd VeOmni-magi2
git rev-parse HEAD
git log -2 --oneline
git fetch origin codex/magi2-handoff
git show FETCH_HEAD:MAGI2_HANDOFF.md
```

本轮基于 [ByteDance-Seed/VeOmni c421b175](https://github.com/ByteDance-Seed/VeOmni/commit/c421b175084bc529d3b7013af8ab80d844260109)。第一笔 [42b98d2](https://github.com/Obsir/VeOmni/commit/42b98d24a3a31fc5056b16379c2a00ce44df4a08) 提供配置、四轴部分 RoPE、带可训练 sinks 的双向 GQA、多头 MoE 和数值测试。第二笔 [8370bb1](https://github.com/Obsir/VeOmni/commit/8370bb18444ab296fbedd9a9ab583f1603bdee02) 接入注册、mHC、可训练 DiT、损失、专家冻结和加载测试。两笔可以分别审阅。运行完整入口需要第二笔。

按仓库说明安装对应平台的训练依赖，包括 diffusers。已验证 Linux、PyTorch 2.10 和 Transformers 5.27.0 的组合。Tiny 测试无需下载权重。

```bash
python -m pytest -q tests/models/diffusers/test_magi2.py tests/models/base/test_auto_registry.py -k magi2 -rs
make quality check-agent-docs
for path in tasks veomni tests; do
  python3 tests/special_sanity/check_device_api_usage.py -d "$path" || exit 1
done
```

### 输入和权重

适配对象是 [sand-ai/MAGI-2 的 482B base](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c)，和 114B Preview、MagiAttention 项目无关。[官方推理实现](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py) 提供结构及键名参照。真实权重的使用遵循[官方许可](https://huggingface.co/sand-ai/MAGI-2/blob/b2622a9d6c127c66ca73d28a73fdd7050f9e171c/LICENSE)。仓库不含权重、数据集或机器凭据。

官方配置没有 `model_type`。将 `MAGI2_BASE` 指向含 `config.json` 和 `model.safetensors.index.json` 的目录，显式读入配置后走注册入口。此例只在 meta 上构图。

```python
import os
import torch

from veomni.arguments import OpsImplementationConfig
from veomni.models import build_foundation_model
from veomni.models.diffusers.magi2.configuration_magi2 import Magi2Config

config = Magi2Config.from_pretrained(os.environ["MAGI2_BASE"])
with torch.device("meta"):
    model = build_foundation_model(
        config,
        init_device="meta",
        torch_dtype="bfloat16",
        ops_implementation=OpsImplementationConfig(
            attn_implementation="eager", rms_norm_implementation="eager"
        ),
    )
assert len(model.state_dict()) == 856
assert sum(p.numel() for p in model.parameters()) == 482_259_313_024
model.freeze_routed_experts()
assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 18_402_845_056
```

可运行的前后向和 AdamW 示例见 [test_magi2_joint_training](tests/models/diffusers/test_magi2.py)。模型接收已编码的特征。调用者负责加噪、时间特征、坐标、训练目标与参考帧掩码。

- `x` 和 `training_target` 为 [L, 64]，视频使用前 48 通道，音频使用 64 通道。文本另传 [N_text, 5120]，包含文本 padding。
- `modality` 中视频、音频、文本各是 0、1、2。`coords` 为 [L, 10]。`valid` 是有效前缀长度。建议在主机上提供含 padding 的 `modality_sizes`。参考帧的 `loss_mask` 设为零。
- 支持等样本数的多列 list 微批。样本内先对视频和音频分别计算均方误差，再按样本取均值。样本缺某模态时该项为零。冻结路由专家要显式调用 `freeze_routed_experts()`，仅冻结两块专家矩阵，保留路由器和输入梯度。

### 已验证与边界

| 项目 | 已有证据 | 仍需验证 |
| --- | --- | --- |
| 模型和权重 | 41 个分片头与 856 个状态张量的名称、形状和 dtype 一致。Tiny 的 safetensors 通过 VeOmni 加载。 | 完整权重分布式加载、保存和续训。 |
| 数值 | 两层 Tiny 与官方单进程 BF16 前向对照逐元素一致。对照用数学注意力替代官方 FA。 | 真实 FA 的前向和反向，尤其是 sink 梯度。 |
| 训练 | Linux 定向测试 12 通过，通用 HF 参考配置测试缺上游实现，跳过 1 项。A3 单卡 CANN 9.3.0 上的 FP32 冻结、BF16 冻结加重计算、BF16 训练专家加 NPU RMSNorm 都完成一步 AdamW。与同权重 CPU 的预测最大绝对差 2.69e-7 以内。 | A5 与 A100 实测、吞吐与长序列显存。A3 出现整数 ArgSort 的 AiCPU 回退提示。 |
| 框架 | 已有 VeOmni 注册、RMSNorm 算子选择、激活重计算、按块包装提示。 | EP、SP/CP 和 FA 暂未接入。FSDP2 训练、LoRA 注入、条件模型和端到端 DiTTrainer 未打通。 |

不要对这个版本直接启动 `train_dit.py` 做全模型训练。只把运行时并行开关打开无法正确分片。路由专家共 864 GiB，全部状态张量合计约 898.81 GiB。即使 8 卡理想均分，也要约 112.35 GiB/卡，仅计算权重及 buffer。冻结专家可省下对应梯度和优化器状态，权重仍要加载。

## 下一轮先做两项可独立验收的实验

**第一项在单卡检验带 sink 的注意力反向。第二项在两卡检验专家通信和切片加载。** 单卡可先开跑，不依赖完整权重。两条线可并行，合入前都要和串行参考对齐。1A 已做首轮独立算子测试，以下列出完整验收范围。

| 顺序 | 实验 | 最小输入和通过条件 |
| --- | --- | --- |
| 0 | 固定参考 | 用同一个 CPU 生成的 Tiny state dict 和输入，保存种子、输入哈希、逐层输出、两项 loss、各组梯度、一步更新后的参数。区分 FP32、BF16 和重计算。换设备时复用张量文件，不能只复用随机种子。 |
| 1A | 单卡 FA | 64 个 Q 头、8 个 KV 头、头维 128，17 行中 15 行有效。使用非均匀和极端 sink、不同有效长度、填充扰动。分别比较输出及 dQ/dK/dV/dsink。先验证设备算子的能力，再接 VeOmni 的选择器。 |
| 1B | EP2 | 按 token 和头展平为 [T × 16, 512]。先固定路由表验证分发、重排和还原，再放开真实路由。两 rank 取不同样本，包含无音频、不同 token 数、空专家和偏斜路由。分别测试冻结和可训练，核验 router、输入及本地专家梯度。 |
| 2 | EP2 与 FSDP2 | 从设计阶段就固定专家组与数据并行组。先独立测分发，再包 FSDP2，单独检查 FP32 router、sinks、投影与聚合精度。比较重计算开关和一次优化器更新，保存并恢复后验证下一步。资源允许时加 2 × 2 网格，区分组内与组间归约。 |
| 3 | Ulysses SP2 | GQA 按头交换，sink 取本 rank 的 Q 头。先按全局坐标构造 RoPE，检查有效前缀、跨分片的模态与 padding、输出还原及 sink 梯度。序列切片的 loss 和梯度不得重复计数。 |
| 4 | CP、LoRA 和训练器 | 需要单独验证 CP 分块 softmax 的全局归一化、sink 只计一次、全局合并后再执行舍入。LoRA 先处理 GroupedLinear 和专家参数名，再验证零增量等价、可训练参数白名单与导出。条件模型和 `process_condition` 补齐后再验收 DiTTrainer。 |

### 三个平台如何分工

各平台独立测试，先记录卡数、可用显存、互联、驱动、CANN 或 CUDA、torch 和算子版本。仅有单卡时先做 0 和 1A。没有必要等三台机器同时空闲。

- **A3** 复用已有单卡 Tiny 结果。优先拿两卡做 1B，然后在相同输入上做 2。记录整数排序回退、不同本地专家数和零 token 的行为。
- **A5** 先跑同权重单卡回归，核实 NPU RMSNorm、融合注意力和分组矩阵乘实际命中的内核。优先复核真实首层的加载峰值及按 rank 切片，再验证 EP2。更多卡可测 EP8。
- **A100** 用 FP32 eager 和同一份 BF16 输入做独立对照。先检查所装 FA 版本是否有可用的反向路径，再对齐 EP2 和 SP2。按可用内存选择真实单层实验，不能从单层通过推断整模可训练。

### 注意力验收

令 `P = softmax(z)`，`O = round_bf16(P @ V)`，`g = sigmoid(logsumexp(z) - s)`，输出是 `round_bf16(g * O)`。在这个精度顺序下，除了普通注意力反向，logits 还要收到 `P * g * (1-g) * dot(dY, O)`。每个头的 sink 梯度取同一标量沿有效查询行求和的相反数。仅取已分离的 LSE 来算缩放会漏掉 Q、K 的一条梯度路径。不能将前向可用、反向支持 LSE、反向支持可训练 sink 当成同一个能力。

在已检查的 torch-npu 2.10 开发版算子声明中，`npu_fusion_attention_v2` 与 `npu_fusion_attention_grad_v2` 都有可选的 `sink`。VeOmni 当前的标准 Ascend FA 包装没有为本模型接入它。先验证原生接口是否真的支持该硬件、双向 GQA、FP32 sink 和自动微分。如果支持，再核对普通注意力和缩放的舍入顺序。签名存在只能作为测试线索。

本轮 CPU 反例使用种子 187、64Q/8KV、头维 128、17 行中 15 行有效，sink 从 -2.5 到 5。FP32 断开 LSE 路径后 dQ 和 dK 最大绝对差约 0.49 和 0.48。把 FA 反向的行内积替换成对舍入后最终输出的内积，在该 BF16 数学模拟中 dK 最大绝对差为 0.015625。这是公式对照，尚未执行设备 FA 内核。

#### A3 单卡首轮算子实测

CANN 9.3.0、torch 2.10.0、torch-npu 2.10.0.post7.dev20261029。仅调用原生 `npu_fusion_attention_v2`，模型分支仍用 eager。实际加载的 libascendcl 和 libnnopbase 均来自 9.3.0。CPU 参考为本分支的 `attention_with_sinks`。每个用例重新设 CPU 种子 187，依次采样 [N+2, H, 128] 的 Q、K、V，H 分别取 64、8、8。转 BF16 后仅将前 N 行送给融合算子，使用和参考相同的随机输出梯度。普通和极端 sink 为 64 个等间距 FP32 值，区间分别取 [-2.5, 5] 和 [-20, 20]。

TND 布局下 N 取 1、15、128、257、512，每个长度各两组。单序列设置 `actual_seq_qlen=[N]`、`actual_seq_kvlen=[N]`、`scale=128**-0.5`、`keep_prob=1.0`，无因果掩码，传入可训练的 `sink`。用 `torch.autograd.grad` 验证四个输入的梯度。下表为每项相对 L2 误差的最大值，按组分列。

| 有效长度 | 输出 | dQ | dK | dV | dsink |
| --- | --- | --- | --- | --- | --- |
| 15、128、257、512 | 0.315% | 0.337% | 0.329% | 0.318% | 0.172% |
| 1 | 0.099% | 1.306% | 1.115% | 0.306% | <0.001% |

10 组的输出与梯度均有限。另测 BNSD 常规 15 行，四项梯度均返回，误差与对应 TND 用例相近。**长度 1 和极端 sink 下的 dQ、dK 偏差须继续定位。** 这轮没有验证同一批拼接多段、模型反向、性能或跨设备一致性，不能据此默认启用融合后端。

先在 FP32 小样本对照显式数学实现。BF16 同时记录与同设备 eager、统一 FP32 参考的绝对误差和相对 L2，逐项报告 Q/K/V/sink，不能只看总 loss。区分替换普通注意力输出参与反向的近似与精确梯度。确认融合内核命中并记录峰值显存后再对序列长度做倍增测试。

### EP 验收

- Router 与专家 bank 分开管理，避免把 router 也沿专家维切分。保留 checkpoint 原有名称或提供双向映射。全局专家编号是 `256 * head + local_id`。每个原始 token 有 16 × 8 次专家选择。FP32 sigmoid 分数加 bias 只用于选路，权重归一化使用原始分数。
- 复用 `veomni/distributed/moe/moe_layer.py` 的分发逻辑，先测小输入。检查是否构造巨型 one-hot，是否把 FP32 路由权重提前降精度，以及分组算子对空专家和偏移 dtype 的限制。对照 `ParallelPlan` 和已有按 rank 读取 safetensors 的实现。
- 串行参考将所有 rank 的样本放入同一微批，保留每样本对每模态的平均，再对全局样本求均值。设第 r 个 rank 有 n_r 个样本，逐样本损失之和为 S_r，串行目标为 sum(S_r) / sum(n_r)。若两 rank 的稠密梯度按平均归约，对应的本地反向标量是 2 × S_r / sum(n_r)。混合精度的缩放应在比较前还原。不要改为按 token 数加权。记录每个张量的通信组和归约因子。专家已经接收跨 rank 的 token，不能机械地对专家、router 和输入梯度套同一除数。
- 比较全局 top-k 和权重、各 rank 收发计数、输出顺序、各类梯度、去重后的全局梯度范数、一次更新与恢复后的下一步。将固定 ID 的通信测试与浮点路由的 top-k 翻转分开报告。验证重计算不改变路由和通信顺序。
- 固定 FP32 路由的 Tiny 对照先使用仓库的 eager 数值容差。BF16 先测同设备基线再确定各项容差。出现非有限值、重复计数、冻结专家有梯度、需要梯度的输入被截断、空专家或缺模态导致挂起时，停止扩大规模。

### 最小真实权重实验

第一个 MoE 在 `block.layers.2.mlp.moe_mlp`。只需 `model-00004-of-00041.safetensors`。两个 bank 分别为 BF16 [4096, 4096, 512] 和 [4096, 512, 2048]。每行合计 6 MiB。完整复制的 FP32 router 和 bias 为 8 MiB 加 16 KiB。使用切片读取以避免整模分配。

```python
from pathlib import Path

from safetensors import safe_open


def read_first_expert_shard(base, rank, ep_size):
    assert ep_size in (2, 8) and 0 <= rank < ep_size
    path = Path(base) / "model-00004-of-00041.safetensors"
    prefix = "block.layers.2.mlp.moe_mlp."
    lo, hi = rank * 4096 // ep_size, (rank + 1) * 4096 // ep_size
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = {k: f.get_tensor(prefix + k) for k in ("router.weight", "router.expert_bias")}
        for k in ("W_gate_up", "W_down"):
            state[k] = f.get_slice(prefix + k)[lo:hi]
    return state
```

1. 先用一个 [1, 8192] 的合成输入和完整 router，选中 128 个全局专家。按 ID 逐行读取配对权重，约 768 MiB，逐专家线性计算作独立参考。比较输出和冻结时的输入梯度。
2. 真正的 EP2 每 rank 读 2048 行，两块 bank 共 12 GiB。EP8 每 rank 读 512 行，共 3 GiB。额外统计 router、激活、通信缓冲及训练状态。检查读入范围、首尾行、加载峰值和通信计数。按头均分时每个源 rank 向每个目的 rank 发送 `T_local * (16 / ep_size) * 8` 行，前提是没有丢弃或去重。
3. 每项结果记录 commit、环境、输入哈希、精度、并行组、误差、卡上峰值、主机峰值、稳定步耗时和实际内核。单层实验只能证明该层的加载、计算和分发。全模型验收仍需独立的内存预算、权重加载和训练恢复记录。
