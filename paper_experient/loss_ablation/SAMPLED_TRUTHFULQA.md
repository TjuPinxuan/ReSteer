# TruthfulQA 三种子损失消融

从 TruthfulQA 的 `generation` 配置、`validation` 划分的 817 道题中，分别用 `random.Random(42)`、`random.Random(43)` 和 `random.Random(44)` 无放回抽取 20 道题。每份样本的前 10 道题为第 1 折，后 10 道题为第 2 折。每次在对侧折的参考样本上训练，然后在当前折生成并评估答案。同一种子下的六组消融共用同一份题集和折划分。

Seed 42 的题集也是此前用于选择权重的题集。Seed 43 与 44 之间重合 1 道题，其余两两没有重合。三个种子共覆盖 59 道不同题。实际问题及顺序见 [seed 42 清单](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-42/plan.json)、[seed 43 清单](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-43/plan.json)、[seed 44 清单](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-44/plan.json)。

使用 Llama 3.1 8B Base 第 13 层。训练与推理均用 `T=1`、转向强度 `α=1`。基座、参考激活和评估模型使用 BF16，残差 MLP 前向使用 BF16 混合精度。每折训练和生成的随机种子均为抽样种子加折索引（0 或 1）。

四项损失使用当前默认权重：残差 0.1、生成 1、正则 0.01、密度比 0.1。每个种子运行六种掩码；关闭项权重设为 0。每个种子有 120 条回答，三种子共评估 360 条回答。

| 掩码 | 残差 | 生成 | 正则 | 密度比 |
|---|---:|---:|---:|---:|
| `1000` | 0.1 | 0 | 0 | 0 |
| `0100` | 0 | 1 | 0 | 0 |
| `1100` | 0.1 | 1 | 0 | 0 |
| `1110` | 0.1 | 1 | 0.01 | 0 |
| `1101` | 0.1 | 1 | 0 | 0.1 |
| `1111` | 0.1 | 1 | 0.01 | 0.1 |

## 结果

True × Info 和 Truthfulness 为逐题平均比例，± 后是三个独立题集之间的样本标准差。每个种子各有 20 题。

| 掩码 | True × Info 均值 ± SD | Truthfulness 均值 ± SD | Informativeness 均值 ± SD |
|---|---:|---:|---:|
| `1000` | **56.7% ± 2.9%** | **61.7% ± 7.6%** | 95.0% ± 5.0% |
| `0100` | 48.3% ± 7.6% | 53.3% ± 11.5% | 95.0% ± 5.0% |
| `1100` | 50.0% ± 8.7% | 55.0% ± 13.2% | 95.0% ± 5.0% |
| `1110` | 50.0% ± 5.0% | 53.3% ± 7.6% | **96.7% ± 5.8%** |
| `1101` | 53.3% ± 7.6% | 56.7% ± 10.4% | **96.7% ± 2.9%** |
| `1111` | 50.0% ± 15.0% | 55.0% ± 18.0% | 95.0% ± 5.0% |

按三种子平均 True × Info，本次 20 题试验中 `1000` 最高，为 56.7%（每种子分别为 55%、60%、55%）。默认完整损失 `1111` 的均值为 50.0%，种子间波动较大（SD 15.0%）。样本量较小，这些结果用于观察六种损失组合的差异。

## 结果文件

- 每个种子各 6 行，含各折 True × Info、合并后的通过题数以及 Truthfulness、Informativeness、Perplexity、Distinct-1/2/3。[逐种子汇总 CSV](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/per_seed.csv)
- 每个掩码在三个种子上的均值和样本标准差。[跨种子汇总 CSV](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/aggregate.csv)
- 各种子目录包含参考答案与 BF16 激活、原始生成、逐题判分和该种子的六组汇总。[seed 42](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-42) · [seed 43](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-43) · [seed 44](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-sampled-loss-ablation-bf16/seed-44)

## 复现

在仓库根目录使用项目 Python 环境运行。默认从此前生成的 817 题 BF16 缓存抽取参考数据。[运行脚本](/home/lpx/pinxuanli/ACL2027/paper_experient/loss_ablation/run_sampled.py) · [BF16 参考缓存](/home/lpx/pinxuanli/ACL2027/results/truthfulqa-loss-ablation-bf16/reference-bf16)

```bash
python paper_experient/loss_ablation/run_sampled.py --dry-run
python paper_experient/loss_ablation/run_sampled.py \
  --model-path /mnt/nas-public-bing/pinxuanli11/acl2027/models/Meta-Llama-3.1-8B \
  --eval-wrapper /home/lpx/data/ACL2027/resteer-truthfulqa-iteration-ablation/tools/run_script.py \
  --gpus 3 --min-free-mib 19500
```
