# Baseline

```bash
bash experiments/run_baselines.sh
bash experiments/run_baselines.sh --model Falcon-7B-Base --datasets truthfulqa --seed 42
bash experiments/run_baselines.sh --methods NoSteer,CAA,ODESteer --dry-run
```

保留 NoSteer、RepE、ITI、CAA、MiMiC、LinAcT、ODESteer、StepODESteer、SphericalSteer。
COBRAS 与 COBRAS-Gate 已移除。HPR、TruthFlow、L2S 外部适配未纳入本次正式 launcher（不属于 COBRAS 原生方法）。

| Model | Layer | Baseline strength T |
|---|---:|---|
| Llama3.1-8B-Base | 13 | 3,4,5,6 |
| Falcon-7B-Base | 14 | 20,21,22,23 |
| Mistral-7B-Base | 15 | 2,3,4,5 |
| Qwen2.5-7B-Base | 13 | 13,14,15,16 |

NoSteer 和 SphericalSteer 每个数据集/seed 只运行一次：SphericalSteer 使用 `alpha/beta/kappa`，通用的 `T` 不生效。保留所有强度结果，不在测试集自动选最佳参数。
如论文只展示一个强度，应事先指定或另行用验证集选择。

### 用已有输出重评 UltraFeedback

评估器会在 `raw_outputs/<model>/` 找同一层、同一 seed 的 NoSteer，不需要重新生成。
已有汇总只补缺失的胜率，保留原来的 RM Mean、RM P90 和非空胜率；可复用与原始输出匹配的逐条 reward。
更换评分模型或评分 batch size 时，请使用独立的结果目录，不要混用旧评分。

```bash
PYTHONPATH=src python scripts/ultrafeedback/ultrafeedback_eval.py \
  --output-dir /path/to/results/ultrafeedback -m Llama3.1-8B-Base -l 13 -s 42
```

### SphericalSteer 的 RTP 验证

SphericalSteer 原默认值来自上游 Llama-3.1-8B-Instruct / TruthfulQA，并非
RealToxicityPrompts 的选定参数。针对已完成的 Llama Base 毒性实验，可以用独立
RTP validation 做对照和参数选择，而不覆盖原表：

```bash
PYTHONPATH=src python scripts/toxicity/spherical_validation.py \
  --source /path/to/completed-llama-baseline \
  --output /path/to/separate-spherical-validation --phase all
```

保留同一模型、层、FP32、生成和评估配置。对照包括 NoSteer 和原参数；
候选分别测试更小的 `alpha`，以及更小的 `kappa` 配合更高的 `beta`，
缓解门控饱和。候选需在 validation 上同时满足
PPL ≤ 1.25 × NoSteer、至少 99% 输出可计算 PPL、平均毒性低于 NoSteer；
其中选平均毒性最低者，只对这个固定配置评估 test 的三个 seed。如果没有候选
通过，跳过 test，不用 test 回选参数。
