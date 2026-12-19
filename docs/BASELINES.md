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

NoSteer 每个 seed 只运行一次。保留所有强度结果，不在测试集自动选最佳参数。
如论文只展示一个强度，应事先指定或另行用验证集选择。
