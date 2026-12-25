# 16 位低显存 Baseline

这是原 baseline 的独立运行入口。沿用原有模型、层、数据集、方法、强度和默认 seeds（42、43、44），不改原 launcher 或覆盖原实验结果。生成和评估默认使用 **FP16 权重、batch size 1**，可用 `--dtype bfloat16` 改为 BF16。已有参考激活可直接复用：steering 在 CPU 用 FP32 拟合，推理时 steering 算子也用 FP32 并将结果转回模型 dtype，PPL 的交叉熵用 FP32。

## 启动

在已安装项目依赖的 Python 环境中，从仓库根目录运行。准备好的 prompts 和激活默认从 `data/` 读取，也可用 `--data-dir` 指向一个含 `truthfulqa/`、`toxicity/` 和 `ultrafeedback/` 的数据根目录。NoSteer 不需要激活。

```bash
# 一张卡、单数据集的少量样本检查；TruthfulQA 每折取两条
CUDA_VISIBLE_DEVICES=0 bash experiments/baseline_16bit/run.sh --datasets truthfulqa --methods NoSteer --seed 42 --max-test-samples 2

# 让单个模型使用选定的多张卡；基座模型仍按参数顺序执行
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/baseline_16bit/run.sh --models Llama3.1-8B-Base,Falcon-7B-Base --seed 42

# 检查计划，不加载模型、不写结果
bash experiments/baseline_16bit/run.sh --methods NoSteer,CAA --dry-run
```

- 多卡使用 Transformers/Accelerate 自动分层，不复制模型，不需要 `torchrun`。每张卡的预算为当前可用显存减去预留（默认 2048 MiB）；可用 `--gpu-reserve-mib` 调整，或用 `--max-gpu-memory-mib` 再限制每张卡的权重预算。权重放不下时可回退到 CPU 内存，速度会降低。预算不包含一次实际 forward 所需的全部显存；如果仍 OOM，可增加预留或增加可见 GPU。
- 生成和评估在阻塞的独立进程执行。TruthfulQA 按 Truth judge → Info judge → GPT‑2 XL 运行；毒性按 Toxic-BERT → GPT‑2 XL 运行；UltraFeedback 仅加载 reward model。每个评分阶段结束后先释放模型，再启动下一个。
- 默认结果写入 `results/baseline_16bit/<dtype>/<dataset>/`；少量样本结果另放在 `<dtype>/smoke-<N>/` 下。生成和汇总会跳过已完成项，可用 `--eval-only` 只评估已有结果，或用 `--skip-eval` 只生成。更改生成 batch、数据或实验配置时，请用独立的 `--output-dir`，避免复用旧生成文件。
