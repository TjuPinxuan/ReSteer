# Paper experiments

参见 [消融说明](../docs/ABLATIONS.md)。
- `iteration_ablation/run.sh`: TruthfulQA，seeds 42、43、44；固定训练 T=5，推理 T=1、3、5、7，支持 `--gpus` 并行。
- `kernel_ablation/run.sh`: ReSteer vs ReSteer-Kernel，默认 T=3。
- `loss_ablation/run.sh`: TruthfulQA 两折，Llama3.1-8B-Base 第 13 层，seed 42，固定训练 T=5、推理 T=1，α=1，支持 `--gpus` 并行。
  掩码依次对应残差、生成、正则、密度比；按 `1000 → 0100 → 1100 → 1110 → 1101 → 1111` 运行和汇总。
  `1` 使用本消融预设的权重（1、1、0.01、0.1），`0` 关闭该项。各组保留相同的初始转向向量。
  使用 `--dry-run` 核对配置，`--data-dir` 指向包含已格式化两折 `texts/` 的 TruthfulQA 目录。
  参考激活用 BF16 重新抽取，生成和评估模型以 BF16 加载，残差 MLP 前向使用 BF16 混合精度；
  优化器、损失归约和密度比拟合保留高精度以维持数值稳定。不会加载旧的 FP32 参考激活。
  可用 `--wait-for-vram 24000` 等待满足显存门槛的单卡，或用 `--gpus 2,5` 并行运行多个 GPU；已完成的 BF16 组不会重复生成。
  默认汇总到 `results/truthfulqa-loss-ablation-train5-infer1-bf16/loss_ablation.csv`，与旧设置及 FP32 输出隔离。
- `loss_ablation/run_sampled.py` 用 seed 42、43、44 各抽取 20 道 TruthfulQA 题，在相同的六组掩码下比较现行 ReSteer 默认权重。题目、结果及复现命令见 [三种子损失消融](/home/lpx/pinxuanli/ACL2027/paper_experient/loss_ablation/SAMPLED_TRUTHFULQA.md)。

## TruthfulQA 损失权重网格搜索

在固定的 20 题、两折、BF16 设置下联合搜索四项损失权重，共 175 个组合。实验说明见 [实验报告](/home/lpx/pinxuanli/ACL2027/paper_experient/truthfulqa_loss_weight_grid_search/README.md)。

```bash
python paper_experient/truthfulqa_loss_weight_grid_search/run.py --dry-run
```

用 `--seeds 42 43 44` 在三份各 20 题的样本上分别执行完整网格，命令和输出见同一份实验报告。
