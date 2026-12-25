# 论文消融

## T 消融：固定训练 T=5，改变推理次数
```bash
bash paper_experient/iteration_ablation/run.sh --gpus 0,1,2,3
bash paper_experient/iteration_ablation/run.sh --seed 42 --gpus 0,1,2,3 --dry-run
```
TruthfulQA 默认使用随机种子 42、43、44，alpha=1.0。每个 seed 的两个对侧 fold 各以 T=5 训练一次；
随后复用同一对 checkpoint 分别推理 T=1、3、5、7，合计 6 次拟合、12 组推理/模型。
每次最终生成需要 T+1 次 rollout。各 GPU 同时只运行一个任务，少于四张 GPU 时自动排队。
未指定 `--gpus` 时优先使用 `CUDA_VISIBLE_DEVICES`；两者均未设置时自动选择空闲显存最多的至多四张 GPU。
每个训练、推理和评测进程将模型权重放在该任务的 GPU 上，不回退到 CPU 或磁盘卸载；请为单个完整模型和运行时张量预留显存。

`--data-dir` 可指定包含 `texts/` 和 `activations/` 的现有 TruthfulQA 数据目录。
默认输出到 `results/truthfulqa-iteration-train5/`，与旧实验隔离；重跑会复用该配置已完成的 checkpoint 和生成结果。
修改训练配置或数据时请指定新的 `--output-dir`。汇总文件为 `*-per_seed_metrics.csv` 和
`*-mean_std_metrics.csv`，后者每个推理 T 一行。评测依次加载两个判分器和 GPT-2 XL。

## Residual direction learning
```bash
bash paper_experient/kernel_ablation/run.sh
bash paper_experient/kernel_ablation/run.sh --datasets toxicity --rounds 3 --seed 42 --kernel-alpha 0.25
```
原始 ReSteer 与 ReSteer-Kernel 在相同数据及默认 T=3 下比较。
Kernel 使用 COBRAS ODESteer 的 NormedPolyClassifier：
degree=2, n_components=8000, gamma=0.1, coef0=1, logistic regression。
训练样本 z+=[h,h+,h+-h] 与 z-=[h,h-,h--h]；
推理 z=[h,h',h'-h]，固定 h，g=grad_z2+grad_z3，
更新 v ← v + alpha*g/(||g||+eps)。
Jigsaw 没有配对 prompt，使用空 prompt 与独立正负评论。
Kernel 是一次监督分类拟合、共享分类器做 T 次反馈更新，
并非 T 次在线 MLP 训练，因此上述迭代次数消融只针对 MLP。
本变体改变了训练目标和方向尺度，不是纯网络结构替换；不使用 LM generation loss。
默认 alpha=0.25 仅为初始实验设置，不能宣称与 MLP 强度等价。
如需校准 kernel alpha，请使用验证集，不应在测试集挑选最优。
