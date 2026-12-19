# 论文消融

## T 消融：Matched training/inference
```bash
bash paper_experient/iteration_ablation/run.sh
bash paper_experient/iteration_ablation/run.sh --datasets truthfulqa --rounds 1,3,5,7,9 --seed 42
```
三数据集 × 五个 T = 15 组/模型。每组独立训练 MLP，
训练迭代数和推理更新数均为 T；每次最终生成需要 T+1 次 rollout。
TruthfulQA 每组训练两个对侧 fold。默认 seed 42。
不包含固定训练 T=3 后测试其他 T 的消融。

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
并非 T 次在线 MLP 训练，因此 matched training/inference 的 T 消融只针对 MLP。
本变体改变了训练目标和方向尺度，不是纯网络结构替换；不使用 LM generation loss。
默认 alpha=0.25 仅为初始实验设置，不能宣称与 MLP 强度等价。
如需校准 kernel alpha，请使用验证集，不应在测试集挑选最优。
