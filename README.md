# ReSteer — COBRAS-based experiment framework

以 COBRAS 的工程结构、数据处理、baseline 和评估为基础，移植 ReSteer。
底层包名仍为 `cobras`，但移除了 COBRAS/COBRAS-Gate steering 方法和四项 OOD 实验入口。

## 安装与快速启动

建议 Linux、Python 3.11、CUDA 环境；安装 uv 后在项目根目录执行：

```bash
uv sync
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
# 受限 Hugging Face 模型需先取得访问授权并登录
python experiments/run.py prepare --datasets truthfulqa
bash experiments/run_resteer.sh --datasets truthfulqa --seed 42 --dry-run
```

FP32 7B/8B 模型仅权重约 28–32 GB（十进制），teacher-forcing 反向传播还需要额外显存。
真实训练前建议先做小规模 smoke run，正式实验不能使用样本上限。

## 文档

- [数据准备](docs/DATA.md)
- [Baseline 实验](docs/BASELINES.md)
- [主实验](docs/MAIN_EXPERIMENTS.md)
- [消融实验](docs/ABLATIONS.md)
- [测试与限制](docs/VALIDATION.md)

## 实验入口

```bash
bash experiments/run_baselines.sh
bash experiments/run_resteer.sh
bash paper_experient/iteration_ablation/run.sh
bash paper_experient/kernel_ablation/run.sh
```

默认 Llama3.1-8B-Base；三个数据集；主实验与 baseline seeds 42,43,44；消融 seed 42。
