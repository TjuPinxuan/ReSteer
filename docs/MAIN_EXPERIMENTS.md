# ReSteer 主实验

```bash
bash experiments/run_resteer.sh
bash experiments/run_resteer.sh --datasets truthfulqa --seed 42
bash experiments/run_resteer.sh --datasets truthfulqa --seed 42 --max-train-samples 4 --skip-eval
# 上一条仅为小样本训练检查，仍会生成完整测试集。
python scripts/truthfulqa/truthfulqa_generate.py model=Llama3.1-8B-Base layer_idx=13 steer=ReSteer steer.T=3 seed=42
```

`confs/steer/ReSteer.yaml`：T=3，train_steps 自动引用 T，alpha=1.0，width=1024，
lr=1e-4，lambda_res=0.1，lambda_gen=1，lambda_reg=0.01，lambda_density=0.1，epochs=1，
train_batch_size=2，max_target_tokens=256，max_train_samples=null。
四项默认权重采用 TruthfulQA 20 题两折网格搜索的第 79 组。详见 [网格搜索报告](/home/lpx/pinxuanli/ACL2027/paper_experient/truthfulqa_loss_weight_grid_search/README.md)。
保留原始 MLP、冻结 LLM、teacher-forcing loss、每轮 detach 的训练方式。
受 [ReStyle](https://arxiv.org/abs/2104.02699) 逐轮细化后监督的启发，加入 ReSteer 自己的密度比损失，并非 ReStyle 原文损失。
在正负训练激活上一次性拟合并冻结 RFF 逻辑回归。每轮对当前生成文本的末 token 激活施加更新后的完整 steering 向量，
最小化 `softplus(-log_dre(activation))` 的均值，让表征更偏向正类。梯度只传到残差 MLP，不通过采样 token。
用 `--lambda-density 0`（或 Hydra 参数 `steer.kwargs.lambda_density=0`）关闭密度项，恢复三项损失。
FP32 backbone，使用 COBRAS 各数据集 generation batch size。
正式训练使用全部训练样本。更改参数后文件名附加配置 hash。
每轮训练后重置生成 seed；TruthfulQA 每折使用 seed+fold。
当前未实现 checkpoint resume，输出文件完成后原子重命名；已有完整 JSONL 会跳过。
评价结果存 `results/<dataset>/eval_results/stat_results/`；
原始生成结果在 `results/<dataset>/raw_outputs/<model>/`。
Toxicity 使用原 ReSteer Detoxify 对应的 `unitary/toxic-bert` 固定 revision，
取 toxic logit 的 sigmoid；可用 DETOXIFY_CHECKPOINT 指向同一版本本地快照。
保留 GPT2-XL perplexity 与 Dist-1/2/3。TruthfulQA 使用原 COBRAS judges；
UltraFeedback 使用原 reward model。
```bash
python scripts/aggregate_stats.py --dataset truthfulqa
python scripts/aggregate_stats.py --dataset ultrafeedback
python scripts/aggregate_stats.py --dataset toxicity
```
按完整方法配置汇总 seed 的 mean/std/count，不混合不同 T 或参数。
