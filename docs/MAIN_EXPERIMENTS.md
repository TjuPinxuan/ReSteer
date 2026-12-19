# ReSteer 主实验

```bash
bash experiments/run_resteer.sh
bash experiments/run_resteer.sh --datasets truthfulqa --seed 42
bash experiments/run_resteer.sh --datasets truthfulqa --seed 42 --max-train-samples 4 --skip-eval
# 上一条仅为小样本训练检查，仍会生成完整测试集。
python scripts/truthfulqa/truthfulqa_generate.py model=Llama3.1-8B-Base layer_idx=13 steer=ReSteer steer.T=3 seed=42
```

`confs/steer/ReSteer.yaml`：T=3，train_steps 自动引用 T，alpha=0.25，width=1024，
lr=1e-4，lambda_res=1，lambda_gen=1，lambda_reg=0.01，epochs=1，
train_batch_size=2，max_target_tokens=256，max_train_samples=null。
保留原始 MLP、冻结 LLM、teacher-forcing loss、每轮 detach 的训练方式。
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
