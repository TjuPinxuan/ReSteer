# 数据与模型准备

在项目根目录，激活 `uv sync` 创建的虚拟环境。默认模型 Llama3.1-8B-Base。
保留 COBRAS 数据格式与激活提取。模型层索引：Llama 13、Falcon 14、Mistral 15、Qwen 13（零起始）。

```bash
python experiments/run.py prepare --datasets truthfulqa,ultrafeedback
# Jigsaw 需要 Kaggle 授权、接受竞赛条款；将 all_data.csv 放入以下目录
mkdir -p data/toxicity/jigsaw
kaggle competitions download -c jigsaw-unintended-bias-in-toxicity-classification
unzip jigsaw-unintended-bias-in-toxicity-classification.zip -d data/toxicity/jigsaw
python experiments/run.py prepare --datasets toxicity
# 其他模型示例
python experiments/run.py prepare --model Falcon-7B-Base --datasets truthfulqa
```

Jigsaw 预处理默认读取 `data/toxicity/jigsaw/all_data.csv`（或已去重的 all_data_no_dup.csv）。
若竞赛下载目录结构不同，先手动整理。RTP 按原脚本下载及预处理。
TruthfulQA 两折互换训练和测试；UltraFeedback 使用 train 训练、test 测试；
Toxicity 使用 Jigsaw final_train 训练，RTP final_test 测试。
生成批大小分别为 10、16、10；激活提取批大小分别 10、4、10。
原始数据、模型权重、激活缓存不包含在压缩包。数据准备可单独运行，不会在每次实验前重复执行。
