# 验证状态

已进行 Python AST 语法检查、Bash 语法检查，以及 baseline/main/iteration launcher 的 dry-run 检查。
原 ReSteer tiny-Llama 测试已迁移，新增 kernel 解析梯度与 autograd 对比测试。
本交付环境没有 Transformers，未执行 tiny-Llama 测试、完整依赖安装、GPU 训练或真实数据集评价。
Kernel 数值测试尚未实际执行，待安装依赖后运行：
```bash
uv run pytest -q tests
```
未验证其他三个 backbone 的端到端训练兼容性。原 FP32 配置可能 OOM。
没有复现结果、训练 checkpoint 或性能提升结论。
原有部分 OOD 相关底层通用接口仍存在，但 OOD 实验脚本、配置、入口及专用绘图已移除。
TruthfulQA judge 修正 padding 和只解码生成后缀，可能影响与旧评价结果的一致性，应重新评价所有方法。
UltraFeedback NoSteer 路径修复后建议在全新 results 目录运行。
