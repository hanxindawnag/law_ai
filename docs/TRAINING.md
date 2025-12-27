# Training Notes

本项目采用 **多任务学习**：
- 共享编码器：`bert-base-chinese`（或同类中文 encoder）
- 三个任务头：
  - 罪名（multi-label）→ BCEWithLogitsLoss
  - 法条（multi-label）→ BCEWithLogitsLoss
  - 刑期分桶（multi-class）→ CrossEntropyLoss

训练流程：
1. 读取 `train.jsonl` / `dev.jsonl`（脚本 `scripts/prepare_cail2018.py` 负责生成）
2. 构建 label space（训练集出现的罪名/法条映射为 id；长尾标签可被归入 `__OTHER__`）
3. 前向计算三个任务的 logits
4. 计算三项 loss 并加权求和（当前实现为直接相加）
5. 反向传播与优化（AdamW），可选 AMP 混合精度
6. 每 epoch 在 dev 上评估并保存 ckpt

输出文件常见含义：
- `label_space.json`：标签到 id 的映射（推理必须使用同一份）
- `best.pt`：dev 指标最优的 checkpoint
- `last.pt`：最后一个 epoch 的 checkpoint

## 输出文件说明（runs/*）

训练目录（`run_dir`）通常包含：
- `label_space.json`：标签映射（charge/article/term bucket）
- `last.pt`：最后一轮权重
- `best.pt`：验证集指标最优权重（如果训练脚本有 best 保存逻辑）
- `model.pt`：兼容/中间格式（视脚本而定）

## 常见问题

### loss 很大（例如 1e4 ~ 1e5）
多见于：
- 标签空间过大且样本不均衡
- multi-label 的 `y` 不是 0/1（而是计数或未归一化）
- 文本过长导致无效 padding 或异常 token

建议：
- 检查 JSONL 中 `charges` / `articles` 字段是否为 **集合**（而非重复项）
- 在 dataset 构建阶段保证 multi-hot 向量是 0/1
- 观察 per-task loss（分别打印 charge/article/term）定位异常
