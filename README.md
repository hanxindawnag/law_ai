# LawPilot-RAG（LJP MVP）

> **定位：** 一个可训练、可评测、可部署的 **法律判决预测（LJP, Legal Judgment Prediction）** MVP：
> 输入「案情事实」文本，输出 **罪名 Top-K**、**法条 Top-K** 与 **量刑区间（分桶）**。

## 技术栈

- **PyTorch**：训练与推理的深度学习框架
- **Transformers（Hugging Face）**：预训练中文编码器（如 `bert-base-chinese`）
- **多任务学习（Multi-Task Learning）**：同一编码器共享表示，分别做罪名/法条/刑期三个头
- **FastAPI + Uvicorn**：后端推理服务（REST API） + 内置极简前端页面
- **JSONL 数据管线**：将 CAIL2018 原始数据清洗→抽字段→输出为 `train.jsonl` / `dev.jsonl`

## 目录结构（建议）

```
LawPilot-RAG/
  configs/                 # 训练/服务配置（train.yaml 等）
  scripts/                 # 数据准备/训练/服务脚本
  src/lawpilot/            # 核心代码（dataset / model / service 等）
  data/
    raw/                   # 原始数据（不提交到 Git）
    processed/             # 清洗后的 jsonl（不提交到 Git）
    statutes/              # 法条映射（可选，不提交原文）
  runs/                    # 训练产物（不提交到 Git）
```

> 注意：为了让仓库可公开发布，本仓库默认 **不包含** 数据集、训练产物（`.pt`）与 Hugging Face 模型文件（`model.safetensors`）。

## 快速开始

### 1）创建环境并安装依赖

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -U pip
pip install -e .
```

### 2）准备数据（CAIL2018 → JSONL）

将解压后的 CAIL2018 放到 `data/raw/cail2018/`，然后执行：

```bash
python scripts/prepare_cail2018.py \
  --src data/raw/cail2018/final_all_data \
  --out data/processed/cail2018 \
  --split first_stage \
  --dev_ratio 0.01
```

生成：
- `data/processed/cail2018/train.jsonl`
- `data/processed/cail2018/dev.jsonl`

### 3）训练（Fine-tuning）

编辑 `configs/train.yaml` 中的路径：

- `data.train_path = data/processed/cail2018/train.jsonl`
- `data.dev_path = data/processed/cail2018/dev.jsonl`

然后训练：

```bash
python -u scripts/train.py --config configs/train.yaml
```

训练产物默认会写入 `runs/<run_name>/`（由 `run_dir` 决定），包含：
- `best.pt`：按 dev 指标保存的最佳模型
- `last.pt`：最后一次保存的模型
- `label_space.json`：标签映射（罪名/法条/刑期分桶）

### 4）启动服务（API + 内置前端）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

浏览器打开：
- `http://127.0.0.1:8000/`

## 法条原文（可选增强）

你可以将刑法原文解析为 `article_id → 条文文本` 的映射（用于前端“展开查看条文”）：

```bash
python scripts/laws.py --src "你的刑法.docx" --out data/statutes/criminal_law.json
```

然后在 API 层读取该 json，为每条预测的法条附上 `text` 字段。

## 公开发布建议

- **不要上传：**
  - 数据集（`data/raw`、`data/processed`、`*.jsonl`）
  - 训练产物（`runs/`、`*.pt`）
  - 本地 Hugging Face 模型文件（`hf_models/`、`hf/`）
- **可以上传：**
  - `src/`、`scripts/`、`configs/`、`pyproject.toml`、`README.md`

## 许可证

如果你准备开源，建议补一个 `LICENSE`（MIT / Apache-2.0 都行）。

## 目录结构（面向开源）

```
configs/                 # 训练/服务配置（YAML）
scripts/                 # 训练、推理、数据处理脚本
src/lawpilot/            # 核心代码（数据集/模型/评测/API）
runs/                    # （本地生成）训练产物：ckpt、label_space、logs（已在 .gitignore）
data/                    # （本地生成）数据集与处理结果（已在 .gitignore）
hf_models/ hf/           # （本地生成）离线模型目录（已在 .gitignore）
```

> 说明：本仓库**不提交**大文件（训练数据、权重、HF 模型缓存），请按下面流程在本地/云端生成。

## 环境安装

建议 Python 3.10+（也可用 3.12）。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install -U pip
pip install -e .
```

## 离线/在线加载 BERT（推荐离线）

1) **本地提前下载并保存模型目录**（示例：`hf_models/bert-base-chinese/`）
2) 运行时设置环境变量：

```bash
# Windows PowerShell
$env:LAWPILOT_HF_MODEL = "./hf_models/bert-base-chinese"
$env:LAWPILOT_OFFLINE = "1"

# Linux
export LAWPILOT_HF_MODEL=./hf_models/bert-base-chinese
export LAWPILOT_OFFLINE=1
```

> `LAWPILOT_HF_MODEL` 会被训练脚本与服务脚本读取，用作 Transformers 的 `from_pretrained()` 路径。

## 数据准备（CAIL2018 → JSONL）

把 CAIL2018 原始数据解压到 `data/raw/cail2018/final_all_data/`（或你自己的路径），然后生成 JSONL：

```bash
python scripts/prepare_cail2018.py \
  --src data/raw/cail2018/final_all_data \
  --out data/processed/cail2018 \
  --split first_stage \
  --dev_ratio 0.01
```

生成：
- `data/processed/cail2018/train.jsonl`
- `data/processed/cail2018/dev.jsonl`

## 训练

修改 `configs/train.yaml`：
- `data.train_path` / `data.dev_path` 指向上面的 JSONL
- `model.hf_model` 指向 `LAWPILOT_HF_MODEL`（或直接写绝对路径）

然后开训：

```bash
python -u scripts/train.py --config configs/train.yaml
```

训练产物默认在 `runs/mvp/` 下：
- `best.pt`：验证集指标最优的 checkpoint
- `last.pt`：最后一次保存的 checkpoint
- `label_space.json`：标签映射（罪名/法条/刑期桶）

## 启动服务（本地 Web 页面 + API）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
# 默认：http://127.0.0.1:8000
```

接口：
- `POST /predict`：输入案情事实，输出三项预测
- `GET /`：极简网页 Demo

## 许可证

如需开源请自行补充 LICENSE（MIT/Apache-2.0 等）。

### 安装依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -U pip
pip install -e .
```

## 数据准备（CAIL2018 → JSONL）

1. 下载/解压 CAIL2018（建议放在 `data/raw/cail2018/`）
2. 转 JSONL（训练脚本读取的是 JSONL）：

```bash
python scripts/prepare_cail2018.py \
  --src data/raw/cail2018/final_all_data \
  --out data/processed/cail2018 \
  --split first_stage \
  --dev_ratio 0.01
```

输出：
- `data/processed/cail2018/train.jsonl`
- `data/processed/cail2018/dev.jsonl`

## 离线模型准备（可选但推荐）

如果云端网络不稳定，建议提前把 `bert-base-chinese` 保存为本地目录（例如：`hf_models/bert-base-chinese/`）...

```python
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
out = Path('hf_models/bert-base-chinese')
out.mkdir(parents=True, exist_ok=True)
AutoTokenizer.from_pretrained('bert-base-chinese').save_pretrained(out)
AutoModel.from_pretrained('bert-base-chinese').save_pretrained(out)
```

然后在训练/服务时把 `hf_model` 指向这个目录。

## 训练

修改 `configs/train.yaml`（只需确认 3 个关键项）：

- `data.train_path` / `data.dev_path`
- `model.hf_model`（可用 `bert-base-chinese` 或本地目录）
- `run_dir`（训练产物输出目录）

启动训练：

```bash
python -u scripts/train.py --config configs/train.yaml
```

训练产物默认写入 `runs/` 下（由 `configs/train.yaml` 的 `run_dir` 决定），典型包括：
- `best.pt`：验证集指标最佳的权重
- `last.pt`：最后一个 epoch 的权重
- `model.pt`：兼容旧流程的权重（如果存在）
- `label_space.json`：标签映射（罪名/法条/刑期分桶）

## 启动推理服务（本地）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

浏览器打开：
- `http://127.0.0.1:8000/`（简易页面）
- `POST http://127.0.0.1:8000/predict`（API）

## 许可证

仅用于学习与研究。请确保使用的数据与法条文本符合你的所在地法律、数据授权与平台条款。

生成结果：
- `data/processed/cail2018/train.jsonl`
- `data/processed/cail2018/dev.jsonl`

## 预训练模型离线准备（推荐）

由于国内网络/限流问题，推荐把 `bert-base-chinese` 下载为**本地目录**，例如：

```
hf_models/bert-base-chinese/
  config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.txt
  special_tokens_map.json
```

然后在配置或环境变量里指定本地路径：

```bash
# Linux
export LAWPILOT_HF_MODEL=hf_models/bert-base-chinese
export LAWPILOT_OFFLINE=1

# Windows（PowerShell）
$env:LAWPILOT_HF_MODEL="hf_models/bert-base-chinese"
$env:LAWPILOT_OFFLINE="1"
```

> 关键点：用**相对路径**（不带盘符、不含反斜杠）能避免 Windows 下被 HF 校验误当成 repo id。

## 训练

确认 `configs/train.yaml` 里的路径指向你的 JSONL：

- `data.train_path: data/processed/cail2018/train.jsonl`
- `data.dev_path: data/processed/cail2018/dev.jsonl`

运行：

```bash
python -u scripts/train.py --config configs/train.yaml
```

训练产物默认写到 `run_dir`（例如 `runs/mvp/`），会生成：

- `best.pt`：验证集指标最优的 checkpoint
- `last.pt`：最后一个 epoch 的 checkpoint
- `label_space.json`：label 到 id 的映射（罪名/法条/刑期分桶）

## 启动服务（推理）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

浏览器打开：`http://127.0.0.1:8000/`

## （可选）把“法条号”映射成“法条原文”

将刑法原文保存为 docx（例如 `scripts/刑法.docx`），运行解析脚本生成结构化条文：

```bash
python scripts/laws.py --src "scripts/刑法.docx" --out "data/statutes/criminal_law.json"
```

服务端可在返回里把 `266` 映射到 “第二百六十六条 诈骗罪（……）”。

## 许可证

建议自行添加许可证（如 MIT/Apache-2.0），本仓库默认未声明。
# （可选）强制 Transformers 离线
export TRANSFORMERS_OFFLINE=1
export HF_HOME=./hf_cache
```

> Windows 建议在 `configs/train.yaml` 里直接写相对路径：`hf_models/bert-base-chinese`，避免 `E:\...` 这类路径被当作 Hugging Face repo id 解析。

## 训练

编辑 `configs/train.yaml`：
- `data.train_path` / `data.dev_path`
- `model.hf_model`（本地目录或 HF repo id）
- `run_dir`（输出目录）

启动训练：

```bash
python -u scripts/train.py --config configs/train.yaml
```

训练产物默认输出到：`runs/…/`（见 `run_dir`），典型包含：
- `best.pt`：验证集最优权重
- `last.pt`：最后一个 step/epoch 权重
- `label_space.json`：标签到 id 的映射（罪名/法条/刑期分桶）

## 启动推理服务（含前端）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

打开浏览器访问：
- `http://127.0.0.1:8000/`（极简页面）
- `POST /predict`（接口）

## （可选）法条原文解析

如果你有刑法原文（DOCX 或 TXT），可解析生成 `data/statutes/criminal_law.json`，用于前端展示“第X条”原文：

```bash
python scripts/laws.py --src "刑法.docx" --out "data/statutes/criminal_law.json"
```

## 常见问题

- **显卡不动/卡在下载**：请优先用离线模型目录；或设置 `HF_ENDPOINT` 镜像。
- **Windows 路径报 repo id 错**：配置里用相对路径（不要 `E:\...`）。
- **为什么有 `__OTHER__`**：这是标签裁剪策略的兜底类（见 `max_*_labels` 配置）。

更多说明见 `docs/`。

## 推理服务（API + 极简前端）

```bash
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

- 浏览器打开：`http://127.0.0.1:8000/`
- 预测接口：`POST /predict`

## 生成法条原文索引（可选）

如果你希望在前端把“法条号”展开成“法条原文”，可以把刑法原文（docx/txt）转换为结构化 JSON：

```bash
python scripts/laws.py --src "刑法.docx" --out "data/statutes/criminal_law.json"
```
