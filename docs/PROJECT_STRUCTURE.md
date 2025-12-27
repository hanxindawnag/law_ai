# Project Structure

- `scripts/train.py`：训练入口（读取 YAML、构建数据集/模型、训练、评测、保存 ckpt）
- `scripts/serve_api.py`：启动 FastAPI 服务（加载 ckpt，提供 `/` 和 `/predict`）
- `src/lawpilot/datasets/`：JSONL 解析、label space 构建、collate_fn
- `src/lawpilot/models/`：多任务模型（encoder + heads）
- `src/lawpilot/eval/`：metrics（micro-f1、topk hit、acc）
- `src/lawpilot/services/api.py`：API 逻辑 + 内置 HTML/JS 页面

如需删减/重构，优先从 `scripts/` 和 `src/lawpilot/services/api.py` 开始。
