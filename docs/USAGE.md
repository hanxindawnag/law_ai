# Usage

## 本地（Windows）

1. 准备离线模型目录：`hf_models/bert-base-chinese/`
2. 将训练产生的 ckpt 放到 `runs/<your_run>/` 下
3. 启动服务：

```powershell
(.venv) PS> python scripts\serve_api.py --ckpt runs\mvp\best.pt
```

浏览器打开：`http://127.0.0.1:8000/`

## 云端（Linux）

```bash
export LAWPILOT_HF_MODEL=hf_models/bert-base-chinese
export LAWPILOT_OFFLINE=1
python scripts/serve_api.py --ckpt runs/mvp/best.pt
```

> 若要在公网访问，请按你的云平台文档做端口映射/安全组开放。
