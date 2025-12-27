# Statutes (法条原文展开)

目标：把模型输出的“法条号”（如 266）在前端展开为对应的刑法条文原文。

## 1. 生成结构化法条文件

把刑法原文保存为 docx 或 txt（例如 `刑法.docx`），运行：

```bash
python scripts/laws.py --src "刑法.docx" --out "data/statutes/criminal_law.json"
```

生成的 `criminal_law.json` 是一个 **article_no → text** 的映射（或包含更丰富字段）。

## 2. 在 API 中加载并返回条文

服务端可以在启动时加载 `criminal_law.json`，然后把每个 article 的原文一起返回给前端。

## 3. 前端展示建议

- 默认只展示 Top-K 的法条号
- 点击某一条展开：显示条文原文（可折叠）
- 展开内容可以用 `<details><summary>...</summary>...</details>` 实现（无需引入前端框架）
