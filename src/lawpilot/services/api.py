from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from transformers import AutoTokenizer

from lawpilot.models.multitask import MultiTaskLJP
from lawpilot.services.schemas import PredictRequest, PredictResponse, ScoredLabel, StatuteResponse


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_label_space(path: str):
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    charge2id = j["charge2id"]
    article2id = j["article2id"]
    term2id = j["term2id"]
    id2charge = {v: k for k, v in charge2id.items()}
    id2article = {v: k for k, v in article2id.items()}
    id2term = {v: k for k, v in term2id.items()}
    return charge2id, article2id, term2id, id2charge, id2article, id2term


def load_statutes(statutes_path: str) -> Dict[str, Dict[str, Any]]:
    p = Path(statutes_path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


HTML_PAGE = r"""<!doctype html>
<html lang="zh">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>LawPilot-RAG</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; margin: 24px; }
    textarea { width: 100%; height: 180px; font-size: 14px; padding: 10px; box-sizing: border-box; }
    button { padding: 10px 14px; margin-top: 10px; cursor: pointer; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
    .card { border: 1px solid #eee; border-radius: 12px; padding: 14px; }
    .row { display:flex; justify-content:space-between; gap:12px; padding: 6px 0; border-bottom: 1px dashed #f0f0f0; align-items:center;}
    .row:last-child { border-bottom: none; }
    .muted { color:#666; font-size: 12px; }
    .smallbtn { padding: 4px 8px; font-size: 12px; }
    .statute { margin-top: 6px; padding: 8px; background: #fafafa; border: 1px solid #eee; border-radius: 10px; white-space: pre-wrap; display:none; }
  </style>
</head>
<body>
  <h2>LawPilot-RAG</h2>
  <div class="muted">输入案情事实 → 点击确定 → 输出预测结果（罪名 / 法条 / 量刑档位）</div>

  <textarea id="fact" placeholder="粘贴案情事实..."></textarea>
  <div>
    <button id="btn">确定</button>
  </div>

  <div class="grid">
    <div class="card">
      <h3>罪名 Top-5</h3>
      <div id="charges"></div>
    </div>
    <div class="card">
      <h3>法条 Top-5（可展开）</h3>
      <div id="articles"></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px;">
    <h3>量刑建议（区间/档位）</h3>
    <div class="row"><div>档位</div><div id="term_bucket">-</div></div>
    <div class="row"><div>置信度</div><div id="term_p">-</div></div>
    <details style="margin-top:10px;">
      <summary class="muted">调试：查看原始 JSON</summary>
      <pre id="raw" style="white-space:pre-wrap;"></pre>
    </details>
  </div>

<script>
function pct(x){ return (x*100).toFixed(2) + "%"; }

function renderSimpleList(el, arr){
  el.innerHTML = "";
  arr.forEach(it=>{
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<div>${it.label}</div><div>${pct(it.p)}</div>`;
    el.appendChild(row);
  })
}

function renderArticleList(el, arr){
  el.innerHTML = "";
  arr.forEach((it, idx)=>{
    const wrap = document.createElement("div");
    wrap.className = "row";
    wrap.style.flexDirection = "column";
    wrap.style.alignItems = "stretch";

    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.justifyContent = "space-between";
    head.style.alignItems = "center";
    head.style.gap = "12px";

    const left = document.createElement("div");
    left.textContent = it.label + (it.title ? `（${it.title}）` : "");

    const right = document.createElement("div");
    right.innerHTML = `<span style="margin-right:10px;">${pct(it.p)}</span>`;

    const btn = document.createElement("button");
    btn.className = "smallbtn";
    btn.textContent = "展开";

    const body = document.createElement("div");
    body.className = "statute";
    body.id = "st_" + idx;

    btn.onclick = async ()=>{
      const show = body.style.display !== "none";
      if (show){
        body.style.display = "none";
        btn.textContent = "展开";
        return;
      }
      // 优先用 /predict 带回来的 text；没有再请求 /statute/{id}
      if (it.text){
        body.textContent = it.text;
      } else {
        try{
          const r = await fetch("/statute/" + encodeURIComponent(it.label));
          const j = await r.json();
          body.textContent = j.text || "(无正文)";
        }catch(e){
          body.textContent = "(加载失败)";
        }
      }
      body.style.display = "block";
      btn.textContent = "收起";
    };

    head.appendChild(left);
    right.appendChild(btn);
    head.appendChild(right);

    wrap.appendChild(head);
    wrap.appendChild(body);
    el.appendChild(wrap);
  })
}

document.getElementById("btn").onclick = async () => {
  const fact = document.getElementById("fact").value.trim();
  if(!fact){ alert("先输入案情事实"); return; }
  const r = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({fact})
  });
  const j = await r.json();

  renderSimpleList(document.getElementById("charges"), j.charges || []);
  renderArticleList(document.getElementById("articles"), j.articles || []);
  document.getElementById("term_bucket").textContent = j.term_bucket || "-";
  document.getElementById("term_p").textContent = (j.term_p!=null) ? pct(j.term_p) : "-";
  document.getElementById("raw").textContent = JSON.stringify(j, null, 2);
};
</script>
</body>
</html>
"""


def build_app(ckpt_path: str) -> FastAPI:
    ckpt = torch.load(ckpt_path, map_location="cpu")

    label_space_path = ckpt["label_space_path"]

                                                                 
    hf_model = os.environ.get("LAWPILOT_HF_MODEL", ckpt.get("hf_model", "bert-base-chinese"))
    offline = os.environ.get("LAWPILOT_OFFLINE", "0") == "1"

    statutes_path = os.environ.get("LAWPILOT_STATUTES_PATH", "data/statutes/criminal_law.json")
    statutes = load_statutes(statutes_path)

    charge2id, article2id, term2id, id2charge, id2article, id2term = load_label_space(label_space_path)

    model = MultiTaskLJP(
        hf_model=hf_model,
        n_charge=len(charge2id),
        n_article=len(article2id),
        n_term=len(term2id),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = AutoTokenizer.from_pretrained(hf_model, use_fast=True, local_files_only=offline)

    app = FastAPI(title="LawPilot-RAG MVP", version="0.0.1")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PAGE

    @app.get("/health")
    def health():
        return {"ok": True, "hf_model": hf_model, "offline": offline, "statutes_loaded": len(statutes)}

    @app.get("/statute/{article_id}", response_model=StatuteResponse)
    def statute(article_id: str):
                                       
        it = statutes.get(article_id)
        if not it:
                                                        
            return StatuteResponse(id=article_id, title=None, text="(未找到该条文，请检查 criminal_law.json 是否包含该条)")
        return StatuteResponse(id=it.get("id", article_id), title=it.get("title"), text=it.get("text", ""))

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        enc = tok(req.fact, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = model(enc["input_ids"], enc["attention_mask"])

        ch_p = _sigmoid(out["logits_charge"].cpu().numpy()[0])
        ar_p = _sigmoid(out["logits_article"].cpu().numpy()[0])

        te_logits = out["logits_term"].cpu().numpy()[0]
        te_idx = int(te_logits.argmax())
        te_prob = float(torch.softmax(out["logits_term"], dim=-1)[0, te_idx].item())
        te_bucket = id2term[te_idx]

        def topk(prob, id2label, k=5):
            idx = np.argsort(-prob)[:k]
            return [ScoredLabel(label=id2label[int(i)], p=float(prob[int(i)])) for i in idx]

        charges = topk(ch_p, id2charge, 5)

                                       
        raw_articles = topk(ar_p, id2article, 5)
        articles = []
        for it in raw_articles:
            art_id = it.label
            st = statutes.get(art_id)
            if st:
                it.title = st.get("title")
                it.text = st.get("text")
            articles.append(it)

        return PredictResponse(
            charges=charges,
            articles=articles,
            term_bucket=te_bucket,
            term_p=te_prob,
            meta={
                "note": "MVP. Frontend: minimal input-submit-output at /",
                "statutes_path": statutes_path,
                "statutes_loaded": len(statutes),
            },
        )

    return app
