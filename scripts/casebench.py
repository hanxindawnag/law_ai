import argparse, json, os, csv
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from transformers import AutoTokenizer

from lawpilot.models.multitask import MultiTaskLJP
from lawpilot.services.api import load_label_space             


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)             
    ap.add_argument("--out", default="reports/slice_eval")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--min_support", type=int, default=30)
    args = ap.parse_args()

                        
    for k in ["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"]:
        os.environ.pop(k, None)
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    label_space_path = ckpt["label_space_path"]

    hf_model = os.environ.get("LAWPILOT_HF_MODEL", ckpt.get("hf_model", "bert-base-chinese"))
    offline = os.environ.get("LAWPILOT_OFFLINE", "0") == "1"

    charge2id, article2id, term2id, id2charge, id2article, id2term = load_label_space(label_space_path)

    model = MultiTaskLJP(
        hf_model=hf_model,
        n_charge=len(charge2id),
        n_article=len(article2id),
        n_term=len(term2id),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(hf_model, use_fast=True, local_files_only=offline)

                                             
    stat = defaultdict(lambda: {"support": 0, "hit1": 0, "hit3": 0, "hit5": 0, "top1_in_gold": 0})

                                        
    term_total = 0
    term_ok = 0
    term_stat = defaultdict(lambda: {"support": 0, "ok": 0})

    buf = []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def flush(batch):
        nonlocal term_total, term_ok
        facts = [x["fact"] for x in batch]
        gold_charges = [x.get("charges", []) for x in batch]
        gold_terms = [x.get("term_bucket", None) for x in batch]

        enc = tok(
            facts,
            truncation=True,
            max_length=args.max_len,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(enc["input_ids"], enc["attention_mask"])

        ch_prob = sigmoid(out["logits_charge"].detach().cpu().numpy())          
        te_idx = out["logits_term"].detach().cpu().numpy().argmax(-1)        

                             
        topk = args.topk
        topk_idx = np.argsort(-ch_prob, axis=1)[:, :topk]          
        topk_labels = [[id2charge[int(i)] for i in row] for row in topk_idx]

        for i in range(len(batch)):
            gold = set(gold_charges[i] or [])
            predk = topk_labels[i]
            if gold:
                                       
                if predk[0] in gold:
                    for g in gold:
                        stat[g]["top1_in_gold"] += 1

                for g in gold:
                    stat[g]["support"] += 1
                    if g in predk[:1]:
                        stat[g]["hit1"] += 1
                    if g in predk[:3]:
                        stat[g]["hit3"] += 1
                    if g in predk[:5]:
                        stat[g]["hit5"] += 1

                         
            gt = gold_terms[i]
            if gt is not None:
                term_total += 1
                pred_term = id2term[int(te_idx[i])]
                ok = (pred_term == gt)
                term_ok += int(ok)
                term_stat[gt]["support"] += 1
                term_stat[gt]["ok"] += int(ok)

    for x in iter_jsonl(args.data):
        buf.append(x)
        if len(buf) >= args.batch_size:
            flush(buf)
            buf = []
    if buf:
        flush(buf)

                                           
    rows = []
    for charge, s in stat.items():
        sup = s["support"]
        rows.append({
            "charge": charge,
            "support": sup,
            "hit@1": s["hit1"] / sup if sup else 0.0,
            "hit@3": s["hit3"] / sup if sup else 0.0,
            "hit@5": s["hit5"] / sup if sup else 0.0,
            "top1_in_gold_rate": s["top1_in_gold"] / sup if sup else 0.0,
        })

    rows.sort(key=lambda r: (r["hit@3"], r["support"]), reverse=True)

    out_csv = out_dir / "charge_slices.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["charge","support","hit@1","hit@3","hit@5","top1_in_gold_rate"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

                                             
    filtered = [r for r in rows if r["support"] >= args.min_support]
    best = filtered[:30]
    worst = sorted(filtered, key=lambda r: r["hit@3"])[:30]

    summary = {
        "device": str(device),
        "n_samples": sum(1 for _ in iter_jsonl(args.data)),
        "term_acc": (term_ok / term_total) if term_total else None,
        "best_30_by_hit3": best,
        "worst_30_by_hit3": worst,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

                     
    term_rows = []
    for k, v in term_stat.items():
        sup = v["support"]
        term_rows.append({"term_bucket": k, "support": sup, "acc": (v["ok"]/sup if sup else 0.0)})
    term_rows.sort(key=lambda r: (r["acc"], r["support"]), reverse=True)
    out_term = out_dir / "term_slices.csv"
    with open(out_term, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["term_bucket","support","acc"])
        w.writeheader()
        w.writerows(term_rows)

    print("OK:")
    print(" -", out_csv)
    print(" -", out_term)
    print(" -", out_dir / "summary.json")


if __name__ == "__main__":
    main()
