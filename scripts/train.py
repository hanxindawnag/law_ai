from __future__ import annotations

import os
import json
import argparse
from pathlib import Path

import yaml
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lawpilot.utils.seed import set_seed
from lawpilot.datasets.jsonl_multitask import (
    build_label_space,
    JsonlMultiTaskDataset,
    collate_fn,
)
from lawpilot.models.multitask import MultiTaskLJP
from lawpilot.eval.metrics import sigmoid, micro_f1, topk_hit, acc


def pick_device(s: str) -> torch.device:
    s = (s or "auto").lower()
    if s == "cpu":
        return torch.device("cpu")
    if s == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_charge_t, all_charge_p = [], []
    all_article_t, all_article_p = [], []
    all_term_t, all_term_p = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        out = model(input_ids, attention_mask)

        ch = sigmoid(out["logits_charge"].detach().cpu().numpy())
        ar = sigmoid(out["logits_article"].detach().cpu().numpy())
        te = out["logits_term"].detach().cpu().numpy().argmax(-1)

        all_charge_p.append(ch)
        all_article_p.append(ar)
        all_term_p.append(te)
        all_charge_t.append(batch["y_charge"].numpy())
        all_article_t.append(batch["y_article"].numpy())
        all_term_t.append(batch["y_term"].numpy())

    ch_t = np.concatenate(all_charge_t, 0)
    ch_p = np.concatenate(all_charge_p, 0)
    ar_t = np.concatenate(all_article_t, 0)
    ar_p = np.concatenate(all_article_p, 0)
    te_t = np.concatenate(all_term_t, 0)
    te_p = np.concatenate(all_term_p, 0)

    return {
        "charge_micro_f1": micro_f1(ch_t, ch_p, 0.5),
        "charge_top5_hit": topk_hit(ch_t, ch_p, 5),
        "article_micro_f1": micro_f1(ar_t, ar_p, 0.5),
        "article_top5_hit": topk_hit(ar_t, ar_p, 5),
        "term_acc": acc(te_t, te_p),
    }


def _apply_offline_flags():
    """
    Set offline env vars for transformers/hf datasets. User can enable by:
    - LAWPILOT_OFFLINE=1
    """
    if os.environ.get("LAWPILOT_OFFLINE", "").strip() in {"1", "true", "True", "yes", "YES"}:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
                                                                                 
        for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"]:
            os.environ.pop(k, None)


def _resolve_hf_model(cfg: dict) -> str:
    """
    Priority:
      1) env LAWPILOT_HF_MODEL
      2) cfg["model"]["hf_model"]
    """
    env_path = os.environ.get("LAWPILOT_HF_MODEL")
    if env_path and env_path.strip():
        return env_path.strip()
    return cfg["model"]["hf_model"]


def _save_checkpoint(path: Path, model, opt, scaler, ep: int, global_step: int, best_metric: float, hf_model: str, label_space_path: Path):
    ckpt = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": ep,
        "global_step": global_step,
        "best_metric": best_metric,
        "hf_model": hf_model,
        "label_space_path": str(label_space_path),
    }
    torch.save(ckpt, path)


def _try_load_resume(path: Path, model, opt, scaler):
    if not path.exists():
        return 1, 0, float("-inf")                                      

    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if "opt" in ckpt and ckpt["opt"] is not None:
        opt.load_state_dict(ckpt["opt"])
    if scaler is not None and ckpt.get("scaler") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception:
            pass

    start_ep = int(ckpt.get("epoch", 0)) + 1
    global_step = int(ckpt.get("global_step", 0))
    best_metric = float(ckpt.get("best_metric", float("-inf")))
    return start_ep, global_step, best_metric


def main():
    print("TRAIN START")              
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="resume from run_dir/last.pt if exists")
    args = ap.parse_args()

    _apply_offline_flags()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg.get("seed", 42)))
    device = pick_device(cfg["train"].get("device", "auto"))
    print("[device]", device)

    train_path = cfg["data"]["train_path"]
    dev_path = cfg["data"]["dev_path"]
    max_len = int(cfg["data"].get("max_len", 256))

                                      
    label_space = build_label_space(
        train_path=train_path,
        max_charge_labels=int(cfg["data"].get("max_charge_labels", 64)),
        max_article_labels=int(cfg["data"].get("max_article_labels", 128)),
    )

    label_space_path = run_dir / "label_space.json"
    label_space_path.write_text(
        json.dumps(
            {
                "charge2id": label_space.charge2id,
                "article2id": label_space.article2id,
                "term2id": label_space.term2id,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

                                                          
    hf_model = _resolve_hf_model(cfg)
    print("[hf_model]", hf_model)

    train_ds = JsonlMultiTaskDataset(train_path, hf_model, label_space, max_len=max_len)
    dev_ds = JsonlMultiTaskDataset(dev_path, hf_model, label_space, max_len=max_len)

    bs = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"].get("num_workers", 2))
    pin_memory = bool(cfg["train"].get("pin_memory", device.type == "cuda"))

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=bs,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = MultiTaskLJP(
        hf_model=hf_model,
        n_charge=len(label_space.charge2id),
        n_article=len(label_space.article2id),
        n_term=len(label_space.term2id),
        dropout=float(cfg["model"].get("dropout", 0.1)),
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

                             
    use_amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    grad_accum = int(cfg["train"].get("grad_accum", 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    epochs = int(cfg["train"]["epochs"])

            
    resume_cfg = bool(cfg["train"].get("resume", False))
    do_resume = args.resume or resume_cfg
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"

    start_ep, global_step, best_metric = 1, 0, float("-inf")
    if do_resume:
        start_ep, global_step, best_metric = _try_load_resume(last_ckpt, model, opt, scaler if use_amp else None)
        print(f"[resume] start_ep={start_ep} global_step={global_step} best_metric={best_metric}")

    for ep in range(start_ep, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"ep{ep}")
        running = 0.0

        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_charge = batch["y_charge"].to(device)
            y_article = batch["y_article"].to(device)
            y_term = batch["y_term"].to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(input_ids, attention_mask)
                loss = (
                    bce(out["logits_charge"], y_charge)
                    + bce(out["logits_article"], y_article)
                    + ce(out["logits_term"], y_term)
                )
                loss = loss / max(1, grad_accum)

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += float(loss.item())

            if step % grad_accum == 0:
                if use_amp:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if use_amp:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()

                opt.zero_grad(set_to_none=True)
                global_step += 1

            pbar.set_postfix(loss=float(running))

        metrics = evaluate(model, dev_loader, device)
        print(f"[ep{ep}] metrics:", metrics)

                                                          
        _save_checkpoint(last_ckpt, model, opt, scaler if use_amp else None, ep, global_step, best_metric, hf_model, label_space_path)
        torch.save(
            {
                "model": model.state_dict(),
                "hf_model": hf_model,
                "label_space_path": str(label_space_path),
            },
            run_dir / "model.pt",
        )
        print("[saved]", run_dir / "model.pt")
        print("[saved]", last_ckpt)

                               
        term_acc = float(metrics.get("term_acc", 0.0))
        if term_acc > best_metric:
            best_metric = term_acc
            _save_checkpoint(best_ckpt, model, opt, scaler if use_amp else None, ep, global_step, best_metric, hf_model, label_space_path)
            print("[best]", best_ckpt, "best_metric(term_acc)=", best_metric)

    print("[done] best_metric(term_acc)=", best_metric)


if __name__ == "__main__":
    main()
