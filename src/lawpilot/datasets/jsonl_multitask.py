from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from collections import Counter

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

@dataclass
class LabelSpace:
    charge2id: Dict[str, int]
    article2id: Dict[str, int]
    term2id: Dict[str, int]

TERM_BUCKETS = [
    "0-6m", "6-12m", "1-3y", "3-10y", "10y+", "life", "death"
]

def term_to_bucket(term: dict) -> str:
    if term.get("death"):
        return "death"
    if term.get("life"):
        return "life"
    months = int(term.get("months", 0))
    if months <= 6: return "0-6m"
    if months <= 12: return "6-12m"
    if months <= 36: return "1-3y"
    if months <= 120: return "3-10y"
    return "10y+"

def build_label_space(
    train_path: str,
    max_charge_labels: int = 512,
    max_article_labels: int = 1024,
) -> LabelSpace:
    charge_cnt = Counter()
    article_cnt = Counter()

    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            j = json.loads(line)
            for c in j.get("charges", []):
                charge_cnt[str(c)] += 1
            for a in j.get("articles", []):
                article_cnt[str(a)] += 1

                            
    charge_items = [x for x, _ in charge_cnt.most_common(max_charge_labels - 1)]
    article_items = [x for x, _ in article_cnt.most_common(max_article_labels - 1)]

    charge2id = {"__OTHER__": 0}
    for i, x in enumerate(charge_items, start=1):
        charge2id[x] = i

    article2id = {"__OTHER__": 0}
    for i, x in enumerate(article_items, start=1):
        article2id[x] = i

    term2id = {b: i for i, b in enumerate(TERM_BUCKETS)}

    return LabelSpace(charge2id=charge2id, article2id=article2id, term2id=term2id)

class JsonlMultiTaskDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer_name_or_path: str,
        label_space: LabelSpace,
        max_len: int = 256,
    ) -> None:
        self.path = path
        self.samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

        self.label_space = label_space
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def _mlabel_vec(self, labels: List[str], mapping: Dict[str, int]) -> torch.Tensor:
        v = torch.zeros(len(mapping), dtype=torch.float32)
        for x in labels:
            x = str(x)
            idx = mapping.get(x, mapping["__OTHER__"])
            v[idx] = 1.0
        return v

    def __getitem__(self, idx: int):
        j = self.samples[idx]
        fact = str(j["fact"])

        enc = self.tok(
            fact,
            truncation=True,
            max_length=self.max_len,
            padding=False,
            return_tensors="pt",
        )

        charge_y = self._mlabel_vec(j.get("charges", []), self.label_space.charge2id)
        article_y = self._mlabel_vec(j.get("articles", []), self.label_space.article2id)

        bucket = term_to_bucket(j.get("term", {"months": 0, "life": False, "death": False}))
        term_y = torch.tensor(self.label_space.term2id[bucket], dtype=torch.long)

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "y_charge": charge_y,
            "y_article": article_y,
            "y_term": term_y,
        }

def collate_fn(batch):
                
    max_len = max(x["input_ids"].shape[0] for x in batch)
    def pad1d(t, pad_value=0):
        if t.shape[0] == max_len:
            return t
        pad = torch.full((max_len - t.shape[0],), pad_value, dtype=t.dtype)
        return torch.cat([t, pad], dim=0)

    input_ids = torch.stack([pad1d(x["input_ids"], 0) for x in batch], dim=0)
    attention_mask = torch.stack([pad1d(x["attention_mask"], 0) for x in batch], dim=0)

    y_charge = torch.stack([x["y_charge"] for x in batch], dim=0)
    y_article = torch.stack([x["y_article"] for x in batch], dim=0)
    y_term = torch.stack([x["y_term"] for x in batch], dim=0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "y_charge": y_charge,
        "y_article": y_article,
        "y_term": y_term,
    }
