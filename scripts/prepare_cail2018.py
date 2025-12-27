                             
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, List

                               
                          
                               

def _peek_first_non_ws_char(f) -> str:
    pos = f.tell()
    ch = ""
    while True:
        c = f.read(1)
        if not c:
            break
        if not c.isspace():
            ch = c
            break
    f.seek(pos)
    return ch

def iter_json_array_stream(path: Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[Dict[str, Any]]:
    """
    流式解析一个 JSON array 文件： [ {...}, {...}, ... ]
    不会 json.load 整个文件到内存，适合很大的 rest_data.json。
    """
    decoder = json.JSONDecoder()
    buf = ""
    idx = 0

    with path.open("r", encoding="utf-8") as f:
                                                        
        while True:
            c = f.read(1)
            if not c:
                return
            if c.isspace():
                continue
            if c == "[":
                break
                          
            return

        while True:
            if idx >= len(buf) - 1024:
                more = f.read(chunk_size)
                if not more:
                                                 
                    buf = buf[idx:]
                    idx = 0
                    tail = buf.strip()
                    if tail in ("", "]"):
                        return
                else:
                    buf = buf[idx:] + more
                    idx = 0

                                        
            while idx < len(buf) and buf[idx].isspace():
                idx += 1
            while idx < len(buf) and buf[idx] == ",":
                idx += 1
                while idx < len(buf) and buf[idx].isspace():
                    idx += 1

            if idx < len(buf) and buf[idx] == "]":
                return
            if idx >= len(buf):
                continue

            try:
                obj, end = decoder.raw_decode(buf, idx)
            except json.JSONDecodeError:
                more = f.read(chunk_size)
                if not more:
                    return
                buf += more
                continue

            idx = end
            if isinstance(obj, dict):
                yield obj
            elif isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict):
                        yield it

def iter_json_items(path: Path) -> Iterator[Dict[str, Any]]:
    """
    兼容两种常见格式：
      1) jsonl：一行一个 dict
      2) json array：整个文件是 [ {...}, {...} ]（可能单行，也可能多行）
    """
    with path.open("r", encoding="utf-8") as f:
        first = _peek_first_non_ws_char(f)

    if first == "[":
        yield from iter_json_array_stream(path)
        return

    if first == "{":
                           
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                yield obj
                return
            if isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict):
                        yield it
                return
        except Exception:
            pass

                    
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            if s in ("[", "]") or s == ",":
                continue
            if s.endswith(","):
                s = s[:-1].strip()
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj
            elif isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict):
                        yield it

                               
                     
                               

def _stable_bucket_from_term(term: Dict[str, Any]) -> Tuple[str, int, bool, bool]:
    death = bool(term.get("death_penalty", False))
    life = bool(term.get("life_imprisonment", False))
    months = int(term.get("imprisonment", 0) or 0)

    if death:
        return ("death", -2, False, True)
    if life:
        return ("life", -1, True, False)

    if months <= 6:
        b = "0-6"
    elif months <= 12:
        b = "6-12"
    elif months <= 24:
        b = "12-24"
    elif months <= 36:
        b = "24-36"
    elif months <= 60:
        b = "36-60"
    elif months <= 120:
        b = "60-120"
    else:
        b = "120+"
    return (b, months, False, False)

def _bucket_align_to_project(bucket: str) -> str:
    try:
        from lawpilot.datasets.jsonl_multitask import TERM_BUCKETS                
    except Exception:
        return bucket

    tb = TERM_BUCKETS
    if isinstance(tb, (list, tuple)) and tb and isinstance(tb[0], str):
        for s in tb:
            if s == bucket:
                return s
            ss = str(s).replace("m", "").replace("月", "").strip()
            if ss == bucket:
                return s
        return bucket

    if isinstance(tb, dict):
        return bucket if bucket in tb else bucket

    if isinstance(tb, (list, tuple)) and tb and isinstance(tb[0], (list, tuple)) and len(tb[0]) >= 1:
        names = [x[0] for x in tb if len(x) >= 1]
        return bucket if bucket in names else bucket

    return bucket

def normalize_one(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fact = obj.get("fact") or obj.get("fact_description") or obj.get("content")
    if not fact or not isinstance(fact, str):
        return None

    meta = obj.get("meta") or {}
    articles = meta.get("relevant_articles") or obj.get("relevant_articles") or obj.get("articles")
    accusations = meta.get("accusation") or obj.get("accusation") or obj.get("charges") or obj.get("accusations")
    term = meta.get("term_of_imprisonment") or obj.get("term_of_imprisonment") or obj.get("term")

    if isinstance(articles, (list, tuple)):
        articles_out = [str(x) for x in articles if str(x).strip()]
    else:
        articles_out = []

    if isinstance(accusations, (list, tuple)):
        charges_out = [str(x) for x in accusations if str(x).strip()]
    else:
        charges_out = []

    if isinstance(term, dict):
        bucket, months, life, death = _stable_bucket_from_term(term)
        bucket = _bucket_align_to_project(bucket)
        term_out = {"months": months, "life": life, "death": death}
    else:
        bucket = _bucket_align_to_project("unknown")
        term_out = {"months": 0, "life": False, "death": False}

    case_id = obj.get("caseID") or obj.get("id") or obj.get("case_id")
    case_id = str(case_id) if case_id is not None else None

    return {
        "id": case_id,
        "fact": fact,
        "charges": charges_out,
        "articles": articles_out,
        "term_bucket": bucket,
        "term": term_out,
    }

def stable_split_key(s: str, seed: int) -> int:
    h = hashlib.md5((str(seed) + "::" + s).encode("utf-8")).hexdigest()
    return int(h[:8], 16)

def resolve_train_test_files(src: Path, split: str) -> List[Tuple[str, Path, Optional[Path]]]:
    """
    返回 [(name, train_path, test_path_or_none), ...]
    split:
      - "auto": 自动搜集 first_stage/train.json + restData/rest_data.json + 其他子目录/train.json（若有）
      - 其他：按子目录名处理（优先 train.json，其次 rest_data.json）
    """
    items: List[Tuple[str, Path, Optional[Path]]] = []

    if split == "auto":
        for p in src.rglob("train.json"):
            name = p.parent.name
            testp = p.parent / "test.json"
            items.append((name, p, testp if testp.exists() else None))

        rest = src / "restData" / "rest_data.json"
        if rest.exists():
            testp = (src / "restData" / "test.json")
            items.append(("restData(rest_data.json)", rest, testp if testp.exists() else None))

        seen = set()
        uniq: List[Tuple[str, Path, Optional[Path]]] = []
        for name, tr, te in items:
            key = str(tr.resolve())
            if key in seen:
                continue
            seen.add(key)
            uniq.append((name, tr, te))
        return uniq

    split_dir = src / split
    tr1 = split_dir / "train.json"
    tr2 = split_dir / "rest_data.json"
    if tr1.exists():
        train_path = tr1
    elif tr2.exists():
        train_path = tr2
    else:
        raise FileNotFoundError(f"找不到 {split_dir}/train.json 或 {split_dir}/rest_data.json")

    test_path = split_dir / "test.json"
    return [(split, train_path, test_path if test_path.exists() else None)]

                               
                        
                               

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default="data/raw/cail2018", help="解压后的 CAIL2018 根目录（例如 final_all_data）")
    ap.add_argument("--out", type=str, default="data/processed/cail2018", help="输出目录")
    ap.add_argument("--split", type=str, default="auto", help="子目录名，或 auto（推荐）")
    ap.add_argument("--dev_ratio", type=float, default=0.01, help="从 train 中划分 dev 的比例（可复现）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reset", action="store_true", help="清空旧输出（推荐全量时加上）")
    ap.add_argument("--write_test", action="store_true", help="如果有 test.json，也输出 test.jsonl")
    ap.add_argument("--flush_every", type=int, default=20000, help="每写入 N 条 flush 一次（更安全，但略慢）")
    ap.add_argument("--buffer_mb", type=int, default=8, help="写文件缓冲区大小（MB）")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_train = out_dir / "train.jsonl"
    out_dev = out_dir / "dev.jsonl"
    out_test = out_dir / "test.jsonl"

    if args.reset:
        for p in (out_train, out_dev, out_test):
            if p.exists():
                p.unlink()

    groups = resolve_train_test_files(src, args.split)
    if not groups:
        raise RuntimeError("没有找到可用的训练文件。请检查 --src 是否指向 final_all_data")

    print("[FOUND] datasets:")
    for name, tr, te in groups:
        print(" -", name, "train=", tr, "test=" + (str(te) if te else "None"))

    buf = max(1, int(args.buffer_mb)) * 1024 * 1024

    n_train = n_dev = n_test = 0
    written_since_flush = 0
    dev_threshold = int(args.dev_ratio * 10_000)

                                       
    with out_train.open("a", encoding="utf-8", buffering=buf) as f_tr,          out_dev.open("a", encoding="utf-8", buffering=buf) as f_dev:

        f_te = None
        if args.write_test:
            f_te = out_test.open("a", encoding="utf-8", buffering=buf)

        try:
            for name, train_path, test_path in groups:
                print(f"[READ] {name}: {train_path.name}")
                for obj in iter_json_items(train_path):
                    ex = normalize_one(obj)
                    if ex is None:
                        continue
                    key = ex.get("id") or ex["fact"][:50]
                    r = stable_split_key(str(key), args.seed) % 10_000
                    line = json.dumps(ex, ensure_ascii=False) + "\n"

                    if r < dev_threshold:
                        f_dev.write(line)
                        n_dev += 1
                    else:
                        f_tr.write(line)
                        n_train += 1

                    if args.flush_every > 0:
                        written_since_flush += 1
                        if written_since_flush >= args.flush_every:
                            f_tr.flush()
                            f_dev.flush()
                            if f_te is not None:
                                f_te.flush()
                            written_since_flush = 0

                if args.write_test and f_te is not None and test_path is not None and test_path.exists():
                    print(f"[READ] {name}: test.json")
                    for obj in iter_json_items(test_path):
                        ex = normalize_one(obj)
                        if ex is None:
                            continue
                        f_te.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        n_test += 1

                         
            f_tr.flush()
            f_dev.flush()
            if f_te is not None:
                f_te.flush()
        finally:
            if f_te is not None:
                f_te.close()

    print(f"[OK] wrote: {out_train} ({n_train})")
    print(f"[OK] wrote: {out_dev}   ({n_dev})")
    if args.write_test:
        print(f"[OK] wrote: {out_test}  ({n_test})")
    print("NOTE: 如果 TERM_BUCKETS 与默认分桶不一致，优先对齐分桶逻辑。")

if __name__ == "__main__":
    main()
