                       
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, Optional

                            
from docx import Document

CN_NUM = {
    "零": 0, "〇": 0,
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9
}
CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}

def cn2int(s: str) -> int:
    s = s.strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)

    total = 0
    section = 0
    number = 0
    for ch in s:
        if ch in CN_NUM:
            number = CN_NUM[ch]
        elif ch in CN_UNIT:
            unit = CN_UNIT[ch]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
                number = 0
            else:
                if number == 0:
                    number = 1
                section += number * unit
                number = 0
    return total + section + number

ARTICLE_RE = re.compile(
    r"第(?P<num>[零〇一二两三四五六七八九十百千万]+)(?P<zhi>之[零〇一二两三四五六七八九十百千万]+)?条"
)
TITLE_RE = re.compile(r"[【\（(](?P<title>[^】\）)]+)[】\）)]")

def normalize_ws(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t\u00A0]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def extract_title(header_line: str) -> Optional[str]:
    m = TITLE_RE.search(header_line)
    if not m:
        return None
    t = m.group("title").strip()
    return t or None

def read_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".docx":
        doc = Document(path)
                                     
        lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        return "\n".join(lines)

                   
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="gb18030", errors="ignore")

def parse_articles(text: str) -> Dict[str, Dict[str, Any]]:
    text = normalize_ws(text)
    matches = list(ARTICLE_RE.finditer(text))
    out: Dict[str, Dict[str, Any]] = {}

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()

        first_line = chunk.split("\n", 1)[0].strip()

        base = cn2int(m.group("num"))
        zhi = m.group("zhi")
        if zhi:
            suffix = cn2int(zhi.replace("之", ""))
            art_id = f"{base}-{suffix}"
        else:
            art_id = str(base)

        title = extract_title(first_line)

        out[art_id] = {
            "id": art_id,
            "title": title,
            "text": chunk
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="刑法.docx", help="刑法原文路径（支持 .docx/.txt/纯文本）")
    ap.add_argument("--out", default="data/statutes/criminal_law.json", help="输出 json 路径")
    args = ap.parse_args()

    src = Path(args.src)

                            
    if not src.exists():
        cand = [Path(args.src), Path(args.src + ".docx"), Path(args.src + ".txt")]
        src = next((p for p in cand if p.exists()), None)
        if src is None:
            raise FileNotFoundError(f"找不到原文：{args.src}（也没找到 {args.src}.docx / {args.src}.txt）")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    text = read_text(src)
    arts = parse_articles(text)
    out_path.write_text(json.dumps(arts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] parsed {len(arts)} articles -> {out_path}")

if __name__ == "__main__":
    main()
