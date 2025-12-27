import json
from pathlib import Path
import random

random.seed(42)

def gen_sample(i):
                  
    fact_pool = [
        ("被告人夜间撬门进入他人住宅窃取现金2000元。", ["盗窃罪"], ["264"], {"months": 8, "life": False, "death": False}),
        ("被告人以虚构投资项目骗取被害人资金5万元。", ["诈骗罪"], ["266"], {"months": 24, "life": False, "death": False}),
        ("被告人持刀抢劫路人手机并致轻伤。", ["抢劫罪"], ["263"], {"months": 60, "life": False, "death": False}),
        ("被告人故意殴打他人致轻伤二级。", ["故意伤害罪"], ["234"], {"months": 18, "life": False, "death": False}),
    ]
    fact, charges, articles, term = random.choice(fact_pool)
            
    if random.random() < 0.2:
        fact += " 其到案后如实供述。"
    return {"id": f"s{i}", "fact": fact, "charges": charges, "articles": articles, "term": term}

def write(path, n):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps(gen_sample(i), ensure_ascii=False) + "\n")

if __name__ == "__main__":
    write("data/processed/train.jsonl", 200)
    write("data/processed/dev.jsonl", 40)
    print("dummy data written to data/processed/")
