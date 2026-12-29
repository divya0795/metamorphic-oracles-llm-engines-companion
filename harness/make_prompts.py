"""Build the fixed prompt set from Dolly-15k (CC BY-SA 3.0).

30 prompts per category x 8 categories = 240, seed 4101. The first 10 of each category
form the calibration split (80); the remaining 20 form the evaluation split (160).
Usage: make_prompts.py <dolly.jsonl> <out.jsonl>
"""
import json, random, sys
from collections import defaultdict

SYSTEM = ("You are a careful assistant. Answer the user's request accurately and concisely. "
          "If a passage is supplied, base your answer on it and do not invent facts.")

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for i, r in enumerate(rows):
    by[r["category"]].append((i, r))
rng = random.Random(4101)
out = []
for cat in sorted(by):
    pick = rng.sample(by[cat], 30)
    for j, (i, r) in enumerate(pick):
        user = r["instruction"].strip()
        ctx = r["context"].strip()
        if ctx:
            user = f"{user}\n\nPassage:\n{ctx[:1200]}"
        out.append({"pid": len(out), "dolly_index": i, "category": cat,
                    "split": "calib" if j < 10 else "eval",
                    "system": SYSTEM, "user": user})
with open(sys.argv[2], "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
print(len(out), sum(o["split"] == "calib" for o in out))
