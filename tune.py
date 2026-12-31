import json

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

themes = ["course", "teaching", "assignments", "material", "grading", "workload"]
groups = {"course": "course", "faculty": "teaching", "presentation": "teaching",
          "assignments": "assignments", "material": "material", "grades": "grading"}

data = load_dataset("jordiclive/OATS-ABSA")


def theme_of(tag):
    group, detail = tag.split()
    return "workload" if detail == "workload" else groups.get(group)


def prepare(split):
    rows = [r for r in data[split] if r["dataset"] == "coursera"]
    X = [r["comment"] for r in rows]
    y = [[int(any(theme_of(p[0]) == t for p in r["quad"])) for t in themes] for r in rows]
    return X, np.array(y)


labels = ["negative", "positive", "mixed"]


def run(folder, first, second=None):
    tok = AutoTokenizer.from_pretrained(folder)
    net = AutoModelForSequenceClassification.from_pretrained(folder).eval()
    out = []
    for i in range(0, len(first), 8):
        pair = None if second is None else second[i:i + 8]
        x = tok(first[i:i + 8], pair, padding=True, truncation=True,
                max_length=256, return_tensors="pt")
        with torch.no_grad():
            out.append(net(**x).logits)
    return torch.cat(out)


X, y = prepare("validation")
probs = torch.sigmoid(run("theme_model", X)).numpy()
grid = np.arange(0.30, 0.96, 0.05)
cuts = {}
for i, theme in enumerate(themes):
    scores = [f1_score(y[:, i], probs[:, i] > c, zero_division=0) for c in grid]
    # if several cut-offs tie, take the one closest to 0.5
    best = max(zip(scores, grid), key=lambda s: (s[0], -abs(s[1] - 0.5)))
    cuts[theme] = round(float(best[1]), 2)
    print(theme, "cut-off", cuts[theme], "validation F1", round(float(best[0]), 2))

with open("thresholds.json", "w") as f:
    json.dump(cuts, f)
print("Saved thresholds.json")