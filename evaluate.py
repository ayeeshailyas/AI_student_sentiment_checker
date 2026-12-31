import json
import os

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import classification_report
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


X, y = prepare("test")
print("THEME MODEL on", len(X), "test comments")
cuts = [0.5] * len(themes)
if os.path.exists("thresholds.json"):
    with open("thresholds.json") as f:
        saved = json.load(f)
    cuts = [saved[t] for t in themes]
pred = torch.sigmoid(run("theme_model", X)).numpy() > np.array(cuts)
print(classification_report(y, pred, target_names=themes, zero_division=0))

pairs, true = [], []
for r in data["test"]:
    if r["dataset"] != "coursera":
        continue
    found = {}
    for p in r["quad"]:
        theme = theme_of(p[0])
        if theme:
            found.setdefault(theme, set()).add(p[1].strip().lower())
    for theme, feelings in found.items():
        feeling = feelings.pop() if len(feelings) == 1 else "mixed"
        pairs.append((theme, r["comment"]))
        true.append(labels.index(feeling) if feeling in labels else 2)

best = run("sentiment_model", [t for t, _ in pairs], [c for _, c in pairs]).argmax(1)
print("SENTIMENT MODEL on", len(true), "test examples")
print(classification_report(true, best.tolist(), labels=[0, 1, 2], target_names=labels, zero_division=0))