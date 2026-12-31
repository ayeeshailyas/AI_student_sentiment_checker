import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

groups = {"course": "course", "faculty": "teaching", "presentation": "teaching",
          "assignments": "assignments", "material": "material", "grades": "grading"}
labels = ["negative", "positive", "mixed"]  # mixed also covers neutral

data = load_dataset("jordiclive/OATS-ABSA")


def theme_of(tag):
    group, detail = tag.split()
    return "workload" if detail == "workload" else groups.get(group)


def prepare(split):
    examples = []
    for r in data[split]:
        if r["dataset"] != "coursera":
            continue
        found = {}
        for p in r["quad"]:
            theme = theme_of(p[0])
            if theme:
                found.setdefault(theme, set()).add(p[1].strip().lower())
        for theme, feelings in found.items():
            feeling = feelings.pop() if len(feelings) == 1 else "mixed"
            label = labels.index(feeling) if feeling in labels else 2
            examples.append((r["comment"], theme, label))
    return examples


train, val = prepare("train"), prepare("validation")
counts = np.bincount([e[2] for e in train], minlength=3)
print("training examples:", dict(zip(labels, counts)))

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
name = "distilroberta-base"
tok = AutoTokenizer.from_pretrained(name)
net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3).to(device)


def encode(comments, themes):
    return tok(list(themes), list(comments), padding=True, truncation=True,
               max_length=256, return_tensors="pt").to(device)


weight = np.sqrt(counts.sum() / (3 * np.maximum(counts, 1)))
loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float).to(device))
opt = torch.optim.AdamW(net.parameters(), lr=2e-5)
loader = DataLoader(train, batch_size=8, shuffle=True)

best = -1
for epoch in range(3):
    net.train()
    for step, (comments, themes, y) in enumerate(loader, 1):
        loss = loss_fn(net(**encode(comments, themes)).logits, y.to(device))
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 20 == 0:
            print(f"epoch {epoch + 1}: batch {step}/{len(loader)}")

    net.eval()
    pred, true = [], []
    with torch.no_grad():
        for comments, themes, y in DataLoader(val, batch_size=8):
            pred += net(**encode(comments, themes)).logits.argmax(1).tolist()
            true += y.tolist()
    score = f1_score(true, pred, average="macro", zero_division=0)
    print(f"epoch {epoch + 1} macro F1: {score:.3f}")
    if score > best:
        best = score
        net.save_pretrained("sentiment_model")
        tok.save_pretrained("sentiment_model")
        report = classification_report(true, pred, labels=[0, 1, 2], target_names=labels, zero_division=0)

print("\nBEST SENTIMENT MODEL (saved in the sentiment_model folder)")
print(report)