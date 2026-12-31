import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader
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


X_train, y_train = prepare("train")
X_val, y_val = prepare("validation")

# 1. Baseline
baseline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000)))
baseline.fit(X_train, y_train)
print("BASELINE")
print(classification_report(y_val, baseline.predict(X_val), target_names=themes, zero_division=0))

# 2. Transformer: full model on a GPU, smaller one on a CPU
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
name = "roberta-base" if device == "cuda" else "distilroberta-base"
batch = 16 if device == "cuda" else 8
print("Using", device, "with", name)

tok = AutoTokenizer.from_pretrained(name)
net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(themes)).to(device)


def encode(texts):
    return tok(list(texts), padding=True, truncation=True, max_length=256,
               return_tensors="pt").to(device)


def predict(texts):
    net.eval()
    with torch.no_grad():
        parts = [torch.sigmoid(net(**encode(texts[i:i + batch])).logits).cpu()
                 for i in range(0, len(texts), batch)]
    return torch.cat(parts).numpy()


pos = y_train.sum(axis=0)
weight = torch.tensor(((len(y_train) - pos) / pos).clip(1, 10), dtype=torch.float).to(device)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
opt = torch.optim.AdamW(net.parameters(), lr=2e-5)
loader = DataLoader(list(zip(X_train, y_train)), batch_size=batch, shuffle=True)

best = -1
for epoch in range(5):
    net.train()
    for step, (texts, labels) in enumerate(loader, 1):
        loss = loss_fn(net(**encode(texts)).logits, labels.float().to(device))
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 20 == 0:
            print(f"epoch {epoch + 1}: batch {step}/{len(loader)}")

    probs = predict(X_val)
    score = f1_score(y_val, probs > 0.5, average="macro", zero_division=0)
    print(f"epoch {epoch + 1} macro F1: {score:.3f}")
    if score > best:  # keep the best epoch
        best = score
        net.save_pretrained("theme_model")
        tok.save_pretrained("theme_model")
        report = classification_report(y_val, probs > 0.5, target_names=themes, zero_division=0)

print("\nBEST MODEL (saved in the theme_model folder)")
print(report)