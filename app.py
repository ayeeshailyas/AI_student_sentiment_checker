import json
import os
import re

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

THEMES = ["course", "teaching", "assignments", "material", "grading", "workload"]
LABELS = ["negative", "positive", "mixed"]
CUTS = {t: 0.5 for t in THEMES}
if os.path.exists("thresholds.json"):
    with open("thresholds.json") as f:
        CUTS.update(json.load(f))
SAMPLE = [
    "Great course and the professor explains everything clearly.",
    "The assignments were confusing and the grading was unfair.",
    "Useful material, but the workload was far too heavy.",
    "The videos are boring and the instructor reads from the slides.",
    "I loved the quizzes, they helped me learn a lot.",
]


@st.cache_resource
def load(folder):
    tok = AutoTokenizer.from_pretrained(folder)
    net = AutoModelForSequenceClassification.from_pretrained(folder)
    return tok, net.eval()


def run(folder, first, second=None):
    tok, net = load(folder)
    out = []
    for i in range(0, len(first), 8):
        pair = None if second is None else second[i:i + 8]
        x = tok(first[i:i + 8], pair, padding=True, truncation=True,
                max_length=256, return_tensors="pt")
        with torch.no_grad():
            out.append(net(**x).logits)
    return torch.cat(out)


def split(comment):
    pattern = r"(?<=[.!?;])\s+|,?\s*\b(?:but|however|although|though)\b,?\s*"
    parts = re.split(pattern, comment, flags=re.IGNORECASE)
    return [p.strip() for p in parts if len(p.split()) >= 3] or [comment]


@st.cache_data
def analyse(comments):
    owners = [c for c in comments for _ in split(c)]
    parts = [p for c in comments for p in split(c)]
    probs = torch.sigmoid(run("theme_model", parts))
    pairs = [(c, part, t) for c, part, row in zip(owners, parts, probs)
             for t, p in zip(THEMES, row) if p > CUTS[t]]
    if not pairs:
        return pd.DataFrame(columns=["comment", "theme", "feeling"])
    best = run("sentiment_model", [t for _, _, t in pairs],
               [part for _, part, _ in pairs]).argmax(1).tolist()
    result = pd.DataFrame({"comment": [c for c, _, _ in pairs],
                           "theme": [t for _, _, t in pairs],
                           "feeling": [LABELS[i] for i in best]})
    # one row per comment and theme; disagreeing parts become "mixed"
    return result.groupby(["comment", "theme"], sort=False, as_index=False).agg(
        {"feeling": lambda f: f.iloc[0] if f.nunique() == 1 else "mixed"})


st.title("Student Feedback Analyzer")

st.subheader("Try one comment")
text = st.text_input("Type a comment and press Enter")
if text.strip():
    one = analyse([text.strip()])
    if one.empty:
        st.warning("No theme found in this comment.")
    else:
        st.dataframe(one[["theme", "feeling"]], hide_index=True)

st.subheader("Analyze a whole file")
file = st.file_uploader("Upload a CSV of student comments", type="csv")

if file:
    data = pd.read_csv(file)
    column = st.selectbox("Which column has the comments?", data.columns)
    comments = data[column].dropna().astype(str).tolist()
else:
    st.info("No file yet, so these are sample comments.")
    comments = SAMPLE

if st.button("Analyze", type="primary"):
    with st.spinner("Reading comments..."):
        st.session_state["result"] = analyse(comments)
        st.session_state["source"] = comments

# show results only if they belong to the current comments
if st.session_state.get("source") == comments:
    result = st.session_state["result"]
    if result.empty:
        st.warning("No themes found in these comments.")
        st.stop()

    st.subheader("What students feel about each theme")
    table = pd.crosstab(result["theme"], result["feeling"]).reindex(columns=LABELS, fill_value=0)
    st.bar_chart(table)
    st.dataframe(table)

    st.subheader("Read the comments")
    theme = st.selectbox("Theme", table.index)
    feeling = st.radio("Feeling", LABELS, horizontal=True)
    shown = result[(result["theme"] == theme) & (result["feeling"] == feeling)]
    st.dataframe(shown[["comment"]], hide_index=True)

    st.download_button("Download all results", result.to_csv(index=False), "results.csv")