# Student Course Feedback Analyzer

Reads student comments, finds what each one is about, and says how the student feels about it, so teachers can spot problems without reading every comment.

**Example:** “The professor is excellent but the quizzes are confusing” → teaching: positive, assignments: negative.

## How it works

1. **Theme model** (DistilRoBERTa, multi-label): course, teaching, assignments, material, grading, workload.
2. **Sentiment model** (DistilRoBERTa): positive, negative or mixed (mixed also covers neutral) for each theme found.
3. **Dashboard** (Streamlit): analyze one typed comment or a CSV file. It reads the two sides of words like “but” separately.

## Data

Coursera comments from [OATS-ABSA](https://huggingface.co/datasets/jordiclive/OATS-ABSA), using its train, validation and test splits. The detailed tags were merged into six themes. Check the dataset page for its terms of use.

## Results (macro F1)

| Model | Validation | Test |
|---|---|---|
| Theme baseline (TF-IDF + logistic regression) | 0.52 | not run |
| Theme model | 0.73 | **0.77** |
| Sentiment model | 0.61 | **0.60** |

Test scores are for the models on whole comments, without the dashboard’s splitting step.

Per-theme cut-offs tuned on validation data (`tune.py`) lowered test macro F1 to 0.75, so the default of 0.5 is used.

## How to run

The trained models are not in this repository because of their size, so train them first. Training on a CPU can take a few hours.

```bash
pip install torch transformers datasets scikit-learn numpy pandas streamlit
python train.py
python train_sentiment.py
python evaluate.py
python -m streamlit run app.py
```

With an NVIDIA GPU, `train.py` uses RoBERTa instead of DistilRoBERTa, so theme scores will differ from those above.

For file upload, use a CSV with one column of comments. You choose the column in the app.

`tune.py` is optional. It creates `thresholds.json`, which the app and `evaluate.py` then use. Delete that file to return to the default.

## Limitations

- The sentiment model found only 38% of negative cases in the test set, so it can miss complaints.
- There are few grading and workload examples, so those scores are less reliable.
- The model can add themes that a comment does not mention.
- It was trained on English online course reviews. There is no labs theme, and results on university feedback or other languages are untested or unreliable.

## Future work

Label more negative, grading and workload comments, especially from university students, add a labs theme and retrain.
