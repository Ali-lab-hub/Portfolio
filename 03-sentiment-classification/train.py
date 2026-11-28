"""Compare a TF-IDF + Logistic Regression baseline with a fine-tuned DistilBERT on IMDB sentiment.
Usage: python train.py [--skip-transformer] [--n-train 2000] [--n-test 1000]"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score

p = argparse.ArgumentParser()
p.add_argument("--n-train", type=int, default=2000)
p.add_argument("--n-test", type=int, default=1000)
p.add_argument("--skip-transformer", action="store_true")
p.add_argument("--epochs", type=int, default=2)
args = p.parse_args()

ds = load_dataset("stanfordnlp/imdb")
train = ds["train"].shuffle(seed=42).select(range(args.n_train))
test = ds["test"].shuffle(seed=42).select(range(args.n_test))
y_test = np.array(test["label"])
results, preds = {}, {}


def score(name, y_pred):
    results[name] = {"accuracy": round(accuracy_score(y_test, y_pred), 4),
                     "f1": round(f1_score(y_test, y_pred), 4)}
    preds[name] = y_pred
    print(name, results[name])


# ---- baseline ----
vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True)
Xtr = vec.fit_transform(train["text"])
clf = LogisticRegression(max_iter=1000).fit(Xtr, train["label"])
score("tfidf_logreg", clf.predict(vec.transform(test["text"])))

# ---- transformer ----
if not args.skip_transformer:
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              Trainer, TrainingArguments)
    name = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(name)
    enc = lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=256)
    tr_t = train.map(enc, batched=True).remove_columns(["text"])
    te_t = test.map(enc, batched=True).remove_columns(["text"])
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="out", num_train_epochs=args.epochs,
                               per_device_train_batch_size=16, learning_rate=2e-5,
                               save_strategy="no", report_to="none", seed=42),
        train_dataset=tr_t,
    )
    trainer.train()
    logits = trainer.predict(te_t).predictions
    score("distilbert", logits.argmax(-1))

# ---- confusion matrices ----
fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4))
axes = np.atleast_1d(axes)
for ax, (n, yp) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["neg", "pos"]).plot(ax=ax, colorbar=False)
    ax.set_title(n)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)

# ---- error analysis: show misclassified examples from the best model ----
best = max(results, key=lambda k: results[k]["f1"])
wrong = np.where(preds[best] != y_test)[0][:5]
errors = [{"text": test["text"][i][:300], "true": int(y_test[i]), "pred": int(preds[best][i])} for i in wrong]

json.dump({"config": vars(args), "results": results, "best": best, "sample_errors": errors},
          open("results.json", "w"), indent=2)
print("Saved results.json and confusion_matrices.png")
