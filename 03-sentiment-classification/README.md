# Sentiment Classification: Baseline vs Fine-Tuned Transformer

Does a fine-tuned transformer really beat a simple baseline, and by how much? This project answers that with a controlled comparison on IMDB reviews.

## Setup
- Data: IMDB (subset: 2,000 train / 1,000 test, fixed seed). Change with `--n-train` / `--n-test`.
- Baseline: TF-IDF (1-2 grams) + Logistic Regression.
- Model: DistilBERT fine-tuned for 2 epochs (max length 256, lr 2e-5).
- Metrics: accuracy, F1, confusion matrices, sample misclassified reviews.

## Run
```bash
pip install -r requirements.txt
python train.py                      # full comparison (GPU recommended; free Google Colab works)
python train.py --skip-transformer   # baseline only, runs in seconds
```
Outputs: `results.json`, `confusion_matrices.png`.

## Results
> Fill this table with YOUR numbers from `results.json` after running.

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + LogReg | _ | _ |
| DistilBERT | _ | _ |

## Takeaways (write your own after looking at the errors)
- Where does each model fail (sarcasm, negation, long reviews)?
- Is the accuracy gain worth the extra training time and compute?

## Next steps
- Train on the full dataset, tune hyperparameters, add multiple seeds for confidence intervals.
