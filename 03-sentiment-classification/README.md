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
IMDB sentiment, 2,000 training / 1,000 test reviews (fixed seed), one run each.

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.829 | 0.8281 |
| DistilBERT (2 epochs, max length 256) | 0.869 | 0.8691 |

<img width="1500" height="600" alt="confusion_matrices" src="https://github.com/user-attachments/assets/719d00a7-c22a-494a-bc0b-c5ee9507a3e7" />


## Takeaways
- DistilBERT scored about 4 points higher in accuracy and F1 than the baseline, using only 2,000 training examples.
- This is a single run on a 1,000-review test set, so the gap is suggestive rather than conclusive. Multiple seeds and the full test set would give a confidence interval.
- Error analysis: (write 1-2 sentences here after reading the 5 reviews in results.json)
- Limitations: reviews longer than 256 tokens are truncated for DistilBERT, and no hyperparameters were tuned.
