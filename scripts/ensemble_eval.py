# scripts/ensemble_eval.py
"""Evaluate an ensemble of fine-tuned RoBERTa models on the same stratified
val/test split used by scripts/train.py (probabilities are averaged).

Example:
  python scripts/ensemble_eval.py --models models/roberta-ambiguity-final models/seed-43 models/seed-44
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_data
from src.model import ID2LABEL


def model_probs(model_dir, texts, device, batch_size=64, max_length=128):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def scores(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default=str(PROJECT_ROOT / "data" / "dataset.csv"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    df = load_data(args.data)
    # Identical split to scripts/train.py
    _, rest = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label_id"])
    val_df, test_df = train_test_split(rest, test_size=0.5, random_state=42, stratify=rest["label_id"])
    yv, yt = val_df["label_id"].to_numpy(), test_df["label_id"].to_numpy()

    val_p, test_p = [], []
    print(f"{'model':40s} | val acc  val F1 | test acc test F1")
    for m in args.models:
        pv = model_probs(m, val_df["text"].tolist(), args.device)
        pt = model_probs(m, test_df["text"].tolist(), args.device)
        val_p.append(pv); test_p.append(pt)
        va, vf = scores(yv, pv.argmax(-1)); ta, tf = scores(yt, pt.argmax(-1))
        print(f"{Path(m).name:40s} | {va:.4f}  {vf:.4f} | {ta:.4f}  {tf:.4f}")

    ens_v, ens_t = np.mean(val_p, 0).argmax(-1), np.mean(test_p, 0).argmax(-1)
    va, vf = scores(yv, ens_v); ta, tf = scores(yt, ens_t)
    print(f"{'ENSEMBLE (mean probs)':40s} | {va:.4f}  {vf:.4f} | {ta:.4f}  {tf:.4f}")

    print("\nEnsemble test report:")
    print(classification_report(yt, ens_t, labels=list(ID2LABEL), target_names=list(ID2LABEL.values()),
                                zero_division=0, digits=3))
    cm = confusion_matrix(yt, ens_t, labels=list(ID2LABEL))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("            " + " ".join(f"{n[:5]:>6}" for n in ID2LABEL.values()))
    for i, row in enumerate(cm):
        print(f"{ID2LABEL[i]:>10}  " + " ".join(f"{v:6d}" for v in row))


if __name__ == "__main__":
    main()
