# scripts/predict.py
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ID2LABEL
from src.utils import rule_based_ambiguity
from src.training import load_logit_bias, apply_logit_bias


def main():
    parser = argparse.ArgumentParser(description="Predict ambiguity in SRS requirements")
    parser.add_argument("--text", type=str, help="Single requirement text")
    parser.add_argument("--file", type=str, help="CSV file with 'text' column")
    parser.add_argument("--model_path", type=str,
                        default=str(PROJECT_ROOT / "models" / "roberta-ambiguity-final"))
    parser.add_argument("--output", type=str, default="predictions.csv")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide --text or --file")

    # Load the fine-tuned model directly (no roberta-base download)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()
    bias = load_logit_bias(args.model_path)  # tuned during training, if present

    def predict_one(text: str):
        rule_class, rule_flags = rule_based_ambiguity(text)

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            logits = model(**inputs).logits

        adjusted = apply_logit_bias(logits, bias)
        probs = torch.softmax(adjusted, dim=-1).squeeze(0).tolist()
        pred_idx = int(torch.argmax(adjusted, dim=-1))

        return {
            "text": text,
            "rule_class": rule_class,
            "rule_flags": rule_flags,
            "model_pred": ID2LABEL.get(pred_idx, f"Label_{pred_idx}"),
            "model_conf": probs[pred_idx],
            "all_probs": {ID2LABEL.get(i, f"Label_{i}"): p for i, p in enumerate(probs)},
        }

    if args.text:
        res = predict_one(args.text)
        print(f"Text: {res['text']}")
        print(f"Rule-Based Prediction: {res['rule_class']}")
        print(f"Rule Flags: {res['rule_flags']}")
        print(f"Model-Based Prediction: {res['model_pred']} (Conf: {res['model_conf']:.2f})")
        print("Model Probability Distribution:")
        for k, v in sorted(res['all_probs'].items(), key=lambda x: -x[1]):
            print(f"  {k}: {v:.2f}")
    else:
        df = pd.read_csv(args.file)
        results = df['text'].astype(str).apply(predict_one).apply(pd.Series)
        df = pd.concat([df, results.drop('text', axis=1)], axis=1)
        df.to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output} ({len(df)} rows)")


if __name__ == "__main__":
    main()
