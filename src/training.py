"""Training helpers shared by scripts/train.py and the notebook.

- class-weighted cross-entropy (the dataset is ~57% Clean)
- metrics including macro F1 (used to pick the best epoch)
- per-class logit bias tuning on the validation set, saved next to the model
  and applied at inference time by the backend / predict script
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import Trainer

BIAS_FILENAME = "logit_bias.json"


# ─────────────────────────────────────────────
#  Class weights
# ─────────────────────────────────────────────
def compute_class_weights(label_ids, num_labels: int, mode: str = "sqrt") -> torch.Tensor | None:
    """Inverse-frequency class weights, normalised to mean 1.

    mode: "none" -> no weighting, "balanced" -> 1/freq, "sqrt" -> 1/sqrt(freq)
    ("sqrt" boosts minority classes without wrecking Clean precision).
    """
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(label_ids), minlength=num_labels).astype(float)
    present = counts > 0
    w = np.zeros(num_labels)
    w[present] = 1.0 / counts[present] if mode == "balanced" else 1.0 / np.sqrt(counts[present])
    w[present] = w[present] / w[present].mean()   # absent classes keep weight 0
    return torch.tensor(w, dtype=torch.float)


class WeightedTrainer(Trainer):
    """Trainer with optional class-weighted (and label-smoothed) cross-entropy."""

    def __init__(self, *args, class_weights=None, label_smoothing: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device, logits.dtype) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(
            logits, labels, weight=weight, label_smoothing=self.label_smoothing,
        )
        return (loss, outputs) if return_outputs else loss


# ─────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────
def compute_metrics(eval_pred):
    """For Hugging Face Trainer. `f1` is weighted (kept for compatibility);
    `f1_macro` treats every class equally and is used to pick the best epoch."""
    predictions, labels = eval_pred
    preds = np.asarray(predictions).argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1,
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "precision": precision,
        "recall": recall,
    }


# ─────────────────────────────────────────────
#  Logit bias (decision-threshold) tuning
# ─────────────────────────────────────────────
def tune_logit_bias(logits, labels, grid=np.arange(-2.0, 2.01, 0.1), passes: int = 3):
    """Coordinate ascent over a per-class additive bias on log-probabilities,
    maximising macro F1. Returns (bias array, tuned macro F1)."""
    logp = torch.log_softmax(torch.tensor(np.asarray(logits), dtype=torch.float), dim=-1).numpy()
    labels = np.asarray(labels)
    bias = np.zeros(logp.shape[1])

    def score(b):
        return f1_score(labels, (logp + b).argmax(-1), average="macro", zero_division=0)

    best = score(bias)
    for _ in range(passes):
        improved = False
        for c in range(len(bias)):
            for v in grid:
                trial = bias.copy()
                trial[c] = v
                s = score(trial)
                if s > best + 1e-6:
                    best, bias, improved = s, trial, True
        if not improved:
            break
    return bias, best


def save_logit_bias(model_dir, bias):
    path = Path(model_dir) / BIAS_FILENAME
    path.write_text(json.dumps({"bias": [round(float(b), 4) for b in bias]}, indent=2))
    return path


def load_logit_bias(model_dir):
    """Return the saved bias as a list of floats, or None if absent/invalid."""
    path = Path(model_dir) / BIAS_FILENAME
    if not path.exists():
        return None
    try:
        return [float(b) for b in json.loads(path.read_text())["bias"]]
    except Exception:
        return None


def apply_logit_bias(logits: torch.Tensor, bias) -> torch.Tensor:
    """Turn raw logits into bias-adjusted log-probabilities (softmax of the
    result gives the adjusted class probabilities)."""
    logp = torch.log_softmax(logits, dim=-1)
    if bias is None:
        return logp
    return logp + torch.tensor(bias, dtype=logp.dtype, device=logp.device)
