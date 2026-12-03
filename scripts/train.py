# scripts/train.py
"""Fine-tune RoBERTa for SRS ambiguity classification.

Improvements over a plain Trainer run:
  * stratified train / val / test split (80/10/10) -> honest test numbers
  * class-weighted loss (dataset is ~57% Clean)
  * best epoch chosen by macro F1, with early stopping
  * dynamic padding (median sentence is ~19 tokens) -> much faster epochs
  * optional (--tune_bias) per-class logit bias tuned on val, saved as
    logit_bias.json and applied automatically by the backend / predict.py
"""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_data
from src.model import AmbiguityRoBERTa, ID2LABEL, NUM_LABELS
from src.training import (WeightedTrainer, compute_class_weights, compute_metrics,
                          tune_logit_bias, save_logit_bias)

from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from transformers import (DataCollatorWithPadding, EarlyStoppingCallback,
                          TrainingArguments, set_seed)


def report(name, labels, preds):
    acc = accuracy_score(labels, preds)
    f1m = f1_score(labels, preds, average="macro", zero_division=0)
    f1w = f1_score(labels, preds, average="weighted", zero_division=0)
    print(f"\n=== {name}: accuracy={acc:.4f}  macro-F1={f1m:.4f}  weighted-F1={f1w:.4f}")
    print(classification_report(labels, preds, labels=list(ID2LABEL),
                                target_names=list(ID2LABEL.values()), zero_division=0, digits=3))
    return {"accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w}


def main():
    p = argparse.ArgumentParser(description="Train RoBERTa for SRS Ambiguity Detection")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--class_weighting", choices=["none", "sqrt", "balanced"], default="sqrt")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    # Off by default: with a ~680-sentence val set the tuned bias overfit val and
    # lowered test macro-F1 (0.563 -> 0.554) in our experiments.
    p.add_argument("--tune_bias", action="store_true")
    p.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data" / "dataset.csv"))
    p.add_argument("--checkpoint_dir", type=str, default=str(PROJECT_ROOT / "models" / "roberta-ambiguity"))
    # The backend loads the final model from this folder
    p.add_argument("--model_dir", type=str, default=str(PROJECT_ROOT / "models" / "roberta-ambiguity-final"))
    p.add_argument("--overwrite", action="store_true",
                   help="Allow replacing an existing trained model in --model_dir")
    args = p.parse_args()

    # Refuse to clobber an existing trained model (checked before spending time training)
    if (Path(args.model_dir) / "model.safetensors").exists() and not args.overwrite:
        p.error(f"A trained model already exists in {args.model_dir}. "
                "Pass a different --model_dir, or --overwrite to replace it.")

    set_seed(args.seed)
    print(f"Config: {vars(args)}\n")

    df = load_data(args.data)

    # Stratified 80 / 10 / 10 split. Val: early stopping + bias tuning. Test: final report.
    # (random_state is fixed so the split is identical across runs / seeds)
    train_df, rest = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label_id"])
    val_df, test_df = train_test_split(rest, test_size=0.5, random_state=42, stratify=rest["label_id"])
    print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)}")

    model_obj = AmbiguityRoBERTa()
    tokenizer = model_obj.tokenizer

    def to_ds(frame):
        ds = Dataset.from_pandas(
            frame[["text", "label_id"]].rename(columns={"label_id": "label"}), preserve_index=False)
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length),
                      batched=True, remove_columns=["text"])

    train_ds, val_ds, test_ds = to_ds(train_df), to_ds(val_df), to_ds(test_df)

    class_weights = compute_class_weights(train_df["label_id"], NUM_LABELS, args.class_weighting)
    if class_weights is not None:
        print("Class weights:", {ID2LABEL[i]: round(float(w), 3) for i, w in enumerate(class_weights)})

    # Handle renamed arguments across transformers versions
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    training_args = TrainingArguments(
        output_dir=args.checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_steps=int(0.1 * args.epochs * np.ceil(len(train_ds) / args.batch_size)),
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        **{strategy_key: "epoch"},
    )

    tr_params = inspect.signature(WeightedTrainer.__mro__[1].__init__).parameters
    tok_key = "processing_class" if "processing_class" in tr_params else "tokenizer"

    trainer = WeightedTrainer(
        model=model_obj.model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        **{tok_key: tokenizer},
    )

    print(f"Starting training (up to {args.epochs} epochs, patience {args.patience})...")
    trainer.train()

    # Per-epoch validation curve
    print("\nEpoch | val macro-F1 | val acc | val loss")
    for log in trainer.state.log_history:
        if "eval_f1_macro" in log:
            print(f"{log['epoch']:5.1f} | {log['eval_f1_macro']:.4f}       | "
                  f"{log['eval_accuracy']:.4f}  | {log['eval_loss']:.4f}")

    val_out = trainer.predict(val_ds)
    test_out = trainer.predict(test_ds)
    results = {"config": vars(args)}

    results["val"] = report("Validation (argmax)", val_out.label_ids, val_out.predictions.argmax(-1))
    results["test"] = report("Test (argmax)", test_out.label_ids, test_out.predictions.argmax(-1))

    bias = None
    if args.tune_bias:
        bias, val_f1 = tune_logit_bias(val_out.predictions, val_out.label_ids)
        print("\nTuned logit bias:", {ID2LABEL[i]: round(float(b), 2) for i, b in enumerate(bias)},
              f"(val macro-F1 -> {val_f1:.4f})")
        logp = torch.log_softmax(torch.tensor(test_out.predictions, dtype=torch.float), -1).numpy()
        test_preds = (logp + bias).argmax(-1)
        results["test_bias"] = report("Test (with tuned bias)", test_out.label_ids, test_preds)
    else:
        test_preds = test_out.predictions.argmax(-1)

    cm = confusion_matrix(test_out.label_ids, test_preds, labels=list(ID2LABEL))
    print("Test confusion matrix (rows = true, cols = predicted):")
    print("            " + " ".join(f"{n[:5]:>6}" for n in ID2LABEL.values()))
    for i, row in enumerate(cm):
        print(f"{ID2LABEL[i]:>10}  " + " ".join(f"{v:6d}" for v in row))

    # Save best model (+ bias) where the backend expects it
    model_obj.model = trainer.model
    model_obj.save(args.model_dir)
    if bias is not None:
        save_logit_bias(args.model_dir, bias)
    else:
        (Path(args.model_dir) / "logit_bias.json").unlink(missing_ok=True)
    results["confusion_matrix_test"] = cm.tolist()
    (Path(args.model_dir) / "training_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nTraining completed! Model saved to: {args.model_dir}")


if __name__ == "__main__":
    main()
