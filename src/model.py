from transformers import AutoModelForSequenceClassification, AutoConfig
from .preprocessor import get_tokenizer

# ─────────────────────────────────────────────
#  Single source of truth for labels
# ─────────────────────────────────────────────
# Model class ids (0-5) -> canonical short names (also used by the backend
# and by the rule-based engine in src/utils.py).
ID2LABEL = {
    0: "Lexical",
    1: "Syntactic",
    2: "Semantic",
    3: "Syntax",
    4: "Pragmatic",
    5: "Clean",
}
LABEL2ID = {name: idx for idx, name in ID2LABEL.items()}
NUM_LABELS = len(ID2LABEL)

# data/dataset.csv stores labels as integers 1-6 (no header row).
# ASSUMPTION: they follow the README / category order, i.e. 1=Lexical ... 6=Clean
# (6 is by far the largest class, consistent with "Clean").
# If the dataset documentation says otherwise, change only this dict.
DATASET_LABEL_TO_ID = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}

# Accepted textual variants -> class id (for datasets with string labels)
LABEL_MAP = {
    **LABEL2ID,
    **{name.lower(): idx for name, idx in LABEL2ID.items()},
    **{f"{name} ambiguity": idx for name, idx in LABEL2ID.items() if name != "Clean"},
    **{f"{name.lower()} ambiguity": idx for name, idx in LABEL2ID.items() if name != "Clean"},
}


def to_label_id(value):
    """Convert a raw dataset label (int 1-6, numeric string, or name) to a class id 0-5.
    Returns None if the label is not recognised."""
    if value is None:
        return None
    s = str(value).strip()
    try:
        return DATASET_LABEL_TO_ID.get(int(float(s)))
    except ValueError:
        return LABEL_MAP.get(s, LABEL_MAP.get(s.lower()))


class AmbiguityRoBERTa:
    def __init__(self, model_name: str = "roberta-base", num_labels: int = NUM_LABELS):
        self.tokenizer = get_tokenizer(model_name)
        config = AutoConfig.from_pretrained(
            model_name, num_labels=num_labels, id2label=ID2LABEL, label2id=LABEL2ID,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)

    def save(self, path: str):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f" Model saved to {path}")
