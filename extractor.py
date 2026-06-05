import re
import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


_PATTERNS = [
    (r'upi[/-]([a-z0-9.]+)[/-]', 1),
    (r'imps[-/]\d+[-/]([a-z0-9._]+)[-/]', 1),
    (r'neftcr[-/][a-z0-9.]+[-/]([a-z0-9._]+)[-/]', 1),
    (r'neftdr[-/][a-z0-9.]+[-/]([a-z0-9._]+)[-/]', 1),
    (r'rtgscr[-/][a-z0-9.]+[-/]([a-z0-9._]+)[-/]', 1),
    (r'rtgsdr[-/][a-z0-9.]+[-/]([a-z0-9._]+)[-/]', 1),
    (r'nach[-/]([a-z0-9.]+)[-/]', 1),
]

_COMPILED = [(re.compile(p), g) for p, g in _PATTERNS]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "ml_fallback.pkl")


def _rule_extract(narration: str) -> str | None:
    text = str(narration).lower().strip()
    for pattern, group in _COMPILED:
        m = pattern.search(text)
        if m:
            entity = re.sub(r'\d{6,}$', '', m.group(group)).strip('-._')
            if entity:
                return entity
    return None


def _load_ml_model() -> Pipeline | None:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None


def train_ml_fallback(df: pd.DataFrame, min_samples: int = 2) -> Pipeline:
    labeled = df[df["Entity"] != "unknown"].copy()
    labeled["rule_pred"] = labeled["Description"].apply(_rule_extract)
    fallback_df = labeled[labeled["rule_pred"].isna()].copy()

    if len(fallback_df) < 10:
        print(f"not enough rule-miss samples ({len(fallback_df)}) to train fallback, skipping")
        return None

    vc = fallback_df["Entity"].value_counts()
    fallback_df = fallback_df[fallback_df["Entity"].isin(vc[vc >= min_samples].index)]

    if len(fallback_df) < 10:
        print("not enough samples after filtering, skipping ml training")
        return None

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=8000)),
        ("clf",   LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])
    pipeline.fit(fallback_df["Description"].str.lower(), fallback_df["Entity"])

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"ml fallback trained — {len(fallback_df)} samples, {fallback_df['Entity'].nunique()} classes")
    return pipeline


class EntityExtractor:
    def __init__(self, use_ml_fallback: bool = True):
        self.use_ml_fallback = use_ml_fallback
        self._ml_model = _load_ml_model() if use_ml_fallback else None

    def extract(self, narration: str) -> str:
        entity = _rule_extract(narration)
        if entity:
            return entity
        if self.use_ml_fallback and self._ml_model is not None:
            try:
                return self._ml_model.predict([narration.lower()])[0]
            except Exception:
                pass
        return "unknown"

    def extract_batch(self, narrations: pd.Series) -> pd.Series:
        return narrations.apply(self.extract)

    def train(self, df: pd.DataFrame) -> None:
        self._ml_model = train_ml_fallback(df)
