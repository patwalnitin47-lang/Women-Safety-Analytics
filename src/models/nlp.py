"""Social media & news NLP classifier + Delhi location extractor (Days 18-19)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import RANDOM_SEED
from src.features.grid import lat_lon_to_h3
from src.ingestion.crime_loader import strip_pii
from src.ingestion.osm_loader import DELHI_LOCALITIES

SAFETY_LEXICON = {
    "harassment",
    "stalking",
    "eve-teasing",
    "unsafe",
    "dark",
    "streetlight",
    "streetlights",
    "cctv",
    "snatching",
    "assault",
    "intimidation",
    "catcalling",
    "isolated",
    "patrol",
    "scary",
    "unlit",
    "molestation",
    "helpline",
}

# Gazetteer lookup built from Delhi localities + lowercase aliases
GAZETTEER: dict[str, tuple[float, float]] = {
    loc["name"].lower(): (float(loc["lat"]), float(loc["lon"])) for loc in DELHI_LOCALITIES
}
GAZETTEER.update(
    {
        "cp": (28.6315, 77.2167),
        "rajiv chowk": (28.6328, 77.2195),
        "anand vihar": (28.6469, 77.3160),
        "kashmere gate": (28.6675, 77.2282),
        "dwarka": (28.5811, 77.0588),
        "rohini": (28.7041, 77.1180),
        "mayur vihar": (28.6090, 77.2945),
        "aiims": (28.5672, 77.2100),
        "green park": (28.5597, 77.2068),
    }
)


def preprocess_text(text: str) -> str:
    """Clean URLs, PII handles, and extra punctuation while preserving safety keywords."""
    cleaned = strip_pii(str(text))
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_location(text: str, fallback_hint: str | None = None) -> tuple[str | None, float | None, float | None]:
    """Extract Delhi locality coordinates using gazetteer matching (longest match first)."""
    norm = preprocess_text(text)
    for name in sorted(GAZETTEER.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", norm):
            lat, lon = GAZETTEER[name]
            return name.title(), lat, lon

    if fallback_hint:
        hint_key = str(fallback_hint).strip().lower()
        if hint_key in GAZETTEER:
            lat, lon = GAZETTEER[hint_key]
            return str(fallback_hint), lat, lon
    return None, None, None


class SafetyNLPClassifier:
    """TF-IDF + Logistic Regression baseline and word+char ensemble classifier."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.seed = seed
        self.baseline_pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=4000, stop_words="english")),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        self.upgraded_union = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=5000)),
            ]
        )
        self.lr_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
        self.nb_clf = MultinomialNB(alpha=0.5)
        self.metrics: dict[str, Any] = {}

    def fit(self, texts: pd.Series, labels: pd.Series) -> dict[str, Any]:
        """Train baseline & upgraded classifiers and evaluate on a stratified holdout split."""
        clean_texts = texts.map(preprocess_text)
        y = labels.astype(int).to_numpy()

        X_tr, X_te, y_tr, y_te = train_test_split(
            clean_texts, y, test_size=0.25, random_state=self.seed, stratify=y
        )

        # Baseline: TF-IDF + Logistic Regression
        self.baseline_pipeline.fit(X_tr, y_tr)
        base_pred = self.baseline_pipeline.predict(X_te)

        # Upgraded: Word+Char TF-IDF + LR & NB soft ensemble
        X_tr_vec = self.upgraded_union.fit_transform(X_tr)
        X_te_vec = self.upgraded_union.transform(X_te)
        self.lr_clf.fit(X_tr_vec, y_tr)
        self.nb_clf.fit(X_tr_vec, y_tr)
        prob_te = 0.7 * self.lr_clf.predict_proba(X_te_vec)[:, 1] + 0.3 * self.nb_clf.predict_proba(X_te_vec)[:, 1]
        up_pred = (prob_te >= 0.5).astype(int)

        self.metrics = {
            "baseline_f1": round(float(f1_score(y_te, base_pred)), 4),
            "baseline_accuracy": round(float(accuracy_score(y_te, base_pred)), 4),
            "upgraded_f1": round(float(f1_score(y_te, up_pred)), 4),
            "upgraded_precision": round(float(precision_score(y_te, up_pred)), 4),
            "upgraded_recall": round(float(recall_score(y_te, up_pred)), 4),
            "upgraded_accuracy": round(float(accuracy_score(y_te, up_pred)), 4),
        }

        # Refit upgraded components on full dataset for serving
        X_all = self.upgraded_union.fit_transform(clean_texts)
        self.lr_clf.fit(X_all, y)
        self.nb_clf.fit(X_all, y)
        self.baseline_pipeline.fit(clean_texts, y)
        return self.metrics

    def predict_safety_probability(self, texts: pd.Series) -> np.ndarray:
        """Predict probability [0, 1] that each post is safety-relevant."""
        clean_texts = texts.map(preprocess_text)
        X_vec = self.upgraded_union.transform(clean_texts)
        probs = 0.7 * self.lr_clf.predict_proba(X_vec)[:, 1] + 0.3 * self.nb_clf.predict_proba(X_vec)[:, 1]
        # Small lexicon boost for rare unseen terms
        lex_boost = np.array(
            [
                0.08 if any(tok in t.split() for tok in SAFETY_LEXICON) else 0.0
                for t in clean_texts
            ]
        )
        return np.clip(probs + lex_boost * (1.0 - probs), 0.0, 1.0)


def score_and_aggregate_social_signals(
    social_df: pd.DataFrame,
    classifier: SafetyNLPClassifier | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Classify social/news posts, extract locations, and aggregate cell-level signal intensity."""
    df = social_df.copy()
    clf = classifier or SafetyNLPClassifier()
    metrics = clf.fit(df["text"], df["label_safety_relevant"])
    df["safety_prob"] = np.round(clf.predict_safety_probability(df["text"]), 4)
    df["pred_safety_relevant"] = (df["safety_prob"] >= 0.5).astype(int)

    locs = [
        extract_location(txt, hint)
        for txt, hint in zip(df["text"], df.get("locality_hint", [None] * len(df)))
    ]
    df["extracted_locality"] = [loc[0] for loc in locs]
    df["lat"] = [loc[1] for loc in locs]
    df["lon"] = [loc[2] for loc in locs]

    geo_df = df.dropna(subset=["lat", "lon"]).copy()
    geo_df["h3_index"] = [lat_lon_to_h3(la, lo) for la, lo in zip(geo_df["lat"], geo_df["lon"])]

    cell_signals = (
        geo_df.groupby("h3_index")
        .agg(
            social_post_count=("post_id", "count"),
            safety_post_count=("pred_safety_relevant", "sum"),
            mean_safety_prob=("safety_prob", "mean"),
        )
        .reset_index()
    )
    max_cnt = max(1.0, float(cell_signals["safety_post_count"].max())) if not cell_signals.empty else 1.0
    cell_signals["social_signal"] = np.round(
        np.clip(
            0.65 * (cell_signals["safety_post_count"] / max_cnt)
            + 0.35 * cell_signals["mean_safety_prob"],
            0.0,
            1.0,
        ),
        4,
    )
    return df, cell_signals, metrics
