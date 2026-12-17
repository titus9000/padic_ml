"""Step 2b: spam detection on the UCI SMS Spam Collection.

Compares real-valued baselines (tf-idf + linear / kNN / random forest), string
distances (Hamming, Levenshtein) and 257-adic tapes (ball classifier, random
forest on digits), with stratified 5-fold cross-validation.

Outputs, in results/:
  spam_cv.csv      mean and std of ROC AUC, F1 and accuracy over the folds
  spam_roc.png     ROC curves of the pooled out-of-fold scores

Run:  python experiments/spam_baselines.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rapidfuzz.distance import Hamming, Levenshtein
from rapidfuzz.process import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padiclearn import PadicBallClassifier, RawByteTape, TfidfTrigramTape  # noqa: E402
from padiclearn.data import load_sms_spam  # noqa: E402

SEED = 0
N_FOLDS = 5
K = 5
RESULTS = Path(__file__).resolve().parents[1] / "results"


def tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True, sublinear_tf=True)


# name -> (family, factory). Factories take nothing and return an estimator on raw texts,
# except "precomputed" ones, which are handled below.
MODELS = {
    "Linéaire (tf-idf trigrammes, réels)": ("réel", lambda: make_pipeline(tfidf(), LogisticRegression(alpha=0.1, max_iter=2000))),
    "kNN cosinus (tf-idf trigrammes, réels)": ("réel", lambda: make_pipeline(tfidf(), KNeighborsClassifier(K, metric="cosine"))),
    "Random forest (tf-idf trigrammes, réels)": ("réel", lambda: make_pipeline(tfidf(), RandomForestClassifier(300, n_jobs=-1, random_state=SEED))),
    "kNN Hamming (octets)": ("chaîne", "hamming"),
    "kNN Levenshtein (octets)": ("chaîne", "levenshtein"),
    "Boules 257-adiques (octets bruts, N=64)": ("p-adique", lambda: make_pipeline(RawByteTape(64), PadicBallClassifier(K))),
    "Boules 257-adiques (ruban tf-idf, 8 trigrammes)": ("p-adique", lambda: make_pipeline(TfidfTrigramTape(8), PadicBallClassifier(K))),
    "Random forest (ruban tf-idf, chiffres 257-adiques)": ("p-adique", lambda: make_pipeline(TfidfTrigramTape(8), RandomForestClassifier(300, n_jobs=-1, random_state=SEED))),
}


def string_distance_matrix(texts, kind):
    scorer = {"hamming": Hamming.normalized_distance, "levenshtein": Levenshtein.normalized_distance}[kind]
    kwargs = {"scorer_kwargs": {"pad": True}} if kind == "hamming" else {}
    t0 = time.time()
    D = cdist(texts, texts, scorer=scorer, workers=-1, dtype=np.float32, **kwargs)
    print(f"  {kind} distance matrix {D.shape} in {time.time() - t0:.1f}s", flush=True)
    return D


def main():
    texts, y = load_sms_spam()
    texts = np.array(texts, dtype=object)
    print(f"{len(texts)} SMS, {y.sum()} spam ({y.mean():.1%})")
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(texts, y))
    dist = {k: string_distance_matrix(list(texts), k) for k in ("hamming", "levenshtein")}

    rows, roc = [], {}
    for name, (family, spec) in MODELS.items():
        t0 = time.time()
        oof = np.zeros(len(y))
        aucs, f1s, accs = [], [], []
        for tr, te in folds:
            if isinstance(spec, str):
                D = dist[spec]
                clf = KNeighborsClassifier(K, metric="precomputed").fit(D[np.ix_(tr, tr)], y[tr])
                s = clf.predict_proba(D[np.ix_(te, tr)])[:, 1]
            else:
                clf = spec().fit(texts[tr], y[tr])
                s = clf.predict_proba(texts[te])[:, 1]
            oof[te] = s
            pred = (s >= 0.5).astype(int)
            aucs.append(roc_auc_score(y[te], s))
            f1s.append(f1_score(y[te], pred))
            accs.append(accuracy_score(y[te], pred))
        roc[name] = (family, roc_curve(y, oof), roc_auc_score(y, oof))
        rows.append([name, family, np.mean(aucs), np.std(aucs), np.mean(f1s), np.std(f1s), np.mean(accs), np.std(accs)])
        print(f"  {name:55s} AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  F1 {np.mean(f1s):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "spam_cv.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modele", "famille", "auc_moy", "auc_std", "f1_moy", "f1_std", "acc_moy", "acc_std"])
        for r in rows:
            w.writerow(r[:2] + [f"{v:.4f}" for v in r[2:]])

    styles = {"réel": "-", "chaîne": ":", "p-adique": "--"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (family, (fpr, tpr, _), auc) in sorted(roc.items(), key=lambda kv: -kv[1][2]):
        ax.plot(fpr, tpr, styles[family], lw=1.6, label=f"{name} — AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.8)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(f"SMS Spam Collection, {N_FOLDS} plis (scores hors pli regroupés)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "spam_roc.png", dpi=150)
    print(f"wrote {RESULTS / 'spam_cv.csv'} and {RESULTS / 'spam_roc.png'}")


if __name__ == "__main__":
    main()
