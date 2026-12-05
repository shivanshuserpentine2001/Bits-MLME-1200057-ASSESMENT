"""
evaluate.py

Load the serialized bundle and report honest metrics on the TEST window, which
was never seen during fitting or threshold selection. Produces the metric table,
a PR curve (LightGBM vs baseline) and a confusion matrix, saved under
artifacts/figures/ for the report.

    python src/evaluate.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_pipeline as dp  # noqa: E402

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("evaluate")

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FIGDIR = ARTIFACTS / "figures"


def metrics_at(y_true, scores, threshold) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "f1_macro": round(float(f1_score(y_true, pred, average="macro")), 4),
        "fraud_precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "fraud_recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "fraud_f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion": confusion_matrix(y_true, pred).tolist(),
    }


def plot_pr(y_true, lgb_scores, base_scores, threshold, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, s, color in [("LightGBM", lgb_scores, "#1f77b4"), ("LogReg baseline", base_scores, "#999999")]:
        p, r, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        ax.plot(r, p, color=color, lw=2, label=f"{name} (PR-AUC={ap:.3f})")
    # mark the operating point on the LightGBM curve
    pred = (lgb_scores >= threshold).astype(int)
    op_p = precision_score(y_true, pred, zero_division=0)
    op_r = recall_score(y_true, pred, zero_division=0)
    ax.scatter([op_r], [op_p], color="#d62728", zorder=5, label=f"operating point (thr={threshold:.2f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall on the test window"); ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    labels = ["legit (0)", "fraud (1)"]
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(ARTIFACTS / "model.joblib")
    b = dp.get_splits()
    Xte = bundle["preprocessor"].transform(b.X_test)
    thr = bundle["threshold"]

    lgb_scores = bundle["model"].predict_proba(Xte)[:, 1]
    base_scores = bundle["baseline"].predict_proba(Xte)[:, 1]

    lgb_m = metrics_at(b.y_test, lgb_scores, thr)
    base_m = metrics_at(b.y_test, base_scores, thr)

    cm = np.array(lgb_m["confusion"])
    plot_pr(b.y_test, lgb_scores, base_scores, thr, FIGDIR / "pr_curve.png")
    plot_confusion(cm, FIGDIR / "confusion_matrix.png")

    out = {
        "threshold": thr,
        "target_precision": bundle["target_precision"],
        "test_frauds": int(b.y_test.sum()),
        "test_rows": int(len(b.y_test)),
        "lightgbm": lgb_m,
        "baseline": base_m,
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(out, indent=2))

    tn, fp, fn, tp = cm.ravel()
    print("\n=== Phase 2 evaluation on the untouched TEST window ===")
    print(f"test rows={out['test_rows']:,}  frauds={out['test_frauds']}  threshold={thr:.4f}\n")
    print(f"{'metric':<18}{'LightGBM':>12}{'LogReg base':>14}")
    for k in ["pr_auc", "roc_auc", "f1_macro", "fraud_precision", "fraud_recall", "fraud_f1"]:
        print(f"{k:<18}{lgb_m[k]:>12}{base_m[k]:>14}")
    print(f"\nConfusion matrix (LightGBM @ thr={thr:.2f}):")
    print(f"  true negatives (legit kept) : {tn:,}")
    print(f"  false positives (false alarm): {fp:,}")
    print(f"  false negatives (missed fraud): {fn}")
    print(f"  true positives (caught fraud) : {tp}")
    print(f"\nFigures saved: {FIGDIR/'pr_curve.png'}  and  {FIGDIR/'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
