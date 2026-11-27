"""Metrik performa prediktif dan metrik keadilan algoritma (fairness).

Definisi fairness mengikuti Fairlearn (`MetricFrame.difference(method="between_groups")`),
yaitu selisih nilai terbesar dan terkecil antar kelompok atribut sensitif:

    DPD  = max_g SR(g)  - min_g SR(g)            SR  = P(Ŷ=1 | G=g)
    EOD  = max_g TPR(g) - min_g TPR(g)           TPR = P(Ŷ=1 | Y=1, G=g)
    EQOD = max(EOD, max_g FPR(g) - min_g FPR(g)) FPR = P(Ŷ=1 | Y=0, G=g)

Ŷ=1 adalah hasil menguntungkan (Pass/Distinction). Pada mode multi-kelas,
label asli dan prediksi dipetakan ke hasil menguntungkan terlebih dahulu.

Perhitungan dilakukan langsung dengan pandas groupby (±20x lebih cepat daripada
fairlearn.MetricFrame, penting karena audit dihitung ulang setiap interaksi UI).
Hasilnya identik dengan demographic_parity_difference, equal_opportunity_difference,
dan equalized_odds_difference milik Fairlearn, dengan satu perbedaan yang disengaja:
TPR/FPR sebuah kelompok yang tidak memiliki kasus positif/negatif dianggap tidak
terdefinisi (NaN) dan tidak ikut dihitung, alih-alih bernilai 0 seperti di Fairlearn
yang akan membesar-besarkan disparitas pada kelompok kecil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

PERFORMANCE_METRICS = ["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
FAIRNESS_METRICS = ["DPD", "EOD", "EQOD"]
FAIRNESS_NAMES = {
    "DPD": "Demographic Parity Difference",
    "EOD": "Equal Opportunity Difference",
    "EQOD": "Equalized Odds Difference",
}


# ---------------------------------------------------------------------------
# Performa
# ---------------------------------------------------------------------------
def performance_metrics(y_true, y_pred, y_proba, mode: str, classes=None) -> dict[str, float]:
    avg = "binary" if mode == "binary" else "macro"
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "ROC-AUC": np.nan,
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            if mode == "binary":
                out["ROC-AUC"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                out["ROC-AUC"] = roc_auc_score(y_true, y_proba, multi_class="ovr",
                                               average="macro", labels=classes)
        except ValueError:
            pass  # mis. kelas di data uji tidak lengkap
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------
def group_metrics(y_true_fav, y_pred_fav, groups) -> pd.DataFrame:
    """Metrik per kelompok sensitif (label & prediksi sudah 0/1 'lulus')."""
    d = pd.DataFrame({"g": np.asarray(groups).astype(str),
                      "y": np.asarray(y_true_fav).astype(int),
                      "p": np.asarray(y_pred_fav).astype(int)})
    d["correct"] = (d["y"] == d["p"]).astype(float)
    out = d.groupby("g").agg(n=("y", "size"), Accuracy=("correct", "mean"),
                             SR=("p", "mean"), Base=("y", "mean"))
    out["TPR"] = d[d["y"] == 1].groupby("g")["p"].mean()   # NaN bila tak ada kasus positif
    out["FPR"] = d[d["y"] == 0].groupby("g")["p"].mean()   # NaN bila tak ada kasus negatif
    out = out.rename(columns={"SR": "Selection Rate", "Base": "Base Rate"})
    out.index.name = "Kelompok"
    return out[["n", "Accuracy", "TPR", "FPR", "Selection Rate", "Base Rate"]]


def _spread(series: pd.Series) -> float:
    s = series.dropna()
    return float(s.max() - s.min()) if len(s) >= 2 else np.nan


def fairness_summary(by_group: pd.DataFrame) -> dict[str, float]:
    eod = _spread(by_group["TPR"])
    fpr_gap = _spread(by_group["FPR"])
    eqod = np.nanmax([eod, fpr_gap]) if not (np.isnan(eod) and np.isnan(fpr_gap)) else np.nan
    return {"DPD": _spread(by_group["Selection Rate"]), "EOD": eod, "EQOD": float(eqod)}


def audit(y_true_fav, y_pred_fav, groups) -> tuple[pd.DataFrame, dict[str, float]]:
    by_group = group_metrics(y_true_fav, y_pred_fav, groups)
    return by_group, fairness_summary(by_group)


def add_reference_deltas(by_group: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Selisih tiap kelompok terhadap kelompok referensi (privileged)."""
    out = by_group.copy()
    if reference in out.index:
        for m in ("Selection Rate", "TPR", "FPR"):
            out[f"Δ {m}"] = out[m] - out.loc[reference, m]
    return out


def is_fair(dpd: float, threshold: float) -> bool:
    return bool(np.isfinite(dpd) and dpd <= threshold)


def default_reference(y_true_fav, groups) -> str:
    """Kelompok dengan tingkat kelulusan historis tertinggi = referensi default."""
    rates = pd.Series(np.asarray(y_true_fav)).groupby(np.asarray(groups)).mean()
    return str(rates.idxmax())


def subgroup_confusion(y_true, y_pred, groups, labels) -> dict[str, np.ndarray]:
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    return {g: confusion_matrix(y_true[groups == g], y_pred[groups == g], labels=labels)
            for g in pd.unique(groups)}
