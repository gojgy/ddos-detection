"""Выбор порогов и расчёт метрик."""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


ATTACK_TYPES = ("hoic", "cache_busting", "low_rate_botnet")


def _scores(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Ожидался непустой вектор конечных оценок.")
    return values


def calibrate(val_scores):
    """Наибольшее достижимое число срабатываний в пределах заданной FPR."""
    ordered = np.sort(_scores(val_scores))
    n = len(ordered)
    modes = {}
    for mode, divisor in (("soft", 100), ("hard", 1000)):
        threshold = float(ordered[n - n // divisor - 1])
        fp = int(np.count_nonzero(ordered > threshold))
        modes[mode] = {
            "threshold": threshold, "target_fpr": 1 / divisor,
            "val_fpr": fp / n, "val_fp": fp, "val_n": n,
        }
    return modes


def _ratio(num, denom):
    return float(num / denom) if denom else None


def evaluate(test_scores, is_attack, attack_type, ts, calibration):
    """Окна атак — календарные секунды и минуты хотя бы с одним запросом атаки."""
    scores = _scores(test_scores)
    labels = np.asarray(is_attack)
    types = np.asarray(attack_type)
    times = np.asarray(ts, dtype=np.float64)
    if any(v.shape != scores.shape for v in (labels, types, times)):
        raise ValueError("Длина оценок, времени и меток должна совпадать.")
    if not np.isfinite(times).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Некорректное время или метка test.")
    attack = labels.astype(bool)
    if np.any((types == "normal") == attack):
        raise ValueError("Метки is_attack и attack_type расходятся.")
    normal = ~attack
    second = np.floor(times).astype(np.int64)
    minute = second // 60
    subsets = {
        "attack_seconds": normal & np.isin(second, np.unique(second[attack])),
        "attack_minutes": normal & np.isin(minute, np.unique(minute[attack])),
    }
    by_type = {name: types == name for name in dict.fromkeys(
        [*ATTACK_TYPES, *np.unique(types[attack]).tolist()]
    )}
    pr_auc = roc_auc = None
    if np.any(attack) and np.any(normal):
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = float(auc(recall, precision))
        roc_auc = float(roc_auc_score(labels, scores))

    result = {}
    for mode, settings in calibration.items():
        alert = scores > settings["threshold"]
        tp = int(np.count_nonzero(alert & attack))
        fp = int(np.count_nonzero(alert & normal))
        tn = int(np.count_nonzero(~alert & normal))
        fn = int(np.count_nonzero(~alert & attack))
        entry = {
            **settings, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "Precision": _ratio(tp, tp + fp), "Recall": _ratio(tp, tp + fn),
            "F1": _ratio(2 * tp, 2 * tp + fp + fn),
            "PR-AUC": pr_auc, "ROC-AUC": roc_auc, "FPR": _ratio(fp, fp + tn),
            "n_by_attack_type": {
                name: int(np.count_nonzero(mask)) for name, mask in by_type.items()
            },
            "recall_by_attack_type": {
                name: _ratio(np.count_nonzero(alert & mask), np.count_nonzero(mask))
                for name, mask in by_type.items()
            },
        }
        for name, mask in subsets.items():
            n = int(np.count_nonzero(mask))
            n_fp = int(np.count_nonzero(alert & mask))
            entry[f"normal_{name}"] = n
            entry[f"FP_{name}"] = n_fp
            entry[f"FPR_{name}"] = _ratio(n_fp, n)
        result[mode] = entry
    return result
