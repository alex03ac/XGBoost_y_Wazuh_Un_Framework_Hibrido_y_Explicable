"""
metrics.py — Único módulo de métricas del framework Wazuh + XGBoost-xAI (IIoT) v2.

Funciones puras (sin I/O), usadas por train_xgb.py, evaluate.py,
eval/evaluate_offline.py y los benchmarks. Sustituye las implementaciones
duplicadas: el cálculo inline de fpr/fnr (evaluate.py) y compute_metrics
(train_xgb.py).

Contratos:
  from_confusion(tp, fp, tn, fn)         -> fpr, fnr, precision, recall, f1, accuracy
  binary_report(y_true, y_pred, y_proba) -> lo anterior + auc_roc + confusion_matrix
  multiclass_report(y_true, y_pred, labels) -> f1 macro/por clase + matriz
  roc_points(y_true, y_proba)            -> curva ROC real
  detection_metrics(tp, fp, tn, fn, ...) -> TP/FP/FN/TN + tasas + MTTD (live)
  compare_systems({name: (y_true, y_pred[, y_proba])}) -> tabla del versus
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Núcleo: tasas y puntuaciones a partir de una matriz de confusión binaria
# ---------------------------------------------------------------------------

def from_confusion(tp, fp, tn, fn) -> dict:
    """
    Deriva fpr, fnr, precision, recall, f1 y accuracy a partir de los cuatro
    conteos de una matriz de confusión binaria (clase positiva = "attack").
    """
    tp, fp, tn, fn = float(tp), float(fp), float(tn), float(fn)
    total = tp + fp + tn + fn

    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr       = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)
    accuracy  = (tp + tn) / total if total > 0 else 0.0

    return dict(
        fpr=fpr, fnr=fnr, precision=precision, recall=recall,
        f1=f1, accuracy=accuracy,
    )


# ---------------------------------------------------------------------------
# Reporte binario (benigno vs. ataque)
# ---------------------------------------------------------------------------

def binary_report(y_true, y_pred, y_proba=None) -> dict:
    """
    Reporte completo del clasificador binario: tp/fp/tn/fn, tasas
    (from_confusion), accuracy/precision/recall/f1 macro (ambas clases),
    matriz de confusión y, si se provee y_proba, auc_roc.

    `confusion_matrix` sigue el orden de sklearn para labels=[0, 1]:
    [[tn, fp], [fn, tp]] — mismo schema que training_metrics.json.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    report = from_confusion(tp, fp, tn, fn)
    report.update(
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        confusion_matrix=cm.tolist(),
        precision_macro=float(precision_score(
            y_true, y_pred, average='macro', zero_division=0)),
        recall_macro=float(recall_score(
            y_true, y_pred, average='macro', zero_division=0)),
        f1_macro=float(f1_score(
            y_true, y_pred, average='macro', zero_division=0)),
    )

    if y_proba is not None:
        report['auc_roc'] = float(roc_auc_score(y_true, y_proba))

    return report


# ---------------------------------------------------------------------------
# Reporte multiclase (9 categorías de ataque)
# ---------------------------------------------------------------------------

def multiclass_report(y_true, y_pred, labels) -> dict:
    """
    Reporte del clasificador multiclase.

    `labels`: lista ordenada de nombres de clase, donde el índice de la
    lista coincide con el id de clase (0..n-1) — p.ej. CLASS1_INVERSE
    ordenado por id.

    Retorna accuracy, precision/recall/f1 macro, f1 por clase
    (`f1_per_class`, dict nombre→valor) y matriz de confusión (n×n).
    """
    label_ids = list(range(len(labels)))

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    f1_arr = f1_score(
        y_true, y_pred, average=None, labels=label_ids, zero_division=0
    )
    f1_per_class = {
        labels[i]: float(round(float(f1_arr[i]), 6))
        for i in label_ids
    }

    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(
            y_true, y_pred, average='macro', labels=label_ids, zero_division=0)),
        recall_macro=float(recall_score(
            y_true, y_pred, average='macro', labels=label_ids, zero_division=0)),
        f1_macro=float(f1_score(
            y_true, y_pred, average='macro', labels=label_ids, zero_division=0)),
        f1_per_class=f1_per_class,
        confusion_matrix=cm.tolist(),
    )


# ---------------------------------------------------------------------------
# Curva ROC real (barrido de umbrales, no un triángulo sintético desde la CM)
# ---------------------------------------------------------------------------

def roc_points(y_true, y_proba) -> dict:
    """
    Curva ROC real barriendo umbrales con sklearn.roc_curve, más el AUC.
    Retorna listas serializables a JSON (fpr, tpr, thresholds) y `auc`.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return dict(
        fpr=fpr.tolist(),
        tpr=tpr.tolist(),
        thresholds=thresholds.tolist(),
        auc=float(roc_auc_score(y_true, y_proba)),
    )


# ---------------------------------------------------------------------------
# Métricas de detección en vivo (MTTD) — usado por evaluate.py
# ---------------------------------------------------------------------------

def detection_metrics(tp, fp, tn, fn, mttd_values=None, **extra) -> dict:
    """
    Empaqueta las métricas de detección en vivo: tp/fp/tn/fn, fpr/fnr
    (from_confusion) y MTTD mediana a partir de una lista de tiempos de
    detección en segundos. `extra` se mezcla en el dict de salida (p.ej.
    fn_count, alertas_totales) para preservar el schema de evaluate.py.
    """
    base = from_confusion(tp, fp, tn, fn)
    mttd_values = list(mttd_values) if mttd_values else []
    mttd_mediana = float(np.median(mttd_values)) if mttd_values else float('nan')

    result = {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'fpr': round(base['fpr'], 6),
        'fnr': round(base['fnr'], 6),
        'mttd_mediana_s': round(mttd_mediana, 3),
        'mttd_values': mttd_values,
    }
    result.update(extra)
    return result


# ---------------------------------------------------------------------------
# Tabla del versus (Wazuh-only / XGBoost-only / Híbrido) — usado por
# eval/evaluate_offline.py
# ---------------------------------------------------------------------------

def compare_systems(systems: dict) -> pd.DataFrame:
    """
    `systems`: {nombre: (y_true, y_pred)} o {nombre: (y_true, y_pred, y_proba)}.

    Retorna un DataFrame indexado por nombre de sistema con columnas
    tp, fp, tn, fn, fpr, fnr, precision, recall, f1, accuracy y, si se
    provee y_proba, auc_roc.
    """
    rows = {}
    for name, values in systems.items():
        y_true, y_pred = values[0], values[1]
        y_proba = values[2] if len(values) > 2 else None

        report = binary_report(y_true, y_pred, y_proba)
        cols = ['tp', 'fp', 'tn', 'fn', 'fpr', 'fnr',
                'precision', 'recall', 'f1', 'accuracy']
        row = {c: report[c] for c in cols}
        if y_proba is not None:
            row['auc_roc'] = report['auc_roc']
        rows[name] = row

    return pd.DataFrame.from_dict(rows, orient='index')
