"""
derive_rules.py — deriva reglas IIoT estáticas e interpretables desde
X_train y las persiste en models/rules_iiot.json.

Estas reglas son el componente "Wazuh-only / nivel fuerte" del híbrido
regla ∨ ML: umbrales sobre features de red/host (`byte_rate`, `paket_rate`,
`total_packet`, `Login_attempt`, `is_syn_only`, `Conn_state` —
config.RULE_CANDIDATE_FEATURES) derivados de los datos de entrenamiento, no
arbitrarios.

Para cada feature candidata se busca, sobre X_train (post-split, SIN
imputar/codificar — son los valores "crudos" que recibe app.py en
/predict), el decision stump tipo OneR que maximiza el recall sujeto a:
  - precision >= config.RULES_MIN_PRECISION  (controla el FPR de la fusión OR)
  - recall    >= config.RULES_MIN_RECALL     (descarta reglas sin señal)
  - soporte   >= config.RULES_MIN_SUPPORT_FRAC * len(X_train)

Features numéricas/booleanas: umbral `>=` o `<=`.
Features categóricas (config.CATEGORICAL_COLS): unión de categorías cuya
precisión individual cumple el mínimo (regla `in`).

Si ninguna combinación cumple los mínimos para una feature, se omite (no
se inventan umbrales arbitrarios) y se deja constancia en el log.

Uso:
  python derive_rules.py
"""

import json
import logging

import numpy as np
import pandas as pd

import config
import metrics as metrics_lib
import preprocessing
import rules_engine
from train_xgb import load_raw

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


# ---------------------------------------------------------------------------
# OneR — features numéricas/booleanas (umbral '>=' o '<=')
# ---------------------------------------------------------------------------

def _best_numeric_rule(values: pd.Series, y: pd.Series, n_train: int):
    """
    Busca, entre umbrales en percentiles 0.5..99.5 de `values` (ambas
    direcciones), el que maximiza recall sujeto a precision/recall/soporte
    mínimos. Devuelve dict con la regla aceptada (incluye percentile_level)
    o None.

    `percentile_level` registra a qué percentil de la distribución de
    entrenamiento corresponde el umbral elegido. Esto permite que calibrate.py
    recalcule el umbral sobre un nuevo entorno sin reentrenar XGBoost: basta
    con aplicar el mismo percentil sobre la distribución local del tráfico.
    """
    values = pd.to_numeric(values, errors='coerce').astype(float)
    mask_valid = values.notna()
    pct_grid = np.arange(0.5, 100, 0.5)
    raw_candidates = np.percentile(values[mask_valid], pct_grid)

    # Mapeo threshold → percentile_level (primer percentil que lo genera)
    threshold_to_pct: dict = {}
    for pct, t in zip(pct_grid, raw_candidates):
        if t not in threshold_to_pct:
            threshold_to_pct[t] = float(pct)

    candidates = np.unique(raw_candidates)
    min_support = config.RULES_MIN_SUPPORT_FRAC * n_train
    best = None

    for op in ('>=', '<='):
        for t in candidates:
            fires = (values >= t) if op == '>=' else (values <= t)
            fires = fires & mask_valid

            tp = int((fires & (y == 1)).sum())
            fp = int((fires & (y == 0)).sum())
            support = tp + fp
            if support < min_support:
                continue

            precision = tp / support
            recall = tp / int((y == 1).sum())
            if precision < config.RULES_MIN_PRECISION or recall < config.RULES_MIN_RECALL:
                continue

            if best is None or recall > best['recall']:
                best = {
                    'operator': op, 'threshold': float(t),
                    'percentile_level': threshold_to_pct.get(t, 50.0),
                    'precision': precision, 'recall': recall, 'support': support,
                }

    return best


# ---------------------------------------------------------------------------
# Features categóricas (config.CATEGORICAL_COLS) — unión de categorías
# ---------------------------------------------------------------------------

def _best_categorical_rule(values: pd.Series, y: pd.Series, n_train: int):
    """
    Selecciona la unión de categorías cuya precisión individual cumple
    config.RULES_MIN_PRECISION y soporte mínimo. Devuelve dict con la regla
    aceptada (operator='in') o None si la unión no alcanza el recall mínimo.
    """
    min_support = config.RULES_MIN_SUPPORT_FRAC * n_train
    total_attacks = int((y == 1).sum())

    selected = []
    tp_total, support_total = 0, 0
    for category, group_y in y.groupby(values, observed=True):
        tp = int((group_y == 1).sum())
        support = len(group_y)
        if support < min_support:
            continue
        precision = tp / support
        if precision < config.RULES_MIN_PRECISION:
            continue
        selected.append(str(category))
        tp_total += tp
        support_total += support

    if not selected or support_total == 0:
        return None

    precision = tp_total / support_total
    recall = tp_total / total_attacks
    if recall < config.RULES_MIN_RECALL:
        return None

    return {
        'operator': 'in', 'values': selected,
        'precision': precision, 'recall': recall, 'support': support_total,
    }


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def derive_rules(X_train: pd.DataFrame, y_train_bin: pd.Series) -> list:
    n_train = len(X_train)
    rules = []

    for feature in config.RULE_CANDIDATE_FEATURES:
        if feature not in X_train.columns:
            logging.warning(f'Feature candidata "{feature}" no existe en X_train. Omitida.')
            continue

        if feature in config.CATEGORICAL_COLS:
            best = _best_categorical_rule(X_train[feature], y_train_bin, n_train)
        else:
            best = _best_numeric_rule(X_train[feature], y_train_bin, n_train)

        if best is None:
            logging.info(
                f'{feature}: ninguna regla cumple precision>={config.RULES_MIN_PRECISION} '
                f'y recall>={config.RULES_MIN_RECALL} sobre X_train. Omitida.'
            )
            continue

        suffix = {'in': 'in', '>=': 'ge', '<=': 'le'}[best['operator']]
        rule = {
            'name': f'{feature}_{suffix}',
            'feature': feature,
            'operator': best['operator'],
            'precision_train': round(best['precision'], 6),
            'recall_train':    round(best['recall'], 6),
            'support_train':   best['support'],
        }
        if best['operator'] == 'in':
            rule['values'] = best['values']
        else:
            rule['threshold'] = round(best['threshold'], 6)
            # Percentil del conjunto de entrenamiento que generó este umbral.
            # calibrate.py lo usa para recalcular el umbral sobre tráfico local
            # de un nuevo entorno sin reentrenar XGBoost.
            rule['percentile_level'] = round(best.get('percentile_level', 50.0), 2)

        rules.append(rule)
        logging.info(
            f'{feature}: regla aceptada {rule["operator"]} '
            f'{rule.get("threshold", rule.get("values"))} '
            f'(precision={rule["precision_train"]:.4f}, '
            f'recall={rule["recall_train"]:.4f}, '
            f'support={rule["support_train"]})'
        )

    return rules


def _rules_confusion(rules: list, X: pd.DataFrame, y: pd.Series):
    """Matriz de confusión de la fusión OR de `rules` (solas) sobre (X, y)."""
    fires = rules_engine.evaluate_rules_vectorized(X, rules)

    tp = int((fires & (y == 1)).sum())
    fp = int((fires & (y == 0)).sum())
    fn = int((~fires & (y == 1)).sum())
    tn = int((~fires & (y == 0)).sum())
    return tp, fp, tn, fn


if __name__ == '__main__':
    logging.info('=== Derivando reglas IIoT (rules_iiot.json) ===')

    X_raw, y_binary, y_multiclass, _ = load_raw()
    X_train, X_test, y_train_bin, y_test_bin, _, _ = preprocessing.split(
        X_raw, y_binary, y_multiclass
    )

    rules = derive_rules(X_train, y_train_bin)

    output = {
        'random_state': config.RANDOM_STATE,
        'test_size':    config.TEST_SIZE,
        'min_precision': config.RULES_MIN_PRECISION,
        'min_recall':    config.RULES_MIN_RECALL,
        'n_train':       len(X_train),
        'rules':         rules,
    }

    with open(config.RULES_IIOT_PATH, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logging.info(f'{config.RULES_IIOT_PATH} guardado con {len(rules)} reglas.')

    # Sanity check: desempeño de las reglas SOLAS (sin XGBoost) en train y test
    for split_name, X_split, y_split in (('train', X_train, y_train_bin),
                                          ('test',  X_test,  y_test_bin)):
        tp, fp, tn, fn = _rules_confusion(rules, X_split, y_split)
        report = metrics_lib.from_confusion(tp, fp, tn, fn)
        logging.info(
            f'[Reglas solas | {split_name}] '
            f'precision={report["precision"]:.4f} recall={report["recall"]:.4f} '
            f'f1={report["f1"]:.4f} fpr={report["fpr"]:.4f} '
            f'(tp={tp}, fp={fp}, fn={fn}, tn={tn})'
        )
