"""
eval/evaluate_offline.py — versus unificado Wazuh-only vs XGBoost-only vs
Híbrido (XGBoost + correlación temporal Wazuh), sobre el MISMO test split.

Reconstruye el split 70/30 (config.RANDOM_STATE) vía train_xgb.load_raw() +
preprocessing.split(), y evalúa sobre X_test las TRES variantes del versus:

  - Wazuh-only  : reglas IIoT estáticas (models/rules_iiot.json, derivadas de
                  X_train por derive_rules.py) vía rules_engine.
  - XGBoost-only: modelo binario entrenado, prob >= config.BINARY_THRESHOLD.
  - Híbrido     : XGBoost + correlación temporal Wazuh. Simula las reglas
                  100003/100004: flujos con prob ∈ [SUSPECT_THRESHOLD, 0.50)
                  se agrupan por Scr_IP + ventana 1h; si una IP origina ≥5
                  flujos sospechosos, todos quedan detectados como ataque.

Salidas en --out (default ./results/offline_evaluation/):
  - comparison_table.csv  — tabla del versus (metrics.compare_systems)
  - offline_metrics.json  — tabla + metadatos (reglas usadas, tamaños)
  - roc_curve.png         — ROC real de XGBoost + puntos de operación
  - confusion_matrices.png

Uso:
  python eval/evaluate_offline.py
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier

import config
import metrics as metrics_lib
import preprocessing
import rules_engine
from data_utils import CATEGORICAL_COLS, normalize_columns
from train_xgb import load_raw

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


def parse_args():
    p = argparse.ArgumentParser(
        description='Versus Wazuh-only vs XGBoost-only vs Híbrido (mismo test split)'
    )
    p.add_argument('--out', default=os.path.join(config.RESULTS_DIR, 'offline_evaluation'))
    return p.parse_args()


# ---------------------------------------------------------------------------
# Reconstrucción del test split (idéntico al de train_xgb.py)
# ---------------------------------------------------------------------------

def load_test_split():
    X_raw, y_binary, y_multiclass, feature_cols = load_raw()
    X_train_raw, X_test_raw, y_train_bin, y_test_bin, _, _ = preprocessing.split(
        X_raw, y_binary, y_multiclass
    )
    return X_test_raw, y_test_bin, feature_cols


def load_meta_test(test_idx):
    """Carga Scr_IP y Timestamp del dataset para simulación de correlación temporal."""
    df_raw = pd.read_csv(config.CSV_PATH, low_memory=False)
    df_raw = normalize_columns(df_raw)
    meta = df_raw.loc[test_idx, ['Scr_IP', 'Timestamp']].copy()
    meta['Timestamp'] = pd.to_numeric(meta['Timestamp'], errors='coerce').fillna(0).astype(int)
    return meta.reset_index(drop=True)


def simulate_temporal_correlation(prob, y_true, meta, suspect_thresh=0.30,
                                   binary_thresh=0.50, timeframe=3600, freq_min=5):
    """Simula reglas Wazuh 100003/100004: agrupa flujos sospechosos por IP+ventana."""
    mask_suspect = (prob >= suspect_thresh) & (prob < binary_thresh)
    indices = np.where(mask_suspect)[0]
    df_susp = pd.DataFrame({
        'arr_idx':   indices,
        'Scr_IP':    meta['Scr_IP'].values[indices],
        'Timestamp': meta['Timestamp'].values[indices],
    }).sort_values('Timestamp').reset_index(drop=True)

    captured = set()
    for ip, grp in df_susp.groupby('Scr_IP', sort=False):
        ts   = grp['Timestamp'].values
        aidx = grp['arr_idx'].values
        n    = len(ts)
        if n < freq_min:
            continue
        left = 0
        for right in range(freq_min - 1, n):
            while ts[right] - ts[left] > timeframe:
                left += 1
            if right - left + 1 >= freq_min:
                for k in range(left, right + 1):
                    captured.add(aidx[k])

    captured_mask = np.zeros(len(y_true), dtype=bool)
    for i in captured:
        captured_mask[i] = True
    return captured_mask


# ---------------------------------------------------------------------------
# Reproduce la imputación/encoding de X_test con los artefactos de train_xgb.py
# (feature_means.pkl, label_encoders.pkl) — para que XGBoost-only reproduzca
# exactamente xgboost_binary.json / training_metrics.json.
# ---------------------------------------------------------------------------

def encode_for_xgboost(X_test_raw, feature_cols):
    feature_means  = joblib.load(config.FEATURE_MEANS_PATH)
    label_encoders = joblib.load(config.LABEL_ENCODERS_PATH)
    numeric_cols   = [c for c in feature_cols if c not in CATEGORICAL_COLS]

    X = X_test_raw.copy()
    X[numeric_cols] = X[numeric_cols].fillna(feature_means)

    for col in CATEGORICAL_COLS:
        enc = label_encoders[col]
        known = set(enc.classes_)
        X[col] = X[col].map(
            lambda v, e=enc: e.transform([v])[0] if v in known else -1
        ).astype(int)

    return X[feature_cols]


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

_DISPLAY = {
    'wazuh_only': 'Línea base (wazuh-only)',
    'xgboost':    'Ablación ML (xgboost-only)',
    'hybrid':     'Framework completo (híbrido)',
}
_ROLE = {
    'wazuh_only': 'Línea base\nwazuh-only',
    'xgboost':    'Ablación ML\nxgboost-only',
    'hybrid':     'Framework completo\nhíbrido',
}


def plot_roc(y_true, prob_xgb, table, out_dir):
    roc = metrics_lib.roc_points(y_true, prob_xgb)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Aleatorio (AUC=0.50)')
    ax.plot(roc['fpr'], roc['tpr'], color='#2E86AB', lw=2.5,
            label=f"Componente XGBoost — curva ROC (AUC={roc['auc']:.4f})")

    colors = {'wazuh_only': '#A23B72', 'xgboost': '#2E86AB', 'hybrid': '#43AA8B'}
    for name in table.index:
        label = _DISPLAY.get(name, name)
        ax.scatter([table.loc[name, 'fpr']], [table.loc[name, 'recall']],
                    color=colors.get(name, 'gray'), s=90, zorder=5,
                    label=f'{label}\n'
                          f'FPR={table.loc[name, "fpr"]:.4f}  '
                          f'Recall={table.loc[name, "recall"]:.4f}')

    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR (Recall)')
    ax.set_title('Curva ROC del componente XGBoost\ny puntos de operación del framework')
    ax.legend(loc='lower right', fontsize=7.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    path = os.path.join(out_dir, 'roc_curve.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'  -> {path}')


def plot_confusion_matrices(table, out_dir):
    names = list(table.index)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        row = table.loc[name]
        cm = np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]], dtype=int)
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=12)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Normal', 'Ataque'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Normal', 'Ataque'])
        ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
        role = _ROLE.get(name, name)
        ax.set_title(f'{role}\nF1={row["f1"]:.4f}  FPR={row["fpr"]:.4f}')

    fig.suptitle(
        'Matrices de confusión: línea base (wazuh-only), ablación ML (xgboost-only) y framework completo (híbrido)',
        fontsize=12, fontweight='bold'
    )
    fig.tight_layout()

    path = os.path.join(out_dir, 'confusion_matrices.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'  -> {path}')


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    logging.info('=== Evaluación offline — versus sobre el mismo test split ===')

    X_test_raw, y_test_bin, feature_cols = load_test_split()
    y_true    = y_test_bin.values
    test_idx  = y_test_bin.index
    logging.info(f'Test set: {len(X_test_raw):,} filas '
                  f'({int(y_true.sum()):,} ataques, {int((y_true == 0).sum()):,} normales)')

    # ── XGBoost-only ──────────────────────────────────────────────────────
    model_binary = XGBClassifier()
    model_binary.load_model(config.MODEL_BINARY_PATH)
    X_test_enc = encode_for_xgboost(X_test_raw, feature_cols)
    prob_xgb   = model_binary.predict_proba(X_test_enc)[:, 1]
    y_pred_xgb = (prob_xgb >= config.BINARY_THRESHOLD).astype(int)

    # ── Wazuh-only (reglas IIoT derivadas de entrenamiento, baseline) ─────
    rules        = rules_engine.load_rules()
    y_pred_rules = rules_engine.evaluate_rules_vectorized(X_test_raw, rules).astype(int).values

    # ── Híbrido = XGBoost + correlación temporal Wazuh ────────────────────
    # Simula reglas 100003/100004: flujos sospechosos [SUSPECT_THRESHOLD, 0.50)
    # se agrupan por Scr_IP y ventana 1h; ≥5 flujos de la misma IP → detectados.
    meta_test      = load_meta_test(test_idx)
    captured_mask  = simulate_temporal_correlation(
        prob_xgb, y_true, meta_test,
        suspect_thresh=config.SUSPECT_THRESHOLD,
        binary_thresh=config.BINARY_THRESHOLD,
    )
    y_pred_hybrid  = y_pred_xgb.copy()
    y_pred_hybrid[captured_mask & (y_pred_xgb == 0)] = 1
    logging.info(f'Correlación temporal: {captured_mask.sum():,} flujos capturados '
                  f'({int((captured_mask & (y_true==1) & (y_pred_xgb==0)).sum()):,} TP adicionales, '
                  f'{int((captured_mask & (y_true==0) & (y_pred_xgb==0)).sum()):,} FP adicionales)')

    table = metrics_lib.compare_systems({
        'wazuh_only': (y_true, y_pred_rules),
        'xgboost':    (y_true, y_pred_xgb, prob_xgb),
        'hybrid':     (y_true, y_pred_hybrid),
    })
    table = table.loc[['wazuh_only', 'xgboost', 'hybrid']]

    logging.info('Tabla del versus:\n' + table.to_string())

    # ── Persistencia ────────────────────────────────────────────────────
    table_path = os.path.join(args.out, 'comparison_table.csv')
    table.to_csv(table_path)
    logging.info(f'  -> {table_path}')

    summary = {
        'n_test':   len(X_test_raw),
        'n_attack': int(y_true.sum()),
        'n_normal': int((y_true == 0).sum()),
        'rules_used':       [r['name'] for r in rules],
        'binary_threshold': config.BINARY_THRESHOLD,
        'suspect_threshold': config.SUSPECT_THRESHOLD,
        'table': table.reset_index().rename(columns={'index': 'system'}).to_dict(orient='records'),
    }
    metrics_path = os.path.join(args.out, 'offline_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logging.info(f'  -> {metrics_path}')

    plot_roc(y_true, prob_xgb, table, args.out)
    plot_confusion_matrices(table, args.out)

    # ── Mensajes clave del versus ───────────────────────────────────────
    logging.info(
        f"Híbrido vs XGBoost-solo: recall {table.loc['xgboost','recall']:.4f} -> "
        f"{table.loc['hybrid','recall']:.4f} | "
        f"FPR {table.loc['xgboost','fpr']:.4f} -> {table.loc['hybrid','fpr']:.4f} | "
        f"F1 {table.loc['xgboost','f1']:.4f} -> {table.loc['hybrid','f1']:.4f}"
    )
    logging.info(
        f"Híbrido vs Wazuh-only: F1 {table.loc['wazuh_only','f1']:.4f} -> "
        f"{table.loc['hybrid','f1']:.4f} | "
        f"Recall {table.loc['wazuh_only','recall']:.4f} -> {table.loc['hybrid','recall']:.4f}"
    )


if __name__ == '__main__':
    main()
