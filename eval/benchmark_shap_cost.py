"""
benchmark_shap_cost.py — Costo de cómputo de SHAP vs inferencia pura.

Microbenchmark local (sin HTTP) que mide, sobre una fila clasificada como
ataque, el tiempo de:
  1. predict_proba() del modelo binario     (xgboost_binary.json)
  2. predict_proba() del modelo multiclase  (xgboost_multiclass.json)
  3. shap_values() del TreeExplainer multiclase — el mismo cálculo que
     /predict ejecuta en app.py (_compute_shap_array) para construir la
     explicación XAI

Cuantifica qué fracción de la latencia del path "ataque" en app.py
corresponde al costo de explicabilidad (SHAP), aislado del overhead de
Flask/syslog/red medido por benchmark_latency.py.

Uso:
  python benchmark_shap_cost.py --csv ./data/X-IIoTID_live5000.csv --n-reps 50
"""

import matplotlib
matplotlib.use('Agg')

import argparse
import json
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

# data_utils.py vive en la raíz del proyecto, no en eval/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_utils import normalize_columns, apply_encoders, CATEGORICAL_COLS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

FEATURE_COLUMNS_PKL    = './models/feature_columns.pkl'
LABEL_ENCODERS_PKL     = './models/label_encoders.pkl'
FEATURE_MEANS_PKL      = './models/feature_means.pkl'
MODEL_BINARY_JSON      = './models/xgboost_binary.json'
MODEL_MULTICLASS_JSON  = './models/xgboost_multiclass.json'
RESULTS_DIR            = './results'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Microbenchmark SHAP vs inferencia pura (path de ataque)'
    )
    parser.add_argument('--csv', default='./data/X-IIoTID_live5000.csv')
    parser.add_argument(
        '--n-reps', type=int, default=50,
        help='Repeticiones por etapa sobre la misma fila (default: 50)'
    )
    parser.add_argument(
        '--output', default=os.path.join(RESULTS_DIR, 'shap_cost_benchmark.json')
    )
    return parser.parse_args()


def time_stage(fn, n: int) -> np.ndarray:
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return np.array(times)


def stage_summary(times: np.ndarray) -> dict:
    return {
        'mean_ms': round(float(times.mean()), 2),
        'p50_ms':  round(float(np.percentile(times, 50)), 2),
        'p95_ms':  round(float(np.percentile(times, 95)), 2),
    }


def main() -> None:
    args = parse_args()

    feature_columns = joblib.load(FEATURE_COLUMNS_PKL)
    label_encoders  = joblib.load(LABEL_ENCODERS_PKL)
    feature_means   = joblib.load(FEATURE_MEANS_PKL)
    numeric_cols = [c for c in feature_columns if c not in CATEGORICAL_COLS]

    model_binary = XGBClassifier()
    model_binary.load_model(MODEL_BINARY_JSON)
    model_multiclass = XGBClassifier()
    model_multiclass.load_model(MODEL_MULTICLASS_JSON)
    explainer_multiclass = shap.TreeExplainer(model_multiclass)

    df = pd.read_csv(args.csv, low_memory=False)
    df = normalize_columns(df)
    df_enc = apply_encoders(df.copy(), label_encoders, CATEGORICAL_COLS)
    for c in numeric_cols:
        df_enc[c] = pd.to_numeric(df_enc[c], errors='coerce').fillna(feature_means[c])

    proba = model_binary.predict_proba(df_enc[feature_columns])[:, 1]
    attack_idx = np.where(proba >= 0.5)[0]
    if len(attack_idx) == 0:
        logging.critical('No hay filas clasificadas como ataque en el CSV.')
        raise SystemExit(1)

    row = df_enc[feature_columns].iloc[[attack_idx[0]]]
    pred_class = int(np.argmax(model_multiclass.predict_proba(row)[0]))

    logging.info(f'Midiendo {args.n_reps} repeticiones por etapa...')
    t_bin   = time_stage(lambda: model_binary.predict_proba(row), args.n_reps)
    t_multi = time_stage(lambda: model_multiclass.predict_proba(row), args.n_reps)
    t_shap  = time_stage(lambda: explainer_multiclass.shap_values(row), args.n_reps)

    total = t_bin.mean() + t_multi.mean() + t_shap.mean()
    results = {
        'csv':    args.csv,
        'n_reps': args.n_reps,
        'predicted_class_id': pred_class,
        'predict_proba_binario':    stage_summary(t_bin),
        'predict_proba_multiclase': stage_summary(t_multi),
        'shap_values_multiclase':   stage_summary(t_shap),
        'total_ml_ms':           round(float(total), 2),
        'shap_pct_of_ml_total':  round(100.0 * t_shap.mean() / total, 1),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logging.info(f'Guardado: {args.output}')
    logging.info(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
