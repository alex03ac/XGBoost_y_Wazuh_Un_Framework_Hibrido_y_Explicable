"""
benchmark_latency.py — Benchmark de latencia end-to-end del endpoint /predict.

Mide la latencia HTTP de /predict para una muestra de flujos benignos y de
ataque (clasificados según el modelo binario, mismo criterio que app.py:
predict_proba[1] >= BINARY_THRESHOLD). El path "ataque" incluye además
clasificación multiclase + SHAP + envío syslog a Wazuh, por lo que se
reporta por separado.

Requiere que el stack esté arriba (docker compose up) y /predict accesible.

Uso:
  python benchmark_latency.py --csv ./data/X-IIoTID_live5000.csv --n-samples 150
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
import requests
from xgboost import XGBClassifier

# data_utils.py vive en la raíz del proyecto, no en eval/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_utils import normalize_columns, apply_encoders, CATEGORICAL_COLS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

FEATURE_COLUMNS_PKL = './models/feature_columns.pkl'
LABEL_ENCODERS_PKL  = './models/label_encoders.pkl'
FEATURE_MEANS_PKL   = './models/feature_means.pkl'
MODEL_BINARY_JSON   = './models/xgboost_binary.json'
RESULTS_DIR         = './results'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark de latencia end-to-end de /predict (benigno vs ataque)'
    )
    parser.add_argument('--csv', default='./data/X-IIoTID_live5000.csv')
    parser.add_argument('--endpoint', default='http://localhost:5000/predict')
    parser.add_argument(
        '--n-samples', type=int, default=150,
        help='Número de filas benignas y de ataque a muestrear (cada una)'
    )
    parser.add_argument(
        '--output', default=os.path.join(RESULTS_DIR, 'latency_benchmark.json')
    )
    return parser.parse_args()


def build_payload(row: pd.Series, feature_columns: list, flow_id: str) -> dict:
    """Replica la construcción de payload de iiot_simulator.py."""
    features = {}
    for col in feature_columns:
        val = row[col]
        if col in CATEGORICAL_COLS:
            features[col] = str(val)
        else:
            try:
                fval = float(val)
                features[col] = None if pd.isna(fval) else fval
            except (ValueError, TypeError):
                features[col] = None
    return {
        'flow_id': flow_id,
        'sent_timestamp': '2026-01-01T00:00:00.000000Z',
        'features': features,
    }


def bench(df: pd.DataFrame, idx_list, feature_columns: list,
          endpoint: str, label: str) -> np.ndarray:
    times = []
    for i, idx in enumerate(idx_list):
        payload = build_payload(df.iloc[idx], feature_columns, f'bench-{label}-{i}')
        t0 = time.perf_counter()
        requests.post(endpoint, json=payload, timeout=10)
        times.append((time.perf_counter() - t0) * 1000.0)
    return np.array(times)


def percentile_summary(times: np.ndarray) -> dict:
    return {
        'n':       len(times),
        'mean_ms': round(float(times.mean()), 2),
        'p50_ms':  round(float(np.percentile(times, 50)), 2),
        'p95_ms':  round(float(np.percentile(times, 95)), 2),
        'p99_ms':  round(float(np.percentile(times, 99)), 2),
        'max_ms':  round(float(times.max()), 2),
    }


def main() -> None:
    args = parse_args()

    feature_columns = joblib.load(FEATURE_COLUMNS_PKL)
    label_encoders  = joblib.load(LABEL_ENCODERS_PKL)
    feature_means   = joblib.load(FEATURE_MEANS_PKL)
    numeric_cols = [c for c in feature_columns if c not in CATEGORICAL_COLS]

    model_binary = XGBClassifier()
    model_binary.load_model(MODEL_BINARY_JSON)

    df = pd.read_csv(args.csv, low_memory=False)
    df = normalize_columns(df)

    # Clasificar localmente (mismo criterio que app.py) para elegir filas
    # benignas y de ataque sin depender de las respuestas del servidor.
    df_enc = apply_encoders(df.copy(), label_encoders, CATEGORICAL_COLS)
    for c in numeric_cols:
        df_enc[c] = pd.to_numeric(df_enc[c], errors='coerce').fillna(feature_means[c])
    proba = model_binary.predict_proba(df_enc[feature_columns])[:, 1]

    attack_idx = np.where(proba >= 0.5)[0][:args.n_samples]
    benign_idx = np.where(proba < 0.5)[0][:args.n_samples]

    logging.info(
        f'Midiendo latencia /predict: {len(attack_idx)} ataque + '
        f'{len(benign_idx)} benigno (endpoint={args.endpoint})...'
    )
    t_attack = bench(df, attack_idx, feature_columns, args.endpoint, 'attack')
    t_benign = bench(df, benign_idx, feature_columns, args.endpoint, 'benign')

    results = {
        'csv':      args.csv,
        'endpoint': args.endpoint,
        'attack':   percentile_summary(t_attack),
        'benign':   percentile_summary(t_benign),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logging.info(f'Guardado: {args.output}')
    logging.info(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
