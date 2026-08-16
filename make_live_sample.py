"""
make_live_sample.py — Genera la muestra reproducible para la demo en vivo
(iiot_simulator.py / benchmark_latency.py).

Reconstruye el test split held-out usado por train_xgb.py / eval/evaluate_offline.py
(train_xgb.load_raw() + preprocessing.split(), con config.RANDOM_STATE/TEST_SIZE) y
extrae de él una muestra estratificada por class3 (Normal/Attack) de
N_LIVE_SAMPLES filas, preservando el esquema CSV original de 68 columnas
(normalize_columns(), sin encoders) que espera iiot_simulator.py.

Garantiza que la demo live usa flujos NO vistos durante el entrenamiento.

Sobrescribe: data/X-IIoTID_live5000.csv

Uso:
  python make_live_sample.py
"""

import logging

import pandas as pd

import config
import preprocessing
from data_utils import BINARY_MAPPING, CLASS1_MAPPING, normalize_columns
from train_xgb import load_raw

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

N_LIVE_SAMPLES = 5000
OUTPUT_PATH    = './data/X-IIoTID_live5000.csv'


def _load_full_filtered() -> pd.DataFrame:
    """
    Carga el CSV completo (68 columnas) y aplica el mismo filtrado de filas
    que train_xgb.load_raw() (descarta ataques con class2 fuera de
    CLASS1_MAPPING), preservando todas las columnas originales para que el
    resultado sea compatible con iiot_simulator.py.
    """
    df = pd.read_csv(config.CSV_PATH, low_memory=False)
    df = normalize_columns(df)

    y_binary_full     = df['class3'].map(BINARY_MAPPING)
    y_multiclass_full = df['class2'].map(CLASS1_MAPPING)
    valid_mask = (y_binary_full == 0) | ((y_binary_full == 1) & y_multiclass_full.notna())

    return df[valid_mask].reset_index(drop=True)


def main() -> None:
    logging.info('Reconstruyendo el test split held-out (load_raw + preprocessing.split)...')
    X_raw, y_binary, y_multiclass, _ = load_raw()

    df_full_filtered = _load_full_filtered()
    if len(df_full_filtered) != len(X_raw):
        raise RuntimeError(
            f'Desalineación entre load_raw() ({len(X_raw)} filas) y el CSV '
            f'completo filtrado ({len(df_full_filtered)} filas): el filtro de '
            f'este script ya no coincide con train_xgb.load_raw().'
        )

    # Mismo split (semilla y proporción) que preprocessing.split() usa en
    # eval/evaluate_offline.py → df_test queda alineado fila a fila con
    # X_test_raw del versus Wazuh-only vs Wazuh+XGBoost.
    _, df_test, _, _, _, _ = preprocessing.split(df_full_filtered, y_binary, y_multiclass)
    logging.info(f'Test split reconstruido: {len(df_test):,} filas (held-out)')

    # Muestra estratificada por class3 (Normal/Attack), preservando la
    # proporción del test split en N_LIVE_SAMPLES filas.
    frac = N_LIVE_SAMPLES / len(df_test)
    parts = []
    for _, group in df_test.groupby('class3'):
        n = min(len(group), max(1, round(len(group) * frac)))
        parts.append(group.sample(n=n, random_state=config.RANDOM_STATE))
    sample = pd.concat(parts)

    # Ajustar el tamaño exacto a N_LIVE_SAMPLES (el redondeo por grupo puede
    # desviar el total en +/-1 fila).
    if len(sample) > N_LIVE_SAMPLES:
        sample = sample.sample(n=N_LIVE_SAMPLES, random_state=config.RANDOM_STATE)
    elif len(sample) < N_LIVE_SAMPLES:
        remaining = df_test.drop(sample.index)
        extra = remaining.sample(
            n=N_LIVE_SAMPLES - len(sample), random_state=config.RANDOM_STATE
        )
        sample = pd.concat([sample, extra])

    # Mezclar el orden final (evita que la demo procese todo "Normal" y
    # luego todo "Attack" en bloque).
    sample = sample.sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)

    counts = sample['class3'].value_counts().to_dict()
    logging.info(f'Muestra generada: {len(sample):,} filas | distribución class3: {counts}')

    sample.to_csv(OUTPUT_PATH, index=False)
    logging.info(f'Guardado: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
