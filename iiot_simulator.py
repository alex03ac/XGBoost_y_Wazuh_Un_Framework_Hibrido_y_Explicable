"""
iiot_simulator.py — Simulador de flujos IIoT del framework Wazuh + XGBoost.

NOTA CRÍTICA: Este script corre como proceso Python en el host, fuera del
              stack Docker (no es uno de los servicios de docker-compose.yml).

Flujo:
  1. Carga el CSV X-IIoTID y aplica normalize_columns() — PRIMER paso obligatorio
  2. NO aplica apply_encoders() — columnas categóricas se envían como strings originales
     (app.py es el ÚNICO responsable del encoding)
  3. Para cada fila: construye el JSON del request, envía POST a /predict
  4. Mide latencia y ajusta la tasa dinámicamente con update_rate()
  5. Escribe ./logs/sent_timestamps.csv para cálculo de MTTD en evaluate.py

Uso:
  python iiot_simulator.py [--csv PATH] [--endpoint URL] [--rate N] [--limit N]
"""

# NOTA: matplotlib.use('Agg') incluido como salvaguarda para entornos sin
# display. iiot_simulator.py no genera gráficas directamente.
import matplotlib
matplotlib.use('Agg')

import argparse
import csv
import datetime
import logging
import os
import sys
import time
import uuid

import joblib
import pandas as pd
import requests

# CRÍTICO: importar de data_utils.py — NUNCA redefinir localmente
from data_utils import (
    CATEGORICAL_COLS,
    normalize_columns,
)

# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

# ---------------------------------------------------------------------------
# Rutas fijas
# ---------------------------------------------------------------------------

FEATURE_COLUMNS_PATH = './models/feature_columns.pkl'
LOGS_DIR             = './logs'
TIMESTAMPS_CSV       = os.path.join(LOGS_DIR, 'sent_timestamps.csv')

# ---------------------------------------------------------------------------
# Control de tasa dinámico: ajusta flujos/segundo según la latencia observada
# ---------------------------------------------------------------------------

current_rate = 20  # flujos/segundo inicial
MIN_RATE, MAX_RATE, LATENCY_THRESHOLD_MS = 5, 50, 200


def update_rate(elapsed_ms: float) -> float:
    global current_rate
    if elapsed_ms > LATENCY_THRESHOLD_MS:
        current_rate = max(MIN_RATE, current_rate // 2)
    elif elapsed_ms < LATENCY_THRESHOLD_MS * 0.5 and current_rate < MAX_RATE:
        current_rate = min(MAX_RATE, int(current_rate * 1.2))
    return 1.0 / current_rate


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulador de flujos IIoT — Framework Wazuh + XGBoost IIoT'
    )
    parser.add_argument(
        '--csv',
        default='./data/X-IIoTID.csv',
        help='Ruta al CSV X-IIoTID (default: ./data/X-IIoTID.csv)',
    )
    parser.add_argument(
        '--endpoint',
        default='http://localhost:5000/predict',
        help='URL del endpoint /predict de xgboost-xai '
             '(default: http://localhost:5000/predict)',
    )
    parser.add_argument(
        '--rate',
        type=float,
        default=20.0,
        help='Tasa inicial en flujos/segundo (default: 20, rango: 5-50)',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Número máximo de filas a procesar (default: todas)',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Simulación principal
# ---------------------------------------------------------------------------

def run_simulation(args: argparse.Namespace) -> None:
    """
    Ejecuta la simulación completa.
    Maneja KeyboardInterrupt: cierra el CSV correctamente e imprime resumen.
    """
    global current_rate

    # ── Verificar feature_columns.pkl al inicio ───────────────────────────
    # sys.exit(1) con mensaje claro si no existe
    if not os.path.exists(FEATURE_COLUMNS_PATH):
        logging.critical(
            f'feature_columns.pkl no encontrado: {FEATURE_COLUMNS_PATH}\n'
            f'Ejecutar train_xgb.py antes de iniciar el simulador.'
        )
        sys.exit(1)

    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    logging.info(
        f'feature_columns.pkl cargado: {len(feature_columns)} features'
    )

    # Validación: CATEGORICAL_COLS deben estar en feature_columns
    missing_cats = [c for c in CATEGORICAL_COLS if c not in feature_columns]
    if missing_cats:
        logging.critical(
            f'CATEGORICAL_COLS ausentes en feature_columns.pkl: {missing_cats}'
        )
        sys.exit(1)

    # ── Cargar CSV ────────────────────────────────────────────────────────
    if not os.path.exists(args.csv):
        logging.critical(
            f'CSV no encontrado: {args.csv}\n'
            f'Colocar X-IIoTID.csv en ./data/ antes de continuar.'
        )
        sys.exit(1)

    logging.info(f'Cargando {args.csv} ...')
    df = pd.read_csv(args.csv, low_memory=False)

    # PRIMER paso obligatorio tras pd.read_csv() — normaliza nombres de columnas
    # CRÍTICO: NO aplicar apply_encoders() — columnas categóricas como strings
    df = normalize_columns(df)
    logging.info(
        f'Dataset cargado: {len(df):,} filas | normalize_columns() aplicado'
    )

    # Aplicar límite si se especificó
    if args.limit is not None:
        df = df.head(args.limit)
        logging.info(f'Límite aplicado: primeras {args.limit:,} filas')

    # Establecer tasa inicial desde argumento CLI (respetando MIN/MAX)
    current_rate = max(MIN_RATE, min(MAX_RATE, int(args.rate)))
    logging.info(
        f'Configuración: rate={current_rate} flujos/s | '
        f'endpoint={args.endpoint} | '
        f'filas={len(df):,}'
    )

    # ── Preparar directorio de logs ───────────────────────────────────────
    os.makedirs(LOGS_DIR, exist_ok=True)

    # Contadores para resumen final
    sent_ok     = 0
    error_count = 0
    latency_sum = 0.0
    t_start     = time.time()
    last_row_idx = 0

    csv_file   = None
    csv_writer = None

    try:
        # Abrir sent_timestamps.csv — mantener abierto durante toda la simulación
        csv_file = open(TIMESTAMPS_CSV, 'w', newline='', encoding='utf-8')

        # QUOTE_NONNUMERIC: strings → quoted | int (row_index) → sin comillas
        csv_writer = csv.writer(csv_file, quoting=csv.QUOTE_NONNUMERIC)

        csv_writer.writerow(
            ['flow_id', 'sent_timestamp', 'label_real', 'row_index']
        )

        for df_idx, row in df.iterrows():
            last_row_idx = int(df_idx)

            # ── Generar identificadores ───────────────────────────────────
            flow_id        = str(uuid.uuid4())
            sent_timestamp = (
                datetime.datetime.utcnow()
                .strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z'
            )

            # Etiqueta real del flujo (class3: 'Normal' o 'Attack')
            # Usada por evaluate.py para calcular MTTD y FPR/FNR
            label_real = str(row.get('class3', 'Unknown'))

            # ── Construir features dict ───────────────────────────────────
            # CRÍTICO: iterar sobre feature_columns — NUNCA nombres hardcodeados
            features: dict = {}
            for col in feature_columns:
                val = row[col]
                if col in CATEGORICAL_COLS:
                    # String original sin codificar — app.py aplica encoders
                    features[col] = str(val)
                else:
                    # Conversión a float; valores no parseables (p.ej. el
                    # placeholder '-' del dataset) o NaN se envían como
                    # null. app.py los imputa con feature_means.pkl, igual
                    # que en entrenamiento. NO usar 0.0: es un valor real
                    # y distinto de la media de imputación, lo que
                    # desplazaría la predicción del modelo.
                    try:
                        fval = float(val)
                        features[col] = None if pd.isna(fval) else fval
                    except (ValueError, TypeError):
                        features[col] = None

            # ── Payload JSON enviado a POST /predict ──────────────────────
            payload = {
                'flow_id':        flow_id,
                'sent_timestamp': sent_timestamp,
                'features':       features,
            }

            # ── Envío POST y medición de latencia ─────────────────────────
            elapsed_ms = 0.0
            t0 = time.time()
            try:
                resp       = requests.post(
                    args.endpoint,
                    json=payload,
                    timeout=10,
                )
                elapsed_ms  = (time.time() - t0) * 1000.0
                sent_ok    += 1
                latency_sum += elapsed_ms

                if resp.status_code not in (200, 201):
                    logging.warning(
                        f'HTTP {resp.status_code} | '
                        f'flow_id={flow_id} | '
                        f'latencia={elapsed_ms:.1f}ms'
                    )

            except requests.RequestException as e:
                elapsed_ms   = (time.time() - t0) * 1000.0
                error_count += 1
                logging.error(
                    f'Error POST | flow_id={flow_id} | {e}'
                )

            # ── Escribir en sent_timestamps.csv (consumido por evaluate.py) ──
            # Nota: csv_writer con QUOTE_NONNUMERIC → row_index int sin comillas
            csv_writer.writerow([
                flow_id,        # str → quoted
                sent_timestamp, # str → quoted
                label_real,     # str → quoted
                last_row_idx,   # int → sin comillas
            ])

            # ── Control de tasa dinámico ───────────────────────────────────
            sleep_s = update_rate(elapsed_ms)
            time.sleep(sleep_s)

            # ── Progreso cada 1.000 filas ─────────────────────────────────
            processed = sent_ok + error_count
            if processed % 1000 == 0 and processed > 0:
                elapsed_total = time.time() - t_start
                avg_lat = latency_sum / sent_ok if sent_ok > 0 else 0.0
                throughput = processed / elapsed_total if elapsed_total > 0 else 0.0
                logging.info(
                    f'Progreso: {processed:,} filas | '
                    f'OK: {sent_ok:,} | '
                    f'Errores: {error_count} | '
                    f'Tasa: {current_rate} flujos/s | '
                    f'Lat.media: {avg_lat:.1f}ms | '
                    f'Throughput: {throughput:.1f}/s'
                )

    except KeyboardInterrupt:
        logging.info(
            'KeyboardInterrupt recibido — finalizando simulación...'
        )

    finally:
        # Garantizar cierre correcto del CSV en CUALQUIER caso (incluyendo errores)
        if csv_file is not None and not csv_file.closed:
            csv_file.flush()
            csv_file.close()
            logging.info(f'sent_timestamps.csv cerrado: {TIMESTAMPS_CSV}')

    # ── Resumen final (imprime siempre, incluso tras KeyboardInterrupt) ────
    total_time  = time.time() - t_start
    avg_latency = latency_sum / sent_ok  if sent_ok > 0    else 0.0
    avg_rate    = (sent_ok + error_count) / total_time if total_time > 0 else 0.0

    print()
    print('=' * 60)
    print('  RESUMEN SIMULACIÓN')
    print('=' * 60)
    print(f'  Filas procesadas  : {sent_ok + error_count:,}')
    print(f'  Enviadas OK       : {sent_ok:,}')
    print(f'  Errores           : {error_count}')
    print(f'  Tasa promedio     : {avg_rate:.2f} flujos/s')
    print(f'  Latencia media    : {avg_latency:.1f} ms')
    print(f'  Tiempo total      : {total_time:.1f} s')
    print(f'  Tasa final        : {current_rate} flujos/s')
    print(f'  Timestamps CSV    : {TIMESTAMPS_CSV}')
    print('=' * 60)


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = parse_args()
    run_simulation(args)
