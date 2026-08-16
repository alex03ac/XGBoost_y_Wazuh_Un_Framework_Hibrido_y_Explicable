"""
analyze_extra_metrics.py — Métricas IIoT adicionales de una corrida.

Calcula, para la ventana [start_time, end_time] de una corrida de
iiot_simulator.py + monitor_resources.py + evaluate.py:

  - Eficiencia de recursos por contenedor (CPU% y RAM promedio durante la
    ventana, vía resource_samples.csv) y costo de CPU normalizado por cada
    1000 inferencias para xgboost-xai.
  - Desglose de recall/FNR por categoría de ataque (class2), uniendo
    sent_timestamps.csv (flow_id, label_real, row_index) con el CSV de
    entrada (class2) y los hits de OpenSearch en la ventana.
  - Confiabilidad del canal syslog TCP: cuenta líneas "[ATAQUE]" con
    syslog_sent=True/False y "[SYSLOG FALLIDO]" en los logs del contenedor
    xgboost-xai dentro de la ventana.
  - Tamaño en disco de los artefactos del modelo (xgboost_binary.json,
    xgboost_multiclass.json) y RAM/CPU actuales del contenedor xgboost-xai.

Requiere las mismas variables de entorno que evaluate.py para OpenSearch
(OPENSEARCH_USER, OPENSEARCH_PASS) y acceso a `docker compose logs`.

Uso:
  python analyze_extra_metrics.py \
      --start-time 2026-06-11T08:10:04Z --end-time 2026-06-11T08:15:22Z \
      --csv ./data/X-IIoTID_live5000.csv \
      --sent-timestamps ./logs/sent_timestamps.csv
"""

import matplotlib
matplotlib.use('Agg')

import argparse
import json
import logging
import os
import subprocess

import pandas as pd

from evaluate import (
    RESOURCE_SAMPLES_CSV,
    _parse_iso_utc,
    build_opensearch_client,
    query_opensearch_alerts,
    extract_flow_id_from_hit,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

RESULTS_DIR           = './results'
MODEL_BINARY_JSON     = './models/xgboost_binary.json'
MODEL_MULTICLASS_JSON = './models/xgboost_multiclass.json'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Métricas IIoT adicionales (recursos, categorías, red, footprint)'
    )
    parser.add_argument('--start-time', required=True, help='ISO 8601 UTC, ej: 2026-06-11T08:10:04Z')
    parser.add_argument('--end-time',   required=True, help='ISO 8601 UTC, ej: 2026-06-11T08:15:22Z')
    parser.add_argument('--csv', default='./data/X-IIoTID_live5000.csv',
                         help='CSV usado por iiot_simulator.py (debe contener class2)')
    parser.add_argument('--sent-timestamps', default='./logs/sent_timestamps.csv')
    parser.add_argument('--n-inferences', type=int, default=5000,
                         help='Total de filas enviadas en la corrida (para normalizar CPU)')
    parser.add_argument('--output', default=os.path.join(RESULTS_DIR, 'extra_metrics.json'))
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 1. Eficiencia de recursos por contenedor
# ---------------------------------------------------------------------------

def resource_efficiency(start_dt, end_dt, n_inferences: int) -> dict:
    if not os.path.exists(RESOURCE_SAMPLES_CSV):
        logging.warning(f'{RESOURCE_SAMPLES_CSV} no existe.')
        return {}

    df = pd.read_csv(RESOURCE_SAMPLES_CSV)
    df['ts'] = df['timestamp_iso'].apply(_parse_iso_utc)
    df = df[(df['ts'] >= start_dt) & (df['ts'] <= end_dt)]
    if df.empty:
        logging.warning('Sin muestras de resource_samples.csv en la ventana.')
        return {}

    duration_s = (end_dt - start_dt).total_seconds()
    per_container = df.groupby('container')[['cpu_pct', 'ram_mb']].mean().round(2)

    result = {
        'duration_s': round(duration_s, 1),
        'n_samples':  int(df['ts'].nunique()),
        'per_container': per_container.to_dict(orient='index'),
    }

    if 'xgboost-xai' in per_container.index:
        xgb_cpu = per_container.loc['xgboost-xai', 'cpu_pct']
        cpu_seconds_total = xgb_cpu / 100.0 * duration_s
        result['xgboost_xai'] = {
            'cpu_avg_pct': float(xgb_cpu),
            'ram_avg_mb':  float(per_container.loc['xgboost-xai', 'ram_mb']),
            'cpu_ms_per_inference': round(cpu_seconds_total / n_inferences * 1000.0, 2),
        }

    result['stack_total'] = {
        'cpu_avg_pct': round(float(per_container['cpu_pct'].sum()), 2),
        'ram_avg_mb':  round(float(per_container['ram_mb'].sum()), 2),
    }
    return result


# ---------------------------------------------------------------------------
# 2. Desglose por categoría de ataque (class2)
# ---------------------------------------------------------------------------

def category_breakdown(start_iso: str, end_iso: str, csv_path: str,
                        sent_timestamps_path: str) -> dict:
    client = build_opensearch_client()
    hits = query_opensearch_alerts(client, start_iso, end_iso)

    flow_to_hit = {}
    for hit in hits:
        source = hit.get('_source', {})
        fid, _ = extract_flow_id_from_hit(source)
        if fid:
            flow_to_hit[fid] = source

    df_ts   = pd.read_csv(sent_timestamps_path)
    df_live = pd.read_csv(csv_path, low_memory=False)
    if 'class2' not in df_live.columns:
        logging.warning(f'{csv_path} no tiene columna class2 — se omite desglose.')
        return {}

    df_ts['class2']   = df_ts['row_index'].map(df_live['class2'])
    df_ts['detected'] = df_ts['flow_id'].astype(str).map(lambda f: f in flow_to_hit)

    attacks = df_ts[df_ts['label_real'] == 'Attack']
    summary = attacks.groupby('class2').agg(
        total=('detected', 'size'),
        detectados=('detected', 'sum'),
    )
    summary['FN']     = summary['total'] - summary['detectados']
    summary['recall'] = (summary['detectados'] / summary['total']).round(4)
    summary['fnr']    = (summary['FN'] / summary['total']).round(4)
    summary = summary.sort_values('fnr', ascending=False)

    return {
        'total_ataques': int(len(attacks)),
        'total_fn':      int(attacks['detected'].eq(False).sum()),
        'por_categoria': summary.reset_index().to_dict(orient='records'),
    }


# ---------------------------------------------------------------------------
# 3. Confiabilidad del canal syslog TCP
# ---------------------------------------------------------------------------

def network_reliability(start_iso: str, end_iso: str) -> dict:
    try:
        logs = subprocess.run(
            ['docker', 'compose', 'logs', 'xgboost-xai',
             '--since', start_iso, '--until', end_iso],
            capture_output=True, text=True, check=True,
        ).stdout
    except Exception as e:
        logging.warning(f'No se pudieron leer logs de xgboost-xai: {e}')
        return {}

    lines = logs.splitlines()
    n_ataque       = sum(1 for l in lines if '[ATAQUE]' in l)
    n_sent_true    = sum(1 for l in lines if '[ATAQUE]' in l and 'syslog_sent=True' in l)
    n_sent_false   = sum(1 for l in lines if '[ATAQUE]' in l and 'syslog_sent=False' in l)
    n_fallido      = sum(1 for l in lines if '[SYSLOG FALLIDO]' in l)
    n_critico      = sum(1 for l in lines if '[ATAQUE]' in l and 'severity=critical' in l)
    n_errores      = sum(
        1 for l in lines
        if 'Error reconstruyendo' in l or 'Error en encoding' in l or 'Error en features' in l
    )

    return {
        'alertas_ataque':    n_ataque,
        'syslog_sent_true':  n_sent_true,
        'syslog_sent_false': n_sent_false,
        'syslog_fallido':    n_fallido,
        'alertas_criticas':  n_critico,
        'errores_pipeline':  n_errores,
        'perdida_pct': round(100.0 * n_sent_false / n_ataque, 4) if n_ataque else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Tamaño / footprint del modelo
# ---------------------------------------------------------------------------

def model_footprint() -> dict:
    result = {}
    for name, path in [('xgboost_binary.json', MODEL_BINARY_JSON),
                        ('xgboost_multiclass.json', MODEL_MULTICLASS_JSON)]:
        if os.path.exists(path):
            result[name] = {'size_kb': round(os.path.getsize(path) / 1024.0, 1)}

    try:
        stats = subprocess.run(
            ['docker', 'stats', 'xgboost-xai', '--no-stream',
             '--format', '{{.CPUPerc}}|{{.MemUsage}}'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        cpu_str, mem_str = stats.split('|')
        result['container_runtime'] = {
            'cpu_pct_now': cpu_str.strip(),
            'mem_usage_now': mem_str.strip(),
        }
    except Exception as e:
        logging.warning(f'No se pudo leer docker stats: {e}')

    return result


def main() -> None:
    args = parse_args()
    start_dt = _parse_iso_utc(args.start_time)
    end_dt   = _parse_iso_utc(args.end_time)

    logging.info('Calculando eficiencia de recursos...')
    resources = resource_efficiency(start_dt, end_dt, args.n_inferences)

    logging.info('Calculando desglose por categoría de ataque...')
    categories = category_breakdown(args.start_time, args.end_time, args.csv, args.sent_timestamps)

    logging.info('Verificando confiabilidad del canal syslog TCP...')
    network = network_reliability(args.start_time, args.end_time)

    logging.info('Midiendo tamaño/footprint del modelo...')
    footprint = model_footprint()

    results = {
        'window': {'start': args.start_time, 'end': args.end_time},
        'resource_efficiency': resources,
        'category_breakdown':  categories,
        'network_reliability': network,
        'model_footprint':     footprint,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logging.info(f'Guardado: {args.output}')
    logging.info(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
