"""
evaluate.py — Evaluación post-experimento del framework Wazuh + XGBoost IIoT.

NOTA: Corre como proceso Python en el HOST Windows. NO es un servicio Docker.

Modos de operación (--mode):
  hybrid     : Analiza resultados del sistema híbrido XGBoost+Wazuh.
               Requiere: training_metrics.json, shap_mean_importance.pkl, OpenSearch.
               Genera: 4 gráficas + comparison_table.csv completa.

  wazuh-only : Analiza resultados de Wazuh con reglas estáticas (sin XGBoost).
               Requiere: OpenSearch.
               Genera: mttd_comparison.png + comparison_table.csv con columnas
               XGBoost = N/A. Sin shap_importance.png.

  both       : Ejecuta ambos análisis y genera tabla comparativa Modo_A vs Modo_B.
               Requiere ambas fuentes.

Uso:
  python evaluate.py --mode hybrid --start-time 2026-01-15T10:00:00Z --end-time 2026-01-15T12:00:00Z
"""

# CRÍTICO: matplotlib.use('Agg') ANTES de cualquier import matplotlib.pyplot
# Necesario en host sin display conectado.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import argparse
import csv
import datetime
import json
import logging
import os
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import requests
import urllib3

from opensearchpy import OpenSearch

# metrics.py vive en la raíz del proyecto, no en eval/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# metrics.py — ÚNICO módulo de métricas (v2)
import metrics

# Suprimir warnings de certificado TLS (verify_certs=False en OpenSearch)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

TIMESTAMPS_CSV       = './logs/sent_timestamps.csv'
TRAINING_METRICS_JSON = './models/training_metrics.json'
SHAP_IMPORTANCE_PKL  = './models/shap_mean_importance.pkl'
FEATURE_COLUMNS_PKL  = './models/feature_columns.pkl'
RESULTS_DIR          = './results'

# ---------------------------------------------------------------------------
# Credenciales OpenSearch (variables de entorno)
# ---------------------------------------------------------------------------

OPENSEARCH_USER = os.environ.get('OPENSEARCH_USER', 'admin')
OPENSEARCH_PASS = os.environ.get('OPENSEARCH_PASS', 'admin')

# ---------------------------------------------------------------------------
# Wazuh API — autenticación para diagnóstico (no bloqueante)
# ---------------------------------------------------------------------------

# fmt: off
import requests, os, time, logging  # noqa: E401,F811,E402

WAZUH_API  = 'https://localhost:55000'
WAZUH_USER = os.environ.get('WAZUH_API_USER', 'wazuh')
WAZUH_PASS = os.environ.get('WAZUH_API_PASS', 'wazuh')


def get_wazuh_token(max_retries=5):
    for i in range(max_retries):
        try:
            r = requests.post(
                f'{WAZUH_API}/security/user/authenticate',
                auth=(WAZUH_USER, WAZUH_PASS), verify=False,
                timeout=10
            )
            r.raise_for_status()
            return r.json()['data']['token']
        except Exception as e:
            logging.warning(f'Wazuh API intento {i+1}/{max_retries}: {e}')
            time.sleep(5 * (i + 1))
    raise RuntimeError('No se pudo conectar a la API de Wazuh tras 5 intentos')
# fmt: on

# ---------------------------------------------------------------------------
# Backoff por memoria del Indexer
# ---------------------------------------------------------------------------

# fmt: off
import subprocess, time, logging  # noqa: E401,F811,E402


def check_indexer_memory(container_name_fragment='indexer', limit_pct=80.0):
    find_result = subprocess.run(
        ['docker', 'ps', '--filter', f'name={container_name_fragment}',
         '--format', '{{.Names}}'],
        capture_output=True, text=True
    )
    container_names = find_result.stdout.strip().split('\n')
    if not container_names or not container_names[0]:
        return False
    result = subprocess.run(
        ['docker', 'stats', '--no-stream', '--format',
         '{{.MemPerc}}', container_names[0]],
        capture_output=True, text=True
    )
    try:
        return float(result.stdout.strip().replace('%', '')) > limit_pct
    except ValueError:
        return False


def safe_evaluate_step(func, *args, **kwargs):
    backoff = 2
    for attempt in range(5):
        if check_indexer_memory():
            logging.warning(
                f'Indexer >80% RAM. Backoff {backoff}s (intento {attempt+1})')
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
        else:
            return func(*args, **kwargs)
    raise RuntimeError('Indexer saturado tras 5 intentos de backoff')
# fmt: on

# ---------------------------------------------------------------------------
# FPR en tiempo real — alerta si supera el umbral dentro de la ventana
# ---------------------------------------------------------------------------

# fmt: off
FPR_THRESHOLD, FPR_WINDOW_SECS = 0.05, 60


def check_fpr_warning(tp, fp, tn, fn, window_start):
    if time.time() - window_start > FPR_WINDOW_SECS:
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        if fpr > FPR_THRESHOLD:
            logging.warning(
                f'FPR={fpr:.2%} > {FPR_THRESHOLD:.0%} durante > '
                f'{FPR_WINDOW_SECS}s. '
                'Sugerencia: ajustar umbral de probabilidad del modelo.'
            )
        return time.time(), 0, 0, 0, 0
    return window_start, tp, fp, tn, fn
# fmt: on

# ---------------------------------------------------------------------------
# Cliente OpenSearch
# ---------------------------------------------------------------------------

def build_opensearch_client() -> OpenSearch:
    """Construye el cliente OpenSearch con credenciales de variables de entorno."""
    client = OpenSearch(
        hosts=[{'host': 'localhost', 'port': 9200}],
        http_auth=(OPENSEARCH_USER, OPENSEARCH_PASS),
        use_ssl=True, verify_certs=False, ssl_show_warn=False
    )
    # Diagnóstico al inicio: listar índices disponibles
    try:
        indices = client.cat.indices(format='json')
        logging.info(
            f"Índices OpenSearch disponibles: "
            f"{[i['index'] for i in indices]}"
        )
    except Exception as e:
        logging.warning(f'No se pudo listar índices OpenSearch: {e}')
    return client


# ---------------------------------------------------------------------------
# Queries OpenSearch contra wazuh-alerts-*
# ---------------------------------------------------------------------------

def query_opensearch_alerts(client, start_iso: str, end_iso: str) -> list:
    query = {
        'query': {'bool': {'must': [
            {'terms': {'rule.id': ['100001', '100002']}},
            {'range': {'timestamp': {'gte': start_iso, 'lte': end_iso}}}
        ]}},
        '_source': ['timestamp', 'data.flow_id']
    }
    all_hits = []
    response  = client.search(
        index='wazuh-alerts-*', body=query, scroll='2m', size=1000
    )
    scroll_id = response['_scroll_id']
    all_hits.extend(response['hits']['hits'])
    while len(response['hits']['hits']) > 0:
        response = client.scroll(
            body={'scroll_id': scroll_id}, scroll='2m'
        )
        all_hits.extend(response['hits']['hits'])
    client.clear_scroll(body={'scroll_id': [scroll_id]})
    # DECISIÓN DE DISEÑO: clear_scroll usa body={"scroll_id": [...]} — opensearch-py 2.7.1
    if not all_hits:
        indices = client.cat.indices(format='json')
        logging.warning(
            f"0 hits en wazuh-alerts-*. "
            f"Índices: {[i['index'] for i in indices]}"
        )
    return all_hits


def count_critical_alerts(client, start_iso: str, end_iso: str) -> int:
    """Cuenta alertas de nivel 15 (rule.id 100002) en la ventana de tiempo."""
    query = {
        'query': {'bool': {'must': [
            {'term': {'rule.id': '100002'}},
            {'range': {'timestamp': {'gte': start_iso, 'lte': end_iso}}}
        ]}}
    }
    try:
        resp = client.count(index='wazuh-alerts-*', body=query)
        return resp.get('count', 0)
    except Exception as e:
        logging.warning(f'Error contando alertas críticas: {e}')
        return 0


# ---------------------------------------------------------------------------
# Extracción de flow_id desde hit de OpenSearch
# ---------------------------------------------------------------------------

def extract_flow_id_from_hit(source: dict) -> tuple:
    """
    Extrae flow_id del _source de un hit.
    El decodificador lo expone como data.flow_id. Si no se encuentra,
    reintenta con flow_id (sin prefijo). Retorna (flow_id, campo_efectivo).
    """
    # Intento 1: data como dict anidado (Wazuh JSON_Decoder → estructura anidada)
    if isinstance(source.get('data'), dict):
        fid = source['data'].get('flow_id', '')
        if fid:
            return str(fid), 'data.flow_id'

    # Intento 2: clave plana con punto (OpenSearch puede aplanar sub-campos)
    if 'data.flow_id' in source:
        fid = source['data.flow_id']
        if fid:
            return str(fid), 'data.flow_id (flat)'

    # Intento 3: top-level sin prefijo (fallback)
    if 'flow_id' in source:
        fid = source['flow_id']
        if fid:
            return str(fid), 'flow_id'

    return '', 'not found'


# ---------------------------------------------------------------------------
# Docker stats — CPU y RAM de los contenedores
# ---------------------------------------------------------------------------

def get_docker_stats() -> dict:
    """
    Obtiene CPU% y RAM MB de los contenedores del stack.
    Retorna dict {container_name: {'cpu_pct': float, 'ram_mb': float}}.
    """
    stats = {}
    try:
        result = subprocess.run(
            ['docker', 'stats', '--no-stream', '--format',
             '{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}'],
            capture_output=True, text=True, timeout=30
        )
        for line in result.stdout.strip().splitlines():
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            name    = parts[0].strip()
            cpu_str = parts[1].strip().replace('%', '')
            mem_str = parts[2].strip()  # e.g. "1.23GiB / 24GiB"
            try:
                cpu_pct = float(cpu_str)
            except ValueError:
                cpu_pct = 0.0
            # Parsear memoria: "XMiB / YGiB" → X MiB
            try:
                used_part = mem_str.split('/')[0].strip()
                if 'GiB' in used_part:
                    ram_mb = float(used_part.replace('GiB', '').strip()) * 1024
                elif 'MiB' in used_part:
                    ram_mb = float(used_part.replace('MiB', '').strip())
                elif 'kB' in used_part:
                    ram_mb = float(used_part.replace('kB', '').strip()) / 1024
                else:
                    ram_mb = 0.0
            except (ValueError, IndexError):
                ram_mb = 0.0
            stats[name] = {'cpu_pct': cpu_pct, 'ram_mb': ram_mb}
    except Exception as e:
        logging.warning(f'docker stats falló: {e}')
    return stats


def aggregate_docker_stats(stats: dict) -> tuple:
    """Agrega CPU% y RAM MB de todos los contenedores del stack."""
    if not stats:
        return 0.0, 0.0
    cpu_total = sum(v['cpu_pct'] for v in stats.values())
    ram_total = sum(v['ram_mb'] for v in stats.values())
    return round(cpu_total, 2), round(ram_total, 2)


RESOURCE_SAMPLES_CSV = './logs/resource_samples.csv'


def aggregate_resource_samples(start_dt: datetime.datetime,
                                end_dt: datetime.datetime,
                                csv_path: str = RESOURCE_SAMPLES_CSV) -> tuple:
    """
    Promedia CPU%/RAM MB (suma de todos los contenedores del stack por
    instante) sobre las muestras de monitor_resources.py dentro de
    [start_dt, end_dt].

    Retorna (cpu_avg_pct, ram_avg_mb, n_samples). n_samples == 0 si el
    archivo no existe o no hay muestras en la ventana — en ese caso el
    llamador debe usar get_docker_stats()/aggregate_docker_stats() como
    fallback (foto única post-ejecución).
    """
    if not os.path.exists(csv_path):
        return 0.0, 0.0, 0

    df = pd.read_csv(csv_path)
    if df.empty:
        return 0.0, 0.0, 0

    df['ts'] = df['timestamp_iso'].apply(_parse_iso_utc)
    mask = (df['ts'] >= start_dt) & (df['ts'] <= end_dt)
    df = df[mask]
    if df.empty:
        return 0.0, 0.0, 0

    # Sumar CPU/RAM de todos los contenedores en cada instante de muestreo,
    # y promediar esas sumas a lo largo de la ventana.
    per_ts = df.groupby('ts')[['cpu_pct', 'ram_mb']].sum()
    cpu_avg = round(per_ts['cpu_pct'].mean(), 2)
    ram_avg = round(per_ts['ram_mb'].mean(), 2)
    return cpu_avg, ram_avg, len(per_ts)


# ---------------------------------------------------------------------------
# Cálculo de MTTD y métricas de detección
# ---------------------------------------------------------------------------

def _parse_iso_utc(ts: str) -> datetime.datetime:
    """
    Parsea un timestamp ISO 8601 a datetime naive en UTC.

    sent_timestamps.csv usa sufijo 'Z' (ej: '...741585Z'), mientras que
    Wazuh devuelve offset sin separador (ej: '...225+0000'). Python 3.10
    (host) no soporta '+0000' en fromisoformat() y, aunque lo soportara,
    restar un datetime naive con uno aware lanzaría TypeError. Por eso
    ambos formatos se normalizan a naive UTC quitando el sufijo de zona
    horaria (los dos representan UTC).
    """
    ts = ts.strip()
    if ts.endswith('Z'):
        ts = ts[:-1]
    elif ts.endswith('+0000') or ts.endswith('-0000'):
        ts = ts[:-5]
    elif ts.endswith('+00:00') or ts.endswith('-00:00'):
        ts = ts[:-6]
    return datetime.datetime.fromisoformat(ts)


def compute_detection_metrics(df_ts: pd.DataFrame, all_hits: list) -> dict:
    """
    Calcula TP, FP, TN, FN, MTTD_mediana y flujos_no_detectados.

    Lógica:
      TP : flow_id con label_real='Attack' y alerta encontrada en OpenSearch
      FN : flow_id con label_real='Attack' y alerta NO encontrada
      FP : alerta en OpenSearch cuyo flow_id tiene label_real='Normal'
      TN : flow_id con label_real='Normal' sin alerta en OpenSearch
    """
    # Construir índice flow_id → hit para búsqueda O(1)
    flow_to_hit   = {}
    field_found   = None   # campo efectivo encontrado (loggear una vez)

    for hit in all_hits:
        source   = hit.get('_source', {})
        fid, field = extract_flow_id_from_hit(source)
        if field_found is None and fid:
            field_found = field
            logging.info(f'Campo flow_id efectivo en OpenSearch: {field}')
        if fid:
            flow_to_hit[fid] = source

    if not flow_to_hit:
        logging.warning(
            'Ningún hit de OpenSearch tiene flow_id extraíble. '
            'MTTD no calculable.'
        )

    tp = fp = tn = fn = 0
    mttd_values    = []
    fn_flow_ids    = []
    window_start   = time.time()

    for _, row in df_ts.iterrows():
        fid        = str(row['flow_id'])
        label_real = str(row['label_real'])
        sent_ts_str = str(row['sent_timestamp'])

        hit_source = flow_to_hit.get(fid)
        is_detected = hit_source is not None

        if label_real == 'Attack':
            if is_detected:
                tp += 1
                # MTTD = wazuh_alert_timestamp - sent_timestamp
                wazuh_ts_str = hit_source.get('timestamp', '')
                try:
                    sent_dt  = _parse_iso_utc(sent_ts_str)
                    wazuh_dt = _parse_iso_utc(wazuh_ts_str)
                    mttd_s = (wazuh_dt - sent_dt).total_seconds()
                    if mttd_s < 0:
                        logging.warning(
                            f'MTTD negativo para flow_id={fid}: '
                            f'{mttd_s:.3f}s — excluido del cálculo'
                        )
                    else:
                        mttd_values.append(mttd_s)
                except Exception as e:
                    logging.warning(
                        f'Error parseando timestamps para flow_id={fid}: {e}'
                    )
            else:
                fn += 1
                fn_flow_ids.append(fid)
        else:  # Normal
            if is_detected:
                fp += 1
            else:
                tn += 1

        # FPR en tiempo real
        window_start, tp, fp, tn, fn = check_fpr_warning(
            tp, fp, tn, fn, window_start
        )

    fn_count = len(fn_flow_ids)
    logging.info(f'Flujos no detectados: {fn_count}')

    return metrics.detection_metrics(
        tp, fp, tn, fn, mttd_values,
        fn_count=fn_count,
        alertas_totales=len(all_hits),
    )


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def plot_roc_curve(metrics_json: dict, out_path: str) -> None:
    """ROC curve estimada desde AUC y confusion matrix de training_metrics.json."""
    auc = metrics_json['binary'].get('auc_roc', 0.0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Aleatorio (AUC=0.50)')
    # Curva aproximada usando el punto (FPR, TPR) de la confusion matrix
    cm  = metrics_json['binary'].get('confusion_matrix', [[0, 0], [0, 0]])
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    fpr_pt = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr_pt = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ax.plot([0, fpr_pt, 1], [0, tpr_pt, 1], 'b-o',
            lw=2, markersize=6, label=f'XGBoost (AUC={auc:.4f})')
    ax.set_xlabel('Tasa de Falsos Positivos (FPR)')
    ax.set_ylabel('Tasa de Verdaderos Positivos (TPR)')
    ax.set_title('Curva ROC — Clasificador Binario XGBoost')
    ax.legend(loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logging.info(f'Guardado: {out_path}')


def plot_confusion_matrix(metrics_json: dict, out_path: str) -> None:
    """Heatmap de la confusion matrix binaria desde training_metrics.json."""
    cm   = np.array(metrics_json['binary']['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(5, 4))
    im   = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax)
    classes = ['Normal', 'Ataque']
    ticks   = range(len(classes))
    ax.set_xticks(list(ticks)); ax.set_xticklabels(classes)
    ax.set_yticks(list(ticks)); ax.set_yticklabels(classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{int(cm[i, j]):,}',
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_title('Matriz de Confusión — Clasificador Binario')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logging.info(f'Guardado: {out_path}')


def plot_mttd_comparison(mttd_a: list, mttd_b: list,
                         mode: str, out_path: str) -> None:
    """Box plot o histograma del MTTD por modo."""
    fig, ax = plt.subplots(figsize=(7, 5))
    data, labels = [], []
    if mttd_a:
        data.append(mttd_a); labels.append('wazuh-only')
    if mttd_b:
        data.append(mttd_b); labels.append('híbrido')
    if not data:
        ax.text(0.5, 0.5, 'Sin datos de MTTD disponibles',
                ha='center', va='center', transform=ax.transAxes)
    else:
        bp = ax.boxplot(data, labels=labels, patch_artist=True,
                        medianprops={'color': 'red', 'linewidth': 2})
        colors = ['#4C72B0', '#DD8452']
        for patch, color in zip(bp['boxes'], colors[:len(data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    ax.set_ylabel('MTTD (segundos)')
    ax.set_title('Distribución del MTTD — Sistema Híbrido')
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logging.info(f'Guardado: {out_path}')


def plot_shap_importance(shap_pkl: str, feature_columns_pkl: str,
                         out_path: str, top_n: int = 15) -> None:
    """Gráfica horizontal de importancia media SHAP (top 15 features)."""
    mean_importance  = joblib.load(shap_pkl)
    feature_columns  = joblib.load(feature_columns_pkl)

    pairs = sorted(zip(feature_columns, mean_importance),
                   key=lambda x: x[1], reverse=True)[:top_n]
    names  = [p[0] for p in pairs]
    values = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(top_n), values[::-1],
                   color='#4C72B0', alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names[::-1], fontsize=9)
    ax.set_xlabel('Importancia SHAP media |valor|')
    ax.set_title(f'Top {top_n} Features — Importancia SHAP Media (Multiclase)')
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logging.info(f'Guardado: {out_path}')


# ---------------------------------------------------------------------------
# Comparison table CSV
# ---------------------------------------------------------------------------

def write_comparison_table(metrics_a: dict, metrics_b: dict,
                           out_path: str) -> None:
    """
    Escribe comparison_table.csv comparando dos conjuntos de métricas
    (p.ej. Wazuh-only vs. híbrido) lado a lado.
    metrics_a / metrics_b: dict con claves de metrics.py, o None para N/A.
    """
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 'N/A'
        if isinstance(v, float):
            return f'{v:.6f}'
        return str(v)

    def pct_diff(a, b):
        try:
            fa, fb = float(a), float(b)
            if fa == 0:
                return 'N/A'
            return f'{((fb - fa) / abs(fa)) * 100:.2f}%'
        except (TypeError, ValueError):
            return 'N/A'

    rows = [
        ('FPR',
         fmt(metrics_a.get('fpr') if metrics_a else None),
         fmt(metrics_b.get('fpr') if metrics_b else None)),
        ('FNR',
         fmt(metrics_a.get('fnr') if metrics_a else None),
         fmt(metrics_b.get('fnr') if metrics_b else None)),
        ('MTTD_mediana_s',
         fmt(metrics_a.get('mttd_mediana_s') if metrics_a else None),
         fmt(metrics_b.get('mttd_mediana_s') if metrics_b else None)),
        ('CPU_avg_pct',
         fmt(metrics_a.get('cpu_avg_pct') if metrics_a else None),
         fmt(metrics_b.get('cpu_avg_pct') if metrics_b else None)),
        ('RAM_avg_mb',
         fmt(metrics_a.get('ram_avg_mb') if metrics_a else None),
         fmt(metrics_b.get('ram_avg_mb') if metrics_b else None)),
        ('Alertas_totales',
         fmt(metrics_a.get('alertas_totales') if metrics_a else None),
         fmt(metrics_b.get('alertas_totales') if metrics_b else None)),
        ('Alertas_criticas_nivel15',
         fmt(metrics_a.get('alertas_criticas_nivel15') if metrics_a else None),
         fmt(metrics_b.get('alertas_criticas_nivel15') if metrics_b else None)),
        ('Flujos_no_detectados',
         fmt(metrics_a.get('fn_count') if metrics_a else None),
         fmt(metrics_b.get('fn_count') if metrics_b else None)),
    ]

    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['Métrica', 'Modo_A_WazuhPuro', 'Modo_B_Híbrido', 'Diferencia_pct']
        )
        for metric, val_a, val_b in rows:
            diff = pct_diff(val_a, val_b)
            writer.writerow([metric, val_a, val_b, diff])

    logging.info(f'comparison_table.csv guardado: {out_path}')


# ---------------------------------------------------------------------------
# Evaluación por modo
# ---------------------------------------------------------------------------

def evaluate_mode(client: OpenSearch, start_iso: str, end_iso: str,
                  mode_label: str) -> dict:
    """
    Ejecuta la evaluación para un modo (hybrid o wazuh-only).
    Retorna dict con todas las métricas del modo.
    """
    # Cargar sent_timestamps.csv
    if not os.path.exists(TIMESTAMPS_CSV):
        logging.critical(f'sent_timestamps.csv no encontrado: {TIMESTAMPS_CSV}')
        return {}

    df_ts = pd.read_csv(TIMESTAMPS_CSV, dtype=str)
    logging.info(f'sent_timestamps.csv: {len(df_ts):,} filas')

    # Query OpenSearch con backoff por memoria
    logging.info(
        f'[{mode_label}] Consultando OpenSearch '
        f'[{start_iso} → {end_iso}]...'
    )
    all_hits = safe_evaluate_step(
        query_opensearch_alerts, client, start_iso, end_iso
    )
    logging.info(f'[{mode_label}] Hits en OpenSearch: {len(all_hits)}')

    # Alertas críticas (rule.id 100002)
    n_critical = count_critical_alerts(client, start_iso, end_iso)

    # Detección y MTTD
    det_metrics = compute_detection_metrics(df_ts, all_hits)
    det_metrics['alertas_criticas_nivel15'] = n_critical

    # CPU y RAM: promedio de muestras continuas (monitor_resources.py) durante
    # la ventana [start_iso, end_iso]. Si no hay muestras, fallback a una
    # única foto post-ejecución (docker stats --no-stream).
    cpu_avg, ram_avg, n_samples = aggregate_resource_samples(
        _parse_iso_utc(start_iso), _parse_iso_utc(end_iso)
    )
    if n_samples == 0:
        logging.warning(
            'Sin muestras en resource_samples.csv para esta ventana. '
            'Usando foto única de docker stats (menos representativa).'
        )
        docker_stats     = get_docker_stats()
        cpu_avg, ram_avg = aggregate_docker_stats(docker_stats)
    else:
        logging.info(f'CPU/RAM promediados sobre {n_samples} muestras continuas')
    det_metrics['cpu_avg_pct'] = cpu_avg
    det_metrics['ram_avg_mb']  = ram_avg

    logging.info(
        f'[{mode_label}] FPR={det_metrics["fpr"]:.4f} '
        f'FNR={det_metrics["fnr"]:.4f} '
        f'MTTD_mediana={det_metrics["mttd_mediana_s"]:.2f}s '
        f'Alertas={det_metrics["alertas_totales"]} '
        f'Criticas={n_critical} '
        f'FN={det_metrics["fn_count"]}'
    )
    return det_metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluación post-experimento — Framework Wazuh + XGBoost IIoT'
    )
    parser.add_argument(
        '--mode',
        choices=['hybrid', 'wazuh-only', 'both'],
        default='hybrid',
        help='Modo de evaluación (default: hybrid)',
    )
    parser.add_argument(
        '--start-time',
        default=None,
        help='Inicio ventana ISO 8601 UTC (ej: 2026-01-15T10:00:00Z). '
             'Default: 24h atrás.',
    )
    parser.add_argument(
        '--end-time',
        default=None,
        help='Fin ventana ISO 8601 UTC (ej: 2026-01-15T12:00:00Z). '
             'Default: ahora.',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Ventana temporal por defecto: últimas 24 horas
    now = datetime.datetime.utcnow()
    end_iso   = args.end_time   or (now.strftime('%Y-%m-%dT%H:%M:%SZ'))
    start_iso = args.start_time or (
        (now - datetime.timedelta(hours=24)).strftime('%Y-%m-%dT%H:%M:%SZ')
    )
    logging.info(
        f'Modo: {args.mode} | Ventana: {start_iso} → {end_iso}'
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Construir cliente OpenSearch
    client = build_opensearch_client()

    # ── Obtener token Wazuh (diagnóstico — no bloqueante) ─────────────────
    try:
        token = get_wazuh_token()
        logging.info('Wazuh API: token obtenido correctamente')
    except RuntimeError as e:
        logging.warning(f'Wazuh API no disponible: {e}. Continuando sin token.')

    # ── Cargar training_metrics.json (solo para hybrid/both) ──────────────
    training_metrics = None
    if args.mode in ('hybrid', 'both'):
        if os.path.exists(TRAINING_METRICS_JSON):
            with open(TRAINING_METRICS_JSON, encoding='utf-8') as f:
                training_metrics = json.load(f)
            logging.info('training_metrics.json cargado')
        else:
            logging.warning(
                f'training_metrics.json no encontrado: {TRAINING_METRICS_JSON}. '
                f'Columnas XGBoost serán N/A.'
            )

    # ── Evaluación por modo ───────────────────────────────────────────────
    metrics_a = None  # Modo A — Wazuh puro
    metrics_b = None  # Modo B — Híbrido

    if args.mode in ('wazuh-only', 'both'):
        metrics_a = evaluate_mode(client, start_iso, end_iso, 'MODO-A')

    if args.mode in ('hybrid', 'both'):
        metrics_b = evaluate_mode(client, start_iso, end_iso, 'MODO-B')

    # En modo hybrid/wazuh-only usamos el único conjunto calculado
    if args.mode == 'wazuh-only':
        metrics_a = metrics_a  # solo Modo A
        # training_metrics no aplica en wazuh-only
    elif args.mode == 'hybrid':
        metrics_b = metrics_b  # solo Modo B

    # ── Comparison table ──────────────────────────────────────────────────
    table_path = os.path.join(RESULTS_DIR, 'comparison_table.csv')
    write_comparison_table(metrics_a, metrics_b, table_path)

    # ── Gráficas ──────────────────────────────────────────────────────────
    mttd_a = metrics_a['mttd_values'] if metrics_a else []
    mttd_b = metrics_b['mttd_values'] if metrics_b else []

    # mttd_comparison.png — todos los modos
    plot_mttd_comparison(
        mttd_a, mttd_b, args.mode,
        os.path.join(RESULTS_DIR, 'mttd_comparison.png')
    )

    # roc_curve.png, confusion_matrix.png, shap_importance.png — hybrid/both
    if args.mode in ('hybrid', 'both') and training_metrics is not None:
        plot_roc_curve(
            training_metrics,
            os.path.join(RESULTS_DIR, 'roc_curve.png')
        )
        plot_confusion_matrix(
            training_metrics,
            os.path.join(RESULTS_DIR, 'confusion_matrix.png')
        )

    if args.mode in ('hybrid', 'both'):
        shap_ok  = os.path.exists(SHAP_IMPORTANCE_PKL)
        feat_ok  = os.path.exists(FEATURE_COLUMNS_PKL)
        if shap_ok and feat_ok:
            plot_shap_importance(
                SHAP_IMPORTANCE_PKL,
                FEATURE_COLUMNS_PKL,
                os.path.join(RESULTS_DIR, 'shap_importance.png'),
                top_n=15,
            )
        else:
            logging.warning(
                'shap_mean_importance.pkl o feature_columns.pkl no encontrado. '
                'shap_importance.png no generado.'
            )

    logging.info(
        f'Evaluación completada. Resultados en {RESULTS_DIR}/'
    )


if __name__ == '__main__':
    main()
