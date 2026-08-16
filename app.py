"""
app.py — API Flask del servicio xgboost-xai.

Expone dos endpoints:
  POST /predict  — Inferencia binaria + multiclase + SHAP + syslog TCP a Wazuh
  GET  /health   — Health check para Docker (HTTP 200 / 503)

Flujo de inferencia (híbrido XGBoost + correlación temporal Wazuh):
  1. Clasificador binario XGBoost → prob_binary
  2. Si prob_binary >= BINARY_THRESHOLD → ataque: multiclase + SHAP + syslog
  3. Si prob_binary ∈ [SUSPECT_THRESHOLD, BINARY_THRESHOLD) → sospechoso:
     reenviar a Wazuh (regla 100003); la regla 100004 detecta patrones
     persistentes (C&C, Lateral movement, Exfiltración, Reconnaissance)
     cuando la misma IP origina ≥5 eventos sospechosos en 1 hora.
  4. Si prob_binary < SUSPECT_THRESHOLD → benigno confirmado.

PROHIBICIONES activas en este archivo:
  ⛔ NO implementar: respuesta activa, reentrenamiento online, TLS en syslog,
     autenticación en /predict, uso de GPU.
  ⛔ NO duplicar lógica de data_utils.py.
  ⛔ NO redefinir: apply_encoders, CLASS1_INVERSE, CATEGORICAL_COLS.
"""

# NOTA: matplotlib.use('Agg') antes de cualquier import matplotlib.pyplot.
# Necesario en entornos sin display (contenedor Docker sin X11).
import matplotlib
matplotlib.use('Agg')

import datetime
import logging
import os
import socket

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, jsonify, request
from opensearchpy import OpenSearch
from xgboost import XGBClassifier

# CRÍTICO: importar de data_utils.py — NUNCA redefinir localmente
from data_utils import (
    apply_encoders,
    CATEGORICAL_COLS,
    CLASS1_INVERSE,
)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Variables de entorno
# ---------------------------------------------------------------------------

# Umbral de clasificación binaria
BINARY_THRESHOLD  = float(os.environ.get('BINARY_THRESHOLD',  '0.5'))
# Flujos con prob en [SUSPECT_THRESHOLD, BINARY_THRESHOLD) → evento sospechoso
# a Wazuh para correlación temporal C&C (regla 100004)
SUSPECT_THRESHOLD = float(os.environ.get('SUSPECT_THRESHOLD', '0.30'))

# Umbral para alerta crítica (regla Wazuh 100002, nivel 15).
# El modelo binario nunca supera prob≈0.811 en el test set completo (techo
# real del clasificador), por lo que 0.95 es inalcanzable. 0.80 corresponde
# al tramo de máxima confianza alcanzable (precisión empírica ≈99.98%).
CRITICAL_THRESHOLD = float(os.environ.get('CRITICAL_THRESHOLD', '0.80'))

MODEL_PATH = os.environ.get('MODEL_PATH', '/app/models')
LOG_LEVEL  = os.environ.get('LOG_LEVEL',  'INFO')

# Configurar nivel de log
_log_level_int = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
logging.basicConfig(
    level=_log_level_int,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
app.logger.setLevel(_log_level_int)

app.logger.info(f'BINARY_THRESHOLD={BINARY_THRESHOLD}')
app.logger.info(f'SUSPECT_THRESHOLD={SUSPECT_THRESHOLD}')
app.logger.info(f'CRITICAL_THRESHOLD={CRITICAL_THRESHOLD}')
app.logger.info(f'MODEL_PATH={MODEL_PATH}')

# ---------------------------------------------------------------------------
# Cliente OpenSearch — indexación de SHAP para el panel de explicabilidad
# nativo del Wazuh Dashboard (índice xgboost-shap-*). Best-effort: nunca debe
# romper /predict si el indexer no está disponible.
# ---------------------------------------------------------------------------

OPENSEARCH_HOST = os.environ.get('OPENSEARCH_HOST', 'wazuh.indexer')
OPENSEARCH_PORT = int(os.environ.get('OPENSEARCH_PORT', 9200))
OPENSEARCH_USER = os.environ.get('OPENSEARCH_USER', 'admin')
OPENSEARCH_PASS = os.environ.get('OPENSEARCH_PASS', 'admin')

opensearch_client = OpenSearch(
    hosts=[{'host': OPENSEARCH_HOST, 'port': OPENSEARCH_PORT}],
    http_auth=(OPENSEARCH_USER, OPENSEARCH_PASS),
    use_ssl=True,
    verify_certs=False,
    ssl_show_warn=False,
)

# ---------------------------------------------------------------------------
# Syslog TCP — envío de alertas al Wazuh Manager
# ---------------------------------------------------------------------------

# fmt: off
import socket, datetime, os  # noqa: E401,F811
WAZUH_MANAGER_HOST = os.environ.get('WAZUH_MANAGER_HOST',
                                    'wazuh.manager')
WAZUH_SYSLOG_PORT  = int(os.environ.get('WAZUH_SYSLOG_PORT', 1520))
SYSLOG_PREFIX      = '<13>'


def _syslog_timestamp() -> str:
    """Genera timestamp RFC 3164 con día sin cero a la izquierda."""
    now = datetime.datetime.utcnow()
    try:
        return now.strftime('%b %-d %H:%M:%S')  # %-d: sin cero padding (Linux)
    except ValueError:
        return now.strftime('%b ') + str(now.day).rjust(2) + \
               now.strftime(' %H:%M:%S')


def send_syslog_tcp(payload_dict: dict, max_retries: int = 2) -> bool:
    import json
    json_str = json.dumps(payload_dict, ensure_ascii=False)
    tag      = 'xgboost-xai'
    message  = (f"{SYSLOG_PREFIX}{_syslog_timestamp()} "
                f"{tag} {tag}: {json_str}\n")
    encoded  = message.encode('utf-8')
    for attempt in range(max_retries + 1):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(5)
                s.connect((WAZUH_MANAGER_HOST, WAZUH_SYSLOG_PORT))
                s.sendall(encoded)
                return True
        except Exception as e:
            app.logger.warning(
                f'Syslog TCP intento {attempt+1} fallido: {e}')
    return False
# fmt: on

# ---------------------------------------------------------------------------
# Generación de texto SHAP para la alerta de Wazuh
# ---------------------------------------------------------------------------


def generate_shap_text(shap_values, feature_names, top_n=3):
    pairs = sorted(zip(feature_names, shap_values),
                   key=lambda x: abs(x[1]), reverse=True)
    top   = pairs[:top_n]
    items = [f'{name} (impacto={val:+.2f})' for name, val in top]
    nivel = 'CRÍTICA' if abs(top[0][1]) > 0.5 else 'MODERADA'
    return f'Alerta {nivel}. Características decisivas: {", ".join(items)}.'


# ---------------------------------------------------------------------------
# Variables globales — modelos y artefactos
# ---------------------------------------------------------------------------

MODELS_LOADED      : bool             = False
model_binary       : XGBClassifier    = None   # type: ignore[assignment]
model_multiclass   : XGBClassifier    = None   # type: ignore[assignment]
feature_columns    : list             = []
label_encoders     : dict             = {}
feature_means      : "pd.Series"      = None   # type: ignore[assignment]
feature_means_dict : dict             = {}
numeric_cols       : list             = []
explainer_binary   : shap.TreeExplainer = None  # type: ignore[assignment]
explainer_multiclass: shap.TreeExplainer = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Carga de modelos al iniciar el módulo
# ---------------------------------------------------------------------------

def _load_models() -> None:
    """
    Carga todos los artefactos al arrancar.
    Si alguno falta → MODELS_LOADED = False → HTTP 503 en /predict y /health.
    Con gunicorn --preload, este código corre en el proceso master antes del
    fork de workers; los objetos son read-only → seguros para fork.
    """
    global MODELS_LOADED, model_binary, model_multiclass
    global feature_columns, label_encoders, feature_means, feature_means_dict, numeric_cols
    global explainer_binary, explainer_multiclass

    required_artifacts = {
        'xgboost_binary.json':    'modelo binario',
        'xgboost_multiclass.json':'modelo multiclase',
        'feature_columns.pkl':    'columnas de features',
        'label_encoders.pkl':     'encoders categóricos',
        'feature_means.pkl':      'medias de imputación (train)',
    }

    # Verificar existencia de todos los artefactos
    missing = []
    for fname, desc in required_artifacts.items():
        path = os.path.join(MODEL_PATH, fname)
        if not os.path.exists(path):
            app.logger.critical(f'Artefacto faltante: {path} ({desc})')
            missing.append(fname)

    if missing:
        app.logger.critical(
            f'MODELS_LOADED=False — artefactos faltantes: {missing}. '
            f'Ejecutar train_xgb.py primero.'
        )
        MODELS_LOADED = False
        return

    # Cargar feature_columns.pkl
    feature_columns = joblib.load(
        os.path.join(MODEL_PATH, 'feature_columns.pkl')
    )
    app.logger.info(
        f'feature_columns.pkl cargado: {len(feature_columns)} features'
    )

    # Verificar que CATEGORICAL_COLS (data_utils.py) estén en
    # feature_columns.pkl, ya que apply_encoders() depende de ello
    missing_cats = [c for c in CATEGORICAL_COLS if c not in feature_columns]
    if missing_cats:
        app.logger.critical(
            f'CATEGORICAL_COLS {missing_cats} no presentes en '
            f'feature_columns.pkl. MODELS_LOADED=False.'
        )
        MODELS_LOADED = False
        return
    app.logger.info(
        f'Validación CATEGORICAL_COLS OK: {CATEGORICAL_COLS} '
        f'presentes en feature_columns.pkl'
    )

    # Cargar label_encoders.pkl
    label_encoders = joblib.load(
        os.path.join(MODEL_PATH, 'label_encoders.pkl')
    )
    app.logger.info('label_encoders.pkl cargado')

    # Cargar feature_means.pkl — medias de X_train para imputar NaN
    # (p.ej. el placeholder '-' del dataset) igual que en entrenamiento.
    feature_means = joblib.load(
        os.path.join(MODEL_PATH, 'feature_means.pkl')
    )
    numeric_cols = [c for c in feature_columns if c not in CATEGORICAL_COLS]
    feature_means_dict = feature_means.to_dict()
    app.logger.info(
        f'feature_means.pkl cargado: {len(feature_means)} columnas numéricas'
    )

    # Cargar modelos XGBoost
    model_binary = XGBClassifier()
    model_binary.load_model(os.path.join(MODEL_PATH, 'xgboost_binary.json'))
    app.logger.info('xgboost_binary.json cargado')

    model_multiclass = XGBClassifier()
    model_multiclass.load_model(
        os.path.join(MODEL_PATH, 'xgboost_multiclass.json')
    )
    app.logger.info('xgboost_multiclass.json cargado')

    # Inicializar SHAP TreeExplainers (uno por modelo)
    try:
        explainer_binary      = shap.TreeExplainer(model_binary)
        explainer_multiclass  = shap.TreeExplainer(model_multiclass)
        app.logger.info('SHAP TreeExplainers inicializados')
    except Exception as e:
        app.logger.critical(f'SHAP TreeExplainer falló al inicializar: {e}')
        MODELS_LOADED = False
        return

    MODELS_LOADED = True
    app.logger.info(
        f'MODELS_LOADED=True | BINARY_THRESHOLD={BINARY_THRESHOLD}'
    )


# Ejecutar carga al importar el módulo (compatible con gunicorn --preload)
_load_models()


# ---------------------------------------------------------------------------
# Helper SHAP para inferencia en tiempo real
# ---------------------------------------------------------------------------

def _compute_shap_array(df_encoded: pd.DataFrame,
                         predicted_class_id: int):
    """
    Calcula el array 1D de SHAP values (multiclase, clase predicha) para
    una instancia. Maneja las distintas formas de retorno de SHAP según
    la versión instalada.
    Retorna np.ndarray o None si SHAP falla.
    """
    try:
        # Manejo defensivo: la forma de retorno de shap_values varía según
        # la versión de la librería SHAP instalada:
        #   - SHAP < 0.40: devuelve lista de arrays, cada uno shape (n_samples, n_features)
        #     → shap_values_multi[predicted_class_id][0]
        #   - SHAP >= 0.40: puede devolver array 3D shape (n_classes, n_samples, n_features)
        #     o array 2D shape (n_samples, n_features) para una sola clase
        #   FIX: detectar el shape real antes de indexar para evitar
        #   "index X is out of bounds for axis 0 with size 1"
        shap_values_multi = explainer_multiclass.shap_values(df_encoded)

        if isinstance(shap_values_multi, list):
            # Lista por clase: shap_values_multi[class_id] → (n_samples, n_features)
            if predicted_class_id < len(shap_values_multi):
                return shap_values_multi[predicted_class_id][0]
            # Fallback: usar clase 0 si el índice está fuera de rango
            app.logger.warning(
                f'SHAP multiclase: predicted_class_id={predicted_class_id} '
                f'fuera de rango (len={len(shap_values_multi)}). Usando clase 0.'
            )
            return shap_values_multi[0][0]

        arr = np.array(shap_values_multi)
        if arr.ndim == 3:
            n_features = len(feature_columns)
            n_classes  = len(CLASS1_INVERSE)

            if arr.shape[1] == n_features and arr.shape[2] == n_classes:
                # shape (n_samples, n_features, n_classes) — SHAP 0.43+ multiclase
                if predicted_class_id < arr.shape[2]:
                    return arr[0, :, predicted_class_id]
                app.logger.warning(
                    f'SHAP 3D (n,f,c): predicted_class_id={predicted_class_id} '
                    f'fuera de rango (shape={arr.shape}). Usando clase 0.'
                )
                return arr[0, :, 0]

            # shape (n_classes, n_samples, n_features) — formato antiguo
            if predicted_class_id < arr.shape[0]:
                return arr[predicted_class_id, 0, :]
            app.logger.warning(
                f'SHAP 3D (c,n,f): predicted_class_id={predicted_class_id} '
                f'fuera de rango (shape={arr.shape}). Usando clase 0.'
            )
            return arr[0, 0, :]

        # array 2D (n_samples, n_features) — modelo de una sola clase
        return arr[0]

    except Exception as e:
        app.logger.warning(f'SHAP falló para esta instancia: {e}')
        return None


def _compute_shap_text(shap_1d) -> str:
    """Genera el texto de explicación SHAP, o mensaje de fallback si shap_1d es None."""
    if shap_1d is None:
        return 'Explicación SHAP no disponible.'
    return generate_shap_text(shap_1d, feature_columns)


def _index_shap_to_opensearch(flow_id: str,
                               attack_category: str,
                               attack_category_id: int,
                               probability_binary: float,
                               probability_multiclass: float,
                               shap_1d,
                               top_n: int = 15) -> None:
    """
    Indexa los top-N valores SHAP (uno por documento) en xgboost-shap-*
    para el panel de explicabilidad nativo del Wazuh Dashboard.
    Best-effort: errores se loguean pero nunca rompen /predict.
    """
    try:
        pairs = sorted(
            zip(feature_columns, shap_1d.tolist()),
            key=lambda x: abs(x[1]), reverse=True
        )[:top_n]

        index_name = 'xgboost-shap-' + datetime.datetime.utcnow().strftime('%Y.%m.%d')
        timestamp   = datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z'

        bulk_body = []
        for rank, (name, value) in enumerate(pairs, start=1):
            bulk_body.append({'index': {'_index': index_name}})
            bulk_body.append({
                'timestamp':              timestamp,
                'flow_id':                flow_id,
                'attack_category':        attack_category,
                'attack_category_id':     attack_category_id,
                'probability_binary':     probability_binary,
                'probability_multiclass': probability_multiclass,
                'feature_name':           name,
                'shap_value':             round(float(value), 6),
                'shap_value_abs':         round(abs(float(value)), 6),
                'rank':                   rank,
            })

        opensearch_client.bulk(body=bulk_body)
    except Exception as e:
        app.logger.warning(f'Indexación SHAP en OpenSearch falló (flow={flow_id}): {e}')


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint de inferencia.

    Request:  {"flow_id": str, "features": {<59 columnas>: valor}}
    Response: 'benign' → {flow_id, prediction, probability_binary,
                           detected_by, fired_rules}
              'attack' → además attack_category(_id), probability_multiclass,
                         shap_explanation, processed_timestamp, severity

    Flujo:
      1. Validar modelos cargados
      2. Parsear JSON
      3. Reconstruir DataFrame en orden de feature_columns (NUNCA hardcodeado)
      4. apply_encoders() — app.py es el ÚNICO responsable de esto
      5. Predicción binaria con BINARY_THRESHOLD
      6. Si ataque: multiclase + SHAP + syslog TCP
      7. Si sospechoso [SUSPECT_THRESHOLD, BINARY_THRESHOLD): syslog a Wazuh
      8. Si benigno: log DEBUG, sin syslog
    """
    if not MODELS_LOADED:
        return jsonify({'error': 'Modelos no disponibles. '
                        'Verificar artefactos en MODEL_PATH.'}), 503

    # ── Parseo del request ────────────────────────────────────────────────
    data = request.get_json(force=True, silent=True)
    if data is None:
        return jsonify({'error': 'Body JSON inválido o ausente'}), 400

    flow_id  = data.get('flow_id', '')
    features = data.get('features')
    src_ip   = data.get('src_ip', '')   # metadato opcional para correlación Wazuh

    if not isinstance(features, dict) or not features:
        return jsonify({'error': 'Campo "features" ausente o inválido'}), 422

    # ── Reconstrucción del DataFrame en orden de feature_columns ──────────
    # CRÍTICO: iterar sobre feature_columns — NUNCA usar nombres hardcodeados
    # Imputación inline: iiot_simulator.py envía null para valores no
    # parseables (p.ej. el placeholder '-' del dataset). Se reemplazan por
    # la MISMA media de X_train usada en train_xgb.py (feature_means.pkl)
    # para que el vector de features en inferencia sea consistente con el
    # de entrenamiento. Se hace aquí (dict lookup) y no con
    # DataFrame.fillna() posterior porque fillna sobre un DataFrame de 1
    # fila añade ~30ms/request por el alineamiento de índices.
    try:
        row_data = []
        for col in feature_columns:
            val = features.get(col)
            if col not in CATEGORICAL_COLS and val is None:
                val = feature_means_dict[col]
            row_data.append(val)
        df_input = pd.DataFrame([row_data], columns=feature_columns)
    except Exception as e:
        app.logger.error(f'Error reconstruyendo DataFrame (flow={flow_id}): {e}')
        return jsonify({'error': f'Error en features: {str(e)}'}), 422

    # ── apply_encoders() — app.py es el ÚNICO responsable de codificar ───
    # iiot_simulator.py envía categóricas como strings originales sin codificar
    try:
        df_encoded = apply_encoders(
            df_input.copy(), label_encoders, CATEGORICAL_COLS
        )
    except Exception as e:
        app.logger.error(f'Error en apply_encoders (flow={flow_id}): {e}')
        return jsonify({'error': f'Error en encoding: {str(e)}'}), 500

    # ── Predicción binaria ────────────────────────────────────────────────
    prob_binary_arr = model_binary.predict_proba(df_encoded)[0]
    prob_binary     = float(prob_binary_arr[1])  # probabilidad de ataque

    # ── Decisión binaria ─────────────────────────────────────────────────
    final_attack = prob_binary >= BINARY_THRESHOLD
    detected_by  = ['xgboost'] if final_attack else []

    if not final_attack:
        # ── Evento sospechoso — correlación temporal C&C vía Wazuh ──────────
        # Flujos en [SUSPECT_THRESHOLD, BINARY_THRESHOLD) no generan alerta
        # inmediata pero se reenvían a Wazuh (regla 100003, nivel 5) para que
        # la regla de frecuencia 100004 detecte beaconing C&C cuando la misma
        # IP origina N eventos sospechosos dentro de una ventana temporal.
        if prob_binary >= SUSPECT_THRESHOLD:
            # Multiclase + SHAP para flujos sospechosos.
            sus_prob_multi_arr    = model_multiclass.predict_proba(df_encoded)[0]
            sus_class_id          = int(np.argmax(sus_prob_multi_arr))
            sus_category          = CLASS1_INVERSE[sus_class_id]
            sus_shap_1d           = _compute_shap_array(df_encoded, sus_class_id)
            sus_shap_text         = _compute_shap_text(sus_shap_1d) if sus_shap_1d is not None else ''
            sus_prob_multi        = float(sus_prob_multi_arr[sus_class_id])

            suspicious_payload = {
                'flow_id':                flow_id,
                'event_type':             'suspicious',
                'prediction':             'suspicious',
                'probability_binary':     str(round(float(prob_binary), 6)),
                'attack_category':        sus_category,
                'attack_category_id':     sus_class_id,
                'probability_multiclass': str(round(sus_prob_multi, 6)),
                'shap_explanation':       sus_shap_text,
                'src_ip':                 src_ip,
            }
            send_syslog_tcp(suspicious_payload)
            if sus_shap_1d is not None:
                _index_shap_to_opensearch(
                    flow_id, sus_category, sus_class_id,
                    round(float(prob_binary), 6), round(sus_prob_multi, 6),
                    sus_shap_1d,
                )
            app.logger.info(
                f'[SOSPECHOSO] flow_id={flow_id} src_ip={src_ip} '
                f'prob_binary={prob_binary:.6f} suspected_cat={sus_category} '
                f'→ Wazuh correlación C&C'
            )

        app.logger.debug(
            f'[BENIGNO] flow_id={flow_id} '
            f'prob_binary={prob_binary:.6f} < {BINARY_THRESHOLD}'
        )
        return jsonify({
            'flow_id':            flow_id,
            'prediction':         'benign',
            'probability_binary': str(round(float(prob_binary), 6)),
            'detected_by':        detected_by,
        })

    # ── Ataque — predicción multiclase + SHAP + syslog ────────────────────
    prob_multi_arr    = model_multiclass.predict_proba(df_encoded)[0]
    predicted_class_id = int(np.argmax(prob_multi_arr))
    prob_multiclass   = float(prob_multi_arr[predicted_class_id])
    attack_category   = CLASS1_INVERSE[predicted_class_id]

    shap_1d   = _compute_shap_array(df_encoded, predicted_class_id)
    shap_text = _compute_shap_text(shap_1d)

    # Timestamp ISO 8601 UTC del momento de inferencia
    processed_timestamp = (
        datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z'
    )

    # ── Construcción del response ─────────────────────────────────────────
    # probability_binary y probability_multiclass como str(round(float(...), 6))
    # Requerido para indexación keyword en OpenSearch y funcionamiento PCRE2
    response_payload = {
        'flow_id':               flow_id,
        'prediction':            'attack',
        'attack_category':       attack_category,
        'attack_category_id':    predicted_class_id,
        'probability_binary':    str(round(float(prob_binary), 6)),
        'probability_multiclass': str(round(float(prob_multiclass), 6)),
        'severity':              'critical' if prob_binary >= CRITICAL_THRESHOLD else 'normal',
        'shap_explanation':      shap_text,
        'processed_timestamp':   processed_timestamp,
        'detected_by':           detected_by,
    }

    # ── Indexación SHAP en OpenSearch (panel de explicabilidad) ───────────
    if shap_1d is not None:
        _index_shap_to_opensearch(
            flow_id, attack_category, predicted_class_id,
            round(prob_binary, 6), round(prob_multiclass, 6), shap_1d
        )

    # ── Envío syslog TCP a Wazuh Manager (un único mensaje; la regla 100002
    # se dispara como hijo de 100001 cuando severity == "critical") ────────
    sent = send_syslog_tcp(response_payload)
    if not sent:
        app.logger.error(
            f'[SYSLOG FALLIDO] flow_id={flow_id} '
            f'→ {WAZUH_MANAGER_HOST}:{WAZUH_SYSLOG_PORT}'
        )

    app.logger.info(
        f'[ATAQUE] flow_id={flow_id} '
        f'category={attack_category} '
        f'prob_bin={prob_binary:.6f} '
        f'prob_multi={prob_multiclass:.6f} '
        f'severity={response_payload["severity"]} '
        f'detected_by={detected_by} '
        f'fired_rules={response_payload.get("fired_rules",[])} '
        f'syslog_sent={sent}'
    )

    return jsonify(response_payload)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.route('/health', methods=['GET'])
def health():
    """
    Health check para Docker (sección healthcheck de docker-compose.yml).
    HTTP 200 si MODELS_LOADED=True, HTTP 503 si no.
    """
    if MODELS_LOADED:
        return jsonify({
            'status':            'ok',
            'models_loaded':     True,
            'binary_threshold':  BINARY_THRESHOLD,
            'feature_count':     len(feature_columns),
        }), 200
    return jsonify({
        'status':        'unavailable',
        'models_loaded': False,
        'reason':        'Artefactos de modelo no cargados. '
                         'Verificar MODEL_PATH y ejecutar train_xgb.py.',
    }), 503
