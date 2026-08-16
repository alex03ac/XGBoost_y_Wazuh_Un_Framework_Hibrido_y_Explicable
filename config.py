"""
config.py — Configuración centralizada del framework Wazuh + XGBoost-xAI (IIoT) v2.

Única fuente de verdad para rutas, semillas, umbrales, hiperparámetros XGBoost,
columnas de preprocesamiento y parámetros de despliegue (Wazuh/OpenSearch).

Principio de diseño: nada hardcodeado en los scripts — todo override por
variable de entorno.

Importado por: train_xgb.py, app.py, app_rt.py, evaluate.py,
preprocessing.py, metrics.py, rules_engine.py, eval/evaluate_offline.py, etc.
"""

import os

# ---------------------------------------------------------------------------
# Rutas base
# ---------------------------------------------------------------------------

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'data')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
LOGS_DIR    = os.path.join(BASE_DIR, 'logs')

CSV_PATH = os.environ.get('CSV_PATH', os.path.join(DATA_DIR, 'X-IIoTID.csv'))

# Artefactos de modelo (rutas en el host, p.ej. para train_xgb.py / evaluate*.py)
MODEL_BINARY_PATH     = os.path.join(MODELS_DIR, 'xgboost_binary.json')
MODEL_MULTICLASS_PATH = os.path.join(MODELS_DIR, 'xgboost_multiclass.json')
FEATURE_COLUMNS_PATH  = os.path.join(MODELS_DIR, 'feature_columns.pkl')
LABEL_ENCODERS_PATH   = os.path.join(MODELS_DIR, 'label_encoders.pkl')
FEATURE_MEANS_PATH    = os.path.join(MODELS_DIR, 'feature_means.pkl')
SHAP_IMPORTANCE_PATH  = os.path.join(MODELS_DIR, 'shap_mean_importance.pkl')
TRAINING_METRICS_PATH = os.path.join(MODELS_DIR, 'training_metrics.json')
RULES_IIOT_PATH       = os.path.join(MODELS_DIR, 'rules_iiot.json')

# Ruta de artefactos DENTRO del contenedor xgboost-xai (montado :ro) — usada
# por app.py / app_rt.py. Independiente de MODELS_DIR (ruta en el host).
MODEL_PATH = os.environ.get('MODEL_PATH', '/app/models')

# ---------------------------------------------------------------------------
# Reproducibilidad — semilla y split
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE    = 0.30

# ---------------------------------------------------------------------------
# Umbrales de clasificación (override por entorno en despliegue)
# ---------------------------------------------------------------------------

# Un flujo es "attack" si predict_proba[1] >= BINARY_THRESHOLD.
BINARY_THRESHOLD = float(os.environ.get('BINARY_THRESHOLD', '0.5'))

# Umbral de alerta crítica (regla Wazuh 100002, nivel 15). El modelo binario
# no supera prob≈0.811 en el test set (techo empírico del clasificador).
CRITICAL_THRESHOLD = float(os.environ.get('CRITICAL_THRESHOLD', '0.80'))

# ---------------------------------------------------------------------------
# Hiperparámetros XGBoost (copiados literalmente de train_xgb.py — no alterar
# sin reentrenar y documentar el cambio)
# ---------------------------------------------------------------------------

PARAMS_BINARY = {
    'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.01,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'eval_metric': 'logloss',
    'n_jobs': 3, 'random_state': RANDOM_STATE, 'tree_method': 'hist',
}

PARAMS_MULTI = {
    **PARAMS_BINARY,
    'objective': 'multi:softprob', 'num_class': 9, 'eval_metric': 'mlogloss',
}

# Nº de muestras estratificadas usadas para SHAP global (shap_mean_importance.pkl)
N_SHAP_SAMPLES = 500

# ---------------------------------------------------------------------------
# Preprocesamiento — columnas y estrategia de valores desconocidos
# ---------------------------------------------------------------------------

# Columnas categóricas codificadas con LabelEncoder (re-exportadas desde
# data_utils.py — NUNCA redefinir el valor en otro módulo).
from data_utils import CATEGORICAL_COLS  # noqa: E402

# Columnas booleanas del dataset X-IIoTID representadas como texto
# ('True'/'False'/'TRUE'/'FALSE') que pandas no siempre infiere como bool.
# `anomaly_alert` además contiene el placeholder '-' (154 filas), lo que
# rompe la inferencia automática de pandas y la coercionaría a NaN íntegra.
# preprocessing.py mapea estas columnas explícitamente a {0, 1, NaN}.
BOOLEAN_COLS = [
    'is_syn_only', 'Is_SYN_ACK', 'is_pure_ack', 'is_with_payload',
    'FIN_or_RST', 'Bad_checksum', 'is_SYN_with_RST', 'anomaly_alert',
]

# Categoría reservada para valores no vistos en entrenamiento, con índice
# propio idéntico en train e inferencia (evita que test e inferencia asignen
# índices distintos a los valores desconocidos).
UNKNOWN_CATEGORY = '<UNK>'

# ---------------------------------------------------------------------------
# Despliegue — Wazuh Manager (syslog TCP) y OpenSearch
# ---------------------------------------------------------------------------

WAZUH_MANAGER_HOST = os.environ.get('WAZUH_MANAGER_HOST', 'wazuh.manager')
WAZUH_SYSLOG_PORT  = int(os.environ.get('WAZUH_SYSLOG_PORT', 1520))

# Defaults para el servicio xgboost-xai (red Docker interna). Scripts en el
# host (evaluate.py) deben pasar OPENSEARCH_HOST=localhost por entorno.
OPENSEARCH_HOST = os.environ.get('OPENSEARCH_HOST', 'wazuh.indexer')
OPENSEARCH_PORT = int(os.environ.get('OPENSEARCH_PORT', 9200))
OPENSEARCH_USER = os.environ.get('OPENSEARCH_USER', 'admin')
OPENSEARCH_PASS = os.environ.get('OPENSEARCH_PASS', 'admin')

LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

# ---------------------------------------------------------------------------
# Evaluación en vivo — control de falsas alarmas (evaluate.py)
# ---------------------------------------------------------------------------

FPR_THRESHOLD   = 0.05  # alerta si FPR > 5% dentro de la ventana
FPR_WINDOW_SECS = 60

# ---------------------------------------------------------------------------
# Reglas IIoT ("nivel fuerte" del híbrido regla ∨ ML)
# ---------------------------------------------------------------------------

# Features candidatas para derive_rules.py: un decision stump tipo OneR
# (umbral + dirección, o subconjunto de categorías) por feature, derivado
# de X_train.
RULE_CANDIDATE_FEATURES = [
    'byte_rate', 'paket_rate', 'total_packet',
    'Login_attempt', 'is_syn_only', 'Conn_state',
]

# Una regla candidata solo se persiste en rules_iiot.json si, sobre X_train,
# alcanza precision >= RULES_MIN_PRECISION (evita que la fusión OR con el
# XGBoost dispare el FPR) con recall >= RULES_MIN_RECALL (evita reglas sin
# señal real) y soporte mínimo RULES_MIN_SUPPORT_FRAC * len(X_train).
RULES_MIN_PRECISION   = 0.85
RULES_MIN_RECALL      = 0.01
RULES_MIN_SUPPORT_FRAC = 0.001

# Umbral de sospecha para correlación temporal vía Wazuh: flujos con
# prob_binary en [SUSPECT_THRESHOLD, BINARY_THRESHOLD) se reenvían al
# Wazuh Manager como eventos "sospechosos" de nivel bajo (regla 100003).
# La regla 100004 de Wazuh detecta C&C beaconing cuando la misma IP origina
# N de estos eventos en una ventana de tiempo, sin modificar el clasificador.
SUSPECT_THRESHOLD = float(
    os.environ.get('SUSPECT_THRESHOLD', '0.33')
)

# Mínimo de eventos sospechosos de la misma IP en una ventana de 1 h
# necesarios para activar la regla de correlación temporal Wazuh 100004.
TEMPORAL_FREQ_MIN = int(os.environ.get('TEMPORAL_FREQ_MIN', '10'))
