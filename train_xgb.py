"""
train_xgb.py — Script de entrenamiento del framework Wazuh + XGBoost IIoT.

Entrena dos clasificadores XGBoost:
  1. Binario  : benigno (0) vs. ataque (1) — usa class3
  2. Multiclase: 9 tipos de ataque         — usa class2 (solo filas con y_binary==1)

Artefactos generados en ./models/:
  xgboost_binary.json, xgboost_multiclass.json,
  label_encoders.pkl, feature_columns.pkl,
  shap_mean_importance.pkl, training_metrics.json

RECOMENDACIÓN: Detener el stack Docker antes de ejecutar este script:
  docker compose down
El entrenamiento puede tardar 30-90 minutos en el hardware especificado
(Intel i5-4440, 24 GB DDR3).

Uso:
  python train_xgb.py

CORRECCIONES APLICADAS (anti data leakage):
  - train_test_split se realiza ANTES de cualquier transformación.
  - La media de imputación (fillna) se calcula solo sobre X_train y
    luego se aplica a X_test con transform(), no fit_transform().
  - fit_and_save_encoders() se ajusta solo sobre X_train y luego
    transforma X_test por separado.
  - Un único train_test_split sobre (X, y_binary, y_multiclass) garantiza
    alineación perfecta de índices entre los tres arrays.
  - SHAP usa muestreo estratificado para representar todas las clases.
"""

# NOTA: matplotlib.use('Agg') incluido como salvaguarda obligatoria.
# train_xgb.py no genera gráficas; eso es responsabilidad de evaluate.py.
import matplotlib
matplotlib.use('Agg')

import datetime
import hashlib
import json
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# CRÍTICO: importar de data_utils.py — NUNCA redefinir localmente
from data_utils import (
    BINARY_MAPPING,
    CATEGORICAL_COLS,
    CLASS1_INVERSE,
    CLASS1_MAPPING,
    fit_and_save_encoders,
    get_feature_columns,
    normalize_columns,
)

# metrics.py — ÚNICO módulo de métricas (v2)
import metrics as metrics_lib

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

CSV_PATH   = './data/X-IIoTID.csv'
MODELS_DIR = './models'

# Semilla y proporción de test usadas en split_dataset() y registradas en
# training_metrics.json por _build_metadata(). Deben coincidir con
# config.RANDOM_STATE / config.TEST_SIZE (usadas por preprocessing.split()
# en eval/evaluate_offline.py para reconstruir el mismo test split).
RANDOM_STATE = 42
TEST_SIZE    = 0.30

# ---------------------------------------------------------------------------
# Hiperparámetros XGBoost (binario y multiclase)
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


# ---------------------------------------------------------------------------
# Carga y preparación del CSV (sin transformar)
# ---------------------------------------------------------------------------

def load_raw():
    """
    Carga el CSV X-IIoTID, normaliza nombres de columnas y construye
    X crudo, y_binary y y_multiclass.
    NO aplica ninguna transformación (fillna, encoding) aquí.
    El split se hace ANTES de transformar para evitar data leakage.
    Retorna: X_raw (DataFrame sin imputar), y_binary, y_multiclass, feature_cols
    """
    logging.info('=' * 60)
    logging.info('RECOMENDACIÓN: ejecutar "docker compose down" antes de')
    logging.info('entrenar para liberar RAM/CPU.')
    logging.info('=' * 60)

    if not os.path.exists(CSV_PATH):
        logging.critical(f'Dataset no encontrado: {CSV_PATH}')
        logging.critical('Colocar X-IIoTID.csv en ./data/ antes de continuar.')
        sys.exit(1)

    logging.info(f'Cargando {CSV_PATH} ...')
    df = pd.read_csv(CSV_PATH, low_memory=False)
    logging.info(f'Cargado: {len(df):,} filas x {len(df.columns)} columnas')

    # PRIMER paso obligatorio tras pd.read_csv(): normaliza nombres de
    # columnas (espacios, mayúsculas) para que coincidan con data_utils.py
    df = normalize_columns(df)
    logging.info('normalize_columns() aplicado')

    # Verificar columnas de etiqueta obligatorias
    for col in ('class2', 'class3'):
        if col not in df.columns:
            logging.critical(
                f'Columna "{col}" no encontrada tras normalize_columns(). '
                f'Verificar integridad del CSV.'
            )
            sys.exit(1)

    # Lista de las 59 columnas de features (data_utils.get_feature_columns)
    feature_cols = get_feature_columns(df)
    if len(feature_cols) != 59:
        logging.warning(
            f'get_feature_columns() retornó {len(feature_cols)} columnas '
            f'(esperadas 59). Verificar el CSV.'
        )
    logging.info(f'Features: {len(feature_cols)} columnas')

    X_raw = df[feature_cols].copy()

    # FIX: preservar columnas categóricas como strings ANTES de coercionar
    # a numérico. pd.to_numeric(errors='coerce') convertiría 'tcp', 'http',
    # etc. a NaN, haciendo que fit_and_save_encoders() solo aprenda ['nan'].
    # Las categóricas se mantienen como object; solo las numéricas se fuerzan.
    numeric_cols = [c for c in X_raw.columns if c not in CATEGORICAL_COLS]
    X_raw[numeric_cols] = X_raw[numeric_cols].apply(
        pd.to_numeric, errors='coerce'
    )
    X_raw[numeric_cols] = X_raw[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )
    # Las categóricas se normalizan como string limpio para el encoder
    for col in CATEGORICAL_COLS:
        if col in X_raw.columns:
            X_raw[col] = X_raw[col].astype(str).str.strip()

    # Etiqueta binaria: class3 → {Normal:0, Attack:1}
    y_binary = df['class3'].map(BINARY_MAPPING)
    n_invalid_bin = int(y_binary.isna().sum())
    if n_invalid_bin > 0:
        logging.warning(
            f'{n_invalid_bin} filas con class3 no mapeado en BINARY_MAPPING.'
        )

    # Etiqueta multiclase: class2 → {0..8}
    y_multiclass = df['class2'].map(CLASS1_MAPPING)

    # Filtrar filas con NaN en y_multiclass (clase de ataque desconocida)
    valid_mask = (y_binary == 0) | ((y_binary == 1) & y_multiclass.notna())
    X_raw        = X_raw[valid_mask]
    y_binary     = y_binary[valid_mask].astype(int)
    y_multiclass = y_multiclass[valid_mask]

    # Reset de índice para garantizar alineación tras filtrado
    X_raw        = X_raw.reset_index(drop=True)
    y_binary     = y_binary.reset_index(drop=True)
    y_multiclass = y_multiclass.reset_index(drop=True)

    n_normal = int((y_binary == 0).sum())
    n_attack = int((y_binary == 1).sum())
    logging.info(
        f'Dataset filtrado: {len(X_raw):,} filas | '
        f'Normal: {n_normal:,} | Ataque: {n_attack:,}'
    )

    return X_raw, y_binary, y_multiclass, feature_cols


# ---------------------------------------------------------------------------
# División del dataset (DEBE ejecutarse ANTES de impute/encode)
# ---------------------------------------------------------------------------

def split_dataset(X_raw, y_binary, y_multiclass):
    """
    División estratificada 70/30 en un único train_test_split sobre los
    tres arrays simultáneamente para garantizar alineación perfecta de
    índices entre etiquetas binaria y multiclase.

    X_raw aún NO ha sido imputado ni codificado: las transformaciones
    se aplican después, solo sobre X_train, para evitar data leakage.
    """
    logging.info(f'Dividiendo dataset (test_size={TEST_SIZE}, stratify=y_binary)...')

    # Un solo split sobre los tres arrays: X, y_binary y y_multiclass.
    # Esto garantiza índices idénticos sin depender de que dos llamadas
    # independientes al RNG produzcan la misma partición.
    (X_train_raw, X_test_raw,
     y_train_bin, y_test_bin,
     y_train_multi, y_test_multi) = train_test_split(
        X_raw, y_binary, y_multiclass,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_binary
    )

    logging.info(
        f'Train: {len(X_train_raw):,} | Test: {len(X_test_raw):,}'
    )

    return (X_train_raw, X_test_raw,
            y_train_bin, y_test_bin,
            y_train_multi, y_test_multi)


# ---------------------------------------------------------------------------
# Imputación (fillna con media de X_train únicamente)
# ---------------------------------------------------------------------------

def impute_datasets(X_train_raw, X_test_raw):
    """
    Calcula la media de imputación SOLO sobre X_train y luego la aplica
    a X_test. Esto evita que el test set influya en la estadística de
    imputación (data leakage).

    Retorna: X_train imputado, X_test imputado
    """
    logging.info('Imputando NaN con media de X_train (sin tocar X_test)...')

    # FIX: calcular media SOLO sobre columnas numéricas — las categóricas
    # (Conn_state, Protocol, Service) son strings y no deben ser imputadas
    # con fillna de media numérica (produciría NaN o error silencioso).
    numeric_cols = [c for c in X_train_raw.columns if c not in CATEGORICAL_COLS]
    train_means  = X_train_raw[numeric_cols].mean()   # estadística SOLO de train

    X_train = X_train_raw.copy()
    X_test  = X_test_raw.copy()
    X_train[numeric_cols] = X_train_raw[numeric_cols].fillna(train_means)
    X_test[numeric_cols]  = X_test_raw[numeric_cols].fillna(train_means)  # misma media, NO recalcular

    # Persistir train_means: app.py debe imputar los NaN de inferencia
    # (p.ej. el placeholder '-' del dataset) con la MISMA media usada en
    # entrenamiento. Sin esto, app.py no tiene forma de replicar la
    # imputación y los flujos con '-' reciben un vector de features
    # distinto al de entrenamiento, degradando las métricas en vivo.
    os.makedirs(MODELS_DIR, exist_ok=True)
    means_path = os.path.join(MODELS_DIR, 'feature_means.pkl')
    joblib.dump(train_means, means_path)
    logging.info(f'feature_means.pkl guardado: {means_path}')

    logging.info('Imputación completada.')
    return X_train, X_test


# ---------------------------------------------------------------------------
# Guardar feature_columns.pkl y aplicar encoding
# ---------------------------------------------------------------------------

def save_feature_columns_and_encode(X_train, X_test, feature_cols):
    """
    ORDEN CRÍTICO:
      1. Guardar feature_columns.pkl ANTES de fit_and_save_encoders()
      2. fit_and_save_encoders() ajusta encoders SOLO sobre X_train
         y transforma X_test por separado

    FIX DE LEAKAGE: el encoder solo ve X_train durante el ajuste.
    X_test se transforma con los encoders ya fijados (no re-ajusta).

    app.py carga feature_columns.pkl para reconstruir el DataFrame
    en el orden correcto durante la inferencia.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Guardar feature_columns.pkl ANTES del encoding
    fc_path = os.path.join(MODELS_DIR, 'feature_columns.pkl')
    joblib.dump(feature_cols, fc_path)
    logging.info(
        f'feature_columns.pkl guardado: {fc_path} '
        f'({len(feature_cols)} features)'
    )

    # 2. Ajustar encoders sobre X_train y transformar X_train
    encoders = fit_and_save_encoders(X_train, CATEGORICAL_COLS, MODELS_DIR)
    logging.info(
        f'label_encoders.pkl guardado: {MODELS_DIR}/label_encoders.pkl | '
        f'Columnas: {CATEGORICAL_COLS}'
    )

    # 3. Aplicar los mismos encoders (ya ajustados) a X_test
    #    sin volver a ajustar — esto elimina el leakage del encoding.
    for col in CATEGORICAL_COLS:
        if col in X_test.columns and col in encoders:
            enc = encoders[col]
            # Valores desconocidos en test → clase -1 (o la última conocida)
            X_test[col] = X_test[col].map(
                lambda v, e=enc: e.transform([v])[0]
                if v in e.classes_ else -1
            )
    logging.info('Encoding aplicado a X_test con encoders de X_train.')

    return encoders


# ---------------------------------------------------------------------------
# Construir subconjuntos solo-ataque para multiclase
# ---------------------------------------------------------------------------

def build_attack_subsets(X_train, X_test,
                          y_train_bin, y_test_bin,
                          y_train_multi, y_test_multi):
    """
    Filtra los subconjuntos de train y test para el clasificador multiclase
    (solo filas etiquetadas como ataque en y_binary).
    """
    mask_attack_train = y_train_bin == 1
    mask_attack_test  = y_test_bin  == 1

    X_train_multi  = X_train[mask_attack_train]
    X_test_multi   = X_test[mask_attack_test]
    y_train_multi  = y_train_multi[mask_attack_train].astype(int)
    y_test_multi   = y_test_multi[mask_attack_test].astype(int)

    assert len(X_test_multi) > 0, \
        'ERROR: X_test_multi vacío. Verificar la división del dataset.'

    logging.info(
        f'Train-multi: {len(X_train_multi):,} | '
        f'Test-multi: {len(X_test_multi):,}'
    )

    return X_train_multi, X_test_multi, y_train_multi, y_test_multi


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

def train_models(X_train, y_train_bin, X_train_multi, y_train_multi):
    """
    Entrena modelo binario y multiclase.
    - Binario: sin sample_weight (clases aproximadamente balanceadas 50/50)
    - Multiclase: con sample_weight para compensar ratio máx/mín ≈ 308:1
    """
    # Pesos para compensar el severo desbalance en multiclase
    # (RDoS: 141.261 instancias vs Crypto Ransomware: 458 — ratio ≈ 308:1)
    sample_weights_train = compute_sample_weight(
        class_weight='balanced', y=y_train_multi
    )

    # ── Clasificador binario ──────────────────────────────────────────────
    logging.info('Entrenando clasificador BINARIO XGBoost...')
    t0 = time.time()
    model_binary = XGBClassifier(**PARAMS_BINARY)
    model_binary.fit(X_train, y_train_bin)
    logging.info(f'Binario completado en {time.time() - t0:.1f}s')

    # ── Clasificador multiclase ───────────────────────────────────────────
    logging.info('Entrenando clasificador MULTICLASE XGBoost (9 clases)...')
    t0 = time.time()
    model_multiclass = XGBClassifier(**PARAMS_MULTI)
    model_multiclass.fit(
        X_train_multi, y_train_multi,
        sample_weight=sample_weights_train
    )
    logging.info(f'Multiclase completado en {time.time() - t0:.1f}s')

    return model_binary, model_multiclass


# ---------------------------------------------------------------------------
# Guardar modelos
# ---------------------------------------------------------------------------

def save_models(model_binary, model_multiclass):
    """Guarda modelos en formato JSON con .save_model()."""
    path_bin   = os.path.join(MODELS_DIR, 'xgboost_binary.json')
    path_multi = os.path.join(MODELS_DIR, 'xgboost_multiclass.json')
    model_binary.save_model(path_bin)
    model_multiclass.save_model(path_multi)
    logging.info(f'Modelos guardados: {path_bin}')
    logging.info(f'                   {path_multi}')
    return path_bin, path_multi


# ---------------------------------------------------------------------------
# SHAP con muestreo estratificado
# ---------------------------------------------------------------------------

def compute_and_save_shap(model_binary, model_multiclass, X_test_multi,
                           y_test_multi):
    """
    Calcula shap_mean_importance.pkl usando muestreo estratificado
    sobre X_test_multi para que todas las clases de ataque estén
    representadas proporcionalmente.

    FIX: muestreo aleatorio simple reemplazado por muestreo estratificado.
    """
    logging.info('Inicializando SHAP TreeExplainer...')
    try:
        explainer_binary     = shap.TreeExplainer(model_binary)
        explainer_multiclass = shap.TreeExplainer(model_multiclass)
    except Exception as e:
        logging.critical(f'SHAP TreeExplainer falló al inicializar: {e}')
        return None, None

    n_shap_samples = min(500, len(X_test_multi))
    logging.info(
        f'Calculando SHAP sobre {n_shap_samples} muestras estratificadas '
        f'de X_test_multi...'
    )

    # Muestreo estratificado: proporcional a cada clase de ataque
    shap_idx = (
        pd.Series(y_test_multi.values, name='label')
        .groupby(y_test_multi.values)
        .apply(lambda g: g.sample(
            min(len(g), max(1, int(n_shap_samples * len(g) / len(y_test_multi)))),
            random_state=42
        ))
        .index.get_level_values(1)
        .tolist()
    )
    # Ajustar al total exacto si hay redondeo
    if len(shap_idx) > n_shap_samples:
        shap_idx = shap_idx[:n_shap_samples]

    X_shap = X_test_multi.iloc[shap_idx]

    shap_all = explainer_multiclass.shap_values(X_shap)

    # FIX: shap==0.46.0 devuelve, para multiclase, un ndarray con shape
    # (n_samples, n_features, n_classes) — NO (n_classes, n_samples,
    # n_features) como asumía la versión anterior. Promediar con
    # axis=(0, 1) colapsaba sobre samples+features y dejaba un array de
    # tamaño n_classes (9), emparejado incorrectamente con los primeros
    # 9 nombres de feature_columns. El promedio correcto de importancia
    # GLOBAL por feature es sobre samples y clases → axis=(0, 2), shape
    # resultante (n_features,).
    shap_arr = np.array(shap_all)
    n_features = X_shap.shape[1]
    if shap_arr.ndim == 3 and shap_arr.shape[1] == n_features:
        mean_importance = np.mean(np.abs(shap_arr), axis=(0, 2))
    elif shap_arr.ndim == 3 and shap_arr.shape[2] == n_features:
        mean_importance = np.mean(np.abs(shap_arr), axis=(0, 1))
    else:
        mean_importance = np.mean(np.abs(shap_arr), axis=0)

    shap_path = os.path.join(MODELS_DIR, 'shap_mean_importance.pkl')
    joblib.dump(mean_importance, shap_path)
    logging.info(
        f'shap_mean_importance.pkl guardado: shape={mean_importance.shape}'
    )

    return explainer_binary, explainer_multiclass


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def compute_metrics(model_binary, model_multiclass,
                    X_test, y_test_bin,
                    X_test_multi, y_test_multi):
    """
    Calcula todas las métricas (vía metrics.py, único módulo de fórmulas)
    y retorna un dict con el schema de training_metrics.json.
    """
    logging.info('Calculando métricas de evaluación...')

    # ── Binario ───────────────────────────────────────────────────────────
    y_pred_bin = model_binary.predict(X_test)
    prob_bin   = model_binary.predict_proba(X_test)[:, 1]
    bin_report = metrics_lib.binary_report(y_test_bin, y_pred_bin, prob_bin)

    metrics_out = {
        'binary': {
            'accuracy':         round(bin_report['accuracy'], 6),
            'precision_macro':  round(bin_report['precision_macro'], 6),
            'recall_macro':     round(bin_report['recall_macro'], 6),
            'f1_macro':         round(bin_report['f1_macro'], 6),
            'auc_roc':          round(bin_report['auc_roc'], 6),
            'fpr_binary':       round(bin_report['fpr'], 6),
            'confusion_matrix': bin_report['confusion_matrix'],
        }
    }

    # ── Multiclase ────────────────────────────────────────────────────────
    y_pred_multi = model_multiclass.predict(X_test_multi)

    # Orden de clases por id (0..8) — mismo orden que CLASS1_MAPPING/CLASS1_INVERSE
    class_names  = [CLASS1_INVERSE[i] for i in range(9)]
    multi_report = metrics_lib.multiclass_report(y_test_multi, y_pred_multi, class_names)

    metrics_out['multiclass'] = {
        'accuracy':         round(multi_report['accuracy'], 6),
        'precision_macro':  round(multi_report['precision_macro'], 6),
        'recall_macro':     round(multi_report['recall_macro'], 6),
        'f1_macro':         round(multi_report['f1_macro'], 6),
        'f1_per_class':     multi_report['f1_per_class'],
        'confusion_matrix': multi_report['confusion_matrix'],
    }

    return metrics_out


# ---------------------------------------------------------------------------
# Metadata de reproducibilidad
# ---------------------------------------------------------------------------

def _build_metadata(feature_cols: list) -> dict:
    """
    Metadata embebida en training_metrics.json (clave 'metadata') para poder
    rastrear con qué dataset y entorno se generaron los artefactos de
    ./models/. No es consumida por app.py/app_rt.py.
    """
    sha256 = hashlib.sha256()
    with open(CSV_PATH, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            sha256.update(chunk)

    return {
        'timestamp_utc':  datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S') + 'Z',
        'dataset_path':   CSV_PATH,
        'dataset_sha256': sha256.hexdigest(),
        'n_features':     len(feature_cols),
        'random_state':   RANDOM_STATE,
        'test_size':      TEST_SIZE,
        'library_versions': {
            'python':  sys.version.split()[0],
            'xgboost': xgboost.__version__,
            'sklearn': sklearn.__version__,
            'pandas':  pd.__version__,
            'numpy':   np.__version__,
            'shap':    shap.__version__,
        },
    }


# ---------------------------------------------------------------------------
# Guardar training_metrics.json
# ---------------------------------------------------------------------------

def save_metrics(metrics):
    """Serializa y guarda training_metrics.json."""
    path = os.path.join(MODELS_DIR, 'training_metrics.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logging.info(f'training_metrics.json guardado: {path}')
    return path


# ---------------------------------------------------------------------------
# Resumen de resultados
# ---------------------------------------------------------------------------

def print_summary(metrics, path_bin, path_multi):
    """
    Imprime un resumen legible de las métricas binarias y multiclase
    junto con las rutas de los modelos guardados.
    """
    b = metrics['binary']
    m = metrics['multiclass']

    print()
    print(
        f"[BINARIO]    "
        f"accuracy={b['accuracy']:.4f}  "
        f"f1={b['f1_macro']:.4f}  "
        f"auc={b['auc_roc']:.4f}  "
        f"fpr={b['fpr_binary']:.6f}  "
        f"→ {path_bin}"
    )
    print(
        f"[MULTICLASE] "
        f"accuracy={m['accuracy']:.4f}  "
        f"f1={m['f1_macro']:.4f}  "
        f"→ {path_multi}"
    )
    print()
    print('[F1 POR CLASE]')
    for cls_name, f1_val in m['f1_per_class'].items():
        print(f"  {cls_name:<25}  f1={f1_val:.4f}")
    print()


# ---------------------------------------------------------------------------
# Punto de entrada principal
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    t_global = time.time()
    logging.info('=== INICIO DEL ENTRENAMIENTO ===')

    # ── PIPELINE CORRECTO (sin data leakage) ─────────────────────────────
    #
    #  1. Cargar CSV y preparar datos crudos (sin transformar)
    #  2. split train/test  ← punto de corte: todo lo que sigue usa
    #                          solo X_train para ajustar parámetros
    #  3. Imputar NaN con media de X_train; aplicar a X_test
    #  4. Ajustar encoders sobre X_train; transformar X_test por separado
    #  5. Construir subconjuntos solo-ataque
    #  6. Entrenar modelos
    #  7. Guardar modelos
    #  8. SHAP con muestreo estratificado
    #  9. Métricas de evaluación
    # 10. Guardar métricas y mostrar resumen
    # ─────────────────────────────────────────────────────────────────────

    # 1. Carga de datos crudos (solo parsing y filtrado — sin transformar)
    X_raw, y_binary, y_multiclass, feature_cols = load_raw()

    # 2. División estratificada 70/30 ANTES de cualquier transformación
    (X_train_raw, X_test_raw,
     y_train_bin, y_test_bin,
     y_train_multi, y_test_multi) = split_dataset(X_raw, y_binary, y_multiclass)

    # 3. Imputación con media calculada solo sobre X_train
    X_train, X_test = impute_datasets(X_train_raw, X_test_raw)

    # 4. Encoding ajustado sobre X_train, aplicado a X_test
    #    También guarda feature_columns.pkl y label_encoders.pkl
    save_feature_columns_and_encode(X_train, X_test, feature_cols)

    # 5. Subconjuntos solo-ataque para el clasificador multiclase
    (X_train_multi, X_test_multi,
     y_train_multi, y_test_multi) = build_attack_subsets(
        X_train, X_test,
        y_train_bin, y_test_bin,
        y_train_multi, y_test_multi
    )

    # 6. Entrenamiento de ambos modelos
    model_binary, model_multiclass = train_models(
        X_train, y_train_bin,
        X_train_multi, y_train_multi
    )

    # 7. Persistencia de modelos
    path_bin, path_multi = save_models(model_binary, model_multiclass)

    # 8. SHAP con muestreo estratificado
    compute_and_save_shap(
        model_binary, model_multiclass,
        X_test_multi, y_test_multi
    )

    # 9. Métricas de evaluación
    metrics = compute_metrics(
        model_binary, model_multiclass,
        X_test, y_test_bin,
        X_test_multi, y_test_multi
    )
    metrics['metadata'] = _build_metadata(feature_cols)

    # 10. Persistencia de métricas y resumen en consola
    save_metrics(metrics)
    print_summary(metrics, path_bin, path_multi)

    elapsed = time.time() - t_global
    logging.info(
        f'=== ENTRENAMIENTO COMPLETADO en '
        f'{elapsed/60:.1f} min ({elapsed:.0f}s) ==='
    )
