"""
preprocessing.py — Preprocesamiento compartido del framework Wazuh + XGBoost-xAI
(IIoT) v2: split, imputación y encoding, con estrategia de unknowns unificada y
manejo explícito de columnas booleanas.

Funciones puras (operan sobre DataFrames/Series ya cargados; sin I/O). La usan
derive_rules.py, eval/evaluate_offline.py y make_live_sample.py para reconstruir
el test split held-out con la misma semilla y proporción que train_xgb.py (que
mantiene su propia copia equivalente de esta lógica, ver comentario junto a su
llamada a train_test_split).

Orden de uso recomendado (idéntico al de train_xgb.py, sin data leakage):
  1. coerce_numeric(X_raw)      — fuerza a numérico, preserva categóricas como str
  2. coerce_booleans(X_raw)     — ANTES de (1) si se aplica el pipeline completo;
                                   mapea columnas True/False/TRUE/FALSE/'-' a {0,1,NaN}
                                   (rescata `anomaly_alert`)
  3. split(X, y_binary, y_multiclass)            — split estratificado 70/30
  4. fit_impute_means(X_train) / apply_impute(X, means) — media de X_train
  5. fit_encoders(X_train) / encode(X, encoders) — LabelEncoder + "<UNK>" para
                                   categorías no vistas en entrenamiento
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config


# ---------------------------------------------------------------------------
# Paso 1 — Coerción numérica (preserva columnas categóricas como string)
# ---------------------------------------------------------------------------

def coerce_numeric(X: pd.DataFrame, categorical_cols=None) -> pd.DataFrame:
    """
    Fuerza a numérico (pd.to_numeric, errors='coerce') todas las columnas
    salvo `categorical_cols`, reemplaza +-inf por NaN, y normaliza las
    categóricas como string limpio (apto para LabelEncoder).
    """
    categorical_cols = (config.CATEGORICAL_COLS if categorical_cols is None
                         else categorical_cols)
    X = X.copy()

    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    X[numeric_cols] = X[numeric_cols].apply(pd.to_numeric, errors='coerce')
    X[numeric_cols] = X[numeric_cols].replace([np.inf, -np.inf], np.nan)

    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].astype(str).str.strip()

    return X


# ---------------------------------------------------------------------------
# Paso 2 — Columnas booleanas (rescata `anomaly_alert`)
# ---------------------------------------------------------------------------

def coerce_booleans(X: pd.DataFrame, boolean_cols=None) -> pd.DataFrame:
    """
    Mapea columnas booleanas representadas como bool, número o texto
    ('True'/'False'/'TRUE'/'FALSE'/'1'/'0', case-insensitive) a {0.0, 1.0}.
    Cualquier otro valor (p.ej. el placeholder '-' de `anomaly_alert`,
    154 filas) se mapea a NaN, quedando imputable como el resto de columnas
    numéricas.

    Sin este paso, `anomaly_alert` contiene 'TRUE'/'FALSE'/'-' y
    `pd.to_numeric(errors='coerce')` la coercionaría ÍNTEGRAMENTE a NaN,
    dejándola como feature inerte. El resto de columnas de `BOOLEAN_COLS` ya
    eran inferidas como bool por pandas y no se ven afectadas (operación
    idempotente).
    """
    boolean_cols = config.BOOLEAN_COLS if boolean_cols is None else boolean_cols
    X = X.copy()

    truthy = {'true', '1', '1.0'}
    falsy  = {'false', '0', '0.0'}

    for col in boolean_cols:
        if col not in X.columns:
            continue
        series = X[col]

        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            X[col] = series.astype(float)
            continue

        normalized = series.astype(str).str.strip().str.lower()
        mapped = pd.Series(np.nan, index=series.index, dtype=float)
        mapped[normalized.isin(truthy)] = 1.0
        mapped[normalized.isin(falsy)] = 0.0
        X[col] = mapped

    return X


# ---------------------------------------------------------------------------
# Paso 3 — Split estratificado (idéntico al de train_xgb.py, semilla de config)
# ---------------------------------------------------------------------------

def split(X: pd.DataFrame, y_binary: pd.Series, y_multiclass: pd.Series,
          test_size=None, random_state=None):
    """
    Split estratificado 70/30 sobre (X, y_binary, y_multiclass) en una sola
    llamada a train_test_split, garantizando índices alineados entre las dos
    etiquetas. Reproduce exactamente el split de train_xgb.py: misma semilla,
    proporción y orden de columnas, por lo que el test set resultante coincide
    fila a fila con el usado para calcular training_metrics.json
    (tests/test_metrics.py lo verifica).

    DEBE ejecutarse ANTES de fit_impute_means / fit_encoders (evita leakage).
    """
    test_size    = config.TEST_SIZE if test_size is None else test_size
    random_state = config.RANDOM_STATE if random_state is None else random_state

    return train_test_split(
        X, y_binary, y_multiclass,
        test_size=test_size, random_state=random_state, stratify=y_binary,
    )


# ---------------------------------------------------------------------------
# Paso 4 — Imputación (media de X_train, aplicada también a X_test/inferencia)
# ---------------------------------------------------------------------------

def fit_impute_means(X_train: pd.DataFrame, categorical_cols=None) -> pd.Series:
    """Calcula la media de imputación SOLO sobre las columnas numéricas de X_train."""
    categorical_cols = (config.CATEGORICAL_COLS if categorical_cols is None
                         else categorical_cols)
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
    return X_train[numeric_cols].mean()


def apply_impute(X: pd.DataFrame, means: pd.Series) -> pd.DataFrame:
    """Rellena NaN en `X` con las medias de `means` (de X_train) — sin recalcular."""
    X = X.copy()
    cols = [c for c in means.index if c in X.columns]
    X[cols] = X[cols].fillna(means[cols])
    return X


# ---------------------------------------------------------------------------
# Paso 5 — Encoding categórico con categoría "<UNK>" unificada
# ---------------------------------------------------------------------------

def fit_encoders(X_train: pd.DataFrame, categorical_cols=None) -> dict:
    """
    Ajusta un LabelEncoder por columna categórica sobre X_train, añadiendo
    `config.UNKNOWN_CATEGORY` ("<UNK>") al vocabulario de clases conocidas.

    Al incluir "<UNK>" en el fit, su índice queda fijo y es el MISMO en
    `encode()` tanto para test como para inferencia — sin esto, cada lugar
    tendría que inventar su propio índice para valores no vistos (p.ej. -1
    en test vs. `classes_[0]` en inferencia), dando resultados inconsistentes.
    """
    categorical_cols = (config.CATEGORICAL_COLS if categorical_cols is None
                         else categorical_cols)
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        values = pd.concat([
            X_train[col].astype(str),
            pd.Series([config.UNKNOWN_CATEGORY]),
        ], ignore_index=True)
        le.fit(values)
        encoders[col] = le
    return encoders


def encode(X: pd.DataFrame, encoders: dict, categorical_cols=None) -> pd.DataFrame:
    """
    Aplica encoders ya ajustados (fit_encoders). Cualquier valor no visto en
    entrenamiento se mapea a `config.UNKNOWN_CATEGORY` antes de transform(),
    obteniendo el mismo índice que en entrenamiento — idéntico en test y en
    inferencia.
    """
    categorical_cols = (config.CATEGORICAL_COLS if categorical_cols is None
                         else categorical_cols)
    X = X.copy()
    for col in categorical_cols:
        le = encoders[col]
        known  = set(le.classes_)
        values = X[col].astype(str)
        values = values.where(values.isin(known), config.UNKNOWN_CATEGORY)
        X[col] = le.transform(values)
    return X
