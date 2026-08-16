"""
data_utils.py — Módulo compartido del framework Wazuh + XGBoost IIoT.

Fuente de verdad para:
  - Normalización de nombres de columnas (normalize_columns)
  - Mapeos de clases (CLASS1_MAPPING, CLASS1_INVERSE, BINARY_MAPPING)
  - Columnas categóricas (CATEGORICAL_COLS)
  - Encoding de variables categóricas (fit_and_save_encoders, apply_encoders)
  - Selección de features (get_feature_columns)

CRÍTICO: Las funciones y constantes definidas aquí deben IMPORTARSE en
train_xgb.py, app.py e iiot_simulator.py. NUNCA redefinirlas localmente
en ningún otro archivo del proyecto.

Contenido exacto (no más, no menos):
  normalize_columns, CLASS1_MAPPING, CLASS1_INVERSE, BINARY_MAPPING,
  CATEGORICAL_COLS, fit_and_save_encoders, apply_encoders, get_feature_columns
"""

import re
import os
import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib


# ---------------------------------------------------------------------------
# Normalización de nombres de columnas
# ---------------------------------------------------------------------------

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normaliza nombres de columnas del CSV X-IIoTID.
    Reemplaza caracteres no-alfanuméricos por "_" y elimina "_"
    duplicados.
    Debe ser el PRIMER paso tras pd.read_csv().
    """
    df.columns = [re.sub(r'[^a-zA-Z0-9_]', '_', col) for col in
                  df.columns]
    df.columns = [re.sub(r'_+', '_', col).strip('_') for col in
                  df.columns]
    return df


# ---------------------------------------------------------------------------
# Mapeos de clases — fuente de verdad para ambos clasificadores
# ---------------------------------------------------------------------------

# Clasificador multiclase (class2): 9 tipos de ataque
# Estos índices son el contrato con xgboost_multiclass.json — no modificar
# sin reentrenar (CLASS1_INVERSE se usa para decodificar attack_category)
CLASS1_MAPPING = {
    'Reconnaissance':    0,
    'Weaponization':     1,
    'Exploitation':      2,
    'Lateral _movement':  3,
    'C&C': 4,
    'Exfiltration':      5,
    'Tampering':         6,
    'crypto-ransomware': 7,
    'RDOS':              8,
}

CLASS1_INVERSE = {v: k for k, v in CLASS1_MAPPING.items()}

# Clasificador binario (class3): Normal=0, Attack=1
BINARY_MAPPING = {'Normal': 0, 'Attack': 1}


# ---------------------------------------------------------------------------
# Columnas categóricas — punto único de referencia
# ---------------------------------------------------------------------------

# CRÍTICO: estas columnas forman parte de las 59 features del modelo.
# Son codificadas con LabelEncoder pero NO excluidas del modelo.
#
# Responsabilidad de encoding (punto único de aplicación):
#   train_xgb.py  : aplica fit_and_save_encoders() durante el entrenamiento.
#   app.py        : es el ÚNICO responsable de aplicar apply_encoders() sobre
#                   datos recibidos en /predict antes de la inferencia.
#   iiot_simulator: envía categóricas en forma ORIGINAL (strings).
#                   NO aplica encoders. Solo aplica normalize_columns()
#                   al cargar el CSV.
#
# ADVERTENCIA: Si iiot_simulator aplica apply_encoders(), las columnas
# categóricas se codificarán dos veces → predicciones incorrectas sin
# error visible. Bug crítico de doble encoding.
CATEGORICAL_COLS = ['Conn_state', 'Protocol', 'Service']


# ---------------------------------------------------------------------------
# Encoding de variables categóricas
# ---------------------------------------------------------------------------

def fit_and_save_encoders(df: pd.DataFrame,
                          categorical_cols: list,
                          models_dir: str = './models') -> dict:
    """Ajusta LabelEncoders sobre el conjunto de entrenamiento y los guarda."""
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(encoders, os.path.join(models_dir, 'label_encoders.pkl'))
    return encoders


def apply_encoders(df: pd.DataFrame,
                   encoders: dict,
                   categorical_cols: list) -> pd.DataFrame:
    """
    Aplica LabelEncoders ya ajustados a nuevas filas.
    Para valores desconocidos: usa la clase más frecuente (índice 0)
    y emite logging.warning con el valor no visto.
    """
    for col in categorical_cols:
        le = encoders[col]
        known = set(le.classes_)

        def encode_val(x, col=col, le=le, known=known):
            s = str(x)
            if s not in known:
                logging.warning(
                    f"Valor desconocido '{s}' en columna '{col}'. "
                    f"Usando '{le.classes_[0]}' como fallback."
                )
                return le.classes_[0]
            return s

        df[col] = df[col].astype(str).apply(encode_val)
        df[col] = le.transform(df[col])
    return df


# ---------------------------------------------------------------------------
# Selección de features
# ---------------------------------------------------------------------------

def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Retorna la lista ordenada de columnas de features.
    Excluye: Date, Timestamp, Scr_IP, Des_IP (identificadores)
             class1, class2, class3 (etiquetas)
             OSSEC_alert, OSSEC_alert_level (veredicto del baseline
             Wazuh-only; incluirlas como feature del modelo XGBoost
             contaminaría la comparación "Wazuh-only vs. híbrido" con
             el propio veredicto del baseline)
    Total esperado: 68 columnas totales − 9 excluidas = 59 features.
    Conn_state, Protocol, Service SÍ están incluidas (se codifican,
    no se excluyen).
    """
    exclude = {
        'Date', 'Timestamp', 'Scr_IP', 'Des_IP',
        'class1', 'class2', 'class3',
        'OSSEC_alert', 'OSSEC_alert_level',
    }
    return [col for col in df.columns if col not in exclude]
