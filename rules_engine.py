"""
rules_engine.py — motor de reglas IIoT estáticas (nivel fuerte del híbrido
regla ∨ ML).

Carga `models/rules_iiot.json` (generado por derive_rules.py, derivado de
X_train) y evalúa cada regla sobre el dict de features CRUDO recibido en
POST /predict (antes de apply_encoders — las reglas usan los mismos nombres
y valores que envía iiot_simulator.py).

API:
  evaluate_rules(features) -> (is_attack: bool, fired_rules: list[str])
  fuse(xgb_attack, rule_attack) -> final_attack   (OR; punto de extensión)
"""

import json
import logging

import pandas as pd

import config


def load_rules(path: str = None) -> list:
    """Carga la lista de reglas desde `path` (default: config.RULES_IIOT_PATH).

    Si el archivo no existe (p.ej. aún no se ejecutó derive_rules.py),
    retorna [] — evaluate_rules() se degrada a "ninguna regla dispara",
    sin romper la fusión (el híbrido cae a XGBoost-solo).
    """
    path = config.RULES_IIOT_PATH if path is None else path
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        return data.get('rules', [])
    except FileNotFoundError:
        logging.warning(
            f'rules_engine: {path} no encontrado. evaluate_rules() no '
            f'disparará ninguna regla hasta ejecutar derive_rules.py.'
        )
        return []


# Cargadas una vez al importar el módulo (mismo patrón que app.py con los
# artefactos de models/).
RULES = load_rules()


def _rule_fires(rule: dict, features: dict) -> bool:
    value = features.get(rule['feature'])
    if value is None:
        return False

    operator = rule['operator']
    if operator == 'in':
        return str(value) in rule['values']

    try:
        value = float(value)
    except (TypeError, ValueError):
        return False

    if operator == '>=':
        return value >= rule['threshold']
    if operator == '<=':
        return value <= rule['threshold']

    raise ValueError(f'Operador de regla desconocido: {operator!r}')


def evaluate_rules(features: dict, rules: list = None) -> tuple:
    """
    Evalúa todas las reglas (OR) sobre `features` (dict crudo, sin codificar).

    Retorna (is_attack, fired_rules): is_attack es True si alguna regla
    dispara; fired_rules es la lista de nombres de las reglas disparadas
    (vacía si ninguna).
    """
    rules = RULES if rules is None else rules
    fired = [rule['name'] for rule in rules if _rule_fires(rule, features)]
    return (len(fired) > 0, fired)


def fuse(xgb_attack: bool, rule_attack: bool, xgb_prob: float = 0.0) -> bool:
    """Fusión inteligente regla ∨ ML con confirmación probabilística.

    Lógica:
      - Si XGBoost supera BINARY_THRESHOLD → alerta (confianza alta del modelo).
      - Si solo la regla dispara → alerta únicamente si XGBoost también asigna
        al flujo una probabilidad >= RULE_CONFIRMATION_THRESHOLD: evita que
        reglas de bajo volumen conviertan en FP los handshakes o keep-alives
        que el modelo clasifica con seguridad como tráfico benigno.

    El parámetro xgb_prob permite ajustar la sensibilidad por entorno mediante
    la variable de entorno RULE_CONFIRMATION_THRESHOLD sin reentrenar el modelo.
    """
    import config as _cfg
    if xgb_attack:
        return True
    if rule_attack and xgb_prob >= _cfg.RULE_CONFIRMATION_THRESHOLD:
        return True
    return False


def evaluate_rules_vectorized(X: pd.DataFrame, rules: list = None) -> pd.Series:
    """
    Versión vectorizada de evaluate_rules() para un DataFrame completo
    (X_test crudo) — usada por derive_rules.py (sanity check) y
    eval/evaluate_offline.py (componente "Wazuh-only" del versus).

    Misma semántica de operadores que _rule_fires(); valores no numéricos
    o features ausentes nunca disparan.
    """
    rules = RULES if rules is None else rules
    fires = pd.Series(False, index=X.index)

    for rule in rules:
        if rule['feature'] not in X.columns:
            continue

        operator = rule['operator']
        if operator == 'in':
            cond = X[rule['feature']].astype(str).isin(rule['values'])
        elif operator == '>=':
            cond = pd.to_numeric(X[rule['feature']], errors='coerce') >= rule['threshold']
        elif operator == '<=':
            cond = pd.to_numeric(X[rule['feature']], errors='coerce') <= rule['threshold']
        else:
            raise ValueError(f'Operador de regla desconocido: {operator!r}')

        fires |= cond.fillna(False)

    return fires
