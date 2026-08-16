"""
calibrate.py — Recalibra los umbrales del motor de reglas IIoT para un nuevo
entorno de despliegue sin reentrenar los clasificadores XGBoost.

Protocolo de uso (modo pasivo, 72 h recomendadas):
  1. Desplegar el contenedor en modo de monitorización pasiva (sin alertas).
  2. Capturar tráfico representativo en un CSV con las mismas columnas que
     X-IIoTID (o un subconjunto que incluya las features de las reglas).
  3. Ejecutar:  python calibrate.py --traffic nuevo_entorno.csv
  4. El script actualiza models/rules_iiot.json con los nuevos umbrales y
     guarda una copia de respaldo (rules_iiot.json.bak).
  5. Reiniciar el microservicio para que rules_engine.py cargue el JSON nuevo.

El modelo XGBoost NO se toca: solo cambian los umbrales de las reglas
derivadas, que ahora se calculan como el mismo percentil sobre la distribución
local del nuevo entorno en lugar de la distribución de X-IIoTID.

Dependencias: numpy, pandas (ya presentes en requirements.txt).
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


# ---------------------------------------------------------------------------
# Carga y validación
# ---------------------------------------------------------------------------

def load_rules(path: Path) -> dict:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    rules = data.get('rules', [])
    numeric_rules = [r for r in rules if r.get('operator') in ('>=', '<=')]
    if not numeric_rules:
        raise ValueError('No se encontraron reglas numéricas en el JSON.')
    missing_pct = [r['name'] for r in numeric_rules if 'percentile_level' not in r]
    if missing_pct:
        raise ValueError(
            f'Las siguientes reglas no tienen percentile_level (regenerar con '
            f'derive_rules.py): {missing_pct}'
        )
    return data


def load_traffic(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    logging.info(f'Tráfico cargado: {len(df):,} filas, {df.shape[1]} columnas.')
    return df


# ---------------------------------------------------------------------------
# Recalibración
# ---------------------------------------------------------------------------

def recalibrate(data: dict, traffic: pd.DataFrame, source_label: str = 'stream') -> dict:
    """
    Para cada regla numérica en `data['rules']`, recalcula el umbral como
    np.percentile(traffic[feature], percentile_level).

    Si la feature no existe en el CSV de tráfico, se conserva el umbral
    original y se emite una advertencia.
    """
    updated_rules = []
    for rule in data['rules']:
        if rule.get('operator') not in ('>=', '<='):
            updated_rules.append(rule)
            continue

        feature = rule['feature']
        pct_level = rule['percentile_level']

        if feature not in traffic.columns:
            logging.warning(
                f'  [{rule["name"]}] Feature "{feature}" no encontrada en el '
                f'CSV de tráfico — umbral original conservado ({rule["threshold"]}).'
            )
            updated_rules.append(rule)
            continue

        col = pd.to_numeric(traffic[feature], errors='coerce').dropna()
        if len(col) < 100:
            logging.warning(
                f'  [{rule["name"]}] Muestra insuficiente ({len(col)} filas) '
                f'para calcular percentil — umbral original conservado.'
            )
            updated_rules.append(rule)
            continue

        new_threshold = float(np.percentile(col, pct_level))
        old_threshold = rule['threshold']

        logging.info(
            f'  [{rule["name"]}] p{pct_level:.1f}: '
            f'{old_threshold:.4f} → {new_threshold:.4f}'
        )

        rule = dict(rule)
        rule['threshold'] = round(new_threshold, 6)
        rule['calibrated_from'] = source_label
        updated_rules.append(rule)

    data = dict(data)
    data['rules'] = updated_rules
    data['calibration_note'] = (
        'Umbrales recalibrados sobre tráfico local. '
        'percentile_level preservado para futuras recalibraciones.'
    )
    return data


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Recalibra umbrales de reglas IIoT para un nuevo entorno.'
    )
    parser.add_argument(
        '--traffic', required=True,
        help='CSV con tráfico representativo del nuevo entorno (columnas IIoT).'
    )
    parser.add_argument(
        '--rules', default=config.RULES_IIOT_PATH,
        help=f'JSON de reglas a actualizar (default: {config.RULES_IIOT_PATH}).'
    )
    parser.add_argument(
        '--out', default=None,
        help='Ruta de salida (default: sobreescribe --rules con backup .bak).'
    )
    args = parser.parse_args()

    rules_path = Path(args.rules)
    traffic_path = Path(args.traffic)
    out_path = Path(args.out) if args.out else rules_path

    # Carga
    data    = load_rules(rules_path)
    traffic = load_traffic(traffic_path)

    # Backup antes de modificar
    if out_path == rules_path:
        bak = rules_path.with_suffix('.json.bak')
        shutil.copy2(rules_path, bak)
        logging.info(f'Backup guardado en {bak}')

    # Recalibración
    logging.info('Recalibrando umbrales...')
    updated = recalibrate(data, traffic, source_label=str(traffic_path))

    # Persistencia
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)
    logging.info(f'Reglas actualizadas guardadas en {out_path}')

    # Resumen
    n_rules = len(updated['rules'])
    n_numeric = sum(1 for r in updated['rules'] if r.get('operator') in ('>=', '<='))
    logging.info(f'Total reglas: {n_rules} ({n_numeric} numéricas recalibradas).')


if __name__ == '__main__':
    main()
