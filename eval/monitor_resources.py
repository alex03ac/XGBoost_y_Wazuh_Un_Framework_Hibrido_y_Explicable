"""
monitor_resources.py — Muestreo continuo de CPU/RAM del stack durante una corrida
del simulador IIoT.

Corre en paralelo a iiot_simulator.py. Cada INTERVAL_SECONDS toma una foto de
`docker stats --no-stream` para los contenedores del stack y la agrega a
./logs/resource_samples.csv (timestamp_iso, container, cpu_pct, ram_mb).

evaluate.py promedia estas muestras (filtradas por ventana de tiempo) para
reportar CPU_avg_pct / RAM_avg_mb representativos de la carga real, en vez
de una única foto post-ejecución.

Uso:
  python3 monitor_resources.py [--interval 2]
  Detener con Ctrl+C.
"""

import argparse
import csv
import datetime
import os
import subprocess
import time

LOGS_DIR = './logs'
SAMPLES_CSV = os.path.join(LOGS_DIR, 'resource_samples.csv')

CONTAINERS = ['xgboost-xai', 'wazuh.manager', 'wazuh.dashboard', 'wazuh.indexer']


def parse_mem(mem_str: str) -> float:
    used_part = mem_str.split('/')[0].strip()
    if 'GiB' in used_part:
        return float(used_part.replace('GiB', '').strip()) * 1024
    if 'MiB' in used_part:
        return float(used_part.replace('MiB', '').strip())
    if 'kB' in used_part:
        return float(used_part.replace('kB', '').strip()) / 1024
    return 0.0


def sample_once() -> list:
    result = subprocess.run(
        ['docker', 'stats', '--no-stream', '--format',
         '{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}'] + CONTAINERS,
        capture_output=True, text=True, timeout=30
    )
    ts = datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    rows = []
    for line in result.stdout.strip().splitlines():
        parts = line.split('\t')
        if len(parts) < 3:
            continue
        name = parts[0].strip()
        try:
            cpu_pct = float(parts[1].strip().replace('%', ''))
        except ValueError:
            cpu_pct = 0.0
        try:
            ram_mb = parse_mem(parts[2].strip())
        except (ValueError, IndexError):
            ram_mb = 0.0
        rows.append([ts, name, cpu_pct, ram_mb])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=float, default=2.0,
                         help='Segundos entre muestras (default: 2)')
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    new_file = not os.path.exists(SAMPLES_CSV)
    f = open(SAMPLES_CSV, 'a', newline='', encoding='utf-8')
    writer = csv.writer(f)
    if new_file:
        writer.writerow(['timestamp_iso', 'container', 'cpu_pct', 'ram_mb'])

    print(f'Muestreando cada {args.interval}s -> {SAMPLES_CSV} (Ctrl+C para detener)')
    try:
        while True:
            for row in sample_once():
                writer.writerow(row)
            f.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        print(f'\nresource_samples.csv cerrado: {SAMPLES_CSV}')


if __name__ == '__main__':
    main()
