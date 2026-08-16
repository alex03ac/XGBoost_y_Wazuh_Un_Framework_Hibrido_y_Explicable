# Dockerfile — Servicio xgboost-xai
# Framework Wazuh + XGBoost IIoT
#
FROM python:3.12.9-slim-bookworm

# ── Dependencias del sistema ───────────────────────────────────────────────
# curl: requerido por el healthcheck de docker-compose.yml
#       (curl -f http://localhost:5000/health)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ── Directorio de trabajo ──────────────────────────────────────────────────
# Todos los volúmenes de docker-compose.yml (xgboost-xai) montan bajo /app
WORKDIR /app

# ── Dependencias Python ────────────────────────────────────────────────────
# Copiar primero para aprovechar la caché de capas de Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Código fuente ──────────────────────────────────────────────────────────
# Los modelos NO se copian — se montan como volumen :ro desde el host:
#   ./models:/app/models
# Copiar los modelos en la imagen violaría la separación de artefactos
# de entrenamiento y despliegue.
# config.py: BASE_DIR=/app dentro del contenedor -> MODELS_DIR=/app/models,
# de donde rules_engine.load_rules() lee rules_iiot.json por defecto.
COPY config.py .
COPY data_utils.py .
COPY rules_engine.py .
COPY app.py .

# app_rt.py: endpoints adicionales (stats/health en tiempo real, SHAP global)
# sobre app.py, servidos por gunicorn como app_rt:app.
COPY app_rt.py .

# ── Variables de entorno con valores por defecto (sobrescribibles desde
# docker-compose.yml) ───────────────────────────────────────────────────
ENV WAZUH_MANAGER_HOST=wazuh.manager \
    WAZUH_SYSLOG_PORT=1520 \
    MODEL_PATH=/app/models \
    PORT=5000 \
    LOG_LEVEL=INFO \
    BINARY_THRESHOLD=0.5 \
    OPENSEARCH_USER=admin \
    OPENSEARCH_PASS=admin
# ADVERTENCIA DE SEGURIDAD: las credenciales por defecto (admin/admin) deben
# cambiarse en producción mediante variables de entorno del host o secrets de
# Docker Compose. No hardcodear credenciales en producción.

# ── Puerto expuesto ────────────────────────────────────────────────────────
EXPOSE 5000

# ── Comando de inicio ──────────────────────────────────────────────────────
# NOTA: --preload carga la aplicación completa en el proceso master ANTES
# de hacer fork de los workers. Esto requiere que todas las variables
# globales inicializadas en app.py (modelos XGBoost, SHAP explainers,
# LabelEncoders, feature_columns) sean seguras para fork, es decir,
# objetos de solo lectura que no mantienen conexiones de red activas
# en el momento del fork.
# Con --workers 1 --threads 8 se usa un proceso único con 8 hilos,
# compatible con el límite de 1.5 vCPU definido en docker-compose.yml.
#
# NOTA: gunicorn NO es compatible con Windows nativo.
# Este CMD se ejecuta ÚNICAMENTE dentro del contenedor Docker.
# Para debug local en Windows usar: flask run con FLASK_ENV=development
#
# CMD usa app_rt:app (parche RT sobre app.py) con worker gthread: el worker
# gevent provoca un deadlock al invocar XGBoost/SHAP (librerías nativas con
# hilos OpenMP incompatibles con el monkey-patching de gevent). gthread es
# seguro con código nativo y soporta /stream/* (SSE) ocupando un hilo por
# conexión activa — suficiente para el panel de explicabilidad.
# -w 1 es OBLIGATORIO: el estado SSE (buffers, colas) vive en un solo proceso.
CMD ["gunicorn", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "1", \
     "--worker-class", "gthread", \
     "--threads", "8", \
     "--timeout", "120", \
     "--preload", \
     "app_rt:app"]
