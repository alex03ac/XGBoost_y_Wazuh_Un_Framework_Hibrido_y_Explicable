# Wazuh + XGBoost: Framework Híbrido Explicable para Detección de Amenazas en IIoT

Repositorio de acompañamiento del artículo:

> **Wazuh + XGBoost: Un Framework Híbrido Explicable para la Detección de Amenazas en Infraestructuras Críticas de IIoT** (2026)

**Autores:**
- Juan Carlos Matías Gonzales Avendaño¹
- Alexandro Achalma Achalma¹
- Yuri Oscar Tello Canchapoma¹

¹ Facultad de Ingeniería Eléctrica y Electrónica, Universidad Nacional de Ingeniería, Lima, Perú


## Resumen

Este proyecto implementa y evalúa un framework híbrido de detección de intrusiones para entornos IIoT que combina:

- Un **motor de reglas propio** derivado automáticamente del conjunto de entrenamiento (línea base `wazuh-only`).
- Dos **clasificadores XGBoost en cascada** (binario → multiclase) sobre 59 características operativas por flujo.
- Un módulo de **explicabilidad SHAP** que genera justificaciones en lenguaje natural por cada alerta.
- **Correlación temporal** en Wazuh (reglas 100003/100004) que recupera ataques de baja señal individual pero patrón repetitivo (C&C, Lateral Movement, Exfiltration, Reconnaissance).

Evaluado sobre el dataset **X-IIoTID** (246 251 flujos de prueba), el framework completo alcanza **recall = 0.984** y **FPR = 0.0293**, frente a un **recall = 0.319** del motor de reglas puro (`wazuh-only`) y **recall = 0.930** del componente ML aislado (`xgboost-only`). En evaluación en vivo (5 000 flujos) el sistema mantiene un **MTTD mediano de 0.061 s** con 0 % de pérdida de alertas.

## Arquitectura

```
Flujos de red (dataset X-IIoTID / simulador IIoT)
        │  HTTP POST /predict (JSON, 59 features)
        ▼
Microservicio de inferencia (Flask + Gunicorn)
XGBoost binario → XGBoost multiclase → SHAP (TreeExplainer)
        │  Syslog TCP :1520
        ▼
Wazuh Manager (decodificador + reglas 100001-100004)
        │
        ▼
Wazuh Indexer (OpenSearch)  ◄── indexado directo de explicaciones SHAP
        │
        ▼
Wazuh Dashboard (analista SOC, HTTPS :5601)
```

- **τ_b = 0.50** → umbral de ataque (regla 100001/100002).
- **τ_s = 0.33** → umbral de sospecha para correlación temporal (regla 100003).
- **τ_c = 0.80** → umbral de escalado a crítico (regla 100002, nivel 15, adaptable según turno del SOC).
- 5+ eventos sospechosos de la misma IP en 1 h → regla 100004 (ataque persistente).

Todo el sistema corre en **Docker Desktop (WSL2)** con cuotas fijas de CPU/RAM por contenedor (presupuesto total: 10 GB RAM / 4.5 vCPU), emulando un nodo de borde industrial.


## Dataset

- **X-IIoTID** (Al-Hawawreh et al., 2022): 820 834 flujos, 68 características, 9 categorías de ataque + tráfico normal.
- Descarga: no incluido en el repo por tamaño/licencia. Debe obtenerse desde la fuente oficial y ubicarse en `data/`.
- División: 70 % train (574 583 filas) / 30 % test (246 251 filas), estratificada, con semilla fija — **antes** de cualquier transformación estadística (evita data leakage).
- Se descartan IPs, timestamps y el veredicto de Wazuh (`OSSEC_alert*`) como features, para no contaminar la comparación con la línea base.

## Requisitos

- Docker Desktop 4.40+ con backend WSL2 (o equivalente Linux/Mac)
- Python 3.12.9 (microservicio) / 3.10.12 (entrenamiento del modelo — ver Tabla 3)
- Dependencias fijadas en `requirements` (XGBoost 2.1.3, SHAP 0.46.0, scikit-learn 1.5.2, pandas 2.2.3, Flask/Gunicorn 3.1.0/23.0.0)
- Wazuh Manager/Indexer/Dashboard 4.9.2

```bash
pip install -r requirements
```

## Resultados clave
 
Evaluado sobre **X-IIoTID** (246,251 flujos de prueba), comparando línea base (`wazuh-only`), componente ML aislado (`xgboost-only`) y el framework completo:
 
| Métrica | wazuh-only | xgboost-only | **Híbrido** |
|---|---|---|---|
| Recall | 0.319 | 0.930 | **0.984** |
| FPR | 0.0431 | 0.0099 | **0.0293** |
| F1-Score | 0.4675 | 0.9584 | **0.9767** |
 
- Clasificador binario: **96.1 % accuracy**, AUC-ROC **0.996**
- Clasificador multiclase (9 categorías): **F1 macro 0.987**
- Evaluación en vivo (5,000 flujos): **MTTD 61 ms**, 266 MB RAM / 58.7 % CPU en el microservicio