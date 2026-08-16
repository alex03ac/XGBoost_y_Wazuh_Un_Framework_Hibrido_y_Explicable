#!/bin/bash
# start.sh — Arranque completo del stack Wazuh + XGBoost IIoT

echo "=== Levantando stack ==="
docker compose up -d

echo "=== Esperando que el indexer esté healthy (hasta 3 min) ==="
until docker inspect wazuh.indexer --format='{{.State.Health.Status}}' 2>/dev/null | grep -q "healthy"; do
  sleep 10
  echo "  Esperando indexer..."
done
echo "  Indexer healthy."

echo "=== Esperando que el manager esté healthy ==="
until docker inspect wazuh.manager --format='{{.State.Health.Status}}' 2>/dev/null | grep -q "healthy"; do
  sleep 10
  echo "  Esperando manager..."
done
echo "  Manager healthy."

echo "=== Aplicando reglas y decoders custom ==="
docker cp ./rules/xgboost_rules.xml wazuh.manager:/var/ossec/etc/rules/xgboost_rules.xml
docker cp ./rules/local_rules.xml wazuh.manager:/var/ossec/etc/rules/local_rules.xml
docker cp ./decoders/xgboost_decoder.xml wazuh.manager:/var/ossec/etc/decoders/xgboost_decoder.xml

echo "=== Ajustando propietario y permisos (docker cp deja UID/GID del host) ==="
docker exec -u root wazuh.manager chown wazuh:wazuh \
  /var/ossec/etc/rules/xgboost_rules.xml \
  /var/ossec/etc/rules/local_rules.xml \
  /var/ossec/etc/decoders/xgboost_decoder.xml
docker exec -u root wazuh.manager chmod 660 \
  /var/ossec/etc/rules/xgboost_rules.xml \
  /var/ossec/etc/rules/local_rules.xml \
  /var/ossec/etc/decoders/xgboost_decoder.xml

echo "=== Reiniciando wazuh-analysisd para cargar reglas ==="
docker exec wazuh.manager /var/ossec/bin/wazuh-control restart
sleep 20

echo "=== Habilitando allow_run_as para wazuh-admin ==="
TOKEN=$(docker exec wazuh.manager curl -sk -X POST \
  https://localhost:55000/security/user/authenticate \
  -u "wazuh-admin:Wazuh.Admin.2024!" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['token'])" 2>/dev/null)

if [ -n "$TOKEN" ]; then
  docker exec wazuh.manager curl -sk -X PUT \
    "https://localhost:55000/security/users/100/run_as?allow_run_as=true" \
    -H "Authorization: Bearer $TOKEN" > /dev/null
  echo "  allow_run_as habilitado."
else
  echo "  ADVERTENCIA: No se pudo obtener token de API."
fi

echo "=== Stack listo ==="
docker ps --format "table {{.Names}}\t{{.Status}}"
