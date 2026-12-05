#!/usr/bin/env bash
# Despliegue en el VPS. Lo ejecuta deploy/recibir-despliegue.sh después de dejar el
# repositorio en el commit pedido; también se puede correr a mano:
#
#   cd /opt/sis-mlops/repo/sis-mlops && bash deploy/desplegar.sh [entrenar] [optimizar]
#
# Pasos: red del proxy → build --pull → up api/mlflow (y airflow si AIRFLOW_ENABLED=true)
# → entrenamiento opcional (o el primero, si no hay champion) → healthcheck dentro del
# contenedor → recarga del modelo → limpieza de imágenes.
set -euo pipefail

cd "$(dirname "$0")/.."
ENTRENAR=no
OPTIMIZAR=no
for arg in "$@"; do
    case "$arg" in
        entrenar) ENTRENAR=si ;;
        optimizar) OPTIMIZAR=si ;;
        *) echo "Argumento desconocido: $arg" >&2; exit 2 ;;
    esac
done

log() { printf '%s | %s\n' "$(date '+%F %T')" "$*"; }
env_valor() { grep -E "^$1=" .env | tail -1 | cut -d= -f2- | sed 's/[[:space:]]*#.*$//'; }

[ -f .env ] || { echo "Falta .env en $(pwd): copie .env.example y complételo" >&2; exit 1; }
grep -q '^COMPOSE_FILE=' .env || { echo "Falta COMPOSE_FILE en .env" >&2; exit 1; }

RED=edge-sis-mlops
if ! docker network inspect "$RED" >/dev/null 2>&1; then
    log "Creando la red $RED"
    docker network create "$RED" >/dev/null
fi
if ! docker network inspect "$RED" --format '{{range .Containers}}{{.Name}} {{end}}' | grep -qw edge-caddy-1; then
    log "Conectando Caddy a $RED"
    docker network connect "$RED" edge-caddy-1
fi
if [ -f /opt/edge/compose.yaml ] && \
   ! docker compose -f /opt/edge/compose.yaml config --networks 2>/dev/null | grep -qx "$RED"; then
    log "AVISO: $RED no está declarada en /opt/edge/compose.yaml"
fi

log "Construyendo imágenes (con --pull para recibir parches de la base)"
servicios=(api mlflow)
perfiles=()
if [ "$(env_valor AIRFLOW_ENABLED)" = "true" ]; then
    servicios+=(airflow)
    perfiles=(--profile airflow)
fi
docker compose "${perfiles[@]}" build --pull "${servicios[@]}"

log "Levantando ${servicios[*]}"
docker compose "${perfiles[@]}" up -d "${servicios[@]}"

hay_champion() { [ -s models/registry/registry.json ] && grep -q '"champion": [0-9]' models/registry/registry.json; }
if [ "$ENTRENAR" = si ] || ! hay_champion; then
    if [ "$(env_valor SIS_DATA_SOURCE)" != "minio" ] && \
       [ -z "$(find datasets/source -name '*.parquet' -print -quit)" ]; then
        log "Sin datos de origen: se generan datos sintéticos con el esquema Silver"
        docker compose run --rm -T trainer seed
    fi
    argumentos=(pipeline --eda)
    [ "$OPTIMIZAR" = si ] && argumentos+=(--optimize)
    log "Entrenando: ${argumentos[*]}"
    docker compose run --rm -T trainer "${argumentos[@]}"
fi

log "Healthcheck dentro del contenedor"
for intento in $(seq 1 30); do
    if docker compose exec -T api curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        log "API sana (intento $intento)"
        break
    fi
    [ "$intento" -eq 30 ] && { log "La API no respondió"; docker compose logs --tail 50 api; exit 1; }
    sleep 2
done
# Recarga el champion (por si el entrenamiento lo cambió). La clave se lee dentro del
# contenedor, nunca pasa por la línea de comandos del host.
docker compose exec -T api sh -c \
    'curl -fsS -X POST -H "X-API-Key: ${API_KEY}" http://127.0.0.1:8000/model/reload >/dev/null' \
    && log "Modelo recargado"
docker compose exec -T api curl -fsS http://127.0.0.1:8000/health
echo

docker image prune -f >/dev/null
log "Despliegue terminado en $(git -C .. rev-parse --short HEAD)"
