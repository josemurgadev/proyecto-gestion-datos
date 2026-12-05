#!/usr/bin/env bash
# Verificación del servidor antes del primer entrenamiento. SOLO LEE: no cambia nada.
#
#   cd /opt/sis-mlops/repo/sis-mlops && bash check_deploy.sh
#
# Revisa: archivos del proyecto, restos copiados desde Windows, .env (sin mostrar valores),
# dueño de las carpetas montadas (APP_UID), Docker, red del proxy, puertos, MinIO y DNS.
set -uo pipefail

cd "$(dirname "$0")"
FALLAS=0
AVISOS=0
ok()    { printf '  [OK]    %s\n' "$*"; }
aviso() { printf '  [AVISO] %s\n' "$*"; AVISOS=$((AVISOS + 1)); }
falla() { printf '  [FALLA] %s\n' "$*"; FALLAS=$((FALLAS + 1)); }
env_valor() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- | sed 's/[[:space:]]*#.*$//'; }

echo "== Archivos del proyecto ($(pwd))"
for f in Dockerfile docker-compose.yml docker-compose.vps.yml main.py pyproject.toml \
         config/config.yaml config/hyperparameters.yaml docker/mlflow.Dockerfile \
         docker/airflow.Dockerfile airflow/dags/sis_mlops_dags.py deploy/desplegar.sh; do
    [ -f "$f" ] && ok "$f" || falla "falta $f"
done
if git -C .. rev-parse --git-dir >/dev/null 2>&1; then
    ok "repositorio Git en $(git -C .. rev-parse --show-toplevel) ($(git -C .. rev-parse --short HEAD))"
else
    aviso "no es un clon de Git: despliegue por Git, no copiando carpetas"
fi

echo "== Restos copiados desde Windows"
for d in .venv venv .mypy_cache .ruff_cache .pytest_cache; do
    [ -e "$d" ] && falla "$d no debe estar en el servidor" || true
done
pycache=$(find . -name '__pycache__' -not -path './.git/*' 2>/dev/null | wc -l)
[ "$pycache" -eq 0 ] && ok "sin __pycache__" || aviso "$pycache carpetas __pycache__"
crlf=$(grep -rlI $'\r' --include='*.sh' --include='*.py' --include='*.yml' --include='*.yaml' . 2>/dev/null | grep -v '^./.git/' | wc -l)
[ "$crlf" -eq 0 ] && ok "sin finales de línea CRLF" || falla "$crlf archivos con CRLF (revise .gitattributes)"

echo "== .env (solo se revisa que existan las variables)"
if [ -f .env ]; then
    ok ".env existe"
    permisos=$(stat -c '%a' .env)
    [ "$permisos" = "600" ] && ok "permisos de .env: 600" || aviso "permisos de .env: $permisos (se recomienda 600)"
    for v in SIS_ENV SIS_DATA_SOURCE APP_UID API_KEY COMPOSE_FILE; do
        grep -qE "^$v=." .env && ok "$v definida" || falla "falta $v"
    done
    if [ "$(env_valor SIS_DATA_SOURCE)" = "minio" ]; then
        for v in MINIO_ENDPOINT MINIO_ACCESS_KEY MINIO_SECRET_KEY; do
            grep -qE "^$v=." .env && ok "$v definida" || falla "falta $v (SIS_DATA_SOURCE=minio)"
        done
    fi
else
    falla "no existe .env (copie .env.example y complételo)"
fi

echo "== Carpetas montadas y UID"
APP_UID=$(env_valor APP_UID); APP_UID=${APP_UID:-1000}
for d in datasets datasets/source models reports experiments logs; do
    if [ -d "$d" ]; then
        dueno=$(stat -c '%u' "$d")
        [ "$dueno" = "$APP_UID" ] && ok "$d (UID $dueno)" || falla "$d es del UID $dueno y el contenedor usa $APP_UID"
    else
        falla "falta la carpeta $d"
    fi
done

echo "== Docker"
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    ok "Docker $(docker version --format '{{.Server.Version}}'), Compose $(docker compose version --short)"
    docker compose config --quiet 2>/dev/null && ok "docker compose config válido" || falla "docker compose config falla"
else
    falla "Docker no responde para $(id -un)"
fi

echo "== Red del proxy"
if docker network inspect edge-sis-mlops >/dev/null 2>&1; then
    ok "existe la red edge-sis-mlops"
    docker network inspect edge-sis-mlops --format '{{range .Containers}}{{.Name}} {{end}}' | grep -qw edge-caddy-1 \
        && ok "Caddy conectado a edge-sis-mlops" || falla "Caddy no está conectado a edge-sis-mlops"
else
    aviso "no existe edge-sis-mlops (la crea deploy/desplegar.sh)"
fi
if [ -f /opt/edge/compose.yaml ]; then
    docker compose -f /opt/edge/compose.yaml config --networks 2>/dev/null | grep -qx edge-sis-mlops \
        && ok "edge-sis-mlops declarada en /opt/edge/compose.yaml" \
        || aviso "edge-sis-mlops no está declarada en /opt/edge/compose.yaml (Caddy la perdería al recrearse)"
fi

echo "== Puertos en el host"
for p in "$(env_valor API_PORT)" "$(env_valor MLFLOW_PORT)" "$(env_valor AIRFLOW_PORT)"; do
    [ -z "$p" ] && continue
    usado=$(ss -Htln "sport = :$p" 2>/dev/null | wc -l)
    propio=$(docker ps --format '{{.Names}} {{.Ports}}' | grep -c "sis-mlops.*:$p->" || true)
    if [ "$usado" -eq 0 ]; then ok "puerto $p libre"
    elif [ "$propio" -gt 0 ]; then ok "puerto $p en uso por sis-mlops"
    else falla "puerto $p ocupado por otro servicio"; fi
done

echo "== MinIO"
if [ "$(env_valor SIS_DATA_SOURCE)" = "minio" ]; then
    if docker image inspect sis-mlops:latest >/dev/null 2>&1; then
        docker compose run --rm --no-deps -T --entrypoint python trainer -c \
            "from sis_mlops.settings import get_config, get_settings
from sis_mlops.data.ingestion import build_repository
r = build_repository(get_config(), get_settings()); print(len(r.list_files()), 'Parquet en', r.description)" \
            2>/dev/null && ok "el contenedor lee el bucket" || falla "el contenedor no alcanza MinIO (red, credenciales o bucket)"
    else
        aviso "imagen sis-mlops:latest aún no construida: no se probó MinIO"
    fi
else
    ok "SIS_DATA_SOURCE=local: datos en datasets/source ($(find datasets/source -name '*.parquet' | wc -l) Parquet)"
fi

echo "== DNS"
DOMINIO=${SIS_DOMAIN:-sis-mlops.datathink.ing}
ip_dns=$(getent hosts "$DOMINIO" | awk '{print $1}' | head -1)
ip_vps=$(curl -fsS --max-time 5 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')
if [ -z "$ip_dns" ]; then aviso "$DOMINIO no resuelve todavía"
elif [ "$ip_dns" = "$ip_vps" ]; then ok "$DOMINIO → $ip_dns"
else aviso "$DOMINIO resuelve a $ip_dns y el servidor es $ip_vps"; fi

echo "== Disco"
libre=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$libre" -ge 10 ] && ok "${libre} GB libres" || aviso "solo ${libre} GB libres"

echo
echo "Resultado: $FALLAS fallas, $AVISOS avisos"
[ "$FALLAS" -eq 0 ]
