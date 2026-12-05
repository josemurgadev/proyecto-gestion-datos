#!/usr/bin/env bash
# Receptor del despliegue desde GitHub Actions. Se COPIA A MANO fuera del repositorio:
#
#   install -m 750 deploy/recibir-despliegue.sh /opt/sis-mlops/bin/recibir-despliegue.sh
#
# y es el único comando que permite la llave de CI en ~/.ssh/authorized_keys:
#
#   command="/opt/sis-mlops/bin/recibir-despliegue.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty ssh-ed25519 AAAA... sis-mlops-ci
#
# Acepta solo: desplegar <sha de 40 caracteres> [entrenar] [optimizar]
set -euo pipefail

REPO=/opt/sis-mlops/repo
read -r -a partes <<< "${SSH_ORIGINAL_COMMAND:-}"

if [ "${#partes[@]}" -lt 2 ] || [ "${partes[0]}" != "desplegar" ] || \
   ! [[ "${partes[1]}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Comando no permitido. Uso: desplegar <sha> [entrenar] [optimizar]" >&2
    exit 2
fi
SHA=${partes[1]}
extras=()
for arg in "${partes[@]:2}"; do
    case "$arg" in
        entrenar|optimizar) extras+=("$arg") ;;
        *) echo "Opción no permitida: $arg" >&2; exit 2 ;;
    esac
done

exec 9>/opt/sis-mlops/despliegue.lock
flock -n 9 || { echo "Ya hay un despliegue en curso" >&2; exit 3; }

cd "$REPO"
git fetch --quiet origin main
git cat-file -e "${SHA}^{commit}" || { echo "El commit $SHA no está en origin/main" >&2; exit 4; }
git merge-base --is-ancestor "$SHA" origin/main || { echo "$SHA no pertenece a main" >&2; exit 4; }
git reset --quiet --hard "$SHA"
echo "Repositorio en $(git rev-parse --short HEAD): $(git log -1 --format=%s)"

exec bash "$REPO/sis-mlops/deploy/desplegar.sh" "${extras[@]}"
