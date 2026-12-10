#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

mkdir -p .runtime
chmod 700 .runtime

# 1. Detect workstation IPv4 silently (never echo to stdout/logs)
curl -4 -fsSL https://checkip.amazonaws.com | tr -d '[:space:]' > .runtime/allowed_ip
chmod 600 .runtime/allowed_ip
ALLOWED_IP="$(cat .runtime/allowed_ip)"
if [[ ! "$ALLOWED_IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "ERROR: Failed to resolve valid IPv4 address for /32 Security Group." >&2
  exit 1
fi
echo "OK: Resolved workstation /32 CIDR into .runtime/allowed_ip (masked)."

# 2. Generate ephemeral 32-byte Bearer API key if absent (never echo)
if [[ ! -s .runtime/api_key ]]; then
  python3 -c "import secrets; print(secrets.token_hex(32), end='')" > .runtime/api_key
  chmod 600 .runtime/api_key
fi
API_KEY="$(cat .runtime/api_key)"
echo "OK: Ephemeral Bearer API key ready in .runtime/api_key (masked)."

# 3. Export TF_VAR_* without writing secrets to Git-tracked files
export TF_VAR_allowed_cidr="${ALLOWED_IP}/32"
export TF_VAR_api_key="${API_KEY}"

START_TS="$(date +%s)"
echo "=== Running Terraform Init & Apply ==="
terraform -chdir=infra/terraform init -input=false
terraform -chdir=infra/terraform apply -auto-approve -input=false

# 4. Capture outputs safely into .runtime/
EC2_IP="$(terraform -chdir=infra/terraform output -raw public_ip)"
INSTANCE_ID="$(terraform -chdir=infra/terraform output -raw instance_id)"
echo -n "$EC2_IP" > .runtime/ec2_ip
chmod 600 .runtime/ec2_ip

cat > .runtime/endpoint.env <<EOF
ORTHO_LLM_BASE_URL=http://${EC2_IP}:8080/v1
ORTHO_LLM_HEALTH_URL=http://${EC2_IP}:8080/health
ORTHO_LLM_API_KEY=${API_KEY}
ORTHO_INSTANCE_ID=${INSTANCE_ID}
EOF
chmod 600 .runtime/endpoint.env

echo "OK: Provisioned instance ${INSTANCE_ID}. Polling /health endpoint (timeout: 300s)..."

HEALTH_URL="http://${EC2_IP}:8080/health"
READY=0
for i in $(seq 1 60); do
  BODY="$(curl -sS --max-time 4 -H "Authorization: Bearer ${API_KEY}" "$HEALTH_URL" 2>/dev/null || true)"
  if echo "$BODY" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
    END_TS="$(date +%s)"
    ELAPSED="$((END_TS - START_TS))"
    echo "READY: llama-server returned {\"status\":\"ok\"} in ${ELAPSED}s (attempt $i)."
    READY=1
    break
  fi
  sleep 5
done

if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: llama-server /health did not become ready within 300s." >&2
  exit 1
fi
