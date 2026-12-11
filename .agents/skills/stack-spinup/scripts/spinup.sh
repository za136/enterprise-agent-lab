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
PROFILE="${AWS_PROFILE:-ps-sandbox}"
REGION="${AWS_REGION:-us-east-1}"

EC2_IP="$(terraform -chdir=infra/terraform output -raw public_ip)"
INSTANCE_ID="$(terraform -chdir=infra/terraform output -raw instance_id)"
BIOMED_EC2_IP="$(terraform -chdir=infra/terraform output -raw biomed_public_ip)"
BIOMED_INSTANCE_ID="$(terraform -chdir=infra/terraform output -raw biomed_instance_id)"
mapfile -t BIOMED_IPS < <(terraform -chdir=infra/terraform output -json biomed_public_ips | jq -r '.[]')
mapfile -t BIOMED_URLS < <(terraform -chdir=infra/terraform output -json biomed_inference_base_urls | jq -r '.[]')
BIOMED_URLS_CSV="$(IFS=,; echo "${BIOMED_URLS[*]}")"
S3_BUCKET="$(terraform -chdir=infra/terraform output -raw s3_corpus_bucket)"
DDB_TABLE="$(terraform -chdir=infra/terraform output -raw dynamodb_audit_table)"

echo -n "$EC2_IP" > .runtime/ec2_ip
chmod 600 .runtime/ec2_ip
if [[ -n "$BIOMED_EC2_IP" ]]; then
  echo -n "$BIOMED_EC2_IP" > .runtime/biomed_ec2_ip
  chmod 600 .runtime/biomed_ec2_ip
  printf "%s\n" "${BIOMED_IPS[@]}" > .runtime/biomed_ec2_ips
  chmod 600 .runtime/biomed_ec2_ips
fi
echo -n "$S3_BUCKET" > .runtime/s3_bucket
chmod 600 .runtime/s3_bucket

echo "=== Syncing Reference Knowledge Cards to S3 Corpus ==="
aws s3 sync data/knowledge_cards/ "s3://${S3_BUCKET}/knowledge_cards/" \
  --profile "$PROFILE" --region "$REGION" --only-show-errors
echo "OK: Synced data/knowledge_cards/ to ephemeral S3 corpus bucket."

cat > .runtime/endpoint.env <<EOF
AWS_PROFILE=${PROFILE}
AWS_REGION=${REGION}
ORTHO_LLM_BASE_URL=http://${EC2_IP}:8080/v1
ORTHO_LLM_HEALTH_URL=http://${EC2_IP}:8080/health
ORTHO_BIOMED_LLM_BASE_URL=${BIOMED_EC2_IP:+http://${BIOMED_EC2_IP}:8080/v1}
ORTHO_BIOMED_LLM_BASE_URLS=${BIOMED_URLS_CSV}
ORTHO_BIOMED_LLM_HEALTH_URL=${BIOMED_EC2_IP:+http://${BIOMED_EC2_IP}:8080/health}
ORTHO_LLM_API_KEY=${API_KEY}
ORTHO_INSTANCE_ID=${INSTANCE_ID}
ORTHO_BIOMED_INSTANCE_ID=${BIOMED_INSTANCE_ID}
ORTHO_S3_CORPUS_BUCKET=${S3_BUCKET}
ORTHO_DDB_AUDIT_TABLE=${DDB_TABLE}
EOF
chmod 600 .runtime/endpoint.env

poll_health() {
  local label="$1"
  local url="$2"
  local ready=0
  for i in $(seq 1 72); do
    local body
    body="$(curl -sS --max-time 4 -H "Authorization: Bearer ${API_KEY}" "$url" 2>/dev/null || true)"
    if echo "$body" | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
      local now_ts elapsed
      now_ts="$(date +%s)"
      elapsed="$((now_ts - START_TS))"
      echo "READY [$label]: llama-server returned {\"status\":\"ok\"} in ${elapsed}s (attempt $i)."
      ready=1
      break
    fi
    sleep 5
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR [$label]: llama-server /health did not become ready within 360s." >&2
    return 1
  fi
}

echo "OK: Provisioned fast node (${INSTANCE_ID}) and ${#BIOMED_IPS[@]} biomed replica(s). Polling /health (timeout: 360s)..."
poll_health "fast-1.5b" "http://${EC2_IP}:8080/health"
for idx in "${!BIOMED_IPS[@]}"; do
  poll_health "biomed-4b-${idx}" "http://${BIOMED_IPS[$idx]}:8080/health"
done
