#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

PROFILE="${AWS_PROFILE:-ps-sandbox}"
REGION="${AWS_REGION:-us-east-1}"

mkdir -p .runtime
chmod 700 .runtime

echo "=== 1. Local Tooling Check ==="
for cmd in aws terraform uv jq git curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required tool '$cmd' not found on PATH." >&2
    exit 1
  fi
done
echo "OK: aws, terraform ($(terraform version | head -n1)), uv, jq, git, curl present."

echo "=== 2. AWS Sandbox Authentication Check ==="
CALLER_JSON="$(aws sts get-caller-identity --profile "$PROFILE" --output json)"
ACCOUNT_ID="$(echo "$CALLER_JSON" | jq -r '.Account')"
USER_ARN="$(echo "$CALLER_JSON" | jq -r '.Arn')"
echo -n "$ACCOUNT_ID" > .runtime/account_id
chmod 600 .runtime/account_id
echo "OK: Authenticated as ${USER_ARN##*/} in region $REGION (account ID saved to .runtime/account_id)."

echo "=== 3. Sandbox Session Age Check ==="
CREATE_DATE="$(aws iam get-user --user-name cloud_user --profile "$PROFILE" --query 'User.CreateDate' --output text 2>/dev/null || true)"
if [[ -n "$CREATE_DATE" ]]; then
  python3 - "$CREATE_DATE" <<'PY'
from datetime import datetime, timezone
import sys
created = datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
now = datetime.now(timezone.utc)
age_mins = int((now - created).total_seconds() // 60)
hrs, mins = divmod(age_mins, 60)
print(f"Sandbox user created: {created.isoformat()} (elapsed: {hrs}h {mins}m)")
if age_mins >= 210:
    print("WARNING: Sandbox age >= 3h30m; check Pluralsight timer and prioritize teardown/backup!")
PY
fi

echo "=== 4. EC2 Quota Check (Max 9 Instances) ==="
RUNNING_COUNT="$(aws ec2 describe-instances --profile "$PROFILE" --region "$REGION" \
  --filters "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'length(Reservations[*].Instances[])' --output text)"
echo "OK: Active/stopped EC2 instances = $RUNNING_COUNT / 9 max."
if [[ "$RUNNING_COUNT" -ge 9 ]]; then
  echo "ERROR: EC2 instance quota reached ($RUNNING_COUNT/9)." >&2
  exit 1
fi

echo "Preflight PASSED."
