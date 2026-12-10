#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

# Provide TF_VAR_* (either from .runtime or safe dummy placeholders required by Terraform validation)
if [[ -s .runtime/allowed_ip ]]; then
  export TF_VAR_allowed_cidr="$(tr -d '[:space:]' < .runtime/allowed_ip)/32"
else
  export TF_VAR_allowed_cidr="127.0.0.1/32"
fi

if [[ -s .runtime/api_key ]]; then
  export TF_VAR_api_key="$(tr -d '[:space:]' < .runtime/api_key)"
else
  export TF_VAR_api_key="teardown-placeholder-key"
fi

echo "=== 1. Destroying Terraform-Managed AWS Resources ==="
if [[ -f infra/terraform/terraform.tfstate ]]; then
  terraform -chdir=infra/terraform destroy -auto-approve -input=false
else
  echo "No terraform.tfstate found; skipping terraform destroy."
fi

echo "=== 2. Auditing AWS Sandbox for Zero Leftovers ==="
./scripts/audit-aws-clean.sh

echo "=== 3. Running Secret Guard Check Across Tracked Files ==="
./scripts/check-secrets.sh --all

echo "=== 4. Cleaning Ephemeral Runtime Artifacts ==="
rm -rf .runtime
rm -f infra/terraform/terraform.tfstate infra/terraform/terraform.tfstate.backup
echo "Teardown and cleanup PASSED. Update HANDOFF.md, commit, and push to GitHub."
