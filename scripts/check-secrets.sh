#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

MODE="staged"
if [[ "${1:-}" == "--all" ]]; then
  MODE="all"
fi

if [[ "$MODE" == "all" ]]; then
  mapfile -t FILES < <(git ls-files)
else
  mapfile -t FILES < <(git diff --cached --name-only --diff-filter=ACM)
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
  exit 0
fi

FAILED=0

# 1. Path-based forbidden file checks
for f in "${FILES[@]}"; do
  [[ -z "$f" ]] && continue
  if [[ "$f" =~ \.(tfstate|pem|key)$ ]] || [[ "$f" =~ \.tfstate\. ]] || [[ "$f" =~ (^|/)\.env($|\.) ]] || [[ "$f" =~ (^|/)\.runtime/ ]]; then
    echo "SECRET-GUARD ERROR: Forbidden sensitive path staged/tracked: $f" >&2
    FAILED=1
  fi
  if [[ "$f" =~ \.tfvars$ ]] && [[ ! "$f" =~ \.tfvars\.example$ ]]; then
    echo "SECRET-GUARD ERROR: Forbidden .tfvars file staged/tracked: $f" >&2
    FAILED=1
  fi
done

# 2. Content regex checks (AWS keys, private keys, GitHub/HF tokens, 12-digit ARN account IDs)
PATTERN='AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|PRIVATE KEY-----|((ghp|gho|hf)_[A-Za-z0-9]{20,})|arn:aws:[^:]*:[^:]*:[0-9]{12}:'

for f in "${FILES[@]}"; do
  [[ -f "$f" ]] || continue
  # Skip self-inspection only on the regex line if needed, or match cleanly
  if [[ "$f" == "scripts/check-secrets.sh" ]]; then
    continue
  fi
  if grep -qE "$PATTERN" "$f"; then
    echo "SECRET-GUARD ERROR: Sensitive token/key/ARN pattern detected in: $f" >&2
    FAILED=1
  fi
done

# 3. Runtime literal secret checks (IPs, API keys, account IDs, bucket names stored in .runtime/)
for runtime_file in ".runtime/allowed_ip" ".runtime/api_key" ".runtime/ec2_ip" ".runtime/biomed_ec2_ip" ".runtime/biomed_ec2_ips" ".runtime/s3_bucket" ".runtime/account_id"; do
  if [[ -f "$runtime_file" ]]; then
    while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
      secret_val="$(echo "$raw_line" | tr -d '[:space:]')"
      if [[ -n "$secret_val" ]]; then
        for f in "${FILES[@]}"; do
          [[ -f "$f" ]] || continue
          if grep -qF -- "$secret_val" "$f"; then
            echo "SECRET-GUARD ERROR: Runtime sensitive value from $runtime_file leaked into: $f" >&2
            FAILED=1
          fi
        done
      fi
    done < "$runtime_file"
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "Commit/check aborted by scripts/check-secrets.sh." >&2
  exit 1
fi

echo "Secret guard passed (${#FILES[@]} files checked, mode=$MODE)."
