---
name: stack-spinup
description: >-
  Use this skill to provision the ephemeral AWS Terraform inference stack, inject the
  workstation /32 CIDR and ephemeral Bearer API key via runtime environment variables,
  and poll the remote llama.cpp server /health endpoint until ready.
---

# Stack Spinup

Use this runbook to spin up the ephemeral `m5.large` inference node in `ps-sandbox`:

1. Ensure preflight has passed (`./.agents/skills/sandbox-preflight/scripts/preflight.sh`).
2. Run [spinup.sh](./scripts/spinup.sh):
   ```bash
   ./.agents/skills/stack-spinup/scripts/spinup.sh
   ```
3. The script keeps all secrets (`allowed_ip`, `api_key`, `ec2_ip`, `endpoint.env`) strictly inside gitignored `.runtime/` and passes `TF_VAR_allowed_cidr` and `TF_VAR_api_key` via environment variables (no `.tfvars` secrets file).
4. Once healthy, load endpoints with:
   ```bash
   set -a && source .runtime/endpoint.env && set +a
   ```
