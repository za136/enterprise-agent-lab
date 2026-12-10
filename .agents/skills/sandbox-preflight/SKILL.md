---
name: sandbox-preflight
description: >-
  Use this skill at the start of any session before running Terraform or AWS CLI commands
  to verify ps-sandbox authentication, check remaining sandbox time before the 4-hour wipe,
  confirm local tools (terraform, uv, aws), and ensure EC2 instance quotas are clear.
---

# Sandbox Preflight

Run the preflight verification script before provisioning any AWS resources:

1. Execute [preflight.sh](./scripts/preflight.sh) from the repository root:
   ```bash
   ./.agents/skills/sandbox-preflight/scripts/preflight.sh
   ```
2. Verify all checks report `OK`:
   - `ps-sandbox` AWS identity is live (account ID masked in output, saved only to gitignored `.runtime/account_id`).
   - Session age from `cloud_user` `CreateDate` is inspected so you know how much time remains before the sandbox wipe.
   - `terraform`, `uv`, `aws`, and `jq` are available on `$PATH`.
   - Active EC2 count is below the 9-instance sandbox cap.
