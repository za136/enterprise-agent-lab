---
name: backup-and-teardown
description: >-
  Use this skill at the end of a sprint or before the 4-hour sandbox wipe to destroy all
  Terraform-managed AWS resources, audit the AWS account for zero leftovers, clean
  ephemeral .runtime files, and run the secret-guard check prior to Git commit/push.
---

# Backup and Teardown

Run this procedure before ending a session or when approaching the 4-hour Pluralsight sandbox wipe:

1. Execute [teardown.sh](./scripts/teardown.sh):
   ```bash
   ./.agents/skills/backup-and-teardown/scripts/teardown.sh
   ```
2. Update `HANDOFF.md` with `Cloud Status: DESTROYED` and latest evaluation metrics.
3. Verify `./scripts/check-secrets.sh --all` passes, then commit and push to `origin main`.
