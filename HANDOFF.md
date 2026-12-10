# HANDOFF.md — Live Session State & Continuity

- **Active Sprint:** Sprint 1 (POC Implementation & Verification)
- **Cloud Status:** NOT_DEPLOYED (Local scaffold in progress; 0 AWS resources provisioned yet)
- **Target Model:** `Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF) on `m5.large` (`us-east-1`)
- **Last Verified Commit:** Pending initial commit

---

## How Any Agent or Engineer Resumes in < 2 Minutes
1. Read `AGENTS.md` -> `SPEC.md` -> `HANDOFF.md`.
2. Run preflight check (verifies `ps-sandbox` auth, sandbox age, `terraform`, and `uv`):
   ```bash
   ./.agents/skills/sandbox-preflight/scripts/preflight.sh
   ```
3. Spin up the ephemeral AWS inference stack (injects `/32` IP + ephemeral API key via `.runtime/`):
   ```bash
   ./.agents/skills/stack-spinup/scripts/spinup.sh
   ```
4. Load `.runtime/endpoint.env` and run the Sprint 1 benchmark:
   ```bash
   set -a && source .runtime/endpoint.env && set +a
   uv run python evals/run_sprint1_eval.py
   ```
5. Before ending your session (or before the 4-hour sandbox wipe), destroy AWS resources and verify zero leftovers:
   ```bash
   ./.agents/skills/backup-and-teardown/scripts/teardown.sh
   ```

---

## Sprint 1 Progress Checklist
- [x] Pre-flight check of local tools and `ps-sandbox` IAM guardrails
- [x] Install `terraform` (`1.17.3`) in `~/.local/bin` & initialize secret-guarded repo
- [ ] Governance docs (`AGENTS.md`, `SPEC.md`, `docs/INFRA_DECISIONS.md`, `HANDOFF.md`) & `.agents/skills/*`
- [ ] Modular Terraform stack (`infra/terraform/*`) validated
- [ ] OrthoBio agent (`src/ortho_agent/*`), knowledge cards, synthetic cases & unit tests passing
- [ ] Live AWS `m5.large` spin-up & 3-case evaluation (`evals/sprint1_baseline.json`)
- [ ] Clean `terraform destroy`, `audit-aws-clean.sh` pass, and final GitHub backup

## Latest Evaluation Summary
*(Pending Sprint 1 live run.)*
