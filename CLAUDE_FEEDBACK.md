# CLAUDE_FEEDBACK.md: architecture review of enterprise-agent-lab

_Claude (Opus 5.5), 2026-12-14, at the owner's request: "leave feedback and what you think about
the whole architecture, so another agent can pick it up from there."_

**How to use this file**
- It is **feedback, not decisions**. When you act on an item, record the decision as an ADR in
  `docs/INFRA_DECISIONS.md`, then tick the item here.
- Companion: `docs/reviews/2026-12-14-cross-project-review.md`. It covers how this repo relates
  to orthoagent, MedOS and the website, with the evidence for the metric and negation findings.
  This file does not repeat that evidence. It covers **the architecture of this repo as a whole**.
- Every claim names a file, so you can check it. I ran `uv run pytest` (17/17 green) and read
  every source, Terraform, eval and doc file at commit `412ab49`.

---

## 1. Verdict in one paragraph

**The road is built well, but the destination is not measured.**
- **Strong:** the platform layer. Terraform with policy-as-validation, no SSH, IMDSv2, /32,
  teardown audit, a secret guard, measured CPU serving, and a clean three-plane MLOps story.
  That part is better than many first-job codebases.
- **Weak:** the product layer it carries.
  - The "agent" is a fixed pipeline over hand-filled inputs.
  - The safety rule fails on negation.
  - The eval grades the rules against labels written with the same rules, and the prompt hands
    the model the answer.
  - The fine-tune (Sprint 3) is aimed at that leaky metric.
- **Two "enterprise" claims don't hold yet:** artifacts are not immutable, and secrets travel in
  user-data.

**Priority:** fix the truth of the numbers (Phase 0), then harden security (Sprint 4, moved
earlier). Only then decide whether more model training is worth it.

---

## 2. The architecture as it actually runs (vs as the README reads)

```
README picture:   client ─► AWS "platform" (router, RAG, audit, model tiers) ─► assessment

What really runs:
┌───────────────────────── operator laptop ─────────────────────────┐
│ evals/run_sprint2_eval.py (ThreadPool = the "load balancer")       │
│   └─ agent.run_case_assessment(case)                               │
│        ├─ tools.py ← tool_name + tool_args READ FROM THE CASE JSON  │
│        ├─ router.py (red flags by substring, urgency rules, tier)   │
│        ├─ grounding.py ─ boto3 (laptop creds) ─► S3 GetObject ──────┼──► S3 (4 markdown files)
│        ├─ httpx POST /v1/chat/completions (plain HTTP + Bearer) ────┼──► EC2 m5.large × 1..4
│        │                                                            │    llama.cpp (moving tag)
│        │                                                            │    model from HF resolve/main
│        └─ audit.py ─ boto3 (laptop creds) ─► DynamoDB PutItem ──────┼──► DynamoDB
└────────────────────────────────────────────────────────────────────┘
```

**Consequences of the real shape:**
1. **The orchestrator, router and audit writer are a client library on the laptop.** The EC2
   nodes are only model servers. That is fine for a lab, but call it what it is. It also
   means:
   - **The EC2 role's S3/DynamoDB permissions are never used** (`main.tf`,
     `aws_iam_role_policy.ec2_data_plane`). Least privilege says remove them, or move the
     orchestrator onto AWS.
   - The audit trail is written with the **operator's** credentials, so it proves nothing about
     what the serving plane did.
2. **"RAG" is a topic → filename lookup** (`grounding.py::_TOPIC_TO_CARD`), with S3 as storage.
   There is no retrieval, ranking or chunking. Call it a "corpus store". Real retrieval only
   pays off with a corpus too large to hand-map.
3. **Routing is decided by hand labels** (`case["topics"]`, `case["tool_name"]`) that a real
   input would not have.

---

## 3. Layer scorecard

| Layer | Grade | What is good | Top issue | Fix |
|---|---|---|---|---|
| IaC (Terraform) | **A−** | validation blocks encode sandbox policy; `default_tags`; `bucket_prefix`; `force_destroy`; teardown audit | provider `~> 5.0` only; local state (fine in a sandbox, say so) | pin the provider minor version; note the state stance in an ADR |
| Network / identity | **B** | no port 22, SSM, IMDSv2 hop 1, /32 | **API key and prompts over plain HTTP from a public IP**; key in user-data (§4.2) | SSM port forwarding, private subnet, no public IP (Sprint 4 → now) |
| Artifact supply chain | **C** | model URL injected, not hard-coded | **not immutable**: `resolve/main` is a moving branch; `llama.cpp:server` is a moving tag; no checksum | pin the HF revision commit + sha256 check in user-data; pin the container by digest |
| Serving | **B+** | measured tok/s, cold boot, 1 request per 2-vCPU node, Little's-law sizing | `--threads 2` on 2 vCPU = 1 physical core with HT; no restart/readiness beyond `/health`; no logs shipped | measure `--threads 1` vs 2; CloudWatch agent or `docker logs` via SSM in teardown |
| Orchestration ("agent") | **D** | clear code path, retries with a second sampling setting | **no tool choice, no argument extraction**; hand-filled inputs | explicit extraction step with `unknown` + human confirm; tool choice by the LLM via schemas |
| Safety rules | **D** | rules (not the LLM) own urgency: right idea | **substring matching, no negation** (verified); the bare word "compartment" counts as evidence | structured red-flag booleans; text only suggests; negation tests first |
| Output contract | **B** | flat schema, GBNF, `maxItems` bounds | format-only: the prose contradicts tool booleans and invents tool mentions | copy booleans from the tool; a claim check on prose (port orthoagent's gate) |
| Audit | **C+** | prompt hash, route, timings recorded | clinical content stored in clear; written by laptop creds; "redacted" overclaims | rename to "prompt-hashed"; synthetic-only as a hard rule; write from the serving side if it should prove anything |
| Evaluation | **D** | harness, JSON results, A/B structure | circular urgency metric; leaky prompt; keyword recall; n = 7–8 per arm; no held-out set | Phase 0 of the cross-project review (L-1..L-5) |
| Training (Sprint 3) | **C** | leakage guard exists; production-parity prompts; clean T4 → GGUF path | 34 rows aimed at keyword recall; no pre-registered acceptance | pre-register, or park until the eval is fixed |
| Tests / CI | **C** | 17 fast tests, offline | no lint/format, no CI, no negation/paraphrase tests, no claim tests | `scripts/verify.sh` (ruff + format + pytest) + a GitHub Action |
| Governance / docs | **B−** | ADRs with rejected alternatives, HANDOFF, logbook, skills, secret hook | hype tone repeats wrong claims ("100%", "mathematically impossible", "immutable") | plain statements, each number with its limitation |

---

## 4. New architecture findings (not in the cross-project review)

### 4.1 "Immutable artifact promotion" is not immutable yet
- `variables.tf` defaults to `.../resolve/main/...gguf`, and the Sprint 3 HANDOFF uses the same
  pattern. `main` is a branch, so a later push silently changes what "the same deployment"
  serves. That breaks A/B comparability.
- `user_data.sh.tftpl` pulls `ghcr.io/ggml-org/llama.cpp:server`, a moving tag. Two spin-ups a
  week apart can run different server code: different GBNF behaviour, different tok/s.

**Fix:**
- model URL `.../resolve/<commit-sha>/file.gguf` plus `echo "<sha256>  model.gguf" | sha256sum -c`
  in user-data;
- container `@sha256:<digest>`;
- record both in each `evals/*_results.json`.

orthoagent pins its llama.cpp release (`b13056`) for the same reason.

### 4.2 Secrets in user-data and Terraform state
- `--api-key "${api_key}"` is templated into user-data. User-data is readable by anyone with
  `ec2:DescribeInstanceAttribute`, and from inside the instance via IMDS. It is also stored in
  `terraform.tfstate` in clear (marking it `sensitive` hides it from CLI output, not from state).
- In a single-user sandbox the risk is small. As an "enterprise pattern" it is the wrong lesson.

**Fix:** write the key to SSM Parameter Store as a `SecureString`. The instance role gets
`ssm:GetParameter` on that one ARN, and user-data fetches it at boot. The key then never
appears in user-data, and state only holds the parameter name.

### 4.3 The data-plane IAM policy is attached to the wrong principal
See §2 point 1. Either:
- **(a)** remove `ec2_data_plane` (honest: the laptop is the data plane); or
- **(b)** move orchestration into AWS (an ECS Fargate task, which the sandbox allows, or a small
  EC2 "orchestrator" node). Then S3/DynamoDB are accessed by a role, and the audit proves
  something.

**(b) is the better lesson for an enterprise lab.** It is also the shape a MedOS service node
would have (cross-project review §5 Phase 3.4).

### 4.4 Routing lives in the client, so it is not a platform
A platform puts one stable endpoint in front of model tiers: an internal ALB or API Gateway
with a small router service, or a LiteLLM-style proxy. Clients then never see node IPs.
- Today `endpoint.env` hands raw IPs to the eval script, and the "pool" is a Python
  `ThreadPoolExecutor`.
- A Sprint 4/5 router service would make the tiering, fallback and audit server-side, and
  testable in one place.
- Keep it CPU-cheap: one `t3.small` or Fargate task.

### 4.5 No observability
- No container logs leave the instance, and there are no metrics beyond what the client
  measures.
- When a node is slow, you cannot tell prefill from decode from queueing without the client's
  timings.

**Minimum:** ship `docker logs` to CloudWatch Logs, or collect them via SSM in `teardown.sh`
before destroy and store them under `evals/`.

---

## 5. Target architecture (what "enterprise" should mean here)

```
operator laptop ──(SSM port-forward, no public IP)──► orchestrator (Fargate or EC2, role R)
                                                        ├─ orthoagent torch-free core:
                                                        │    clinical tools + grounding gate
                                                        ├─ router service ─► model nodes (private subnet)
                                                        │                     llama.cpp @digest
                                                        │                     GGUF @revision + sha256
                                                        ├─ S3 corpus (role R, read)
                                                        └─ DynamoDB audit (role R, write):
                                                             prompt hash, tool versions, gate verdict,
                                                             model sha256, container digest
secrets: SSM Parameter Store (SecureString)       logs: CloudWatch, pulled before teardown
evals: pre-registered acceptance, held-out cases, claim checks; results record digests
```

It still fits the sandbox: EC2 m5.large ≤ 9 instances, ECS/Fargate, SSM, S3 and DynamoDB are
all on the allowed list (`AGENTS.md` §1), and there is no GPU, Bedrock or SageMaker.

---

## 6. Re-planned roadmap (proposal)

| Sprint | Goal | Leaves the repo with |
|---|---|---|
| **2.5 "truth pass"** (laptop, ~1 day) | numbers mean what they say | negation-safe red flags + tests; claim check; an eval arm without the hint; ≥ 15 held-out cases; results relabelled; `verify.sh` + CI (cross-project review L-1..L-6) |
| **3 (decide)** | is fine-tuning worth it? | pre-registered acceptance ADR; then run Phase B, or park it with the reason written down |
| **4 (moved up) security & supply chain** | the enterprise claims hold | SSM port forwarding, private subnet; SSM Parameter Store key; pinned model revision + sha256; container digest; logs pulled at teardown; `ec2_data_plane` fixed (§4.3) |
| **5 platform shape** | a real platform, not a client script | orchestrator on Fargate/EC2 with its own role; a router service; audit written by that role; one endpoint |
| **6 integration** | this lab serves the shared product | depends on orthoagent's torch-free core (clinical tools + gate); serves orthoagent's frozen GGUF/ONNX on CPU; measures quality per CPU-second; doubles as the MedOS service-node reference |

Sprints 2.5 and 4 need no new models and no GPU. They make every later number trustworthy and
every later deploy reproducible.

---

## 7. For the next agent: start here

1. Read `AGENTS.md`, `HANDOFF.md`, this file, then `docs/reviews/2026-12-14-cross-project-review.md`.
2. **Do not run Sprint 3 Phase B** until the owner has answered §9 of the cross-project review,
   or until Sprint 2.5 is done.
3. **Start with L-1 (negation), test first.** Add failing tests for these sentences:
   - "denies saddle anesthesia or urinary retention" → no flag;
   - "No open fracture. Skin intact." → no flag;
   - "compartments soft, not tense" → no flag;
   - plus ≥ 10 paraphrased positives that must still flag.

   Then change `router.py`.
4. **Then L-2, the claim check.** Re-score the committed `evals/sprint2_results.json`
   **offline**; no AWS is needed. It must flag CASE-ORTHO-004, -006 and -008 (reasons in the
   cross-project review §3.2).
5. **Keep the house rules:** synthetic data only; `./scripts/check-secrets.sh --all` before
   every push; never print the account ID or IPs; tear down before the 4-hour wipe.
6. **Record each change** as an ADR, plus a SPRINT_LOGBOOK entry and a HANDOFF update.

### Checklist (tick when an ADR records it)
- [ ] L-1 negation-safe red flags (tests first)
- [ ] L-2 claim check on prose; offline re-score of Sprint 2
- [ ] L-3 eval arm without `Recommended urgency_tier`
- [ ] L-4 held-out cases written after freezing the rules
- [ ] L-5 Sprint 3 acceptance pre-registered, or Sprint 3 parked
- [ ] L-6 `verify.sh` + CI; package renamed `orthobio_lab`
- [ ] §4.1 model revision + sha256 + container digest pinned
- [ ] §4.2 API key via SSM Parameter Store
- [ ] §4.3 data-plane IAM on the right principal
- [ ] Sprint 4 SSM port forwarding, no public IP
- [ ] §4.5 logs collected before teardown
