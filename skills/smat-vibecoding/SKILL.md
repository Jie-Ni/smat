---
name: smat-vibecoding
description: Give YOUR OWN multi-agent or subagent workflow a persistent SMAT team-level self-model so the team self-evolves - it learns which agent is reliable for which category of task, routes new tasks by demonstrated capability, adds verification on blind spots, and updates from verified outcomes every five tasks. Use when the user wants their agents to learn from experience, asks to "apply SMAT" to their team, wants capability-aware routing between subagents, or complains that tasks keep going to the wrong agent.
---

# SMAT for your own agent team

This skill transplants the mechanism of the paper *"Decision-level information
fusion through persistent team-level self-models in multi-agent LLM systems"*
onto whatever agents the user already has: subagents, personas, tool configs,
or teammates in a multi-agent framework. The team keeps a persistent source
model — capability matrix, blind-spot registry, calibration tracker — and gets
measurably better at routing as the task log grows.

The state machinery is the self-contained CLI in this folder
(`smat_team.py`; mirrors `src/smat/self_model.py` and the paper's constants:
EWMA lambda=0.9, refresh every 5 tasks, blind-spot rank-correlation < 0.60
over min(|L|,10) obs with >= 5 obs, dispatch penalty delta=0.10, full-ensemble
floor 0.60). State persists in `.smat/state.json`.

## Setup (once per project)

1. Enumerate the user's agents (e.g. from `.claude/agents/*.md`, their
   framework config, or ask). Agree on a small task taxonomy with the user —
   about five categories, mutually exclusive, matched to their actual work
   (e.g. `coding,debugging,research,writing,review`).
2. Initialise:
   `python skills/smat-vibecoding/smat_team.py init --agents planner,executor,reviewer --categories coding,debugging,research,writing,review`

## Loop (every delegated task)

1. **Classify** the incoming task into one category (deterministic rules or
   your judgement — be consistent).
2. **Dispatch**: `python ... smat_team.py dispatch --category coding` returns
   `{primary, verifier, full_ensemble}`.
   - Send the task to `primary`.
   - If `verifier` is set (blind spot!): have that second agent independently
     check the result; on disagreement, prefer the agent with the higher
     capability estimate unless the verifier shows the rationale is broken.
   - If `full_ensemble` is true: no agent is trustworthy here yet — run all
     of them and reconcile.
3. **Elicit confidence**: ask the executing agent to self-rate 1-5.
4. **Verify the outcome before recording it.** Success must come from a
   checkable signal — tests pass, output accepted by the user, spec satisfied
   — never from the agent's own claim.
5. **Record**: `python ... smat_team.py record --agent executor --category coding --confidence 4 --outcome success`
   The state refreshes automatically every 5 records; routing sharpens as
   evidence accumulates.

## Reading the team

`python ... smat_team.py status` prints the capability matrix (a `!` marks a
blind spot). Interpret it for the user: who leads which category, where
verification fires, which cells are still unobserved.

## Guardrails (from the paper's audits)

- **Cold start is real**: expect near-random routing for roughly the first
  25 tasks; the paper's failure ratio falls from 4.0% to 0.4% between 10 and
  100 warm-up tasks. Do not judge the mechanism before ~5 observations per
  active (agent, category) cell.
- **Never record unverified success** — a self-model fed with unchecked
  claims learns confidence, not competence.
- Blind-spot flags need >= 5 observations by construction; borderline flags
  (rho just under 0.60) can clear at the next refresh — that is expected.
- Keep the taxonomy stable; renaming categories orphans the evidence.
- Do not hand-edit `.smat/state.json`; use `reset` to start over.
