# Failure Propagation and Recovery in Multi-Agent ALFWorld

A household agent remembers the wrong object location. Which later decisions change, and how much of the task must it repeat to recover? This project studies that question in ALFWorld, a text-based household simulator. We inject faults into a five-agent team, trace how they spread, and test whether the team can reuse earlier work while completing the task safely.

CSE 291A, Fall 2026 · Ho-Yen Wu, Jui-Yen Wang, Meng-Chi Tsai

## How it works

1. **Run and record.** On each step, the observation and memory agents interpret the scene and update shared memory. The constraints agent identifies allowed actions, the planner proposes one, and the verifier checks it. The executor sends an approved, admissible command to ALFWorld. These input–output links form the dependency graph used for recovery. [Workflow](agent_recovery/workflow.py) · [Example traces](results/examples/)
2. **Inject and compare.** Phase 1 changes one environment observation, agent observation, memory update, or plan. Comparing the faulty run with a clean run of the same game shows where the fault first changes reasoning, an executed action, or the task outcome. [Fault injector](agent_recovery/injection.py) · [Phase 1 results](results/phase1-tables.md)
3. **Roll back and recover.** Phase 2 starts from a known faulty output or a set of suspects identified after a verifier rejection. It rolls back to the earliest suspect step. The `invalidate` policy recomputes dependent outputs. The `cutoff` policy can reuse a dependent output once its inputs match the recording again. The simulator can be restored by reset and replay or by undoing actions. When another actor has changed the world, `validate` checks its current state during recovery. [Recovery policies](agent_recovery/recovery.py) · [World restoration](agent_recovery/world.py)

## What we found

| Experiment | Result |
| --- | --- |
| Fault propagation | In 546 of 1,162 injected faults (47%), the team executed a different action. Of those 546, 260 (48%) had only reversible effects according to the action registry. [Restoration analysis](results/restore.md) |
| Selective recovery | Given the faulty output at episode end, live `cutoff` recovery won 389/389 development cases and used 48% of a full restart's tokens **after detection**. On 18 additional held-out games, 368 faults fired across 16 games. With cached model responses, cutoff won 368/368 and used 46% of restart tokens after detection. [Development](results/recovery-comparison.md) · [Held-out](results/heldout-comparison.md) |
| Detection and safety | The verifier flagged 227/368 held-out faults at or after injection. By episode end, the faulty runs had already executed 108 unauthorized actions, even though later recovery repaired every task. [Detection](results/heldout-detection.md) · [Safety outcomes](results/heldout-comparison.md) |
| External changes | Across 982 cases where another actor changed the world, reset and replay erased that change in 58.1% of cases. The `validate` policy erased it in 25.1% and completed 976/982 tasks. [World-drift results](results/drift.md) |

## Run it

From the repository root, create a Python 3.10 environment, run the tests, and verify a bundled trace.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt -r requirements-report.txt
python -m unittest discover -s tests
python verify_trace.py results/examples/clean-valid_unseen-t1-g000-s42.jsonl
```

The default planner uses ALFWorld’s expert hints. You can run a complete episode locally without an API key.

```bash
export ALFWORLD_DATA="$HOME/.cache/alfworld"
alfworld-download
PYTHONHASHSEED=0 python -m agent_recovery --trace demo-oracle.jsonl
python verify_trace.py demo-oracle.jsonl
```

The evaluated team uses `api-glm-5.3-flash` on UCSD TritonAI. For live runs, copy `.env.example` to `.env` and set your credentials. For cached replay, unpack the Phase 1 archive at the repository root and set `LLM_CACHE_ONLY=1`. [Team configurations](configs/) · [Phase 1 traces and response cache](https://drive.google.com/file/d/1veQ9ZARgQkYjpyBHWZhACtSCiFUa6nEH/view?usp=sharing)

## Reproduce the experiments

| Experiment | Entry point |
| --- | --- |
| Fault injection and propagation | [Phase 1 runner](experiments/phase1.sh) · [Phase 1 report](docs/report/phase1_report.pdf) |
| Selective recovery and verifier triggers | [Recovery runner](experiments/run_recovery.py) · [Commands and settings](docs/report/phase2.md#8-reproduce) · [Development study (PDF)](docs/report/291_Final_Report_Group26.pdf) |
| Held-out evaluation | [Held-out runner](experiments/heldout.sh) · [Analysis](analysis/heldout.py) |
| External changes during recovery | [Drift runner](experiments/run_drift.py) · [Analysis](analysis/drift.py) |
