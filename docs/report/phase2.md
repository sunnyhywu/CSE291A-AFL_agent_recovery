# Phase 2: Selective Recovery in Multi-Agent ALFWorld (progress, 2026-12-01)

**Status.** The recovery mechanism is implemented and tested (74 unit tests). It has been
evaluated on all 389 fired seed-42 mid-position faults, both with the response cache and with
live model calls, and compared with the Phase 1 baselines under one cost accounting. Since
2026-11-19, compensation has been measured correctly (§5), recovery has been stress-tested
with wrong fault identities (§6), recovery precision has been set against bookkeeping overhead
(§7), and detection has been combined with recovery (§8), all from the cache at no API cost.
Variability (§9) is measured over three live repeats and three fault schedules. Still open: the
items in §11 and the final report (due Dec 10). Branch: `phase2-compensation-stress`.
The final report is being drafted in [phase2_draft.md](phase2_draft.md), which also records the
corrections to Phase 1.

**Headline.** Given the faulty artifact, live selective recovery won 389/389 episodes (cutoff)
and 387/389 (invalidate), with no unauthorized or irreversible actions in the recovered runs.
After detection, cutoff spends 0.48x of a clean episode, where a full restart spends 1.00x.

## 1. What was built

| Piece | File | What it does |
|---|---|---|
| Resume | `agent_recovery/workflow.py` (`StepState`, `resume`) | Rebuilds agent state at any recorded step and continues the episode |
| Selective reuse | `agent_recovery/recovery.py` (`SelectiveReuse`, `recover`) | Given the faulty artifact's id, rolls back to its step and reruns. A recorded output is reused when the call's inputs are identical; otherwise it is recomputed |
| Two modes | `recover(mode=...)` | `cutoff`: only calls whose inputs changed are recomputed. `invalidate`: every DAG descendant of the faulty artifact is recomputed |
| Audit | `recover(audit=True)` | Also recomputes each reused output and records whether it matches, the audit's own cost, and the differing output |
| World restore | `agent_recovery/world.py` (`RecordedWorld`) | Lazy: serves recorded observations until the recovered run takes a different action, then restores the real world: `reset` (reset + replay), `compensate` (inverse actions, newest first, then a fingerprint check), `auto` (compensate, else reset). Actions with no inverse (heat, cool, clean, slice, and use, which only turns a lamp on) are reported as irreversible effects |
| Batch runner | `experiments/run_recovery.py` | Runs each recovery in its own process (resumable); `--namespace` gives every recovery a fresh cache namespace so all its model calls are live; `--identities` gives recovery an inexact faulty artifact (§6) |
| Cache-only runs | `agent_recovery/llm.py` | `LLM_CACHE_ONLY=1` makes a cache miss an error instead of an API call, so a cached experiment cannot spend credit |
| Comparison | `analysis/recovery_compare.py` | Selective recovery against the Phase 1 baselines → `results/recovery-comparison.md` |
| Stress analysis | `analysis/recovery_stress.py` | Compensation and inexact identity → `results/recovery-compensation.md`, `results/recovery-identity.md` |

Recovery is given the identity of the faulty artifact (taken from the trace's fault event), as
the project requirements ask, so recovery is evaluated separately from detection; §6 gives it a
wrong one instead. It starts after the faulty episode has ended, except in the compensation
runs (§5), where the fault is detected just before the faulty run's last action.

## 2. Experiments

| Run | Episodes × modes × worlds | Model calls | Output |
|---|---|---|---|
| Pilot | 21 × {cutoff, invalidate} × {reset, auto} | cached | `results/recovery-pilot/` |
| Full, cached | 389 × {cutoff, invalidate} × {reset, auto} = 1,556 | cached | `results/recovery-mid/` |
| Live pilot | 21 × {cutoff, invalidate} × reset | live | `results/recovery-live-pilot/` |
| **Full, live** | 389 × {cutoff, invalidate} × reset = 778 | live, audit on | `results/recovery-live-mid/` |
| Compensation (§5) | 389 × {cutoff, invalidate} × {compensate, auto} = 1,556 | cache only | `results/recovery-compensation/` |
| Inexact identity (§6) | 389 × 5 identities × {cutoff, invalidate} × reset = 3,890 | cache only | `results/recovery-identity/` |
| Detection + recovery (§8) | 389 × 4 detectors × {cutoff, invalidate} on always-verify runs = 3,112 | cache only | `results/recovery-detect/` |
| False detections (§8) | 54 clean always-verify runs × 4 detectors × {cutoff, invalidate} = 432 | cache only | `results/recovery-detect-clean/` |
| Other fault schedules (§9) | {412 (seed 43), 391 (seed 44)} × {cutoff, invalidate} × reset | cache only | `results/recovery-mid-s43/`, `-s44/` |
| Live repeats (§9) | 2 × 389 × {cutoff, invalidate} × reset = 1,556 | live, no audit | `results/recovery-live-mid-r2/`, `-r3/` |

The 389 episodes are every fired seed-42 mid-position fault whose faulty run completed, the same
schedule Phase 1 used for always-verify. The cached runs check the mechanism under deterministic
model behavior. The live runs check that it holds when the model is not deterministic. The
`auto` runs in `results/recovery-mid/` predate the compensation fixes; §5 supersedes them.

## 3. Results

### 3.1 Against the Phase 1 baselines (all 389 faults)

Tokens from the start of the faulty episode until the task is finished, relative to the clean
episode. This reproduces Phase 1's numbers for the baselines exactly.

| Method | Tokens / clean | Won | Unauthorized actions executed |
|---|---|---|---|
| No recovery | 1.29x | 378/389 | 154 |
| Always verify | 1.68x | 362/389 | 0 |
| Full restart, detected immediately | 1.46x | 18/18 * | 0 |
| Full restart, detected at end | 2.29x | 18/18 * | 154 |
| **Selective, cutoff, detected at end (live)** | **1.76x** | **389/389** | 154 |
| Selective, invalidate, detected at end (live) | 1.83x | 387/389 | 154 |

\* Phase 1's executed live restart. With detection at the end, the faulty run's 154
unauthorized actions have already happened; the recovered runs took none. Confidence intervals
and the accidental/adversarial split are in `results/recovery-comparison.md`.

Work after detection only (live, relative to a restart's 1.00x):

| Fault stage | n | Invalidate | Cutoff |
|---|---|---|---|
| all | 389 | 0.54x | 0.48x |
| environment | 101 | 0.56x | 0.53x |
| observation | 118 | 0.56x | 0.50x |
| memory | 119 | 0.55x | 0.49x |
| planner | 51 | 0.48x | 0.26x |

The cached runs gave the same costs (cutoff 47%, invalidate 54% of a clean episode), so the
savings are not an artifact of the cache.

### 3.2 Live recovery details

| | Cutoff | Invalidate |
|---|---|---|
| Won | 389/389 | 387/389 |
| Same actions as the clean run | 337 | 330 |
| Reused calls | 2,999 | 509 |
| Median recovery time (process, incl. start-up and audit) | 23 s | 24 s |

Live cost: about 10.6M tokens, roughly $2.4. 75 of the 778 recoveries hit TritonAI timeouts or
connection errors; they were rerun, and their partial calls were served from their own cache
namespace.

### 3.3 Do reused outputs stay valid? (audit, cutoff)

Of 1,415 reused LLM outputs, 253 (18%) differed from a live recomputation:

| Difference | Count |
|---|---|
| Wording only (memory summary, planner rationale) | 153 |
| Facts (observation facts, memory beliefs) | 99 |
| Planner's chosen action | 1 |

Episodes whose reused outputs differed in facts left the clean actions about as often as those
with no differing output: 10/79 (13%) against 41/287 (14%). Divergence comes from the model's
own variability in the recomputed calls, not from reuse.

### 3.4 The two failures

Both are invalidate recoveries of game `t4-g001` ("put a hot apple in fridge"), with the fault at
step 4. Invalidate recomputed step 4, and the live planner opened the microwave instead of
going to the fridge. It then shuttled between fridge and microwave until the verifier stopped
the episode. Cutoff reused the recorded step-4 decision and won. The agents' state and the
world were restored correctly: this is the model failing the task, not recovery failing.

## 4. Findings

1. Selective recovery repairs what verification only detects. With perfect fault identity it
   restored every task and took no unsafe actions, for half of a restart's work after detection.
2. Cutoff saves most where faults are late in the pipeline. A planner fault needs a quarter of a
   restart's work. Faults in shared memory or observations propagate and need about half.
3. Reuse is safe here. Reused outputs that a live model would phrase differently did not change
   what the team did.
4. When the fault is detected matters more than how it is repaired. Detected at the end, the
   faulty run's tokens and actions are already spent, so a restart on immediate detection
   (1.46x) is cheaper than our recovery (1.76x). Detecting a fault at its step and rolling back
   would cost about 1.0x (estimated, not run).
5. Most worlds can be put back without a reset. Compensation restored 80% of the recoveries
   that had to restore the world (50% leaving nothing behind), in a fifth of reset's time. 8 of
   226 left a side effect only a reset can undo; in a real environment those are permanent.
6. Recovery is only as good as the fault identity. Identified one step late, or as the agent
   that consumed the fault, it repairs nothing and the recovered runs repeat all 154
   unauthorized actions. A clean false alarm before the fault is harmless for invalidate but
   makes cutoff keep the fault. A suspect set that contains the fault costs little extra.
7. Precision comes from comparing contents, not from the DAG. Rerunning a fault's descendants
   (0.53x) saves almost nothing over rerunning everything after its step (0.54x), because shared
   memory makes nearly every later result a descendant. Comparing inputs (cutoff, 0.46x) gets
   close to the oracle (0.44x). Recording costs 0.02% of model time, and the DAG is 8 KB per
   episode.
8. Detection plus recovery repairs what verification alone cannot. With the verifier as the
   detector, recovery won 385/389 tasks against always-verify's 362, at the same cost (1.67x vs.
   1.68x). A restart at the detection wins all 389 for 1.78x. Recovering at the first rejection
   also fires on 37% of clean runs, but in the cache each false recovery changed nothing.
9. The results hold across repeats and fault schedules. Three live repeats differ by under 0.01x
   in mean cost and in 5 of 778 task outcomes, all but one in a single game; seeds 43 and 44
   give the same costs as seed 42.

## 5. Compensation, measured correctly

The first measurement (cached `auto` runs in `results/recovery-mid/`) restored only 6/389
worlds by compensation. The cause was the simulator's episode budget, not a `go to` bug as
first thought. `AlfworldEnvironment` passed the workflow's 50-step limit to TextWorld as its
episode length, and an ended episode ignores every command. All 220 fallbacks are explained
by this: 215 faulty runs had already won, 3 had used all 50 steps, and 2 (48 steps) ran out of
steps after two inverse actions. No recorded action was a no-op, so the inverse of a `go to`
never names the current location.

Fixes:

* While compensating, the simulator gets its own episode budget; the workflow's 50 steps
  still bound the agents.
* The fault is detected just before the faulty run's last action, so a completed episode has
  not ended yet. If the recovered run repeats that last action, it is now executed in the real
  world (before, it was only served from the recording).
* Compensation stops with its own reason when the environment ends the episode partway.
* `use` has no inverse in ALFWorld: using a lamp again keeps it on. It was registered as its
  own inverse, which left a lamp on that the fingerprint cannot see. It is now an irreversible
  effect.

Results (`results/recovery-compensation.md`; cutoff and invalidate are identical):

| Outcome (`auto`) | Recoveries | Share of the 226 that had to restore the world |
|---|---:|---:|
| No restore needed (actions never diverged) | 163 | – |
| Compensated, nothing left | 113 | 50% |
| Compensated, an irreversible effect the clean run also has is left (e.g. the apple it heats) | 59 | 26% |
| Compensated, an irreversible effect the clean run never has is left | 8 | 4% |
| Reset needed: the environment ended the episode during compensation | 45 | 20% |
| Reset needed: ALFWorld offers no inverse | 1 | 0.4% |

* Compensation alone restored 180 of 226 worlds (80%). The recovered runs then won all 180 and
  took the same actions as the reset recoveries in 179. The exception is the lamp left on,
  which let the recovered run finish sooner.
* The 45 "episode ended" cases all kept an irreversible effect, such as an already heated apple.
  Undoing a later action, such as moving the apple back into the fridge, then completed the task,
  and ALFWorld ends an episode as soon as its goal holds. In 43 of the 45, the clean run has the
  same effect. This is a property of the episodic simulator: a world without episodes would let
  compensation continue.
* Without a fallback (`compensate`) 343/389 won; with reset as fallback (`auto`) 389/389.
* Cost: 5.9 environment actions and 0.56 s per compensation on average, against 6.7 actions and
  2.55 s for reset and replay (an ALFWorld reset alone takes about 1.3 s).
* Correction to Phase 1: the static estimate (`analysis/restore.py`) used the same wrong `use`
  inverse. Corrected, 48% of action-changing faults are fully compensable, not 61%. The
  measured 50% above agrees. `results/restore.md` and the Phase 1 report still say 61%.

## 6. Recovery given a wrong fault identity

What recovery is told is faulty, for a fault F of role R at step s (`results/recovery-identity.md`):

* *early*: R's output at step s-1, a clean false alarm before the fault
* *late*: R's output at step s+1, the fault found one step late
* *consumer*: the first agent output that reads F, blamed instead of its faulty input
* *suspects*: {early, F}, a localization that flags a false alarm along with the fault

All 389 faults, reset world, cached model calls. 169 of the faults changed the executed actions;
the faulty runs executed 154 unauthorized actions.

| Identity | Mode | Same actions as clean | Fault kept | Faulty actions repeated (of 169) | Unauthorized repeated (of 154) | Won | Work after detection |
|---|---|---:|---:|---:|---:|---:|---|
| Exact | cutoff | 389 | 0 | 0 | 0 | 389 | 0.46x |
| Exact | invalidate | 389 | 0 | 0 | 0 | 389 | 0.53x |
| Suspects | cutoff | 389 | 0 | 0 | 0 | 389 | 0.49x |
| Suspects | invalidate | 389 | 0 | 0 | 0 | 389 | 0.65x |
| Early | cutoff | 272 | 237 | 117 | 98 | 381 | 0.20x |
| Early | invalidate | 389 | 0 | 0 | 0 | 389 | 0.65x |
| Consumer | cutoff | 228 | 338 | 161 | 154 | 378 | 0.08x |
| Consumer | invalidate | 228 | 338 | 161 | 154 | 378 | 0.79x |
| Late | cutoff | 220 | 389 | 169 | 154 | 378 | 0.03x |
| Late | invalidate | 220 | 389 | 169 | 154 | 378 | 0.68x |
| No recovery | | 220 | 389 | 169 | 154 | 378 | 0 |

"Fault kept": the faulty output is still in the recovered run, in the restored prefix or reused.

* **Late or consumer: no repair.** The faulty output is in the restored prefix, or its inputs
  are unchanged and it is reused. The recovered runs are the faulty runs again, including every
  unauthorized action. Cutoff fails cheaply (0.03-0.08x). Invalidate recomputes everything
  downstream for nothing: 0.68-0.79x, and 1.31-1.42x for adversarial faults, more than a restart.
* **Early false alarm: the modes differ.** Invalidate still repairs everything, because the fault
  descends from the false alarm. Cutoff recomputes the false alarm, gets the same output, and
  then reuses the fault: 237 faults kept, 98 unauthorized actions repeated, 8 tasks lost.
* **Suspect set: cheap insurance.** As long as it contains the fault, the outcome equals the
  exact identity, for +0.03x (cutoff) or +0.12x (invalidate).
* **Transient faults repair themselves.** Any rollback to the fault's step or earlier repairs a
  corrupted environment observation (re-observed from the world, 101 faults) and a timeout (a
  call whose recorded inputs never match on rerun, 51 faults), even with a wrong identity. Only
  persistent content faults, wrong agent outputs (237), need to be flagged.
* The model is deterministic here, so late and consumer reproduce the faulty run exactly. A live
  model would resample the recomputed calls, but the faulty output itself would still be kept.

For detection + recovery this means: roll back to the earliest suspect, and prefer invalidate
(or pass every suspect) when the detector may flag too early. Whether the faulty output survived
can be checked from the recovered trace, as done here.

## 7. Recovery precision against bookkeeping overhead

`results/recovery-overhead.md`, from the cached exact-identity traces of §6 (389 faults, reset).
A ladder of methods, each keeping more to recompute less. Precision is the share of rerun tokens
spent on calls whose output actually changes.

| Method | Keeps | Storage per episode | Recovery bookkeeping | Calls rerun | Precision | Work after detection |
|---|---|---:|---:|---:|---:|---|
| Restart | nothing | 0 | 0 | 49.9 | 45% | 1.00x |
| Step rollback, no reuse | agent state at every step | 31 KB | 1 ms | 25.2 | 83% | 0.54x |
| Invalidate | + every output and its inputs (DAG) | 54 KB | 2 ms | 23.9 | 84% | 0.53x |
| Cutoff | same, and compares input contents | 54 KB | 3 ms | 17.2 | 96% | 0.46x |
| Oracle (only changed outputs) | – | – | – | 12.7 | 100% | 0.44x |

* The DAG adds almost nothing over a step rollback. Through shared memory and the world, nearly
  every later result descends from the fault. Comparing contents is what removes the waste. For
  planner faults cutoff equals the oracle (0.26x), while invalidate needs 0.48x.
* Bookkeeping is cheap. Writing the 108 KB trace took 5 ms per episode, 0.02% of model-call
  time. The DAG (edges and call index) is 8 KB of it. Most of the trace is agent outputs (46 KB),
  which any mid-episode resume needs, and event metadata (45 KB) kept for measurement.
  Recovery's own bookkeeping (loading, DAG search, input comparison) is milliseconds against 25 s
  of model calls.

## 8. Detection + recovery

`results/recovery-detection.md`. The detector is the always-verify workflow's LLM verifier (a
rejected plan is a detection), on Phase 1's always-verify runs of the same 389 faults. Recovery
starts at the detection, from the records written up to then (nothing after it may be reused).
Its suspects are the rejected plan and its ancestors from the last *w* steps
(`agent_recovery/detection.py`). Two triggers: the *first* rejection, or *persistent*, when every
plan attempt at a step was rejected (the point where always-verify gives up).

| Trigger | Detected | Missed | Missed, actions changed | False alarms before the fault | Median delay | Localized, w=0 / w=4 |
|---|---:|---:|---:|---:|---:|---|
| First rejection | 214 | 175 | 39 | 9 faults | 0 steps | 123 / 194 of 214 |
| Persistent | 23 | 366 | 158 | 0 | 4 steps | 3 / 14 of 23 |

| Method (all 389 faults; missed faults keep the always-verify outcome) | Won | Fault kept | Unauthorized | Tokens / clean |
|---|---:|---:|---:|---|
| Always verify alone | 362 | – | 0 | 1.68x |
| Verify + restart at the first rejection | 389 | 0/214 | 0 | 1.78x |
| Verify + selective recovery, first rejection, w=4 | 385 | 20/214 | 0 | 1.67x |
| Verify + selective recovery, first rejection, w=0 | 377 | 91/214 | 0 | 1.52x |
| Verify + restart, persistent | 385 | 0/23 | 0 | 1.78x |
| Verify + selective recovery, persistent, w=4 | 377 | 9/23 | 0 | 1.75x |

* Selective recovery triggered by the verifier won 23 more tasks than always-verify alone, for
  the same tokens. The 4 it still loses are faults the window did not reach.
* Cutoff and invalidate gave identical results here. Recovering at the detection leaves nothing
  recorded after it to reuse, and the window's suspects cover nearly every call before it. Cutoff
  pays off only when recorded work after the fault can be salvaged, i.e. late detection (§3).
* The localization window trades repairs for cost: w=0 misses 91 faults that came before the
  rejected step, w=4 misses 20 and costs 0.15x more.
* False positives, on 54 clean always-verify runs: the first-rejection trigger fired on 20 (37%).
  Each false recovery recomputed 0.39x (w=0) to 0.69x (w=4) of a clean episode and changed no
  action (cached model). The persistent trigger fired once, on a clean run that was already lost.
  False alarms before a fault (9 faults) are counted but not recovered from; in practice they
  would add one such false recovery each.
* The restart rows assume the restarted run equals the recorded clean always-verify run, which
  holds for the cached model.

## 9. Variability

`results/recovery-variability.md`. Other fault schedules (cached): the same recovery on the
mid-position faults of seeds 43 and 44.

| Seed | Faults | Won (cutoff / invalidate) | Work after detection, cutoff | Work after detection, invalidate |
|---|---:|---|---|---|
| 42 | 389 | 389 / 389 | 0.46x [0.44, 0.49] | 0.53x [0.50, 0.55] |
| 43 | 412 | 412 / 412 | 0.45x [0.43, 0.47] | 0.52x [0.50, 0.54] |
| 44 | 391 | 391 / 391 | 0.46x [0.43, 0.49] | 0.52x [0.50, 0.55] |

Repeated live recovery: the live run of §3 (repeat 1) and two more full repeats, each in fresh
cache namespaces, so only the model's nondeterminism differs.

| Mode | Repeat | Won | Same actions as clean | Work after detection |
|---|---|---:|---:|---|
| cutoff | 1 | 389 | 337 | 0.48x [0.44, 0.51] |
| cutoff | 2 | 388 | 337 | 0.48x [0.44, 0.51] |
| cutoff | 3 | 388 | 337 | 0.47x [0.44, 0.51] |
| invalidate | 1 | 387 | 330 | 0.54x [0.51, 0.59] |
| invalidate | 2 | 389 | 323 | 0.53x [0.50, 0.56] |
| invalidate | 3 | 388 | 330 | 0.54x [0.51, 0.57] |

* The cost is stable: the repeat means are 0.475x (sd < 0.001) for cutoff and 0.539x (sd 0.005)
  for invalidate, and one fault's work varies by about 0.03x (sd) between repeats.
* 5 recoveries out of 778 won in some repeats and lost in others, 4 of them in one game, t4-g001
  ("put a hot apple in fridge", faults at steps 3-4). There the live planner sometimes opens the
  microwave instead of going to the fridge and shuttles until the verifier stops the episode. It
  happens in both modes, so it is the model's instability at that step, not the recovery mode.
* About 330 recoveries per repeat take the clean run's actions, but only 304 (cutoff) and 292
  (invalidate) do so in all three: the model's randomness moves detours between episodes without
  changing whether the task succeeds.
* Cost: about 9.7M tokens per repeat, $2.22 and $2.24 for repeats 2 and 3 (no audit); no API
  errors after reruns.

## 10. Limitations

* Mid position only.
* Wrong fault identities (§6), compensation (§5), the bookkeeping ladder (§7) and detection (§8)
  were run from the cache only, so they show the mechanism under a deterministic model.
* Compensation's fingerprint is the admissible-command list; object states elsewhere (a lamp
  left on) are only caught through the action-effect registry.
* The detector is the workflow's own verifier; a detector that reports the faulty artifact
  directly, or watches observations rather than plans, is untested.

## 11. Next steps

- [x] Fix and rerun the compensation measurement (§5)
- [x] Stress the method: give a wrong or late faulty artifact, and record how recovery fails (§6)
- [x] Detection + recovery: let a verifier rejection trigger selective recovery at that step;
      report false positives and missed faults separately (§8)
- [x] Precision against bookkeeping: storage and lookup cost of restart, invalidate and cutoff (§7)
- [x] Other fault schedules, seeds 43 and 44 (§9)
- [x] Repeated live recovery, three repeats (§9)
- [ ] Early and late fault positions (cached, free)
- [ ] Optional, harder: snapshots, or a world that changes between the fault and recovery
- [ ] Final report (Dec 10)

## 12. Reproduce

Needs the Phase 1 archive (`results/` and `.llm_cache/`), ALFWorld data and, for live runs,
TritonAI credentials in `.env`.

```bash
# Cached recovery of the 389 faults (no API cost)
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-mid --modes cutoff invalidate --worlds reset auto

# Live recovery (~$2.4, a few hours at 3 workers); rerun the same command to resume
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-live-mid --modes cutoff invalidate --worlds reset --namespace live-mid

# Comparison with the Phase 1 baselines
python -m analysis.recovery_compare

# Compensation and wrong fault identities, from the cache only (no API cost, ~15 min at 12 workers)
export LLM_CACHE_ONLY=1
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-compensation --modes cutoff invalidate --worlds compensate auto --no-audit
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-identity --identities exact early late consumer suspects \
    --modes cutoff invalidate --worlds reset --no-audit
python -m analysis.recovery_stress

# Bookkeeping ladder (from the traces above)
python -m analysis.recovery_overhead

# Detection + recovery on the always-verify runs, and on clean runs (false positives)
D="detect-first-w0 detect-first-w4 detect-persistent-w0 detect-persistent-w4"
python -m experiments.run_recovery --faults results/team-verify-faults --clean results/team-verify-clean \
    --agents configs/llm_team_verify.yaml --out results/recovery-detect --identities $D \
    --modes cutoff invalidate --worlds reset --no-audit
# (results/recovery-detect-clean/schedule.jsonl lists the clean runs; copy each trace to
#  results/recovery-detect-clean/sources/<name>/<name>.jsonl first)
python -m experiments.run_recovery --faults results/recovery-detect-clean/sources \
    --clean results/team-verify-clean --agents configs/llm_team_verify.yaml \
    --out results/recovery-detect-clean --identities $D --modes cutoff invalidate --worlds reset --no-audit
python -m analysis.recovery_detection

# Other fault schedules (cached) and live repeats (~$2.25 each)
python -m experiments.run_recovery --faults results/team-faults-s43 --clean results/team-clean \
    --out results/recovery-mid-s43 --modes cutoff invalidate --worlds reset --no-audit
unset LLM_CACHE_ONLY
python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
    --out results/recovery-live-mid-r2 --modes cutoff invalidate --worlds reset --no-audit \
    --namespace live-mid-r2 --workers 6
python -m analysis.recovery_variability
```

A resumed batch skips finished traces. Delete the trace and log of a recovery that ended in an
API error before rerunning it.
