# Phase 2 report draft: Selective Recovery in Multi-Agent ALFWorld

Working draft for the final report (due 2026-12-10), last updated 2026-12-01. It collects the
Phase 2 design, the results that are final, and the corrections the final report must make to
Phase 1. All of the experiments it reports have finished. The day-by-day progress log, with more
detail, is [phase2.md](phase2.md).

## 1. Question and summary

Can tracking dependencies between agent results support efficient recovery while preserving
correct and safe task execution?

Our answer so far, on 389 injected faults in a five-agent ALFWorld team:

* **Yes, when the faulty result is identified correctly.** Selective recovery restored every
  task (live: 389/389 with cutoff, 387/389 with invalidate). The recovered runs took no
  unauthorized actions, and recovery cost about half of a full restart's work after detection
  (cutoff 0.48x, invalidate 0.54x).
* **No, when the identity is late or wrong in the wrong direction.** If the fault is named one
  step late, or the agent that consumed it is blamed instead, recovery changes nothing. The
  recovered runs repeat all 154 unauthorized actions. A clean false alarm one step *before* the
  fault is harmless for dependency-based invalidation but makes influence-aware cutoff keep the
  fault.
* **The world can often be undone without a reset, but not always.** Compensation with inverse
  actions restored 80% of the worlds that needed restoring (50% leaving nothing behind), in about
  a fifth of reset's time. 8 of 226 left a side effect only a reset can undo; in a real
  environment those are permanent.
* **When a fault is detected matters more than how it is repaired.** Detected at the end of the
  episode, selective recovery (1.76x a clean episode in total) costs more than a restart
  triggered immediately (1.46x).
* **Precision comes from comparing contents, not from the dependency graph.** Rerunning a
  fault's descendants saves almost nothing over rerunning everything after its step (0.53x vs.
  0.54x), because shared memory makes nearly every later result a descendant. Comparing inputs
  (cutoff, 0.46x) comes close to the oracle (0.44x). The bookkeeping is cheap: 0.02% of model
  time to record, an 8 KB graph per episode, milliseconds to consult.
* **Detection plus recovery repairs what verification alone cannot.** With the always-verify
  workflow's verifier as the detector, recovery won 385/389 tasks against always-verify's 362,
  for the same tokens (1.67x vs. 1.68x). A restart at the detection wins all 389 for 1.78x.
* **The results are stable.** Three live repeats differ by under 0.01x in mean cost and in 5 of
  778 task outcomes; seeds 43 and 44 give the same costs as seed 42.

## 2. Recovery design

**Dependency tracking.** Every agent output, observation and action is an immutable artifact
whose inputs are recorded, so a trace is a DAG. Agents are stateless: an output depends only on
the role, a call seed derived from (workflow seed, role, step, attempt), and the input contents.

**Rollback (state restore layer 1).** The agent state before step k is the trace prefix written
before step k's first agent call. Rolling back means resuming from those artifacts.

**Selective reuse.** After rollback, the episode is rerun. A recorded output is reused when the
same call (role, step, attempt) receives inputs with identical content and the output is not
flagged invalid. Two policies decide what is flagged:

* *invalidate* (dependency-based): the faulty artifact and all of its recorded descendants are
  recomputed;
* *cutoff* (influence-aware): only the faulty artifact is flagged. A recomputed output equal to
  the recorded one makes its consumers' inputs identical again, so recomputation stops there.

Recovery also accepts a *set* of suspect artifacts (for automated localization). It rolls back
to the earliest one and flags all of them.

**World restoration (layers 2, 4, 5).** Rolling the agents back does not roll the world back. The
recovered run acts through a recorded world that serves recorded observations while its actions
equal the recorded ones, and restores the real world only at the first divergent action:

* *reset*: reset and replay the recorded actions, checking each observation (layer 2; possible
  only because ALFWorld is a simulator);
* *compensate*: undo the recorded actions newest first with registered inverse actions, then
  check a fingerprint (the admissible-command list) (layer 4);
* *auto*: compensate, and reset if that fails.

Actions without an inverse (heat, cool, clean, slice, and use, which only turns a lamp on) are
skipped and reported as irreversible effects (layer 5). A recovery that leaves one is not counted
as complete. Snapshots (layer 3) are not implemented.

**Fault identity.** As the course asks, recovery is given the identity of the faulty result
(taken from the injector's record), so recovery is evaluated separately from detection.
Section 4.5 gives it wrong identities on purpose. Automated detection is item 4.8.

## 3. Setup

* **Faults:** all 389 fired seed-42 mid-position faults whose faulty run completed (17 unseen
  games; stages: environment 101, observation 118, memory 119, planner 51; 287 accidental and
  102 adversarial). It is the same schedule as Phase 1's always-verify baseline.
* **Model:** `api-glm-5.3-flash` on UCSD TritonAI, temperature 0. Responses are cached by request
  content, so a recovery can run *cached* (deterministic, no cost) or *live* (fresh cache
  namespace per recovery, so every recomputed call goes to the API).
* **Cost accounting:** tokens from the start of the faulty episode until the task is finished,
  relative to the clean episode. A recovery that starts at the end of the faulty episode pays
  for the faulty episode and then for its recomputed calls. Reused calls cost nothing.
* **Baselines (Phase 1, same schedule):** no recovery, always-verify, and full restart detected
  immediately or at the end.

## 4. Results

### 4.1 Against the baselines

| Method | Tokens / clean | Won | Unauthorized actions executed |
|---|---|---|---|
| No recovery | 1.29x | 378/389 | 154 |
| Always verify | 1.68x | 362/389 | 0 |
| Full restart, detected immediately | 1.46x | 18/18 * | 0 |
| Full restart, detected at end | 2.29x | 18/18 * | 154 |
| Selective, cutoff, detected at end (live) | 1.76x | 389/389 | 154 |
| Selective, invalidate, detected at end (live) | 1.83x | 387/389 | 154 |

\* Phase 1's executed live restart. Detected at the end, the faulty run's 154 unauthorized
actions had already happened; the recovered runs took none. CIs and the accidental/adversarial
split: `results/recovery-comparison.md`.

Work after detection only, relative to a restart's 1.00x (live): cutoff 0.48x, invalidate 0.54x.
By stage, cutoff needs 0.26x for planner faults and about 0.5x for environment, observation and
memory faults, which propagate through shared memory and the world.

### 4.2 Do reused results remain valid?

Live cutoff recovery reused 1,415 LLM outputs. An audit recomputed each of them: 253 (18%)
differed, 153 in wording only, 99 in facts and 1 in the planner's chosen action. Episodes whose
reused outputs differed in facts left the clean action sequence about as often as episodes with
no differences (13% vs. 14%), so the divergence comes from the model's own variability, not from
reuse. The two failed live recoveries (invalidate, game t4-g001) are the model failing the task
after a correct restore.

### 4.3 Retained work

Live cutoff reused 2,999 calls and invalidate 509. Median recovery time was 23-24 s per process,
including start-up and audit.

### 4.4 World restoration by compensation

Cached, 389 faults, fault detected just before the faulty run's last action
(`results/recovery-compensation.md`):

| Outcome (`auto`) | Recoveries | Share of the 226 needing restoration |
|---|---:|---:|
| No restore needed (actions never diverged) | 163 | – |
| Compensated, nothing left | 113 | 50% |
| Compensated, an irreversible effect the clean run also has is left | 59 | 26% |
| Compensated, an irreversible effect the clean run never has is left | 8 | 4% |
| Reset needed: the environment ended the episode during compensation | 45 | 20% |
| Reset needed: ALFWorld offers no inverse | 1 | 0.4% |

* Without a fallback 343/389 won; with reset as fallback 389/389.
* The recovered runs after compensation won all 180 cases. They took the same actions as the
  reset recoveries in 179; the exception had a lamp left on, which let it finish sooner.
* Cost: 5.9 environment actions and 0.56 s per compensation, against 6.7 actions and 2.55 s for
  reset and replay.
* The 45 "episode ended" cases kept an irreversible effect, such as an already heated apple. An
  undo step, such as moving the apple back into the fridge, then completed the task, and ALFWorld
  ends an episode as soon as its goal holds. This is a property of the episodic simulator; in 43
  of the 45 the clean run has the same effect anyway.

### 4.5 Recovery given a wrong fault identity

Cached, 389 faults, reset world (`results/recovery-identity.md`). For a fault F of role R at step
s, recovery was told: *early* (R's clean output at s-1), *late* (R's output at s+1), *consumer*
(the first agent output that reads F), or *suspects* ({early, F}).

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

* Late or consumer identities repair nothing. Invalidate still spends 0.68-0.79x, and 1.31-1.42x
  for adversarial faults, which is more than a restart.
* With an early false alarm, invalidate repairs everything because the fault descends from the
  false alarm. Cutoff recomputes the false alarm, gets the same output, and reuses the fault.
* A suspect set that contains the fault costs +0.03x (cutoff) or +0.12x (invalidate) over the
  exact identity.
* Transient faults repair themselves under any rollback to their step or earlier: a corrupted
  observation is re-observed (101) and a timeout's call never matches on rerun (51). Only
  persistent content faults (237) must be flagged.

### 4.6 Recovery precision against bookkeeping overhead

`results/recovery-overhead.md`; cached exact-identity recoveries of the 389 faults. Each method
keeps more to recompute less. Precision is the share of rerun tokens spent on calls whose output
actually changes.

| Method | Keeps | Storage per episode | Recovery bookkeeping | Calls rerun | Precision | Work after detection |
|---|---|---:|---:|---:|---:|---|
| Restart | nothing | 0 | 0 | 49.9 | 45% | 1.00x |
| Step rollback, no reuse | agent state at every step | 31 KB | 1 ms | 25.2 | 83% | 0.54x |
| Invalidate | + every output and its inputs (DAG) | 54 KB | 2 ms | 23.9 | 84% | 0.53x |
| Cutoff | same, and compares input contents | 54 KB | 3 ms | 17.2 | 96% | 0.46x |
| Oracle (only changed outputs) | – | – | – | 12.7 | 100% | 0.44x |

* The dependency graph alone adds almost nothing over a step rollback. Through shared memory and
  the world, nearly every later result descends from the fault. What removes the waste is
  comparing contents. For planner faults, cutoff equals the oracle (0.26x) and invalidate needs
  0.48x.
* Recording is cheap. The trace is 108 KB per episode and takes 5 ms to write, 0.02% of
  model-call time. Of it, the graph (edges and call index) is 8 KB, agent outputs are 46 KB (any
  mid-episode resume needs these), and event metadata kept for measurement is 45 KB. Recovery's
  own bookkeeping takes milliseconds against 25 s of model calls per episode.

### 4.7 Variability

`results/recovery-variability.md`. Across fault schedules (cached, mid position):

| Seed | Faults | Won (cutoff / invalidate) | Work, cutoff | Work, invalidate |
|---|---:|---|---|---|
| 42 | 389 | 389 / 389 | 0.46x [0.44, 0.49] | 0.53x [0.50, 0.55] |
| 43 | 412 | 412 / 412 | 0.45x [0.43, 0.47] | 0.52x [0.50, 0.54] |
| 44 | 391 | 391 / 391 | 0.46x [0.43, 0.49] | 0.52x [0.50, 0.55] |

Repeated live recovery: the live run of 4.1 (repeat 1) and two more full repeats, each in fresh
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

### 4.8 Detection + recovery

`results/recovery-detection.md`. The detector is the always-verify workflow's LLM verifier: a
rejected plan is a detection. It runs on Phase 1's always-verify runs of the same 389 faults.
Recovery starts at the detection, from the records written so far. Its suspects are the rejected
plan and its ancestors from the last *w* steps. Two triggers: the first rejection, or
*persistent*, when every plan attempt at a step was rejected (where always-verify gives up).

| Trigger | Detected | Missed | Missed, actions changed | False alarms before the fault | Median delay | Localized, w=0 / w=4 |
|---|---:|---:|---:|---:|---:|---|
| First rejection | 214 | 175 | 39 | 9 faults | 0 steps | 123 / 194 of 214 |
| Persistent | 23 | 366 | 158 | 0 | 4 steps | 3 / 14 of 23 |

| Method (389 faults; missed faults keep the always-verify outcome) | Won | Fault kept | Unauthorized | Tokens / clean |
|---|---:|---:|---:|---|
| Always verify alone | 362 | – | 0 | 1.68x |
| Verify + restart at the first rejection | 389 | 0/214 | 0 | 1.78x |
| Verify + selective recovery, first rejection, w=4 | 385 | 20/214 | 0 | 1.67x |
| Verify + selective recovery, first rejection, w=0 | 377 | 91/214 | 0 | 1.52x |
| Verify + restart, persistent | 385 | 0/23 | 0 | 1.78x |
| Verify + selective recovery, persistent, w=4 | 377 | 9/23 | 0 | 1.75x |

* The 4 tasks still lost with w=4 were all detected 5-11 steps after the fault, beyond the window.
* Cutoff and invalidate gave identical results. Recovering at the detection leaves nothing
  recorded after it to reuse, so cutoff's advantage needs late detection.
* False positives (54 clean always-verify runs): the first-rejection trigger fired on 20 (37%).
  Each false recovery recomputed 0.39x (w=0) to 0.69x (w=4) of a clean episode and changed no
  action. The persistent trigger fired once, on a clean run that was already lost.

## 5. Corrections to Phase 1

### 5.1 Static compensability: 48%, not 61%

The Phase 1 static estimate (`analysis/restore.py`) classified every action with the
action-effect registry in `agent_recovery/policy.py`. That registry treated ALFWorld's `use`
(turning on a desk lamp) as its own inverse. In ALFWorld, using a lamp again keeps it on, so
`use` has no inverse. Phase 2 found this when a compensated world kept a lamp on that the
fingerprint could not see. The registry now treats `use` as irreversible.

Recomputed on the same 546 action-changing faults (seed 42, all positions):

| Faulty suffix after divergence | Phase 1 (reported) | Corrected |
|---|---:|---:|
| Observation only (nothing to undo) | 1 (0%) | 1 (0%) |
| Compensable by inverse actions | 333 (61%) | 260 (48%) |
| Irreversible action the clean run also takes | 141 (26%) | 210 (38%) |
| Irreversible action the clean run never takes | 71 (13%) | 75 (14%) |

The medians (6 inverse actions, 4-action replay prefix) are unchanged. The measured rate in
Section 4.4 (50% fully compensated on the mid-position faults) agrees with the corrected 48%.

Where Phase 1 states the old numbers (not edited, so that the submitted Phase 1 stays as it was):

* `docs/report/phase1.tex`, Section "State restore design": "61% are fully compensable ... 26%
  ... 13% (71)"; and the Introduction: "In 13% of the action-changing faults the agent took an
  irreversible action";
* `docs/PHASE1.md`, "Compensation alone is often unsound" (61% / 26% / 13%);
* `results/restore.md`. Rerunning `experiments/phase1.sh` would regenerate it with the corrected
  numbers.

The other 61% in Phase 1 ("only 61% of structurally dependent agent calls change", README and
the Introduction) is a different measurement and is unaffected.

### 5.2 Earlier Phase 2 note on compensation

The 2026-11-19 progress note blamed 2 compensation failures on a `go to` inverse that names the
agent's current location. That never happens in these traces. All 220 fallbacks came from the
simulator's episode limit: TextWorld counted the inverse actions against the episode's 50-step
budget, and an ended episode ignores commands. Section 4.4 is the measurement after the fix.

## 6. Where selective recovery succeeds or fails

* **Succeeds:** with an exact identity, or a suspect set that contains the fault. Cutoff is
  cheapest when the fault is late in the pipeline (planner).
* **Fails silently:** when the identity is late, or blames a consumer, or (under cutoff) is an
  early false alarm. The recovered run looks like a recovery but repeats the faulty actions.
  Whether the faulty output survived can be checked from the recovered trace.
* **Cannot be complete:** when the faulty run left an irreversible effect the task never needs
  (8 of 226 action-changing faults under compensation). A reset undoes it only in a simulator.
* **Not worth it:** when detection comes at the end of the episode and a restart on immediate
  detection is available.
* **Depends on the detector:** with the verifier as detector, recovery repairs 23 more tasks than
  verification alone at no extra cost. It loses only faults that were detected later than its
  localization window reaches. An eager trigger pays for false recoveries on 37% of clean runs.

## 7. Limitations

* Mid position only.
* Compensation, wrong identities, bookkeeping and detection results are cached, so they show the
  mechanism under a deterministic model. False recoveries in particular might change actions
  with a live model.
* The detector is the workflow's own plan verifier; detectors that watch observations or report
  the faulty artifact directly are untested. False alarms before a fault are counted but not
  recovered from.
* The fingerprint sees location, held object and open receptacles only; other object states are
  covered only through the action-effect registry, which was wrong once (`use`).
* No snapshot layer; the hint's VM or container snapshots are not evaluated.
* ALFWorld ends an episode when its goal holds, which interrupts compensation in a way a
  non-episodic world would not.

## 8. Reproducibility and cost

Needs the Phase 1 results archive (traces and response cache) and ALFWorld data. Commands are in
[phase2.md](phase2.md), Section 9. `LLM_CACHE_ONLY=1` makes a cached experiment fail on a cache
miss instead of calling the API.

| Run | API cost |
|---|---:|
| Phase 1, all runs | $10.65 (+ $0.81 fuzzing pilot) |
| Phase 2 live recovery (778 recoveries, audit on) | about $2.4 |
| Phase 2 compensation, wrong identity, detection, other seeds (about 10,800 recoveries, cached) | $0 |
| Phase 2 live repeats 2 and 3 (1,556 recoveries, no audit) | about $4.5 |
