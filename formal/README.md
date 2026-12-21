# Saturate state machines in Lean 4

From the repository root, with the toolchain in `lean-toolchain` installed:

```sh
cd formal
lake build
lake env lean Check.lean
```

The library imports only Lean's `Init`. `Check.lean` lists the logical dependencies of the main proofs (at most `propext`, `Classical.choice`, `Quot.sound`). These are proofs of hand-written transition models, not an extraction from Python or a verification of the interpreter, network, or storage backend.

## Controller

[`Saturate/Controller.lean`](Saturate/Controller.lean) follows [`controller.py`](../saturate/controller.py) from `_observe` through the priority-ordered `step`. Time is in integer seconds after `_tick` normalization. Rates use integer inputs and exact weighted totals; comparisons use rational thresholds, not binary floating point. Moves round ties to even. The jitter draw is an explicit input. Safety holds even outside the RNG's usual 0–4 range.

- `initial_state_valid` and `valid_state_preserved_by_step` establish window and ceiling bounds, phase-specific backoff, direction, anchor, jitter and stall invariants, and the sample cap. A retained positive sample implies the stall detector is armed; this strengthens the invariant for opening a trial on earlier evidence.
- `note_pause_safety` covers calls **with a limit**: clear silence and evidence, preserve ceilings and arming, keep an existing steady phase, reset other phases, and clamp back to the origin of an upward trial. Python cannot return a rollback limit when none was supplied.
- `ceiling_bound_after_cut` relates a `cut:bp` decision to the lowest ceiling after this tick's expiry check, with the configured minimum taking precedence.
- `trial_termination_no_wedge` proves an exit within `bound` actual steps, including cuts, floor collapse, early keeps and reverts. Ticks must be positive and non-parked. For continuous underuse/input starvation (`k = 0`), `bound` must cover the updated inconclusive horizon. Otherwise every tick must be full, not input-bound and deliver at least `k > 0` completions. Allow at least three ticks, enough time to settle, and `k * min(bound, 1024) ≥ limit`. The proof accounts for sample trimming, including the discarded first sample when computing the reading.

**Positive completions alone do not guarantee progress.** At limit 1025 with one completion per full tick, even 1024 retained ticks cannot qualify as evidence. Python can stay in `hold:ack` indefinitely. Parked ticks also freeze trial progress, and an unboundedly increasing tick duration can keep the underuse horizon ahead of elapsed time.

## Breaker

[`Saturate/Breaker.lean`](Saturate/Breaker.lean) models [`_BreakerAttempt` and `Breaker`](../saturate/transport.py) as interleavings of synchronous actions. Attempt IDs denote single-use leases. The FIFO head reserves its place while waiting for the next probe time; `probing` denotes a returned live trial, not a sleeping lock holder. Passive callers retry on wakeup. The shared outage deadline may be infinite; time is integral, and expiry is checked on operations, not by an autonomous timer.

- `epoch_monotonic` and `epoch_on_change`: Python `opens` is the lease epoch and increments **only on a trip**. A failed probe reschedules without extending the outage. A successful probe closes without incrementing `opens`. A separate proof-only generation counts all three changes.
- `stale_epoch_immunity` compares against the state after checking expiry: even a stale call can observe terminal timeout, but it cannot reschedule or release a newer probe.
- `single_probe_mutual_exclusion` counts live leases independently of the lock flag over arbitrary event lists. `no_stranded_probe_on_cancel_or_settle` proves release on every outcome, including expiry. `ready_head_acquires` proves that a scheduled FIFO head can then probe once due in a live outage. Actual progress assumes scheduling, wakeups and eventual settlement or cancellation; the proofs do not prove asyncio fairness.

## Parquet sink

[`Saturate/Sink.lean`](Saturate/Sink.lean) models [`sink.py`](../saturate/sink.py) and [CONTRACT §3](../CONTRACT.md#3-resume-semantics) at the ID level. It assumes stable listings and decode outcomes. Parquet validation, JSONL framing, schema salvage, byte encoding, diagnostic ordering across files and operational I/O failures are outside the model.

- `no_split_brain_resume_reader` compares manifest-first resume with full decoding. Orphans are ignored. Missing, unreadable or conflicting current/legacy manifests fall back to the part. A full decode failure raises for a readable ID projection or accepted manifest; otherwise both paths skip the part. A single such exception prevents **all** output. Valid JSONL files and legacy failures contribute to resume even with no successes. Default `read_errors` is precisely the disjoint error-only difference; historical mode retains healed errors.
- Equality on successful reads assumes `Faithful`: accepted manifests for intact parts report the part's actual success IDs. **A readable but incorrect sidecar is trusted by resume.** `tampered_manifest_counterexample` checks a part containing ID 1 whose sidecar reports ID 2. Conflicting duplicates need no such trust because they are rejected.
- `pending_flush_idempotent_convergence` covers any finite sequence of acknowledged subsets under the same prepared keys followed by full success. It proves convergence to one publication, success and historical-error visibility, and removal of exactly the prepared row and weight prefixes. No unrelated durable decode failure may block the reader. `scan_fallback` covers a missing best-effort manifest. Keys are assumed fresh for append-only use; chunk concatenation must preserve prepared errors. The model tracks acknowledgments, not individual system calls: unacknowledged bytes may be overwritten. It assumes acknowledged files remain durable and the pending object survives retries; a process restart uses resume, not an in-memory pending object.
