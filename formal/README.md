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

**Positive completions alone do not guarantee progress.** At limit 1025 with one completion per full tick, even 1024 retained ticks cannot qualify as evidence. Python can stay in `hold:ack` indefinitely. Parked ticks also freeze trial *accounting* (advancing `opened` without incrementing `ticks` or `underused`), and an unboundedly increasing tick duration can keep the underuse horizon ahead of elapsed time.

## Breaker

[`Saturate/Breaker.lean`](Saturate/Breaker.lean) models [`_BreakerAttempt` and `Breaker`](../saturate/transport.py) as interleavings of synchronous actions. Attempt IDs denote single-use leases. The FIFO head reserves its place while waiting for the next probe time; `probing` denotes a returned live trial, not a sleeping lock holder. Passive callers retry on wakeup. The shared outage deadline may be infinite; time is integral, and expiry is checked on operations, not by an autonomous timer.

- `epoch_monotonic` and `epoch_on_change`: Python `opens` is the lease epoch and increments **only on a trip**. A failed probe reschedules without extending the outage. A successful probe closes without incrementing `opens`. A separate proof-only generation counts all three changes.
- `stale_epoch_immunity` compares against the state after checking expiry: even a stale call can observe terminal timeout, but it cannot reschedule or release a newer probe.
- `single_probe_mutual_exclusion` counts live leases independently of the lock flag over arbitrary event lists. `no_stranded_probe_on_cancel_or_settle` proves release on every outcome, including expiry. `ready_head_acquires` proves that a scheduled FIFO head can then probe once due in a live outage. Actual progress assumes scheduling, wakeups and eventual settlement or cancellation; the proofs do not prove asyncio fairness.

## Parquet and JSONL sinks

[`Saturate/Sink.lean`](Saturate/Sink.lean) models [`_store.py`](../saturate/_store.py), [`sink.py`](../saturate/sink.py), [`jsonl_sink.py`](../saturate/jsonl_sink.py), and [CONTRACT §3](../CONTRACT.md#3-resume-semantics) at the ID level. It assumes stable listings and decode outcomes. Parquet validation, JSONL framing, byte encoding, diagnostic ordering across files and operational I/O failures are outside the model.

- `no_split_brain_resume_reader` proves **unconditionally within the model** (no sidecar faithfulness premise, given the model's stable-snapshot and decode-outcome assumptions) that direct `part-*.parquet` / `part-*.jsonl` resume agrees with full decoding whenever a directory is format-pure and unblocked. Mixed Parquet+JSONL directories (`MixedFormat`) are refused. Missing or unreadable parts are skipped by both paths. A Parquet full-decode failure raises `RuntimeError` (`Blocked`) whenever the part's ID projection is readable; a single such exception prevents **all** output. Valid JSONL error sidecars contribute to resume even with no successes. Default `read_errors` is precisely the disjoint error-only difference; historical mode retains healed errors.
- `jsonl_never_blocked_no_split_brain` formalizes the structural difference between formats: because `part-*.jsonl` validates the whole file atomically (`.jsonlPart (some ids)` or corrupt `.jsonlPart none`), a JSONL-only directory can never enter `Blocked` or `MixedFormat`, so `readOutput` never returns `.error ()` and always equals `.ok (existingIds fs true)`.
- `pending_flush_idempotent_convergence` covers any finite sequence of acknowledged subsets under the same prepared keys (Parquet or JSONL part + error JSONL chunks) followed by full success. It proves convergence to one publication, success and historical-error visibility, and clearing of the buffer only once every authoritative component of `p` is acknowledged (`AllAcknowledged`). No unrelated durable Parquet decode failure may block the reader, and the flush must match the directory's format (`FormatCompatible`). Keys are assumed fresh for append-only use; chunk concatenation must preserve prepared errors.
- `restart_after_partial_flush` models crashes at any point during a flush via `writeOutcome` with independent net surviving storage-landed (`landed`) and client-acknowledged (`acked`, `acked ≤ landed`) masks—capturing ambiguous remote calls whose bytes survived on storage before a timeout or crash (`writeOutcome_compose` covers multi-attempt retry histories without intervening deletion; remote/bucket cleanup may delete unacknowledged keys, so `landed` represents the net surviving whole-key publication at crash time). On fresh restart (discarding the in-memory `_PendingFlush`), resume preserves every acknowledged key and every previously durable success, never introduces a `Blocked` part, agrees exactly with `readOutput`, leaves every unlanded success ID eligible for success-based resume (`existing_ids(..., retry_errors=True)` / `success_ids()`, while a previously errored ID remains skipped under default `retry_errors=False`), preserves already-landed (even unacknowledged) success IDs, preserves error healing, and commutes exactly with fresh disjoint-name shard publications.
