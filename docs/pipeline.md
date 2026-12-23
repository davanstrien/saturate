# How the pipeline works

This page describes how rows get from your input, through the model endpoint, into the output:
`through()` (`saturate/pipeline.py`) and `drain()` (`saturate/writer.py`). The first half explains
the design in plain terms; the appendix holds the details reviewers need.

## In one paragraph

The work is split into a few small, separate jobs that hand rows to each other through queues.
Reading the input and writing the output run on their own threads, so a slow input or a slow
remote write never blocks the requests in flight. One unified `backlog=` limit bounds rows from
feeder admission through writer acceptance (plus an independent reader read-ahead of up to
`min(64, backlog)` rows), and every way a run can stop is handled so that completed rows are kept.

## The jobs

```text
  input ──▶ reader ──▶ feeder ──▶ one task per row ──▶ drain ──▶ writer ──▶ output
          (thread)                  (request + parse)             (thread)
```

| job | does | runs on |
|---|---|---|
| **reader** | reads rows from your input (applying `order=` when set) and hands each over as soon as it is read | its own thread, so a slow input never blocks requests |
| **feeder** | starts a task for each row, when there is backlog room | the event loop |
| **row task** | builds the request, waits for a window slot, sends it, parses the reply | the event loop (`to_request` can run in threads) |
| **drain** | takes finished rows and hands them to the writer | the event loop |
| **writer** | the only code that mutates the sink (`append`, `append_error`, `flush`) | its own thread, so a slow write never blocks requests |

## A row's life

1. The **reader** reads the row from your input (after `skip_done`, and after `order=` if set)
   and hands it over straight away (it reads at most `min(64, backlog)` rows ahead of the feeder).
2. The **feeder** waits until there is room in `backlog`, then starts the row's task.
3. The **row task** calls your `to_request` to build the request body.
4. It waits for a free **slot** in the window, the number of requests allowed in flight at once,
   which the controller adjusts as the run goes.
5. It sends the request (with retries and the circuit breaker), then gives the slot back straight
   away, so the next row can go.
6. It calls your `parse` on the reply and puts the finished `Done` row in the results queue. From
   this moment the row counts as **finished**: whatever happens next, it will be handed to the
   writer.
7. **drain** takes it from the queue and hands it to the **writer**, which runs the single
   acceptance boundary on the writer thread:
   - On success (`done.error is None`), it calls `sink.append(id, payload)` (stripping reserved
     `"id"` / `"error"` keys from `payload`). If `append()` raises `RowRejected` (e.g. schema,
     JSON, or filename mismatch), the row becomes a per-row failure (`error_kind="schema"`) rather
     than aborting the run.
   - On failure (HTTP, `to_request()`, `parse()`, or `RowRejected`), the writer applies
     `fail_fast` (below) and routes accepted failures to `sink.append_error(id, error)` when the
     sink implements `ErrorSink`.
   - `ParquetSink` and `JsonlSink` flush automatically inside `append`/`append_error` on
     `flush_every` rows, `flush_bytes` soft estimated payload bytes (128 MiB default; `None`
     disables), buffered encoded error bytes reaching 16 MiB, or `flush_interval_s` (10 s local,
     60 s remote; `0` disables). When no new row arrives, the writer calls `flush()` once the
     oldest buffered row's interval is up.

## What keeps memory and concurrency in check

| limit | what it caps |
|---|---|
| the window | requests in flight; the controller tunes it |
| the prepare limit | request bodies built but not yet sent (bodies can be large: images, audio) |
| the unified `backlog=` limit | total rows from feeder admission through writer acceptance (downstream of `order=`, so `sort_window` never deadlocks against a small `backlog=`), while the reader thread adds at most `min(64, backlog)` rows of read-ahead (up to `backlog + min(64, backlog)` rows total across reader + pipeline + writer). Sustained backlog wait contributes to the `sink` bottleneck verdict and `SINK-BOUND: …` hint once ≥30% of ticks (at least 3) are sink-bound |
| `flush_bytes` (`ParquetSink` / `JsonlSink`) | soft per-part estimated payload trigger (128 MiB default, checked after append, allowing single-row overshoot); triggers part flushes rather than bounding total process RAM |

## When something goes wrong

Finished rows (step 6) are always handed to the writer. What happens to the others depends on what
failed:

| what failed | rows in flight | finished rows | then |
|---|---|---|---|
| your input raised an error | finish normally | handed to the writer (failures still held by `fail_fast` are discarded so a re-run retries them) | the input's error is raised |
| the endpoint is gone (breaker gave up, or another `FatalTransportError`) | cancelled | handed to the writer (failures still held by `fail_fast` are discarded) | that error is raised |
| `fail_fast` tripped (first N completed rows all failed, or normal EOF with >0 failures and 0 successes) | cancelled | 0 errors stored so a fixed re-run retries them | `FatalTransportError` is raised |
| writing the output failed (`append`/`append_error`/`flush` raised a non-`RowRejected` error) | cancelled | as many as were written | the write error is raised |
| you cancelled (Ctrl-C) | cancelled | handed to the writer (failures still held by `fail_fast` are discarded) | the cancellation continues |

`fail_fast` is owned by `drain()` (default `32` in `pump()`, `0` in direct `drain()` unless
passed; disabled when `<= 0` or `retry_errors=True`). Before the first row is accepted by
`sink.append()`, failures (HTTP, `to_request()`, `parse()`, and `RowRejected`) are held in memory.
Once the first row succeeds, every held failure is flushed to `append_error()` (if the sink
implements `ErrorSink`) and subsequent failures go straight to `append_error()`. If `fail_fast`
failures occur before any success — or the stream ends cleanly with 0 successes and at least one
failure — `drain()` discards the held failures and raises `FatalTransportError`. If the run
instead aborts or is cancelled before any success, held failures are also discarded silently so a
re-run retries them. Zero-row and all-resumed runs succeed normally.

If two things fail, the first one is the error you see; later ones are logged. A second Ctrl-C
stops waiting: `drain` raises at once while the hand-over and writes carry on in the background
(finished rows are still written, in order; a write already in progress finishes, never half a
file). Rows cancelled in flight were still work for the engine; the policy trades that for
stopping promptly.

## How it is checked

- The contract tests (`tests/test_contract.py`, `pytest -m 'not internals'`) pin the table above
  through public entry points.
- `bench/` measures throughput, CPU per row and event-loop blocking from the outside, locally and
  on a real engine ([bench/README.md](../bench/README.md)).

---

## Appendix: details for reviewers

**Usage.**

```python
async with through(client, rows, to_request, parse) as results:  # pure stream of finished rows
    stats = await drain(results, sink, fail_fast=32)
```

`through()` is a pure streaming async context manager (no `fail_fast` parameter): anyio does not
allow yielding from inside a task group in an async generator. `through` and `drain` stay
separate so they can be used apart; `pump()` is the one-liner. `drain` still accepts any async
iterable of `Done` rows.

**Where a row becomes "finished".** Step 6: `parse` and the put into the results queue run with no
`await` between them, and the queue is unbounded (the backlog limit is the bound), so the put
never waits. No row can be parsed and then lost before it is queued.

**Slots never move between tasks.** A row task acquires and releases its own slot (`_Slot` in
`saturate/core.py`).

**Prepare and unified backlog limits.** The feeder takes one of each per row before starting the
row's task. The prepare limit is returned right before the row's first wire send (once it holds
its window slot and breaker permission, so prepared bodies stay bounded while paused on an open
breaker). When `results` is read directly without `drain()`, `Results` releases the backlog permit
when a `Done` is taken from `results`. When `drain()` consumes a `through()` `Results` instance
(`isinstance(results, Results)`), `drain()` calls `results.defer_release()`, leaves `_Writer`'s
internal queue unbounded, and releases backlog permits only after the writer thread finishes
processing each batch — so `backlog=` bounds the entire span from feeder admission through
writer acceptance with no hidden second queue (the reader thread holds a separate semaphore of
size `min(64, backlog)` ahead of the feeder, so total buffered rows across reader + pipeline +
writer stay within `backlog + min(64, backlog)`). Default backlog size: the controller's maximum
window + 2048 rows (`through(backlog=)` / `pump(backlog=)` sets it; `backlog >= 1`). Time spent
waiting on it feeds the `sink` wait counter (`bound_by="sink"` once admission is underused and
wait dominates). A row task cancelled before it starts cannot return its limits; both belong to
the run and are thrown away with it.

**Fatal errors without cancelling drain.** The feeder runs in one task and the row tasks are its
children; all of them run inside the run's own cancel scope. A stop or a fatal error cancels that
scope only, and a stop that comes before the feeder has started holds too. A fatal error also
records the failure and puts the `_END` sentinel in the results queue (the queue is never closed);
drain keeps going until it has taken everything queued; `through()` raises the recorded error when
the caller leaves the `async with`.

**Cancellation.** saturate runs under `asyncio.run`, so a Ctrl-C arrives as a native
`CancelledError`, which anyio's shield does not stop. `drain` catches it and runs its cleanup as a
separate task under `asyncio.shield` inside `anyio.CancelScope(shield=True)` (so an enclosing
AnyIO cancel scope such as `move_on_after` does not re-fire as a spurious second cancel): stop the
producers, take every row left in the queue, hand them to the writer, wait for it to finish, then
re-raise. A second native cancel (second Ctrl-C) detaches cleanup immediately so the caller exits
promptly; any rows still flushing in the detached task remain best-effort if the process exits
right away.

**Error precedence.** The run records the first failure; later ones are logged. The recorded error
is raised outside the task groups, so the caller gets the error itself, not an exception group.

**The writer thread.** One `ThreadPoolExecutor(1)`: every call that touches the sink's write state
(`append`, `append_error`, `flush`) runs there, sequentially and in order — custom sinks never
need internal threads or locks. Each turn, it takes every row already waiting (so batches form on
their own under load, and a lone row is not held back). `ParquetSink` and `JsonlSink` check their flush triggers inside `append`/`append_error`:
`flush_every` rows, `flush_bytes` (a soft per-part threshold), buffered encoded errors reaching
16 MiB, and `flush_interval_s` (`0` disables age-based flushing consistently in both `append` and
the writer); when no row arrives before the oldest buffered row reaches a positive flush interval, the writer calls `flush()` itself (mirroring `buffered_since()` after each batch).
Failed flushes retain their prepared part and error keys and retry idempotently so
`_Writer._finish()` never duplicates successes. The final stats and marker are written after the
writer has finished, on a worker thread. The thread is never abandoned: abandoning a write could
leave half a file, so shutdown waits for the call in progress. Outputs must bound their own I/O
(fsspec and HfFileSystem have transport timeouts). Telemetry rewrites run separately, on their own
worker thread (CONTRACT §6).

**The reader thread.** It hands each row to the event loop as soon as `next()` returns it
(`loop.call_soon_threadsafe`, a few microseconds), and a semaphore keeps it at most
`min(64, backlog)` rows ahead of the feeder. It hands over each row, not batches: with batches,
the rows read before an input stalls in `next()` would be trapped in the unfinished batch. If the
input raises, the rows before the error are already handed over. The thread is a daemon thread: a
blocking `next()` cannot be interrupted, so a stopped run leaves it behind and it never holds up
exit; an input left behind like that must not be reused (a resume uses a fresh input and the
stored IDs).

**Output protocol.** A 3-method `typing.Protocol` (`Sink`: `success_ids`, `append(id, row)`,
`flush`) plus an optional paired 2-method `ErrorSink` (`error_ids`, `append_error(id, error)` —
implement both or neither; `pump()` and `drain()` reject partial implementations with
`TypeError`). Optional lifecycle and telemetry hooks (`flush_interval_s`, `buffered_since`,
`begin_run`, `write_telemetry`, `write_stats`, `write_marker`, `telemetry_every_ticks`,
`append_error`, `error_ids`, `retry_hint`) are read in one function, `sink_hooks()`. `append(id,
row)` rejects a single row by raising `RowRejected` before mutating sink state; any other
exception aborts the run. No base class.

**Known costs.** The reader and writer threads cost about 0.15 ms of CPU per row (thread wake-ups
in both directions; about 4% of a core at 250 rows/s; throughput is unaffected). And on Linux,
while a process has more than one thread, growing its file-descriptor table waits for an RCU grace
period: opening the 64th, 128th, 256th, 512th and 1024th descriptor takes 60–100 ms, and that call
is a new connection's `socket()` on the event loop. A run that ramps its window to 512 pays this a
few times during the ramp, under half a second in all. Both are measured, and both are left as
they are for now (#55): the second would need a Linux-specific workaround in the HTTP client
setup.

**Leak checks.** The reader is a daemon thread, so the contract harness's check for leftover
non-daemon threads does not count a reader left behind on a stuck input; the test for that case
releases the input before the check anyway.
