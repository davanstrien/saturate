import Init

/-! ID-level semantics of `saturate/_store.py`, `saturate/sink.py`, `saturate/jsonl_sink.py`,
and CONTRACT §§1,3,4. File keys, validated IDs and diagnostics have distinct roles but opaque
numeric identities. One stable directory snapshot; no transient I/O errors or inconsistent
listings. -/
namespace Saturate.Sink
noncomputable section
open scoped Classical

abbrev ID := Nat
abbrev IDs := ID → Prop
abbrev Diagnostic := ID × Nat

inductive Format where
  | parquet
  | jsonl
  deriving DecidableEq

inductive Part where
  | intact (done : IDs)
  | corrupt (projection : Option IDs) -- full decode failed; ID projection may still work

def Part.project : Part → Option IDs
  | .intact done => some done
  | .corrupt projection => projection

inductive Key where
  | part (name : Nat)
  | jsonlPart (name : Nat)
  | jsonl (name index : Nat)
  deriving DecidableEq

inductive Blob where
  | part (p : Part)
  | jsonlPart (rows : Option IDs) -- whole-file strict validation: intact `some ids` or corrupt `none`
  | jsonl (errors : List Diagnostic)
  | corrupt

abbrev Disk := Key → Option Blob

def partAt (fs : Disk) (name : Nat) : Option Part :=
  match fs (.part name) with
  | some (.part p) => some p
  | none => none
  | _ => some (.corrupt none)

def jsonlPartAt (fs : Disk) (name : Nat) : Option (Option IDs) :=
  match fs (.jsonlPart name) with
  | some (.jsonlPart rows) => some rows
  | none => none
  | _ => some none

def resolve (fs : Disk) (name : Nat) : Option IDs :=
  (partAt fs name).bind Part.project

def resolveJsonl (fs : Disk) (name : Nat) : Option IDs :=
  match jsonlPartAt fs name with
  | some rows => rows
  | none => none

/-- Format-purity predicates matching `_detect_output_format` and `_check_no_other_format`. -/
def MixedFormat (fs : Disk) : Prop :=
  (∃ n, fs (.part n) ≠ none) ∧ (∃ m, fs (.jsonlPart m) ≠ none)

def ParquetOnly (fs : Disk) : Prop :=
  ∀ m, fs (.jsonlPart m) = none

def JsonlOnly (fs : Disk) : Prop :=
  ∀ n, fs (.part n) = none

def successes (fs : Disk) : IDs := fun id =>
  (∃ name done, resolve fs name = some done ∧ done id) ∨
  (∃ name done, resolveJsonl fs name = some done ∧ done id)

def failures (fs : Disk) : IDs := fun id =>
  ∃ name index records msg, fs (.jsonl name index) = some (.jsonl records) ∧ (id, msg) ∈ records

def errorOnly (fs : Disk) : IDs := fun id => failures fs id ∧ ¬successes fs id

def existingIds (fs : Disk) (retryErrors : Bool) : IDs := fun id =>
  successes fs id ∨ (retryErrors = false ∧ errorOnly fs id)

/-- ID projection of `read_errors`; the historical stream also has
multiplicities and diagnostic ordering not represented by an ID set. -/
def readErrors (fs : Disk) (unresolvedOnly : Bool := true) : IDs := fun id =>
  failures fs id ∧ (unresolvedOnly = true → ¬successes fs id)

/-- `_part_durability_reason`, consulted only on Parquet decode failure.
JSONL parts validate the entire file atomically (`.jsonlPart (some ids)` or `.jsonlPart none`),
so JSONL parts can never enter `Blocked`. -/
def Blocked (fs : Disk) (name : Nat) : Prop :=
  ∃ projection, partAt fs name = some (.corrupt projection) ∧ projection ≠ none

def fullIds (fs : Disk) : IDs := fun id =>
  (∃ name done, partAt fs name = some (.intact done) ∧ done id) ∨
  (∃ name done, jsonlPartAt fs name = some (some done) ∧ done id)

/-- `read_output` refuses mixed Parquet+JSONL directories and decodes *all* parts before yielding. -/
def readOutput (fs : Disk) : Except Unit IDs :=
  if MixedFormat fs ∨ ∃ name, Blocked fs name then .error () else .ok (fullIds fs)

private theorem full_eq_successes (fs : Disk) (clear : ¬∃ name, Blocked fs name) :
    fullIds fs = successes fs := by
  funext id; apply propext
  constructor
  · rintro (⟨name, done, hp, hd⟩ | ⟨name, done, hj, hd⟩)
    · exact Or.inl ⟨name, done, by simp [resolve, hp, Part.project], hd⟩
    · exact Or.inr ⟨name, done, by simp [resolveJsonl, hj], hd⟩
  · rintro (⟨name, done, hr, hd⟩ | ⟨name, done, hj, hd⟩)
    · cases hp : partAt fs name with
      | none => simp [resolve, hp] at hr
      | some p =>
        cases p with
        | intact a =>
          simp [resolve, hp, Part.project] at hr
          subst hr
          exact Or.inl ⟨name, a, hp, hd⟩
        | corrupt proj =>
          exfalso; apply clear; refine ⟨name, proj, hp, ?_⟩
          intro he; simp [resolve, hp, Part.project, he] at hr
    · cases hjp : jsonlPartAt fs name with
      | none => simp [resolveJsonl, hjp] at hj
      | some rows =>
        simp [resolveJsonl, hjp] at hj
        subst hj
        exact Or.inr ⟨name, done, hjp, hd⟩

private theorem full_eq_resume (fs : Disk) (clear : ¬∃ name, Blocked fs name) :
    fullIds fs = existingIds fs true := by
  rw [full_eq_successes fs clear]
  funext id; apply propext
  simp [existingIds]

/-- Unconditional within-model no-split-brain guarantee across both Parquet and JSONL parts:
direct part resume agrees with full decoding whenever format-pure and unblocked, mixed-format
directories are refused, corrupt unprojectable Parquet parts and corrupt JSONL parts are skipped
by both paths without blocking, and default `read_errors` is the exact error-only difference. -/
theorem no_split_brain_resume_reader (fs : Disk) :
    (∀ name done id, partAt fs name = some (.intact done) → done id →
      existingIds fs true id ∧ fullIds fs id) ∧
    (∀ name done id, jsonlPartAt fs name = some (some done) → done id →
      existingIds fs true id ∧ fullIds fs id) ∧
    (readOutput fs = .ok (existingIds fs true) ∨ readOutput fs = .error ()) ∧
    (MixedFormat fs → readOutput fs = .error ()) ∧
    (∀ name, partAt fs name = none → resolve fs name = none) ∧
    (∀ name, partAt fs name = some (.corrupt none) →
      resolve fs name = none ∧ ¬Blocked fs name ∧ ∀ done, partAt fs name ≠ some (.intact done)) ∧
    (∀ name, jsonlPartAt fs name = some none →
      resolveJsonl fs name = none ∧ ∀ done, jsonlPartAt fs name ≠ some (some done)) ∧
    (∀ name, Blocked fs name → readOutput fs = .error ()) ∧
    (∀ id, existingIds fs false id ↔ existingIds fs true id ∨ errorOnly fs id) ∧
    (∀ id, ¬(errorOnly fs id ∧ existingIds fs true id)) ∧
    (∀ id, readErrors fs true id ↔ existingIds fs false id ∧ ¬existingIds fs true id) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro name done id hp hd
    exact ⟨Or.inl (Or.inl ⟨name, done, by simp [resolve, hp, Part.project], hd⟩),
      Or.inl ⟨name, done, hp, hd⟩⟩
  · intro name done id hj hd
    exact ⟨Or.inl (Or.inr ⟨name, done, by simp [resolveJsonl, hj], hd⟩),
      Or.inr ⟨name, done, hj, hd⟩⟩
  · unfold readOutput; split
    · exact Or.inr rfl
    next ok =>
      have clear : ¬∃ name, Blocked fs name := fun h => ok (Or.inr h)
      exact Or.inl (congrArg Except.ok (full_eq_resume fs clear))
  · intro hm; exact ite_eq_left (Or.inl hm)
  · intro name hp; simp [resolve, hp]
  · intro name hp; simp [resolve, hp, Blocked, Part.project]
  · intro name hj; simp [resolveJsonl, hj]
  · intro name hb; exact ite_eq_left (Or.inr ⟨name, hb⟩)
  · simp [existingIds]
  · simp [existingIds, errorOnly]
  · intro id; simp [readErrors, existingIds, errorOnly]; grind

/-- JSONL-only directories can never enter `Blocked` or `MixedFormat`, so `readOutput` NEVER
returns `.error ()` and always agrees unconditionally with `existingIds fs true`. -/
theorem jsonl_never_blocked_no_split_brain (fs : Disk) (hjsonl : JsonlOnly fs) :
    ¬MixedFormat fs ∧
    (¬∃ name, Blocked fs name) ∧
    readOutput fs = .ok (existingIds fs true) := by
  have hnotMix : ¬MixedFormat fs := by
    rintro ⟨⟨n, hn⟩, _⟩
    exact hn (hjsonl n)
  have hnotBlk : ¬∃ name, Blocked fs name := by
    rintro ⟨name, proj, hp, _⟩
    simp [partAt, hjsonl name] at hp
  refine ⟨hnotMix, hnotBlk, ?_⟩
  unfold readOutput
  rw [ite_eq_right (by rintro (hm | hb); exact hnotMix hm; exact hnotBlk hb)]
  exact congrArg Except.ok (full_eq_resume fs hnotBlk)

/-! ### _PendingFlush and crash/restart semantics -/

inductive Row where
  | success (id : ID)
  | failure (id : ID) (msg : Nat)

def good : Row → Option ID
  | .success id => some id
  | _ => none

def bad : Row → Option Diagnostic
  | .failure id msg => some (id, msg)
  | _ => none

/-- Frozen prepared flush. `name` is the stable `(ms, seq, uuid)` identity shared
by the part and every numbered JSONL error chunk; `format` selects Parquet vs JSONL. -/
structure PendingFlush where
  format : Format
  name : Nat
  rows : List Row
  chunks : List (List Diagnostic)
  encoded : chunks.flatten = rows.filterMap bad

def PendingFlush.done (p : PendingFlush) : IDs :=
  fun id => id ∈ p.rows.filterMap good

def PendingFlush.partKey (p : PendingFlush) : Key :=
  match p.format with
  | .parquet => .part p.name
  | .jsonl => .jsonlPart p.name

/-- `_prepare_flush`: no part in an all-error flush. -/
def payload (p : PendingFlush) : Key → Option Blob
  | .part n =>
      if p.format = .parquet ∧ n = p.name ∧ p.rows.filterMap good ≠ []
      then some (.part (.intact p.done)) else none
  | .jsonlPart n =>
      if p.format = .jsonl ∧ n = p.name ∧ p.rows.filterMap good ≠ []
      then some (.jsonlPart (some p.done)) else none
  | .jsonl n i =>
      if n = p.name then p.chunks[i]?.map Blob.jsonl else none

/-- Format-purity guard (`_check_no_other_format` before writing a success part). -/
def FormatCompatible (p : PendingFlush) (fs : Disk) : Prop :=
  match p.format with
  | .parquet => ParquetOnly fs
  | .jsonl => JsonlOnly fs

/-- Append-only key freshness (`(ms, seq, uuid)` never collides with an existing key). -/
def FreshFor (p : PendingFlush) (fs : Disk) : Prop :=
  ∀ k, payload p k ≠ none → fs k = none

/-- Per-key acknowledgment flags are scoped to this pending flush, not inferred
from existence. A failed remote call may have landed unacknowledged data. -/
structure Slot where
  file : Option Blob
  written : Bool := false

abbrev Publication := Key → Slot
abbrev Mask := Key → Bool

def disk (w : Publication) : Disk := fun k => (w k).file

def startWrite (fs : Disk) : Publication := fun k => ⟨fs k, false⟩

def remaining (p : PendingFlush) (w : Publication) (k : Key) : Bool :=
  (payload p k).isSome && !(w k).written

/-- General write outcome with independent storage-landed (`landed`) and
client-acknowledged (`acked`) masks (`∀ k, acked k = true → landed k = true`).
Captures ambiguous remote calls whose bytes landed on storage before a timeout
or crash prevented client acknowledgment. -/
def writeOutcome (p : PendingFlush) (w : Publication) (landed acked : Mask) : Publication :=
  fun k =>
    if remaining p w k then
      ⟨if landed k then payload p k else (w k).file, acked k⟩
    else w k

/-- Arbitrary subset of components successfully landed and acknowledged by this call. -/
def writePending (p : PendingFlush) (w : Publication) (mask : Mask) : Publication := fun k =>
  if remaining p w k && mask k then ⟨payload p k, true⟩ else w k

def allKeys : Mask := fun _ => true

theorem writePending_eq_writeOutcome (p : PendingFlush) (w : Publication) (mask : Mask) :
    writePending p w mask = writeOutcome p w mask mask := by
  funext k
  cases hrem : remaining p w k with
  | false => simp [writePending, writeOutcome, hrem]
  | true =>
    have hw : (w k).written = false := by
      simp [remaining] at hrem
      exact hrem.2
    cases hm : mask k with
    | true => simp [writePending, writeOutcome, hrem, hm]
    | false =>
      simp only [writePending, writeOutcome, hrem, hm, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      cases hwk : w k with
      | mk file written =>
        simp [hwk] at hw
        subst hw
        rfl

/-- Sequential write outcomes with `a1 ≤ l1` compose by pointwise boolean OR on both
`landed` and `acked`, so any multi-attempt crash history reduces to one `writeOutcome`. -/
theorem writeOutcome_compose (p : PendingFlush) (w : Publication) (l1 a1 l2 a2 : Mask)
    (h1 : ∀ k, a1 k = true → l1 k = true) :
    writeOutcome p (writeOutcome p w l1 a1) l2 a2 =
    writeOutcome p w (fun k => l1 k || l2 k) (fun k => a1 k || a2 k) := by
  funext k
  cases hp : (payload p k).isSome <;> cases hw : (w k).written with
  | false =>
    cases ha1 : a1 k with
    | true =>
      have hl1 : l1 k = true := h1 k ha1
      simp [writeOutcome, remaining, hp, hw, ha1, hl1]
    | false =>
      cases hl1 : l1 k <;> cases hl2 : l2 k <;>
        simp [writeOutcome, remaining, hp, hw, ha1, hl1, hl2]
  | true =>
    simp [writeOutcome, remaining, hp, hw]

theorem skip_unrelated_keys (p : PendingFlush) (w : Publication) (mask : Mask) (k : Key)
    (noneHere : payload p k = none) : writePending p w mask k = w k := by
  simp [writePending, remaining, noneHere]

theorem retry_skips_written (p : PendingFlush) (w : Publication) (mask : Mask) (k : Key)
    (ack : (w k).written = true) :
    remaining p w k = false ∧ writePending p w mask k = w k := by
  simp [writePending, remaining, ack]

theorem retry_idempotent (p : PendingFlush) (w : Publication) (mask : Mask) :
    writePending p (writePending p w mask) mask = writePending p w mask := by
  funext k
  cases h : remaining p w k && mask k <;> simp [writePending, remaining] at h ⊢ <;> grind

private theorem finish_after_partial (p : PendingFlush) (w : Publication) (mask : Mask) :
    writePending p (writePending p w mask) allKeys = writePending p w allKeys := by
  funext k
  cases hp : (payload p k).isSome <;> cases hw : (w k).written <;> cases hm : mask k <;>
    simp [writePending, remaining, hp, hw, hm, allKeys]

private theorem finish_after_retries (p : PendingFlush) (w : Publication) (masks : List Mask) :
    writePending p (masks.foldl (writePending p) w) allKeys = writePending p w allKeys := by
  induction masks generalizing w with
  | nil => rfl
  | cons m ms ih => rw [List.foldl_cons, ih, finish_after_partial]

structure Buffer where
  rows : List Row

def Buffer.empty : Buffer := ⟨[]⟩

def AllAcknowledged (p : PendingFlush) (w : Publication) : Prop :=
  ∀ k, payload p k ≠ none → (w k).written = true

/-- `_commit_pending`: only clears `buf` after every authoritative component of `p` is
acknowledged; appends are refused while `p` is unresolved, so committing clears the
buffer completely and otherwise preserves `buf` intact. -/
def commitPending (p : PendingFlush) (w : Publication) (buf : Buffer) : Buffer :=
  if AllAcknowledged p w then Buffer.empty else buf

private theorem clear_after_writeOutcome (p : PendingFlush) (fs : Disk) (landed acked : Mask)
    (clear : ¬∃ name, Blocked fs name) :
    ¬∃ name, Blocked (disk (writeOutcome p (startWrite fs) landed acked)) name := by
  rintro ⟨name, pr, hp, hd⟩
  by_cases has : p.format = .parquet ∧ name = p.name ∧ p.rows.filterMap good ≠ []
  · rcases has with ⟨hfmt, rfl, hne⟩
    cases hl : landed (.part p.name)
    · apply clear
      refine ⟨p.name, pr, ?_, hd⟩
      simpa [partAt, disk, writeOutcome, startWrite, remaining, payload, hfmt, hne, hl] using hp
    · simp [partAt, disk, writeOutcome, startWrite, remaining, payload, hfmt, hne, hl] at hp
  · apply clear
    refine ⟨name, pr, ?_, hd⟩
    simpa only [partAt, disk, writeOutcome, startWrite, remaining, payload, has,
      ↓reduceIte, Option.isSome_none, Bool.false_and, Bool.false_eq_true] using hp

private theorem clear_after_write (p : PendingFlush) (fs : Disk) (mask : Mask)
    (clear : ¬∃ name, Blocked fs name) :
    ¬∃ name, Blocked (disk (writePending p (startWrite fs) mask)) name := by
  rw [writePending_eq_writeOutcome]
  exact clear_after_writeOutcome p fs mask mask clear

private theorem compat_after_writeOutcome (p : PendingFlush) (fs : Disk) (landed acked : Mask)
    (compat : FormatCompatible p fs) :
    FormatCompatible p (disk (writeOutcome p (startWrite fs) landed acked)) := by
  cases hfmt : p.format with
  | parquet =>
    simp only [FormatCompatible, hfmt, ParquetOnly] at compat ⊢
    intro m
    simp [disk, writeOutcome, startWrite, remaining, payload, hfmt, compat m]
  | jsonl =>
    simp only [FormatCompatible, hfmt, JsonlOnly] at compat ⊢
    intro n
    simp [disk, writeOutcome, startWrite, remaining, payload, hfmt, compat n]

private theorem not_mixed_of_compat (p : PendingFlush) (fs : Disk)
    (compat : FormatCompatible p fs) : ¬MixedFormat fs := by
  cases hfmt : p.format with
  | parquet =>
    simp only [FormatCompatible, hfmt, ParquetOnly] at compat
    rintro ⟨_, ⟨m, hm⟩⟩
    exact hm (compat m)
  | jsonl =>
    simp only [FormatCompatible, hfmt, JsonlOnly] at compat
    rintro ⟨⟨n, hn⟩, _⟩
    exact hn (compat n)

private theorem success_durable_if_landed (p : PendingFlush) (fs : Disk) (landed acked : Mask)
    (hland : landed p.partKey = true) (id : ID) (mem : .success id ∈ p.rows) :
    fullIds (disk (writeOutcome p (startWrite fs) landed acked)) id := by
  have hm : id ∈ p.rows.filterMap good := List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  have ne : p.rows.filterMap good ≠ [] := by intro he; simp [he] at hm
  cases hfmt : p.format with
  | parquet =>
    have hlp : landed (.part p.name) = true := by simpa [PendingFlush.partKey, hfmt] using hland
    refine Or.inl ⟨p.name, p.done, ?_, hm⟩
    simp [partAt, disk, writeOutcome, startWrite, remaining, payload, hfmt, ne, hlp]
  | jsonl =>
    have hlj : landed (.jsonlPart p.name) = true := by simpa [PendingFlush.partKey, hfmt] using hland
    refine Or.inr ⟨p.name, p.done, ?_, hm⟩
    simp [jsonlPartAt, disk, writeOutcome, startWrite, remaining, payload, hfmt, ne, hlj]

private theorem success_durable (p : PendingFlush) (fs : Disk) (id : ID)
    (mem : .success id ∈ p.rows) :
    fullIds (disk (writePending p (startWrite fs) allKeys)) id := by
  rw [writePending_eq_writeOutcome]
  exact success_durable_if_landed p fs allKeys allKeys rfl id mem

private theorem error_durable (p : PendingFlush) (fs : Disk) (id : ID) (msg : Nat)
    (mem : .failure id msg ∈ p.rows) :
    readErrors (disk (writePending p (startWrite fs) allKeys)) false id := by
  have hm : (id, msg) ∈ p.chunks.flatten := by
    rw [p.encoded]; exact List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  obtain ⟨chunk, hc, hm⟩ := List.mem_flatten.mp hm
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hc
  refine ⟨⟨p.name, i, chunk, msg, ?_, hm⟩, by simp⟩
  simp [disk, writePending, startWrite, remaining, allKeys, payload, hi]

private theorem disk_writeOutcome_preserves_existing (p : PendingFlush) (fs : Disk)
    (landed acked : Mask) (fresh : FreshFor p fs) (k : Key) (b : Blob)
    (hfs : fs k = some b) :
    disk (writeOutcome p (startWrite fs) landed acked) k = some b := by
  cases hpk : payload p k with
  | none => simp [disk, writeOutcome, startWrite, remaining, hpk, hfs]
  | some _ =>
    have hnone := fresh k (by simp [hpk])
    rw [hfs] at hnone
    cases hnone

private theorem payload_disjoint_of_ne_name (p q : PendingFlush) (hne : q.name ≠ p.name) (k : Key) :
    payload p k = none ∨ payload q k = none := by
  cases k with
  | part n =>
    by_cases h : n = p.name
    · right; simp [payload, h, hne.symm]
    · left; simp [payload, h]
  | jsonlPart n =>
    by_cases h : n = p.name
    · right; simp [payload, h, hne.symm]
    · left; simp [payload, h]
  | jsonl n i =>
    by_cases h : n = p.name
    · right; simp [payload, h, hne.symm]
    · left; simp [payload, h]

/-- Any finite sequence of partially successful calls followed by a successful
call is exactly one publication (including flags) for either Parquet or JSONL.
Other undecodable durable Parquet parts would make the *entire* reader raise.
Historical errors survive healing. Committing clears the buffer only once every
authoritative component of `p` is acknowledged. -/
theorem pending_flush_idempotent_convergence (p : PendingFlush) (fs : Disk) (masks : List Mask)
    (clear : ¬∃ name, Blocked fs name) (compat : FormatCompatible p fs) :
    let partials := masks.foldl (writePending p) (startWrite fs)
    let final := writePending p partials allKeys
    let buf : Buffer := ⟨p.rows⟩
    final = writePending p (startWrite fs) allKeys ∧
    (∀ k, (partials k).written = true → remaining p partials k = false ∧ final k = partials k) ∧
    (∀ k file, payload p k = some file → final k = ⟨some file, true⟩) ∧
    (∃ ids, readOutput (disk final) = .ok ids ∧ ∀ id, .success id ∈ p.rows → ids id) ∧
    (∀ id msg, .failure id msg ∈ p.rows → readErrors (disk final) false id ∧
      (¬successes (disk final) id → readErrors (disk final) true id)) ∧
    commitPending p final buf = Buffer.empty := by
  simp only
  refine ⟨finish_after_retries _ _ _, fun k => retry_skips_written _ _ _ k, ?_⟩
  rw [finish_after_retries]
  have hclear' : ¬∃ name, Blocked (disk (writePending p (startWrite fs) allKeys)) name :=
    clear_after_write p fs allKeys clear
  have hnotMix' : ¬MixedFormat (disk (writePending p (startWrite fs) allKeys)) := by
    rw [writePending_eq_writeOutcome]
    exact not_mixed_of_compat p _ (compat_after_writeOutcome p fs allKeys allKeys compat)
  have hall : AllAcknowledged p (writePending p (startWrite fs) allKeys) := by
    intro k hne
    cases hpk : payload p k with
    | none => exact absurd hpk hne
    | some b => simp [writePending, remaining, startWrite, allKeys, hpk]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k file hf; simp [writePending, remaining, startWrite, allKeys, hf]
  · refine ⟨fullIds (disk (writePending p (startWrite fs) allKeys)), ?_, success_durable p fs⟩
    unfold readOutput
    exact ite_eq_right (by rintro (hm | hb); exact hnotMix' hm; exact hclear' hb)
  · intro id msg hm
    have hist := error_durable p fs id msg hm
    exact ⟨hist, fun unresolved => ⟨hist.1, fun _ => unresolved⟩⟩
  · simp [commitPending, hall]

/-- Crash/restart safety over arbitrary durable subsets (`landed`) and client
acknowledgments (`acked`, with `acked ≤ landed`). When a process crashes at any
point during a flush—discarding in-memory `_PendingFlush`—a fresh resume on the
resulting disk `disk'`:
1. Never loses any previously durable success.
2. Never introduces a `Blocked` part (for either Parquet or JSONL).
3. Gives exact agreement `readOutput disk' = .ok (successes disk')`.
4. Retries every unlanded success ID (`landed p.partKey = false` → unlanded IDs
   remain eligible unless already durable in `fs`), while landed success IDs are
   already durable even if unacknowledged (`acked p.partKey = false`).
5. Preserves healing (`successes disk' id → ¬readErrors disk' true id`).
6. Commutes exactly with any fresh disjoint-name shard publication `q`. -/
theorem restart_after_partial_flush (p : PendingFlush) (fs : Disk) (landed acked : Mask)
    (clear : ¬∃ name, Blocked fs name)
    (compat : FormatCompatible p fs)
    (fresh : FreshFor p fs)
    (hsub : ∀ k, acked k = true → landed k = true) :
    let w' := writeOutcome p (startWrite fs) landed acked
    let disk' := disk w'
    (∀ k, (w' k).written = true → landed k = true ∧ disk' k = payload p k) ∧
    (∀ id, successes fs id → successes disk' id) ∧
    (¬∃ name, Blocked disk' name) ∧
    (readOutput disk' = .ok (successes disk')) ∧
    ((landed p.partKey = false → ∀ id, ¬successes fs id → ¬existingIds disk' true id) ∧
     (landed p.partKey = true → ∀ id, .success id ∈ p.rows → successes disk' id)) ∧
    (∀ id, successes disk' id → ¬readErrors disk' true id) ∧
    (∀ (q : PendingFlush) (l2 a2 : Mask), q.name ≠ p.name →
      disk (writeOutcome q (startWrite disk') l2 a2) =
      disk (writeOutcome p (startWrite (disk (writeOutcome q (startWrite fs) l2 a2))) landed acked)) := by
  intro w' disk'
  have hclear' : ¬∃ name, Blocked disk' name :=
    clear_after_writeOutcome p fs landed acked clear
  have hnotMix' : ¬MixedFormat disk' :=
    not_mixed_of_compat p disk' (compat_after_writeOutcome p fs landed acked compat)
  refine ⟨?_, ?_, hclear', ?_, ⟨?_, ?_⟩, ?_, ?_⟩
  · -- 0. Every client-acknowledged key is durably landed with its exact payload.
    intro k hack
    cases hrem : remaining p (startWrite fs) k with
    | false =>
      simp [w', writeOutcome, hrem, startWrite] at hack
    | true =>
      have ha : acked k = true := by simpa [w', writeOutcome, hrem] using hack
      have hl : landed k = true := hsub k ha
      exact ⟨hl, by simp [disk', disk, w', writeOutcome, hrem, hl]⟩
  · -- 1. Monotonicity: no previously durable success is ever lost.
    rintro id (⟨name, done, hr, hd⟩ | ⟨name, done, hj, hd⟩)
    · cases hfs : fs (.part name) with
      | none => simp [resolve, partAt, hfs] at hr
      | some b =>
        have hkeep : disk' (.part name) = some b :=
          disk_writeOutcome_preserves_existing p fs landed acked fresh (.part name) b hfs
        have hres : resolve disk' name = resolve fs name := by
          simp [resolve, partAt, hkeep, hfs]
        exact Or.inl ⟨name, done, hres.trans hr, hd⟩
    · cases hfs : fs (.jsonlPart name) with
      | none => simp [resolveJsonl, jsonlPartAt, hfs] at hj
      | some b =>
        have hkeep : disk' (.jsonlPart name) = some b :=
          disk_writeOutcome_preserves_existing p fs landed acked fresh (.jsonlPart name) b hfs
        have hres : resolveJsonl disk' name = resolveJsonl fs name := by
          simp [resolveJsonl, jsonlPartAt, hkeep, hfs]
        exact Or.inr ⟨name, done, hres.trans hj, hd⟩
  · -- 3. Exact reader/resume agreement on the post-crash disk.
    unfold readOutput
    rw [ite_eq_right (by rintro (hm | hb); exact hnotMix' hm; exact hclear' hb)]
    exact congrArg Except.ok (full_eq_successes disk' hclear')
  · -- 4a. Unlanded part: every non-previously-durable ID remains eligible on restart.
    intro hunland id hnot hnow
    apply hnot
    have hsucc : successes disk' id := by simpa [existingIds] using hnow
    rcases hsucc with ⟨name, done, hr, hd⟩ | ⟨name, done, hj, hd⟩
    · have hsame : disk' (.part name) = fs (.part name) := by
        cases hpk : payload p (.part name) with
        | none => simp [disk', w', disk, writeOutcome, startWrite, remaining, hpk]
        | some _ =>
          have hcond : p.format = .parquet ∧ name = p.name ∧ p.rows.filterMap good ≠ [] := by
            simp only [payload] at hpk
            split at hpk
            · assumption
            · cases hpk
          rcases hcond with ⟨hfmt, rfl, _⟩
          have hl : landed (.part p.name) = false := by
            simpa [PendingFlush.partKey, hfmt] using hunland
          simp [disk', w', disk, writeOutcome, startWrite, remaining, hpk, hl]
      refine Or.inl ⟨name, done, ?_, hd⟩
      simpa [resolve, partAt, hsame] using hr
    · have hsame : disk' (.jsonlPart name) = fs (.jsonlPart name) := by
        cases hpk : payload p (.jsonlPart name) with
        | none => simp [disk', w', disk, writeOutcome, startWrite, remaining, hpk]
        | some _ =>
          have hcond : p.format = .jsonl ∧ name = p.name ∧ p.rows.filterMap good ≠ [] := by
            simp only [payload] at hpk
            split at hpk
            · assumption
            · cases hpk
          rcases hcond with ⟨hfmt, rfl, _⟩
          have hl : landed (.jsonlPart p.name) = false := by
            simpa [PendingFlush.partKey, hfmt] using hunland
          simp [disk', w', disk, writeOutcome, startWrite, remaining, hpk, hl]
      refine Or.inr ⟨name, done, ?_, hd⟩
      simpa [resolveJsonl, jsonlPartAt, hsame] using hj
  · -- 4b. Landed part: every success ID is durable on restart even if unacknowledged.
    intro hland id hmem
    have hfull := success_durable_if_landed p fs landed acked hland id hmem
    rw [full_eq_successes disk' hclear'] at hfull
    exact hfull
  · -- 5. Healing preserved on post-crash disk.
    intro id hs herr
    exact herr.2 rfl hs
  · -- 6. Exact commutativity with any fresh disjoint-name shard publication `q`.
    intro q l2 a2 hne
    funext k
    rcases payload_disjoint_of_ne_name p q hne k with hp | hq
    · simp [disk', w', disk, writeOutcome, startWrite, remaining, hp]
    · simp [disk', w', disk, writeOutcome, startWrite, remaining, hq]

end
end Saturate.Sink
