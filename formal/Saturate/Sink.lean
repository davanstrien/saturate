import Init

/-! ID-level semantics of `saturate/sink.py` and CONTRACT §§1,3,4. File keys,
validated IDs and diagnostics have distinct roles but opaque numeric identities.
One stable directory snapshot; no transient I/O errors or inconsistent listings. -/
namespace Saturate.Sink
noncomputable section
open scoped Classical

abbrev ID := Nat
abbrev IDs := ID → Prop
abbrev Diagnostic := ID × Nat

inductive Part where
  | intact (done : IDs)
  | corrupt (projection : Option IDs) -- full decode failed; ID projection may still work

def Part.project : Part → Option IDs
  | .intact done => some done
  | .corrupt projection => projection

inductive Key where
  | part (name : Nat)
  | jsonl (name index : Nat)
  deriving DecidableEq

inductive Blob where
  | part (p : Part)
  | jsonl (errors : List Diagnostic)
  | corrupt

abbrev Disk := Key → Option Blob

def partAt (fs : Disk) (name : Nat) : Option Part :=
  match fs (.part name) with
  | some (.part p) => some p
  | none => none
  | _ => some (.corrupt none)

def resolve (fs : Disk) (name : Nat) : Option IDs :=
  (partAt fs name).bind Part.project

def successes (fs : Disk) : IDs := fun id => ∃ name done, resolve fs name = some done ∧ done id

def failures (fs : Disk) : IDs := fun id =>
  ∃ name index records msg, fs (.jsonl name index) = some (.jsonl records) ∧ (id, msg) ∈ records

def errorOnly (fs : Disk) : IDs := fun id => failures fs id ∧ ¬successes fs id

def existingIds (fs : Disk) (retryErrors : Bool) : IDs := fun id =>
  successes fs id ∨ (retryErrors = false ∧ errorOnly fs id)

/-- ID projection of `read_errors`; the historical stream also has
multiplicities and diagnostic ordering not represented by an ID set. -/
def readErrors (fs : Disk) (unresolvedOnly : Bool := true) : IDs := fun id =>
  failures fs id ∧ (unresolvedOnly = true → ¬successes fs id)

/-- `_part_durability_reason`, consulted only on decode failure. -/
def Blocked (fs : Disk) (name : Nat) : Prop :=
  ∃ projection, partAt fs name = some (.corrupt projection) ∧ projection ≠ none

def fullIds (fs : Disk) : IDs := fun id => ∃ name done, partAt fs name = some (.intact done) ∧ done id

/-- `read_output` decodes *all* parts before yielding its first row. -/
def readOutput (fs : Disk) : Except Unit IDs :=
  if ∃ name, Blocked fs name then .error () else .ok (fullIds fs)

private theorem full_eq_resume (fs : Disk) (clear : ¬∃ name, Blocked fs name) :
    fullIds fs = existingIds fs true := by
  funext id; apply propext
  simp only [existingIds, Bool.true_eq_false, false_and, or_false]
  constructor
  · rintro ⟨name, done, hp, hd⟩
    exact ⟨name, done, by simp [resolve, hp, Part.project], hd⟩
  · rintro ⟨name, done, hr, hd⟩
    cases hp : partAt fs name with
    | none => simp [resolve, hp] at hr
    | some p =>
      cases p with
      | intact a =>
        simp [resolve, hp, Part.project] at hr
        subst hr
        exact ⟨name, a, hp, hd⟩
      | corrupt proj =>
        exfalso; apply clear; refine ⟨name, proj, hp, ?_⟩
        intro he; simp [resolve, hp, Part.project, he] at hr

/-- Unconditional no-split-brain guarantee: without manifest sidecars, `existing_ids`
and `read_output` consult the same `part-*.parquet` files, so no faithfulness premise is needed. -/
theorem no_split_brain_resume_reader (fs : Disk) :
    (∀ name done id, partAt fs name = some (.intact done) → done id →
      existingIds fs true id ∧ fullIds fs id) ∧
    (readOutput fs = .ok (existingIds fs true) ∨ readOutput fs = .error ()) ∧
    (∀ name, partAt fs name = none → resolve fs name = none) ∧
    (∀ name, partAt fs name = some (.corrupt none) →
      resolve fs name = none ∧ ¬Blocked fs name ∧ ∀ done, partAt fs name ≠ some (.intact done)) ∧
    (∀ name, Blocked fs name → readOutput fs = .error ()) ∧
    (∀ id, existingIds fs false id ↔ existingIds fs true id ∨ errorOnly fs id) ∧
    (∀ id, ¬(errorOnly fs id ∧ existingIds fs true id)) ∧
    (∀ id, readErrors fs true id ↔ existingIds fs false id ∧ ¬existingIds fs true id) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro name done id hp hd
    exact ⟨Or.inl ⟨name, done, by simp [resolve, hp, Part.project], hd⟩, name, done, hp, hd⟩
  · unfold readOutput; split
    · exact Or.inr rfl
    next clear => exact Or.inl (congrArg Except.ok (full_eq_resume fs clear))
  · intro name hp; simp [resolve, hp]
  · intro name hp; simp [resolve, hp, Blocked, Part.project]
  · intro name hp; exact ite_eq_left (show ∃ n, Blocked fs n from ⟨name, hp⟩)
  · simp [existingIds]
  · simp [existingIds, errorOnly]
  · intro id; simp [readErrors, existingIds, errorOnly]; grind

/-! ### _PendingFlush -/

inductive Row where
  | success (id : ID)
  | failure (id : ID) (msg : Nat)

def good : Row → Option ID
  | .success id => some id
  | _ => none

def bad : Row → Option Diagnostic
  | .failure id msg => some (id, msg)
  | _ => none

/-- Frozen prepared flush. `name` is the stable (ms,seq,uuid) identity shared
by the part and every numbered JSONL chunk. -/
structure PendingFlush where
  name : Nat
  rows : List Row
  chunks : List (List Diagnostic)
  encoded : chunks.flatten = rows.filterMap bad

def PendingFlush.rowCount (p : PendingFlush) := p.rows.length

def PendingFlush.done (p : PendingFlush) : IDs :=
  fun id => id ∈ p.rows.filterMap good

/-- `_prepare_flush`: no part in an all-error flush. -/
def payload (p : PendingFlush) : Key → Option Blob
  | .part n => if n = p.name ∧ p.rows.filterMap good ≠ [] then some (.part (.intact p.done)) else none
  | .jsonl n i => if n = p.name then p.chunks[i]?.map Blob.jsonl else none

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

/-- Arbitrary subset of components successfully acknowledged by this call.
The local writer attempts part then errors; taking all subsets also covers
partial batches and retries in a different order. -/
def writePending (p : PendingFlush) (w : Publication) (mask : Mask) : Publication := fun k =>
  if remaining p w k && mask k then ⟨payload p k, true⟩ else w k

def allKeys : Mask := fun _ => true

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
  weights : List Nat

def Buffer.empty : Buffer := ⟨[], []⟩

/-- `_commit_pending`: appends are refused while a pending flush is unresolved,
so committing clears the buffer completely. -/
def commitPending (_p : PendingFlush) (_buf : Buffer) : Buffer := Buffer.empty

private theorem clear_after_write (p : PendingFlush) (fs : Disk)
    (clear : ¬∃ name, Blocked fs name) :
    ¬∃ name, Blocked (disk (writePending p (startWrite fs) allKeys)) name := by
  rintro ⟨name, pr, hp, hd⟩
  by_cases has : name = p.name ∧ p.rows.filterMap good ≠ []
  · simp [partAt, disk, writePending, startWrite, remaining, allKeys, payload, has] at hp
  · apply clear
    refine ⟨name, pr, ?_, hd⟩
    simpa only [partAt, disk, writePending, startWrite, remaining, allKeys, payload, has,
      ↓reduceIte, Option.isSome_none, Bool.false_and, Bool.false_eq_true] using hp

private theorem success_durable (p : PendingFlush) (fs : Disk) (id : ID)
    (mem : .success id ∈ p.rows) :
    fullIds (disk (writePending p (startWrite fs) allKeys)) id := by
  have hm : id ∈ p.rows.filterMap good := List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  have ne : p.rows.filterMap good ≠ [] := by intro he; simp [he] at hm
  refine ⟨p.name, p.done, ?_, hm⟩
  simp [partAt, disk, writePending, startWrite, remaining, allKeys, payload, ne]

private theorem error_durable (p : PendingFlush) (fs : Disk) (id : ID) (msg : Nat)
    (mem : .failure id msg ∈ p.rows) :
    readErrors (disk (writePending p (startWrite fs) allKeys)) false id := by
  have hm : (id, msg) ∈ p.chunks.flatten := by
    rw [p.encoded]; exact List.mem_filterMap.mpr ⟨_, mem, rfl⟩
  obtain ⟨chunk, hc, hm⟩ := List.mem_flatten.mp hm
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hc
  refine ⟨⟨p.name, i, chunk, msg, ?_, hm⟩, by simp⟩
  simp [disk, writePending, startWrite, remaining, allKeys, payload, hi]

/-- Any finite sequence of partially successful calls followed by a successful
call is exactly one publication (including flags). Other undecodable durable
parts would make the *entire* reader raise. Historical errors survive healing.
Appends are refused while a pending flush is unresolved, so committing clears
the buffer completely. -/
theorem pending_flush_idempotent_convergence (p : PendingFlush) (fs : Disk) (masks : List Mask)
    (clear : ¬∃ name, Blocked fs name) (weights : List Nat)
    (aligned : weights.length = p.rowCount) :
    let partials := masks.foldl (writePending p) (startWrite fs)
    let final := writePending p partials allKeys
    let buf : Buffer := ⟨p.rows, weights⟩
    final = writePending p (startWrite fs) allKeys ∧
    (∀ k, (partials k).written = true → remaining p partials k = false ∧ final k = partials k) ∧
    (∀ k file, payload p k = some file → final k = ⟨some file, true⟩) ∧
    (∃ ids, readOutput (disk final) = .ok ids ∧ ∀ id, .success id ∈ p.rows → ids id) ∧
    (∀ id msg, .failure id msg ∈ p.rows → readErrors (disk final) false id ∧
      (¬successes (disk final) id → readErrors (disk final) true id)) ∧
    buf.rows.length = buf.weights.length ∧
    commitPending p buf = Buffer.empty := by
  simp only
  refine ⟨finish_after_retries _ _ _, fun k => retry_skips_written _ _ _ k, ?_⟩
  rw [finish_after_retries]
  refine ⟨?_, ⟨_, ite_eq_right (clear_after_write p fs clear), success_durable p fs⟩, ?_, aligned.symm, rfl⟩
  · intro k file hf; simp [writePending, remaining, startWrite, allKeys, hf]
  · intro id msg hm
    have hist := error_durable p fs id msg hm
    exact ⟨hist, fun unresolved => ⟨hist.1, fun _ => unresolved⟩⟩

end
end Saturate.Sink
