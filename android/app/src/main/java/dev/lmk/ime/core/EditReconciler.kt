package dev.lmk.ime.core

/**
 * Main-thread reconciler ordering asynchronous worker edits ([ImeEvent.AsyncEdit] and
 * [ActionOutcome.pendingAsyncEdits]) relative to synchronous foreground edits ([ActionOutcome.edits]).
 *
 * Enforces:
 * - Stale outcomes or async edits from a previous input field generation ([inputGen]) are dropped.
 * - Any unacknowledged worker async edits committed to Rust before a synchronous action are
 *   applied to the host editor BEFORE the synchronous action's own edits, and acknowledged once.
 * - Duplicate delivery of an async edit (first via [ActionOutcome.pendingAsyncEdits], later via
 *   [LmkSession.asyncEdits], or vice versa) is skipped via [lastAppliedAsyncSeq].
 * - A mismatch while applying a pending async edit triggers [onMismatch] and aborts BEFORE
 *   applying the synchronous action's edits so editor state is resynced cleanly.
 */
class EditReconciler(
    private val ackAsyncEdit: (ULong) -> Unit,
    private val applyEdits: (List<EditOp>) -> ApplyResult,
    private val onMismatch: () -> Unit,
) {
    var currentInputGen: ULong = 0uL
        private set

    var lastAppliedAsyncSeq: ULong = 0uL
        private set

    fun onInputBoundary(inputGen: ULong) {
        currentInputGen = inputGen
        lastAppliedAsyncSeq = 0uL
    }

    fun applyOutcome(outcome: ActionOutcome): Boolean {
        if (outcome.inputGen != currentInputGen) return false

        for (pending in outcome.pendingAsyncEdits) {
            if (pending.asyncSeq > lastAppliedAsyncSeq) {
                lastAppliedAsyncSeq = pending.asyncSeq
                ackAsyncEdit(pending.asyncSeq)
                if (pending.edits.isNotEmpty()) {
                    val res = applyEdits(pending.edits)
                    if (res.mismatch) {
                        onMismatch()
                        return true
                    }
                }
            }
        }

        if (outcome.edits.isNotEmpty()) {
            val res = applyEdits(outcome.edits)
            if (res.mismatch) {
                onMismatch()
            }
        }
        return true
    }

    fun applyAsyncEdit(event: ImeEvent.AsyncEdit): Boolean {
        if (event.inputGen != currentInputGen || event.asyncSeq <= lastAppliedAsyncSeq) {
            return false
        }
        lastAppliedAsyncSeq = event.asyncSeq
        ackAsyncEdit(event.asyncSeq)
        if (event.edits.isNotEmpty()) {
            val res = applyEdits(event.edits)
            if (res.mismatch) {
                onMismatch()
            }
        }
        return true
    }
}
