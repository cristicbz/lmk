package dev.lmk.ime.core

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class DictationEditGateTest {

    @Test
    fun queuesInterruptingEditsUntilFinalTranscriptCommitsAndDrainsInOrder() = runTest {
        val log = mutableListOf<String>()
        var stopCalls = 0

        val gate = DictationEditGate(
            scope = backgroundScope,
            timeoutMs = 2_500L,
            onStopDictation = {
                stopCalls++
                log.add("stop_dictation")
            },
        )

        // While recording, user presses 'a', then Space while ASR is finishing.
        gate.submit(DictationPhase.RECORDING) { log.add("key:a") }
        gate.submit(DictationPhase.FINISHING) { log.add("key:space") }

        assertEquals(1, stopCalls)
        assertTrue(gate.isWaiting)
        assertEquals(2, gate.pendingCount)
        assertEquals(listOf("stop_dictation"), log)

        // Final dictation transcript commits, then Rust transitions phase -> IDLE.
        log.add("commit_final_transcript")
        gate.onDictationPhase(DictationPhase.IDLE)

        assertFalse(gate.isWaiting)
        assertEquals(0, gate.pendingCount)
        assertEquals(
            listOf("stop_dictation", "commit_final_transcript", "key:a", "key:space"),
            log,
        )
    }

    @Test
    fun drainsQueuedActionsWhenTimeoutExpires() = runTest {
        val log = mutableListOf<String>()
        val gate = DictationEditGate(
            scope = backgroundScope,
            timeoutMs = 2_500L,
            onStopDictation = { log.add("stop") },
        )

        gate.submit(DictationPhase.RECORDING) { log.add("key:x") }
        gate.submit(DictationPhase.FINISHING) { log.add("key:y") }

        advanceTimeBy(2_499L)
        runCurrent()
        assertEquals(listOf("stop"), log)
        assertTrue(gate.isWaiting)

        advanceTimeBy(1L)
        runCurrent()
        assertFalse(gate.isWaiting)
        assertEquals(0, gate.pendingCount)
        assertEquals(listOf("stop", "key:x", "key:y"), log)
    }

    @Test
    fun clearDiscardsQueuedActionsAndCancelsTimeout() = runTest {
        val log = mutableListOf<String>()
        val gate = DictationEditGate(
            scope = backgroundScope,
            timeoutMs = 2_500L,
            onStopDictation = { log.add("stop") },
        )

        gate.submit(DictationPhase.LOADING_MODEL) { log.add("key:leaked") }
        assertEquals(1, gate.pendingCount)

        // Field switch / onStartInputView / onFinishInputView / cancelDictation clears queue.
        gate.clear()
        assertFalse(gate.isWaiting)
        assertEquals(0, gate.pendingCount)

        advanceTimeBy(5_000L)
        runCurrent()
        gate.onDictationPhase(DictationPhase.IDLE)
        assertEquals(listOf("stop"), log)
    }

    @Test
    fun errorPhaseDismissesAndExecutesImmediatelyOrDrainsOnTransitionToError() = runTest {
        val log = mutableListOf<String>()
        val gate = DictationEditGate(
            scope = backgroundScope,
            timeoutMs = 2_500L,
            onStopDictation = { log.add("stop") },
            onDismissError = { log.add("dismiss_error") },
        )

        gate.submit(DictationPhase.ERROR) { log.add("key:after_err") }
        assertEquals(listOf("dismiss_error", "key:after_err"), log)

        gate.submit(DictationPhase.RECORDING) { log.add("key:queued") }
        gate.onDictationPhase(DictationPhase.ERROR)
        assertEquals(listOf("dismiss_error", "key:after_err", "stop", "key:queued"), log)
    }
}
