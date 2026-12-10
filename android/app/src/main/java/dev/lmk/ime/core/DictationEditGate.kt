package dev.lmk.ime.core

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Dictation-interrupt edit gate.
 *
 * When dictation is active ([DictationPhase.LOADING_MODEL], [DictationPhase.RECORDING], or
 * [DictationPhase.FINISHING]) and an interrupting edit arrives (key tap, space, backspace, enter,
 * caret move, suggestion pick, emoji, glide), stops dictation once and queues the interrupting
 * action(s) in FIFO order until dictation reaches [DictationPhase.IDLE] or [DictationPhase.ERROR]
 * (after the final transcript commits) or until [timeoutMs] expires.
 *
 * Must be driven from a single thread (the Main thread in [dev.lmk.ime.service.LmkInputMethodService]).
 */
class DictationEditGate(
    private val scope: CoroutineScope,
    private val timeoutMs: Long = DEFAULT_TIMEOUT_MS,
    private val onStopDictation: () -> Unit,
    private val onDismissError: () -> Unit = {},
) {
    private val queue = ArrayDeque<() -> Unit>()
    private var waitingForFinish = false
    private var stopRequested = false
    private var timeoutJob: Job? = null

    val pendingCount: Int get() = queue.size
    val isWaiting: Boolean get() = waitingForFinish

    fun submit(phase: DictationPhase, action: () -> Unit) {
        when (phase) {
            DictationPhase.LOADING_MODEL,
            DictationPhase.RECORDING,
            DictationPhase.FINISHING,
            -> {
                queue.addLast(action)
                val firstWait = !waitingForFinish
                waitingForFinish = true
                if (!stopRequested) {
                    stopRequested = true
                    if (phase != DictationPhase.FINISHING) {
                        onStopDictation()
                    }
                }
                if (firstWait && waitingForFinish) {
                    armTimeout()
                }
            }

            DictationPhase.ERROR -> {
                onDismissError()
                if (waitingForFinish) {
                    queue.addLast(action)
                    drain()
                } else {
                    action()
                }
            }

            DictationPhase.IDLE -> {
                if (waitingForFinish) {
                    queue.addLast(action)
                    drain()
                } else {
                    action()
                }
            }
        }
    }

    fun onDictationPhase(phase: DictationPhase) {
        if (phase == DictationPhase.IDLE || phase == DictationPhase.ERROR) {
            if (waitingForFinish) {
                drain()
            } else {
                stopRequested = false
            }
        }
    }

    fun clear() {
        timeoutJob?.cancel()
        timeoutJob = null
        waitingForFinish = false
        stopRequested = false
        queue.clear()
    }

    private fun armTimeout() {
        timeoutJob?.cancel()
        timeoutJob = scope.launch {
            delay(timeoutMs)
            if (waitingForFinish) {
                drain()
            }
        }
    }

    private fun drain() {
        timeoutJob?.cancel()
        timeoutJob = null
        waitingForFinish = false
        stopRequested = false
        while (queue.isNotEmpty()) {
            val next = queue.removeFirst()
            next()
        }
    }

    companion object {
        const val DEFAULT_TIMEOUT_MS = 2_500L
    }
}
