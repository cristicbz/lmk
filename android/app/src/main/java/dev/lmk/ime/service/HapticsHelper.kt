package dev.lmk.ime.service

import android.content.Context
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import dev.lmk.ime.core.HapticCue
import dev.lmk.ime.core.HapticLevel

/**
 * Low-latency Android 13+ haptics wrapper using [VibratorManager] and [VibrationEffect].
 */
class HapticsHelper(context: Context) {
    private val vibrator: Vibrator? =
        context.getSystemService(VibratorManager::class.java)?.defaultVibrator

    private var lastRepeatTickMs: Long = 0L

    fun tickKey(level: HapticLevel) {
        if (level == HapticLevel.OFF) return
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return
        val _ = runCatching {
            val effect = if (vib.hasAmplitudeControl()) {
                VibrationEffect.createOneShot(level.pulseMs, level.amplitude)
            } else {
                val predefined = when (level) {
                    HapticLevel.SUBTLE -> VibrationEffect.EFFECT_TICK
                    HapticLevel.MEDIUM -> VibrationEffect.EFFECT_CLICK
                    HapticLevel.STRONG -> VibrationEffect.EFFECT_HEAVY_CLICK
                    HapticLevel.OFF -> return
                }
                VibrationEffect.createPredefined(predefined)
            }
            vib.vibrate(effect)
        }
    }

    fun tickLight(level: HapticLevel) {
        if (level == HapticLevel.OFF) return
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return
        val _ = runCatching {
            val effect = if (vib.hasAmplitudeControl()) {
                val ms = (level.pulseMs - 1L).coerceAtLeast(2L)
                val amp = (level.amplitude * 0.65f).toInt().coerceIn(25, 255)
                VibrationEffect.createOneShot(ms, amp)
            } else {
                VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK)
            }
            vib.vibrate(effect)
        }
    }

    fun tickRepeatRateLimited(level: HapticLevel, minIntervalMs: Long = 120L) {
        val now = SystemClock.uptimeMillis()
        if (now - lastRepeatTickMs >= minIntervalMs) {
            lastRepeatTickMs = now
            tickLight(level)
        }
    }

    fun tickCue(cue: HapticCue?, level: HapticLevel) {
        if (cue == null || level == HapticLevel.OFF) return
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return
        val _ = runCatching {
            when (cue) {
                HapticCue.TICK -> tickKey(level)
                HapticCue.CONFIRM -> {
                    val effect = if (vib.hasAmplitudeControl()) {
                        VibrationEffect.createOneShot(
                            (level.pulseMs + 3L).coerceAtMost(14L),
                            (level.amplitude + 35).coerceAtMost(240),
                        )
                    } else {
                        VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK)
                    }
                    vib.vibrate(effect)
                }
                HapticCue.UNDO -> {
                    val effect = VibrationEffect.createPredefined(VibrationEffect.EFFECT_DOUBLE_CLICK)
                    vib.vibrate(effect)
                }
            }
        }
    }
}
