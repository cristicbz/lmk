package dev.lmk.ime.ui

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.DictationPhase
import dev.lmk.ime.core.DictationState
import kotlinx.coroutines.delay
import kotlin.math.abs

/**
 * Dictation recording bar replacing the suggestion strip during active dictation.
 */
@Composable
fun DictationBar(
    state: DictationState,
    onCancel: () -> Unit,
    onStop: () -> Unit,
    onDismissError: () -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val scrollState = rememberScrollState()

    // Keep the end of the live partial transcript visible.
    LaunchedEffect(state.partial) {
        scrollState.scrollTo(scrollState.maxValue)
    }

    // Auto-dismiss dictation error banners after 6 seconds.
    LaunchedEffect(state.phase, state.error) {
        if (state.phase == DictationPhase.ERROR) {
            delay(6_000L)
            onDismissError()
        }
    }

    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(44.dp)
            .background(
                if (state.phase == DictationPhase.ERROR) {
                    MaterialTheme.colorScheme.errorContainer
                } else {
                    palette.stripBg
                },
            )
            .padding(horizontal = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        IconButton(
            onClick = if (state.phase == DictationPhase.ERROR) onDismissError else onCancel,
            modifier = Modifier.size(36.dp),
        ) {
            Icon(
                imageVector = Icons.Rounded.Close,
                contentDescription = "Cancel dictation",
                tint = if (state.phase == DictationPhase.ERROR) {
                    MaterialTheme.colorScheme.onErrorContainer
                } else {
                    palette.keyFg
                },
                modifier = Modifier.size(20.dp),
            )
        }

        if (state.phase == DictationPhase.ERROR) {
            val errText = state.error ?: "Dictation error"
            val isPermissionErr = errText.contains("permission", ignoreCase = true) ||
                errText.contains("Settings", ignoreCase = true)
            Text(
                text = errText,
                color = MaterialTheme.colorScheme.onErrorContainer,
                fontSize = 13.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .weight(1f)
                    .clickable(enabled = isPermissionErr) {
                        onDismissError()
                        onOpenSettings()
                    },
            )
            if (isPermissionErr) {
                Text(
                    text = "Settings",
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.error.copy(alpha = 0.2f))
                        .clickable {
                            onDismissError()
                            onOpenSettings()
                        }
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                )
            }
            return@Row
        }

        // Red mic badge + 5-bar RMS meter
        Box(
            modifier = Modifier
                .size(24.dp)
                .clip(CircleShape)
                .background(palette.dictationRed.copy(alpha = 0.18f)),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = LmkIcons.Mic,
                contentDescription = null,
                tint = palette.dictationRed,
                modifier = Modifier.size(15.dp),
            )
        }

        FiveBarLevelMeter(
            meter = state.meter,
            bouncing = state.phase == DictationPhase.FINISHING || state.phase == DictationPhase.LOADING_MODEL,
        )

        // Elapsed clock (e.g. 0:07)
        val totalSec = (state.elapsedMs / 1000L).coerceAtLeast(0L)
        val clock = "%d:%02d".format(totalSec / 60L, totalSec % 60L)
        Text(
            text = clock,
            color = palette.hintFg,
            fontFamily = FontFamily.Monospace,
            fontSize = 12.sp,
        )

        // Status or live partial transcript scrolling to end
        val displayText = when (state.phase) {
            DictationPhase.LOADING_MODEL -> {
                val pct = state.loadingProgress?.let { " ${(it * 100).toInt()}%" }.orEmpty()
                "Loading speech model…$pct"
            }
            DictationPhase.FINISHING -> {
                state.partial.ifBlank { "Transcribing…" }
            }
            else -> {
                state.partial.ifBlank { "Listening…" }
            }
        }
        val isPlaceholder = state.partial.isBlank()

        Box(
            modifier = Modifier
                .weight(1f)
                .horizontalScroll(scrollState),
            contentAlignment = Alignment.CenterStart,
        ) {
            Text(
                text = displayText,
                color = if (isPlaceholder) palette.hintFg else palette.keyFg,
                fontSize = 14.sp,
                maxLines = 1,
                softWrap = false,
            )
        }

        IconButton(
            onClick = onStop,
            enabled = state.phase == DictationPhase.RECORDING || state.phase == DictationPhase.LOADING_MODEL,
            modifier = Modifier
                .size(36.dp)
                .clip(CircleShape)
                .background(palette.enterKeyBg),
        ) {
            Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = "Stop and insert dictation",
                tint = palette.enterKeyFg,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

@Composable
private fun FiveBarLevelMeter(
    meter: Float,
    bouncing: Boolean,
) {
    val palette = LocalLmkPalette.current
    val transition = rememberInfiniteTransition(label = "dictation-meter")
    val phase by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 700),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "meter-phase",
    )

    val weights = floatArrayOf(0.55f, 0.85f, 1.0f, 0.80f, 0.50f)
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(2.dp),
        modifier = Modifier.height(20.dp),
    ) {
        for (i in 0 until 5) {
            val hFraction = if (bouncing) {
                val wave = 1f - abs((i / 4f) - phase)
                (0.25f + wave * 0.65f).coerceIn(0.2f, 1f)
            } else {
                val boosted = (meter * 1.4f * weights[i]).coerceIn(0f, 1f)
                (0.2f + boosted * 0.8f).coerceIn(0.2f, 1f)
            }
            Box(
                modifier = Modifier
                    .width(3.dp)
                    .height((18f * hFraction).dp)
                    .clip(RoundedCornerShape(2.dp))
                    .background(palette.dictationRed),
            )
        }
    }
}
