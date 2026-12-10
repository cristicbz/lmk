package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.EngineState
import dev.lmk.ime.core.EngineStatusState
import dev.lmk.ime.core.PredictTiming
import dev.lmk.ime.core.StripSlot
import dev.lmk.ime.core.StripState
import dev.lmk.ime.core.slots

/**
 * 3-slot Gboard-style suggestion strip + optional 1-line debug latency strip
 * + subtle model-loading progress pill.
 */
@Composable
fun SuggestionStrip(
    strip: StripState,
    engineStatus: EngineStatusState,
    debugOverlay: Boolean,
    lastTiming: PredictTiming?,
    lastForegroundUs: Int,
    onPickSuggestion: (Int) -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val slots = List(3) { idx -> strip.slots.getOrNull(idx) }
    val allEmpty = slots.all { it == null }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(palette.stripBg),
    ) {
        if (debugOverlay) {
            DebugLatencyLine(
                engineStatus = engineStatus,
                lastTiming = lastTiming,
                lastForegroundUs = lastForegroundUs,
            )
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp),
            contentAlignment = Alignment.Center,
        ) {
            if (allEmpty && engineStatus.state == EngineState.LOADING) {
                ModelLoadingPill(engineStatus = engineStatus)
            } else if (allEmpty) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    val statusHint = when (engineStatus.state) {
                        EngineState.READY -> engineStatus.modelId ?: "Lexicon mode"
                        EngineState.FAILED -> engineStatus.error ?: "Engine unavailable"
                        EngineState.UNLOADED -> "Lexicon mode"
                        EngineState.LOADING -> "Loading model…"
                    }
                    Text(
                        text = statusHint,
                        color = palette.hintFg,
                        fontSize = 12.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier
                            .weight(1f)
                            .padding(start = 6.dp),
                    )
                    IconButton(
                        onClick = onOpenSettings,
                        modifier = Modifier.size(34.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Settings,
                            contentDescription = "lmk Settings",
                            tint = palette.hintFg,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            } else {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .fillMaxHeight()
                        .padding(horizontal = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    StripSlotCell(
                        slot = slots[0],
                        isCenter = false,
                        stale = strip.stale,
                        onClick = { onPickSuggestion(0) },
                        modifier = Modifier.weight(1f),
                    )
                    Box(
                        modifier = Modifier
                            .width(1.dp)
                            .height(20.dp)
                            .background(palette.divider),
                    )
                    StripSlotCell(
                        slot = slots[1],
                        isCenter = true,
                        stale = strip.stale,
                        onClick = { onPickSuggestion(1) },
                        modifier = Modifier.weight(1.15f),
                    )
                    Box(
                        modifier = Modifier
                            .width(1.dp)
                            .height(20.dp)
                            .background(palette.divider),
                    )
                    StripSlotCell(
                        slot = slots[2],
                        isCenter = false,
                        stale = strip.stale,
                        onClick = { onPickSuggestion(2) },
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }
    }
}

@Composable
private fun StripSlotCell(
    slot: StripSlot?,
    isCenter: Boolean,
    stale: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val enabled = slot != null && slot.display.isNotEmpty()
    Box(
        modifier = modifier
            .fillMaxHeight()
            .padding(vertical = 4.dp, horizontal = 3.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(
                if (enabled && isCenter && slot.bold) {
                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f)
                } else {
                    palette.stripBg
                },
            )
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 6.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (slot != null) {
            val baseColor = when {
                slot.bold -> palette.stripBoldFg
                else -> palette.keyFg
            }
            Text(
                text = slot.display,
                color = if (stale) baseColor.copy(alpha = 0.65f) else baseColor,
                fontSize = if (isCenter) 15.sp else 14.sp,
                fontWeight = if (slot.bold) FontWeight.Bold else FontWeight.Normal,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun ModelLoadingPill(engineStatus: EngineStatusState) {
    val palette = LocalLmkPalette.current
    val pct = engineStatus.progressFraction?.let { (it * 100).toInt() }
    val label = buildString {
        append("Loading ")
        append(engineStatus.stage ?: "model")
        if (pct != null) append(" $pct%")
    }
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(16.dp))
            .background(palette.actionKeyBg)
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(
            text = label,
            color = palette.keyFg,
            fontSize = 12.sp,
            maxLines = 1,
        )
        val frac = engineStatus.progressFraction
        if (frac != null) {
            LinearProgressIndicator(
                progress = { frac },
                modifier = Modifier
                    .width(72.dp)
                    .height(4.dp)
                    .clip(RoundedCornerShape(2.dp)),
            )
        } else {
            LinearProgressIndicator(
                modifier = Modifier
                    .width(72.dp)
                    .height(4.dp)
                    .clip(RoundedCornerShape(2.dp)),
            )
        }
    }
}

@Composable
private fun DebugLatencyLine(
    engineStatus: EngineStatusState,
    lastTiming: PredictTiming?,
    lastForegroundUs: Int,
) {
    val palette = LocalLmkPalette.current
    val summary = buildString {
        engineStatus.modelId?.let { append("$it · ") }
        append(engineStatus.backend ?: "lex")
        if (engineStatus.threads > 0) append(" ${engineStatus.threads}T")
        if (lastTiming != null) {
            append(" · %.1fms".format(lastTiming.totalMs))
            append(" (r=${lastTiming.rows} ctx=${lastTiming.ctxTokens}")
            append(if (lastTiming.cacheHit) " hit)" else " miss)")
        }
        append(" · fg=${lastForegroundUs}µs")
    }
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(palette.keyboardBg)
            .padding(horizontal = 8.dp, vertical = 2.dp),
    ) {
        Text(
            text = summary,
            color = palette.hintFg,
            fontFamily = FontFamily.Monospace,
            fontSize = 10.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
