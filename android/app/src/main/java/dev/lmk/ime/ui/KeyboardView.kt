package dev.lmk.ime.ui

import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.lmk.ime.core.LayoutKeyRole
import dev.lmk.ime.core.LayoutResponse
import dev.lmk.ime.core.ShiftMode
import dev.lmk.ime.core.SpaceLabelPart

/**
 * Responsive Material 3 keyboard grid hosting laid-out key rows, fading glide trail,
 * key preview bubble, and long-press popup overlays driven by [keyboardGestures].
 */
@Composable
fun KeyboardView(
    layer: LayoutResponse,
    shiftMode: ShiftMode,
    spaceLabel: List<SpaceLabelPart>,
    imeAction: Int,
    enterIsAction: Boolean,
    inEmojiSearch: Boolean,
    keyboardHeight: Dp,
    onShiftModeChange: (ShiftMode) -> Unit,
    onLayerSwitch: (String) -> Unit,
    onEmojiToggle: () -> Unit,
    keyCallbacks: KeyboardKeyCallbacks,
    haptics: KeyboardHaptics,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    val cb = GestureCallbacks(
        layer = rememberUpdatedState(layer),
        shiftMode = rememberUpdatedState(shiftMode),
        inEmojiSearch = rememberUpdatedState(inEmojiSearch),
        onShiftModeChange = rememberUpdatedState(onShiftModeChange),
        onLayerSwitch = rememberUpdatedState(onLayerSwitch),
        onEmojiToggle = rememberUpdatedState(onEmojiToggle),
        keyCallbacks = rememberUpdatedState(keyCallbacks),
        haptics = rememberUpdatedState(haptics),
    )

    val gesture = remember { KeyboardGestureState() }
    val hasTrailSamples by remember { derivedStateOf { gesture.trailSamples.isNotEmpty() } }

    // Drive smooth 60/120 Hz trail fade while any samples remain alive.
    LaunchedEffect(hasTrailSamples) {
        if (!hasTrailSamples) return@LaunchedEffect
        while (gesture.trailSamples.isNotEmpty()) {
            withFrameNanos {
                val now = SystemClock.uptimeMillis()
                gesture.trailClockMs = now
                val _ = gesture.trailSamples.removeAll { now - it.timeMs > TRAIL_LIFETIME_MS }
            }
        }
    }

    // Report layout geometry to Rust whenever layer or dimensions change.
    LaunchedEffect(gesture.gridSize, layer.name, layer.rows.size) {
        val metrics = buildLayoutMetrics(layer, gesture.gridSize.width, gesture.gridSize.height)
        if (metrics != null) {
            cb.keyCallbacks.value.onLayoutMetricsChanged(
                metrics.layer,
                metrics.aspect,
                metrics.spaceBar,
                metrics.charCentres,
            )
        }
    }

    val cellWidthPxDefault = with(density) { 42.dp.toPx() }
    val horizontalPadPx = with(density) { 6.dp.toPx() }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(keyboardHeight)
            .background(palette.keyboardBg)
            .padding(horizontal = 3.dp, vertical = 4.dp)
            .semantics { contentDescription = "Keyboard" },
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { gesture.gridSize = it }
                .keyboardGestures(
                    gesture = gesture,
                    cb = cb,
                    scope = scope,
                    cellWidthPxDefault = cellWidthPxDefault,
                    horizontalPadPx = horizontalPadPx,
                ),
        ) {
            // Keyboard rows
            Column(
                modifier = Modifier.fillMaxSize(),
                verticalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                val upper = gesture.isUpperNow(shiftMode)
                val pressedSet = gesture.pressedKeyIds.values.toSet()

                layer.rows.forEach { row ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        row.forEach { key ->
                            if (key.role == LayoutKeyRole.Gap) {
                                Spacer(modifier = Modifier.weight(key.width.coerceAtLeast(0.01f)))
                            } else {
                                val isPressed = keyIdentity(key) in pressedSet
                                KeyCap(
                                    key = key,
                                    upper = upper,
                                    shiftMode = shiftMode,
                                    spaceLabel = spaceLabel,
                                    imeAction = imeAction,
                                    enterIsAction = enterIsAction,
                                    inEmojiSearch = inEmojiSearch,
                                    pressed = isPressed,
                                    modifier = Modifier
                                        .weight(key.width.coerceAtLeast(0.01f))
                                        .fillMaxHeight(),
                                )
                            }
                        }
                    }
                }
            }

            if (gesture.trailSamples.size >= 2) {
                GlideTrailOverlay(
                    trailSamples = gesture.trailSamples,
                    nowMs = gesture.trailClockMs,
                    trailLifetimeMs = TRAIL_LIFETIME_MS,
                )
            }

            gesture.activePreview?.let { preview ->
                KeyPreviewBubble(
                    preview = preview,
                    gridWidth = gesture.gridSize.width,
                    density = density,
                )
            }

            gesture.activePopup?.let { popup ->
                LongPressPopupBar(
                    popup = popup,
                    density = density,
                )
            }
        }
    }
}
