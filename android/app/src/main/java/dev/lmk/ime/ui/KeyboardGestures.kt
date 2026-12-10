package dev.lmk.ime.ui

import android.os.SystemClock
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.PointerType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntSize
import dev.lmk.ime.core.GlideSample
import dev.lmk.ime.core.ImeAction
import dev.lmk.ime.core.KeyAction
import dev.lmk.ime.core.LayoutKeyInfo
import dev.lmk.ime.core.LayoutKeyRole
import dev.lmk.ime.core.LayoutResponse
import dev.lmk.ime.core.PopupAction
import dev.lmk.ime.core.ShiftMode
import dev.lmk.ime.core.TapSrc
import dev.lmk.ime.core.TouchInput
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.abs

internal const val TRAIL_LIFETIME_MS = 420L

private const val LONG_PRESS_MS = 350L
private const val SPACE_HOLD_MS = 450L
private const val DOUBLE_TAP_SHIFT_MS = 320L
private const val BACKSPACE_REPEAT_DELAY_MS = 380L
private const val BACKSPACE_REPEAT_INTERVAL_MS = 65L
private const val BACKSPACE_WORD_DELETE_AFTER = 20

@Immutable
internal data class LayoutCoords(
    val ux: Float,
    val uy: Float,
    val aspect: Float,
)

internal class ActivePointerState(
    val pointerId: PointerId,
    val downKey: LayoutKeyInfo,
    var currentKey: LayoutKeyInfo,
    val downXPx: Float,
    val downYPx: Float,
    var lastXPx: Float,
    var lastYPx: Float,
    val downTimeMs: Long,
    val src: TapSrc,
    var committed: Boolean = false,
    var glideArmed: Boolean = false,
    var isGliding: Boolean = false,
    var isSpaceDragging: Boolean = false,
    var spaceDragAnchorXPx: Float = downXPx,
    var longPressJob: Job? = null,
    var repeatJob: Job? = null,
    var spaceHoldJob: Job? = null,
)

internal fun keyIdentity(key: LayoutKeyInfo): String = when (val role = key.role) {
    is LayoutKeyRole.Char -> "c:${role.ch}"
    is LayoutKeyRole.Action -> "a:${role.action}:${role.to.orEmpty()}"
    LayoutKeyRole.Gap -> "g:${key.x0}:${key.cy}"
}

internal fun hitKeyAt(layerUi: LayoutResponse, ux: Float, uy: Float): LayoutKeyInfo? {
    if (layerUi.rows.isEmpty()) return null
    val rowIdx = uy.toInt().coerceIn(0, layerUi.rows.lastIndex)
    val row = layerUi.rows[rowIdx]
    val exact = row.firstOrNull { it.role != LayoutKeyRole.Gap && ux >= it.x0 && ux <= it.x1 }
    if (exact != null) return exact
    return row.filter { it.role != LayoutKeyRole.Gap }.minByOrNull { abs(it.cx - ux) }
}

internal fun formatCharLabel(ch: String, upper: Boolean): String {
    if (!upper) return ch
    return if (ch == "ß") "ẞ" else ch.uppercase()
}

internal fun computeLayoutCoords(pos: Offset, rowCount: Int, gridSize: IntSize): LayoutCoords {
    val rows = rowCount.coerceAtLeast(1)
    val unitW = (gridSize.width / 10f).coerceAtLeast(1f)
    val rowH = (gridSize.height.toFloat() / rows).coerceAtLeast(1f)
    val ux = (pos.x / unitW).coerceIn(0f, 10f)
    val uy = (pos.y / rowH).coerceIn(0f, rows.toFloat())
    return LayoutCoords(ux = ux, uy = uy, aspect = rowH / unitW)
}

internal fun cancelPointerJobs(st: ActivePointerState) {
    st.longPressJob?.cancel()
    st.longPressJob = null
    st.repeatJob?.cancel()
    st.repeatJob = null
    st.spaceHoldJob?.cancel()
    st.spaceHoldJob = null
}

internal class KeyboardGestureState {
    var gridSize by mutableStateOf(IntSize.Zero)
    val pressedKeyIds = mutableStateMapOf<PointerId, String>()
    val activePointers = mutableMapOf<PointerId, ActivePointerState>()
    var activePopup by mutableStateOf<ActiveLongPressPopup?>(null)
    var activePreview by mutableStateOf<ActiveKeyPreview?>(null)
    var shiftHeldPointer by mutableStateOf<PointerId?>(null)
    var lastShiftTapMs by mutableLongStateOf(0L)
    val trailSamples = mutableStateListOf<TrailSample>()
    var trailClockMs by mutableLongStateOf(0L)

    fun isUpperNow(shiftMode: ShiftMode): Boolean = shiftMode != ShiftMode.OFF || shiftHeldPointer != null
}

internal class GestureCallbacks(
    val layer: State<LayoutResponse>,
    val shiftMode: State<ShiftMode>,
    val inEmojiSearch: State<Boolean>,
    val onShiftModeChange: State<(ShiftMode) -> Unit>,
    val onLayerSwitch: State<(String) -> Unit>,
    val onEmojiToggle: State<() -> Unit>,
    val keyCallbacks: State<KeyboardKeyCallbacks>,
    val haptics: State<KeyboardHaptics>,
)

@OptIn(ExperimentalComposeUiApi::class)
internal fun Modifier.keyboardGestures(
    gesture: KeyboardGestureState,
    cb: GestureCallbacks,
    scope: CoroutineScope,
    cellWidthPxDefault: Float,
    horizontalPadPx: Float,
): Modifier = pointerInput(gesture, scope, cellWidthPxDefault, horizontalPadPx) {
    fun layoutCoords(pos: Offset): LayoutCoords =
        computeLayoutCoords(pos, cb.layer.value.rows.size, gesture.gridSize)

    fun consumeOneShotShift() {
        if (cb.shiftMode.value == ShiftMode.ON && gesture.shiftHeldPointer == null) {
            cb.onShiftModeChange.value(ShiftMode.OFF)
        }
    }

    fun dispatchTouch(st: ActivePointerState, ux: Float, uy: Float, upper: Boolean, onBar: Boolean, now: Long) {
        cb.keyCallbacks.value.onAction(
            ImeAction.Touch(TouchInput(cb.layer.value.name, ux, uy, st.src, upper, onBar, now)),
        )
    }

    fun commitCharOrBarPointer(st: ActivePointerState, releasePos: Offset) {
        if (st.committed) return
        st.committed = true
        cancelPointerJobs(st)
        (val ux, val uy) = layoutCoords(releasePos)
        val upper = gesture.isUpperNow(cb.shiftMode.value)
        val now = System.currentTimeMillis()
        when (val role = st.currentKey.role) {
            is LayoutKeyRole.Action -> if (role.action == KeyAction.SPACE) {
                if (cb.layer.value.name == "letters" && !cb.inEmojiSearch.value) {
                    dispatchTouch(st, ux, uy, upper, onBar = true, now = now)
                } else {
                    cb.keyCallbacks.value.onAction(ImeAction.Space(now))
                }
            }
            is LayoutKeyRole.Char -> {
                dispatchTouch(st, ux, uy, upper, onBar = false, now = now)
                consumeOneShotShift()
            }
            LayoutKeyRole.Gap -> Unit
        }
    }

    awaitPointerEventScope {
        while (true) {
            val event = awaitPointerEvent()
            val layerUi = cb.layer.value
            val keys = cb.keyCallbacks.value
            val haptics = cb.haptics.value

            when (event.type) {
                PointerEventType.Press -> {
                    for (change in event.changes) {
                        if (!change.pressed || gesture.activePointers.containsKey(change.id)) continue
                        change.consume()
                        val nowUptime = SystemClock.uptimeMillis()
                        (val ux, val uy, val aspect) = layoutCoords(change.position)
                        val hit = hitKeyAt(layerUi, ux, uy) ?: continue
                        val tapSrc = when (change.type) {
                            PointerType.Stylus -> TapSrc.PEN
                            PointerType.Mouse -> TapSrc.MOUSE
                            else -> TapSrc.TOUCH
                        }

                        // Multi-touch rollover: commit any existing uncommitted char pointer,
                        // or end an active glide immediately before starting the second finger.
                        val existing = gesture.activePointers.values.toList()
                        for (prev in existing) {
                            if (prev.isGliding) {
                                prev.committed = true
                                prev.isGliding = false
                                cancelPointerJobs(prev)
                                keys.onGlideEnd(cb.shiftMode.value, gesture.shiftHeldPointer != null, aspect)
                                consumeOneShotShift()
                                val _ = gesture.pressedKeyIds.remove(prev.pointerId)
                            } else if (
                                !prev.committed &&
                                gesture.activePopup?.pointerId != prev.pointerId &&
                                prev.downKey.role is LayoutKeyRole.Char
                            ) {
                                if (prev.glideArmed) {
                                    keys.onGlideCancel()
                                    prev.glideArmed = false
                                }
                                commitCharOrBarPointer(prev, Offset(prev.lastXPx, prev.lastYPx))
                                if (gesture.activePreview?.pointerId == prev.pointerId) {
                                    gesture.activePreview = null
                                }
                            }
                        }

                        val st = ActivePointerState(
                            pointerId = change.id,
                            downKey = hit,
                            currentKey = hit,
                            downXPx = change.position.x,
                            downYPx = change.position.y,
                            lastXPx = change.position.x,
                            lastYPx = change.position.y,
                            downTimeMs = nowUptime,
                            src = tapSrc,
                        )
                        gesture.activePointers[change.id] = st
                        gesture.pressedKeyIds[change.id] = keyIdentity(hit)
                        haptics.onKey()

                        when (val role = hit.role) {
                            is LayoutKeyRole.Char -> {
                                val ch = role.ch
                                val upper = gesture.isUpperNow(cb.shiftMode.value)
                                val rows = layerUi.rows.size.coerceAtLeast(1)
                                val unitW = gesture.gridSize.width / 10f
                                val rowH = gesture.gridSize.height.toFloat() / rows
                                val anchorX = hit.cx * unitW
                                val anchorTopY = (hit.cy - 0.5f) * rowH

                                gesture.activePreview = ActiveKeyPreview(
                                    pointerId = change.id,
                                    label = formatCharLabel(ch, upper),
                                    anchorXPx = anchorX,
                                    anchorTopYPx = anchorTopY,
                                )

                                // Arm glide on single-letter keys of the letters layer (not emoji search).
                                if (
                                    layerUi.name == "letters" &&
                                    !cb.inEmojiSearch.value &&
                                    ch.length == 1 &&
                                    ch[0].isLetter()
                                ) {
                                    st.glideArmed = keys.onGlideStart(ch, ux, uy, nowUptime, aspect)
                                }

                                // Arm 350 ms long-press popup.
                                st.longPressJob = scope.launch {
                                    delay(LONG_PRESS_MS)
                                    if (!isActive || st.committed || st.isGliding) return@launch
                                    val entries = keys.onQueryLongpress(
                                        cb.layer.value.name,
                                        ch,
                                        gesture.isUpperNow(cb.shiftMode.value),
                                    )
                                    if (entries.isNotEmpty()) {
                                        if (st.glideArmed) {
                                            cb.keyCallbacks.value.onGlideCancel()
                                            st.glideArmed = false
                                        }
                                        gesture.activePreview = null
                                        val cellW = cellWidthPxDefault
                                        val totalW = cellW * entries.size + horizontalPadPx * 2f
                                        val left = (anchorX - totalW / 2f).coerceIn(
                                            horizontalPadPx,
                                            (gesture.gridSize.width - totalW - horizontalPadPx).coerceAtLeast(
                                                horizontalPadPx,
                                            ),
                                        )
                                        gesture.activePopup = ActiveLongPressPopup(
                                            pointerId = change.id,
                                            key = hit,
                                            entries = entries,
                                            selectedIndex = 0,
                                            anchorXPx = anchorX,
                                            anchorTopYPx = anchorTopY,
                                            popupLeftPx = left,
                                            cellWidthPx = cellW,
                                        )
                                        cb.haptics.value.onLight()
                                    }
                                }
                            }

                            is LayoutKeyRole.Action -> when (role.action) {
                                KeyAction.SHIFT -> {
                                    gesture.shiftHeldPointer = change.id
                                    val dt = nowUptime - gesture.lastShiftTapMs
                                    gesture.lastShiftTapMs = nowUptime
                                    val curMode = cb.shiftMode.value
                                    val nextMode = when {
                                        curMode == ShiftMode.CAPS -> ShiftMode.OFF
                                        dt in 1..DOUBLE_TAP_SHIFT_MS -> ShiftMode.CAPS
                                        curMode == ShiftMode.OFF -> ShiftMode.ON
                                        else -> ShiftMode.OFF
                                    }
                                    cb.onShiftModeChange.value(nextMode)
                                    st.committed = true
                                }

                                KeyAction.BACKSPACE -> {
                                    keys.onAction(ImeAction.Backspace)
                                    st.committed = true
                                    st.repeatJob = scope.launch {
                                        delay(BACKSPACE_REPEAT_DELAY_MS)
                                        var count = 0
                                        while (isActive) {
                                            count++
                                            val op = if (count >= BACKSPACE_WORD_DELETE_AFTER) {
                                                ImeAction.DeleteWordBack
                                            } else {
                                                ImeAction.Backspace
                                            }
                                            cb.keyCallbacks.value.onAction(op)
                                            cb.haptics.value.onRepeat()
                                            delay(BACKSPACE_REPEAT_INTERVAL_MS)
                                        }
                                    }
                                }

                                KeyAction.LAYER -> {
                                    st.committed = true
                                    role.to?.let { cb.onLayerSwitch.value(it) }
                                }

                                KeyAction.EMOJI -> {
                                    st.committed = true
                                    cb.onEmojiToggle.value()
                                }

                                KeyAction.ENTER -> {
                                    st.committed = true
                                    keys.onAction(ImeAction.Enter)
                                }

                                KeyAction.SPACE -> {
                                    if (!cb.inEmojiSearch.value) {
                                        st.spaceHoldJob = scope.launch {
                                            delay(SPACE_HOLD_MS)
                                            if (!isActive || st.committed || st.isSpaceDragging) {
                                                return@launch
                                            }
                                            st.committed = true
                                            cb.haptics.value.onLight()
                                            cb.keyCallbacks.value.onOpenLanguagePicker()
                                        }
                                    }
                                }
                            }

                            LayoutKeyRole.Gap -> Unit
                        }
                    }
                }

                PointerEventType.Move -> {
                    for (change in event.changes) {
                        val st = gesture.activePointers[change.id] ?: continue
                        change.consume()
                        st.lastXPx = change.position.x
                        st.lastYPx = change.position.y
                        val nowUptime = SystemClock.uptimeMillis()

                        // 1. Active long-press popup horizontal slide-to-select
                        val popup = gesture.activePopup
                        if (popup != null && popup.pointerId == change.id) {
                            val relX = change.position.x - (popup.popupLeftPx + horizontalPadPx)
                            val newIdx = (relX / popup.cellWidthPx)
                                .toInt()
                                .coerceIn(0, popup.entries.lastIndex)
                            if (newIdx != popup.selectedIndex) {
                                gesture.activePopup = popup.copy(selectedIndex = newIdx)
                                haptics.onLight()
                            }
                            continue
                        }

                        if (st.committed) continue

                        (val ux, val uy) = layoutCoords(change.position)
                        val unitW = (gesture.gridSize.width / 10f).coerceAtLeast(1f)

                        // 2. Space bar horizontal caret drag
                        val downRole = st.downKey.role
                        if (downRole is LayoutKeyRole.Action && downRole.action == KeyAction.SPACE) {
                            val dxFromDown = abs(change.position.x - st.downXPx)
                            if (!st.isSpaceDragging && dxFromDown > unitW * 0.35f) {
                                st.isSpaceDragging = true
                                st.spaceHoldJob?.cancel()
                                st.spaceHoldJob = null
                                st.spaceDragAnchorXPx = change.position.x
                            }
                            if (st.isSpaceDragging) {
                                val stepPx = unitW * 0.45f
                                var diff = change.position.x - st.spaceDragAnchorXPx
                                while (abs(diff) >= stepPx) {
                                    val dir = if (diff > 0f) 1 else -1
                                    keys.onAction(ImeAction.CaretStep(dir))
                                    haptics.onLight()
                                    st.spaceDragAnchorXPx += dir * stepPx
                                    diff = change.position.x - st.spaceDragAnchorXPx
                                }
                            }
                            continue
                        }

                        // 3. Glide detection & live trajectory feed
                        val overKey = hitKeyAt(layerUi, ux, uy)
                        if (st.glideArmed || st.isGliding) {
                            val hist = change.historical
                            val crossed = if (hist.size >= 16) {
                                val batch = ArrayList<GlideSample>(hist.size + 1)
                                for (h in hist) {
                                    (val hx = ux, val hy = uy) = layoutCoords(h.position)
                                    val _ = batch.add(GlideSample(hx, hy, h.uptimeMillis))
                                }
                                val _ = batch.add(GlideSample(ux, uy, nowUptime))
                                keys.onGlideMoveBatch(batch)
                            } else {
                                var anyCrossed = false
                                for (h in hist) {
                                    (val hx = ux, val hy = uy) = layoutCoords(h.position)
                                    if (keys.onGlideMove(hx, hy, h.uptimeMillis)) {
                                        anyCrossed = true
                                    }
                                }
                                if (keys.onGlideMove(ux, uy, nowUptime)) {
                                    anyCrossed = true
                                }
                                anyCrossed
                            }
                            if (crossed && !st.isGliding) {
                                st.isGliding = true
                                st.longPressJob?.cancel()
                                st.longPressJob = null
                                if (gesture.activePreview?.pointerId == change.id) {
                                    gesture.activePreview = null
                                }
                                val _ = gesture.trailSamples.add(TrailSample(st.downXPx, st.downYPx, st.downTimeMs))
                            }
                            if (st.isGliding) {
                                for (h in hist) {
                                    val _ = gesture.trailSamples.add(TrailSample(h.position.x, h.position.y, h.uptimeMillis))
                                }
                                val _ = gesture.trailSamples.add(TrailSample(change.position.x, change.position.y, nowUptime))
                                gesture.trailClockMs = nowUptime
                                continue
                            }
                        }

                        // 4. Ordinary sloppy-tap retargeting before glide threshold
                        if (overKey != null && overKey.role is LayoutKeyRole.Char && overKey != st.currentKey) {
                            st.currentKey = overKey
                            gesture.pressedKeyIds[change.id] = keyIdentity(overKey)
                            if (gesture.activePreview?.pointerId == change.id) {
                                val rows = layerUi.rows.size.coerceAtLeast(1)
                                val rowH = gesture.gridSize.height.toFloat() / rows
                                gesture.activePreview = ActiveKeyPreview(
                                    pointerId = change.id,
                                    label = formatCharLabel(overKey.role.ch, gesture.isUpperNow(cb.shiftMode.value)),
                                    anchorXPx = overKey.cx * unitW,
                                    anchorTopYPx = (overKey.cy - 0.5f) * rowH,
                                )
                            }
                        }
                    }
                }

                PointerEventType.Release -> {
                    for (change in event.changes) {
                        if (change.pressed) continue
                        val st = gesture.activePointers.remove(change.id) ?: continue
                        change.consume()
                        cancelPointerJobs(st)
                        val _ = gesture.pressedKeyIds.remove(change.id)
                        if (gesture.shiftHeldPointer == change.id) {
                            gesture.shiftHeldPointer = null
                        }
                        if (gesture.activePreview?.pointerId == change.id) {
                            gesture.activePreview = null
                        }

                        val popup = gesture.activePopup
                        if (popup != null && popup.pointerId == change.id) {
                            gesture.activePopup = null
                            val chosen = popup.entries.getOrNull(popup.selectedIndex)
                            if (chosen != null) {
                                when (chosen.action) {
                                    PopupAction.DICTATE -> keys.onStartDictation()
                                    null -> if (chosen.text.isNotEmpty()) {
                                        keys.onAction(ImeAction.ExactChar(chosen.text, System.currentTimeMillis()))
                                        consumeOneShotShift()
                                    }
                                }
                            }
                            continue
                        }

                        if (st.isGliding) {
                            (val aspect) = layoutCoords(change.position)
                            st.isGliding = false
                            st.committed = true
                            keys.onGlideEnd(cb.shiftMode.value, gesture.shiftHeldPointer != null, aspect)
                            consumeOneShotShift()
                            continue
                        }

                        if (st.glideArmed) {
                            keys.onGlideCancel()
                            st.glideArmed = false
                        }

                        if (!st.committed && !st.isSpaceDragging) {
                            commitCharOrBarPointer(st, change.position)
                        }
                    }
                }

                else -> {
                    // Pointer cancellation / exit safety cleanup
                    for (change in event.changes) {
                        if (!change.pressed) {
                            val st = gesture.activePointers.remove(change.id) ?: continue
                            cancelPointerJobs(st)
                            val _ = gesture.pressedKeyIds.remove(change.id)
                            if (gesture.shiftHeldPointer == change.id) gesture.shiftHeldPointer = null
                            if (gesture.activePreview?.pointerId == change.id) gesture.activePreview = null
                            if (gesture.activePopup?.pointerId == change.id) gesture.activePopup = null
                            if (st.isGliding || st.glideArmed) keys.onGlideCancel()
                        }
                    }
                }
            }
        }
    }
}
