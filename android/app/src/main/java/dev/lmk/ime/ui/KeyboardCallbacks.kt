package dev.lmk.ime.ui

import androidx.compose.runtime.Immutable
import dev.lmk.ime.core.BarGeom
import dev.lmk.ime.core.CharCentre
import dev.lmk.ime.core.EmojiMode
import dev.lmk.ime.core.GlideSample
import dev.lmk.ime.core.ImeAction
import dev.lmk.ime.core.PopupEntry
import dev.lmk.ime.core.ShiftMode

/** Haptic feedback hooks triggered by keyboard key presses, popups, and repeat deletes. */
@Immutable
data class KeyboardHaptics(
    val onKey: () -> Unit,
    val onLight: () -> Unit,
    val onRepeat: () -> Unit,
)

/** Key-level pointer, typing, swipe/glide, and layout metrics callbacks from [KeyboardView]. */
@Immutable
data class KeyboardKeyCallbacks(
    val onAction: (ImeAction) -> Unit,
    val onOpenLanguagePicker: () -> Unit,
    val onStartDictation: () -> Unit,
    val onQueryLongpress: (layer: String, ch: String, upper: Boolean) -> List<PopupEntry>,
    val onGlideStart: (startKey: String, x: Float, y: Float, tMs: Long, aspect: Float) -> Boolean,
    val onGlideMove: (x: Float, y: Float, tMs: Long) -> Boolean,
    val onGlideMoveBatch: (samples: List<GlideSample>) -> Boolean,
    val onGlideEnd: (shiftMode: ShiftMode, shiftHeld: Boolean, aspect: Float) -> Unit,
    val onGlideCancel: () -> Unit,
    val onLayoutMetricsChanged: (layer: String, aspect: Float, spaceBar: BarGeom?, charCentres: List<CharCentre>?) -> Unit,
)

/** Top-level event and settings callback bundle passed into [LmkKeyboardRoot]. */
@Immutable
data class ImeRootCallbacks(
    val keys: KeyboardKeyCallbacks,
    val haptics: KeyboardHaptics,
    val onDismissLanguagePicker: () -> Unit,
    val onLayerChange: (String) -> Unit,
    val onLanguagesSelected: (List<String>) -> Unit,
    val onEmojiModeChange: (EmojiMode) -> Unit,
    val onEmojiClearQuery: () -> Unit,
    val onEmojiSetTone: (base: String, variant: String) -> Unit,
    val onDictationStop: () -> Unit,
    val onDictationCancel: () -> Unit,
    val onDismissDictationError: () -> Unit,
    val onOpenSettings: () -> Unit,
)
