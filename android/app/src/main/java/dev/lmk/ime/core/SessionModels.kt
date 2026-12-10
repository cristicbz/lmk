package dev.lmk.ime.core

import androidx.compose.runtime.Immutable

internal const val DEFAULT_KEYBOARD_ASPECT: Float = 1.35f

val StripState.slots: List<StripSlot?>
    get() = listOf(left, center, right)

fun emptyStripState(): StripState = StripState(
    left = null,
    center = null,
    right = null,
    stale = false,
    detectedLanguage = null,
    mode = StripMode.WORDS,
)

fun emptyActionOutcome(): ActionOutcome = ActionOutcome(
    edits = emptyList(),
    strip = emptyStripState(),
    autoShift = false,
    undo = null,
    emojiQuery = null,
    haptic = null,
    foregroundUs = 0u,
    stateSeq = 0uL,
    inputGen = 0uL,
    pendingAsyncEdits = emptyList(),
    emojiMode = EmojiMode.OFF,
)

fun defaultEditorFlags(): EditorFlags = EditorFlags(
    predictionsEnabled = true,
    autocorrectEnabled = true,
    autoCap = AutoCapMode.SENTENCES,
    enterIsAction = false,
    smartSpace = true,
)

@Immutable
data class EngineStatusState(
    val state: EngineState = EngineState.UNLOADED,
    val stage: String? = null,
    val loadedBytes: Long = 0L,
    val totalBytes: Long = 0L,
    val modelId: String? = null,
    val loadedModels: List<String> = emptyList(),
    val backend: String? = null,
    val threads: Int = 0,
    val keptTokens: Int? = null,
    val dictationAvailable: Boolean = false,
    val memoryBytes: Long = 0L,
    val error: String? = null,
) {
    val progressFraction: Float?
        get() = if (totalBytes > 0L) (loadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else null
}

@Immutable
data class DictationState(
    val phase: DictationPhase = DictationPhase.IDLE,
    val partial: String = "",
    val elapsedMs: Long = 0L,
    val meter: Float = 0f,
    val loadingProgress: Float? = null,
    val error: String? = null,
    val timing: DictationTiming? = null,
) {
    val isActive: Boolean
        get() = phase == DictationPhase.LOADING_MODEL ||
            phase == DictationPhase.RECORDING ||
            phase == DictationPhase.FINISHING
}

@Immutable
data class EmojiPanelState(
    val mode: EmojiMode = EmojiMode.OFF,
    val query: EmojiQueryState = EmojiQueryState(text = "", caretUtf16 = 0u),
    val forMessageResults: List<EmojiResultItem> = emptyList(),
    val searchResults: List<EmojiResultItem> = emptyList(),
    val fromLm: Boolean = false,
    val timingMs: Double = 0.0,
)

@Immutable
data class LanguagesState(
    val selected: List<String> = listOf("en"),
    val detected: String? = null,
    val spaceLabel: List<SpaceLabelPart> = listOf(SpaceLabelPart("en", "EN", on = false)),
    val catalog: List<LanguageCatalogEntry> = emptyList(),
)
