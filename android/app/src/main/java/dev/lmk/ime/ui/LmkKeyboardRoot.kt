package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.unit.dp
import dev.lmk.ime.core.DictationPhase
import dev.lmk.ime.core.EmojiCatalogResponse
import dev.lmk.ime.core.EmojiMode
import dev.lmk.ime.core.ImeAction
import dev.lmk.ime.core.LmkSession
import dev.lmk.ime.core.ShiftMode

/**
 * Top-level Compose root hosted inside [dev.lmk.ime.service.LmkInputMethodService].
 */
@Composable
fun LmkKeyboardRoot(
    session: LmkSession,
    layerName: String,
    imeAction: Int,
    enterIsAction: Boolean,
    debugOverlay: Boolean,
    installedLexicons: Set<String>,
    showLanguagePicker: Boolean,
    callbacks: ImeRootCallbacks,
    modifier: Modifier = Modifier,
    installedTinyModels: Set<String> = emptySet(),
) {
    LmkTheme {
        val palette = LocalLmkPalette.current
        val strip by session.stripState.collectAsState()
        val engineStatus by session.engineStatus.collectAsState()
        val dictation by session.dictationState.collectAsState()
        val emojiPanel by session.emojiPanelState.collectAsState()
        val languages by session.languagesState.collectAsState()
        val autoShift by session.autoShift.collectAsState()
        val inputGen by session.inputGen.collectAsState()
        val emojiCatalogVersion by session.emojiCatalogVersion.collectAsState()
        val lastTiming by session.lastTiming.collectAsState()
        val lastForegroundUs by session.lastForegroundUs.collectAsState()

        var shiftMode by remember { mutableStateOf(ShiftMode.OFF) }
        var lastSyncedInputGen by remember { mutableLongStateOf(inputGen) }
        var emojiCatalog by remember {
            mutableStateOf(
                EmojiCatalogResponse(groups = emptyList(), items = emptyList(), recents = emptyList()),
            )
        }

        // Keep shift synced with Rust's autoShift; always reset (breaking CAPS or manual unshift)
        // whenever inputGen advances to a new input field.
        LaunchedEffect(autoShift, inputGen) {
            val genChanged = inputGen != lastSyncedInputGen
            lastSyncedInputGen = inputGen
            shiftMode = resolveShiftModeOnSync(
                current = shiftMode,
                autoShift = autoShift,
                inputGenChanged = genChanged,
            )
        }

        // Refresh emoji catalog whenever grid opens or recents/tones change.
        LaunchedEffect(session, emojiPanel.mode, emojiCatalogVersion) {
            if (emojiPanel.mode == EmojiMode.GRID) {
                emojiCatalog = session.getEmojiCatalog()
            }
        }

        // Query layer geometry whenever active layer or selected languages change (accent dots!).
        val currentLayer = remember(session, layerName, languages.selected) {
            session.getLayout(layerName)
        }

        val containerSize = LocalWindowInfo.current.containerSize
        val isLandscape = containerSize.width > containerSize.height
        val keysHeight = if (isLandscape) 184.dp else 232.dp
        val stripHeight = 44.dp
        val fullPanelHeight = keysHeight + stripHeight

        Column(
            modifier = modifier
                .fillMaxWidth()
                .background(palette.keyboardBg)
                .navigationBarsPadding(),
        ) {
            when {
                showLanguagePicker -> {
                    LanguagePickerSheet(
                        catalog = languages.catalog,
                        selected = languages.selected,
                        installedLexicons = installedLexicons,
                        panelHeight = fullPanelHeight,
                        onSelectionChanged = callbacks.onLanguagesSelected,
                        onDismiss = callbacks.onDismissLanguagePicker,
                        installedTinyModels = installedTinyModels,
                    )
                }

                emojiPanel.mode == EmojiMode.GRID -> {
                    EmojiGridPanel(
                        catalog = emojiCatalog,
                        panelState = emojiPanel,
                        totalPanelHeight = fullPanelHeight,
                        onEnterSearch = {
                            callbacks.onLayerChange("letters")
                            callbacks.onEmojiModeChange(EmojiMode.SEARCH)
                        },
                        onExitToKeyboard = { callbacks.onEmojiModeChange(EmojiMode.OFF) },
                        onInsertEmoji = { callbacks.keys.onAction(ImeAction.EmojiInsert(it)) },
                        onQueryTones = { base -> session.getEmojiTones(base) },
                        onSelectTone = { base, variant ->
                            callbacks.onEmojiSetTone(base, variant)
                            emojiCatalog = session.getEmojiCatalog()
                        },
                        onBackspace = { callbacks.keys.onAction(ImeAction.Backspace) },
                        onHapticKey = callbacks.haptics.onKey,
                        onHapticLight = callbacks.haptics.onLight,
                    )
                }

                else -> {
                    val inEmojiSearch = emojiPanel.mode == EmojiMode.SEARCH

                    when {
                        dictation.phase != DictationPhase.IDLE -> {
                            DictationBar(
                                state = dictation,
                                onCancel = {
                                    callbacks.haptics.onKey()
                                    callbacks.onDictationCancel()
                                },
                                onStop = {
                                    callbacks.haptics.onKey()
                                    callbacks.onDictationStop()
                                },
                                onDismissError = callbacks.onDismissDictationError,
                                onOpenSettings = callbacks.onOpenSettings,
                            )
                        }

                        inEmojiSearch -> {
                            EmojiSearchHeader(
                                panelState = emojiPanel,
                                onBackToGrid = { callbacks.onEmojiModeChange(EmojiMode.GRID) },
                                onClearQuery = callbacks.onEmojiClearQuery,
                                onInsertEmoji = { callbacks.keys.onAction(ImeAction.EmojiInsert(it)) },
                                onHapticKey = callbacks.haptics.onKey,
                                onHapticLight = callbacks.haptics.onLight,
                            )
                        }

                        else -> {
                            SuggestionStrip(
                                strip = strip,
                                engineStatus = engineStatus,
                                debugOverlay = debugOverlay,
                                lastTiming = lastTiming,
                                lastForegroundUs = lastForegroundUs,
                                onPickSuggestion = { slot ->
                                    callbacks.haptics.onLight()
                                    callbacks.keys.onAction(ImeAction.PickSuggestion(slot.coerceIn(0, 255).toUByte()))
                                },
                                onOpenSettings = callbacks.onOpenSettings,
                            )
                        }
                    }

                    KeyboardView(
                        layer = currentLayer,
                        shiftMode = if (inEmojiSearch) ShiftMode.OFF else shiftMode,
                        spaceLabel = languages.spaceLabel,
                        imeAction = imeAction,
                        enterIsAction = enterIsAction,
                        inEmojiSearch = inEmojiSearch,
                        keyboardHeight = keysHeight,
                        onShiftModeChange = { shiftMode = it },
                        onLayerSwitch = callbacks.onLayerChange,
                        onEmojiToggle = {
                            if (inEmojiSearch) {
                                callbacks.onEmojiModeChange(EmojiMode.OFF)
                            } else {
                                callbacks.onEmojiModeChange(EmojiMode.GRID)
                            }
                        },
                        keyCallbacks = callbacks.keys,
                        haptics = callbacks.haptics,
                    )
                }
            }
        }
    }
}

internal fun resolveShiftModeOnSync(
    current: ShiftMode,
    autoShift: Boolean,
    inputGenChanged: Boolean,
): ShiftMode = when {
    inputGenChanged -> if (autoShift) ShiftMode.ON else ShiftMode.OFF
    current == ShiftMode.CAPS -> ShiftMode.CAPS
    else -> if (autoShift) ShiftMode.ON else ShiftMode.OFF
}
