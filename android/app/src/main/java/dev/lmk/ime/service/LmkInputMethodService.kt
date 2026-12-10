package dev.lmk.ime.service

import android.content.ComponentCallbacks2
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Color
import android.inputmethodservice.InputMethodService
import android.text.InputType
import android.util.Log
import android.view.View
import android.view.inputmethod.EditorInfo
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.ViewCompositionStrategy
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.lifecycle.setViewTreeLifecycleOwner
import androidx.lifecycle.setViewTreeViewModelStoreOwner
import androidx.savedstate.SavedStateRegistry
import androidx.savedstate.SavedStateRegistryController
import androidx.savedstate.SavedStateRegistryOwner
import androidx.savedstate.setViewTreeSavedStateRegistryOwner
import dev.lmk.ime.LmkApplication
import dev.lmk.ime.core.ActionOutcome
import dev.lmk.ime.core.ApplyResult
import dev.lmk.ime.core.AudioCapture
import dev.lmk.ime.core.DEFAULT_KEYBOARD_ASPECT
import dev.lmk.ime.core.DictationEditGate
import dev.lmk.ime.core.DictationPhase
import dev.lmk.ime.core.EditReconciler
import dev.lmk.ime.core.EmojiMode
import dev.lmk.ime.core.ImeAction
import dev.lmk.ime.core.InputConnectionApplier
import dev.lmk.ime.core.LmkSession
import dev.lmk.ime.core.LmkSettings
import dev.lmk.ime.core.ModelSource
import dev.lmk.ime.core.SessionConfig
import dev.lmk.ime.core.resolveActiveModelSource
import dev.lmk.ime.ui.ImeRootCallbacks
import dev.lmk.ime.ui.KeyboardHaptics
import dev.lmk.ime.ui.KeyboardKeyCallbacks
import dev.lmk.ime.ui.LmkKeyboardRoot
import dev.lmk.ime.ui.SettingsActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/**
 * Android [InputMethodService] hosting the Jetpack Compose Material 3 keyboard
 * and bridging Android's [android.view.inputmethod.InputConnection] + [AudioCapture]
 * directly to the Rust [LmkSession].
 */
class LmkInputMethodService :
    InputMethodService(),
    LifecycleOwner,
    ViewModelStoreOwner,
    SavedStateRegistryOwner {

    private val lifecycleRegistry = LifecycleRegistry(this)
    private val savedStateController = SavedStateRegistryController.create(this)
    private val store = ViewModelStore()

    override val lifecycle: Lifecycle get() = lifecycleRegistry
    override val viewModelStore: ViewModelStore get() = store
    override val savedStateRegistry: SavedStateRegistry
        get() = savedStateController.savedStateRegistry

    private lateinit var app: LmkApplication
    private lateinit var haptics: HapticsHelper
    private lateinit var audioCapture: AudioCapture
    private lateinit var serviceScope: CoroutineScope
    private lateinit var editReconciler: EditReconciler
    private lateinit var dictationEditGate: DictationEditGate

    private var session: LmkSession? = null
    private var inputComposeView: ComposeView? = null
    private var currentSettings by mutableStateOf(LmkSettings())
    private var activeLayer by mutableStateOf("letters")
    private var currentImeAction by mutableIntStateOf(EditorInfo.IME_ACTION_NONE)
    private var currentEnterIsAction by mutableStateOf(false)
    private var showLanguagePicker by mutableStateOf(false)
    private var installedLexicons by mutableStateOf(emptySet<String>())
    private var installedTinyModels by mutableStateOf(emptySet<String>())
    private var loadedModelSource: ModelSource? = null

    override fun onCreate() {
        super.onCreate()
        savedStateController.performRestore(null)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)

        app = application as LmkApplication
        haptics = HapticsHelper(this)
        audioCapture = AudioCapture(this)
        serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

        // Load initial settings and extract bundled English assets synchronously once.
        val initialSettings = runBlocking(Dispatchers.IO) {
            app.assetRepository.ensureBundledAssetsExtracted()
            app.settingsStore.settingsFlow.first()
        }
        currentSettings = initialSettings
        installedLexicons = app.assetRepository.installedLexiconCodes()
        val initialTiny = app.assetRepository.resolveInstalledTinyModels()
        installedTinyModels = initialTiny.keys

        val modelSource = resolveActiveModelSource(app.assetRepository, initialSettings)
        loadedModelSource = modelSource

        val config = buildStartupSessionConfig(
            layoutJson = app.assetRepository.readLayoutJson(),
            languagesJson = app.assetRepository.readLanguagesJson(),
            emojiCatalogJson = app.assetRepository.readEmojiCatalogJson(),
            lexiconsDir = app.assetRepository.lexiconsDir.absolutePath,
            emojiKeywordsDir = app.assetRepository.emojiKeywordsDir.absolutePath,
            settings = initialSettings,
            modelSource = modelSource,
        )

        val lmkSession = LmkSession(
            config = config,
            onError = { msg, err -> Log.w(TAG, msg, err) },
        )
        session = lmkSession

        editReconciler = EditReconciler(
            ackAsyncEdit = { seq -> lmkSession.ackAsyncEdit(seq) },
            applyEdits = { edits ->
                val ic = currentInputConnection
                if (ic == null) {
                    ApplyResult(appliedCount = 0, mismatch = false)
                } else {
                    InputConnectionApplier.applyEdits(ic, currentInputEditorInfo, edits)
                }
            },
            onMismatch = { syncCurrentEditor() },
        )

        dictationEditGate = DictationEditGate(
            scope = serviceScope,
            timeoutMs = DictationEditGate.DEFAULT_TIMEOUT_MS,
            onStopDictation = { stopDictation() },
            onDismissError = { lmkSession.dismissDictationError() },
        )

        // Apply async late edits (late autocorrect, late MERGE, LM glide rescore, final dictation)
        // in strict sequence order reconciled with synchronous ActionOutcomes.
        serviceScope.launch(Dispatchers.Main.immediate) {
            lmkSession.asyncEdits.collect { asyncEdit ->
                editReconciler.applyAsyncEdit(asyncEdit)
            }
        }

        // Stop AudioCapture automatically when Rust transitions dictation to FINISHING, IDLE, or ERROR (e.g. 60 s cap),
        // and drain any queued dictation-interrupt edits once dictation settles to IDLE or ERROR.
        serviceScope.launch(Dispatchers.Main.immediate) {
            lmkSession.dictationState.collect { dState ->
                if ((dState.phase == DictationPhase.FINISHING ||
                        dState.phase == DictationPhase.IDLE ||
                        dState.phase == DictationPhase.ERROR) &&
                    audioCapture.isRecording
                ) {
                    audioCapture.stop()
                }
                dictationEditGate.onDictationPhase(dState.phase)
            }
        }

        // Publish live engine status & diagnostics to SettingsActivity.
        serviceScope.launch(Dispatchers.Main.immediate) {
            lmkSession.engineStatus.collect { status ->
                app.updateLiveEngineStatus(status)
                app.updateLiveDiagnostics(lmkSession.getDiagnostics())
            }
        }

        // React to preference updates from SettingsActivity.
        serviceScope.launch(Dispatchers.Main.immediate) {
            app.settingsStore.settingsFlow.collect { updated ->
                val prev = currentSettings
                currentSettings = updated

                if (updated.languages != prev.languages) {
                    lmkSession.setLanguages(updated.languages)
                }
                if (
                    updated.touchV2 != prev.touchV2 ||
                    updated.allowAcCompletions != prev.allowAcCompletions ||
                    updated.debugOverlay != prev.debugOverlay ||
                    updated.threads != prev.threads
                ) {
                    lmkSession.setConfig(
                        touchV2 = updated.touchV2,
                        allowAcCompletions = updated.allowAcCompletions,
                        debug = updated.debugOverlay,
                        threads = updated.threads,
                    )
                }
                if (updated.modelId != prev.modelId || updated.engineTier != prev.engineTier) {
                    refreshInstalledModelAndAssets()
                }
            }
        }

        // React to model/lexicon downloads or deletions in SettingsActivity.
        serviceScope.launch(Dispatchers.Main.immediate) {
            app.assetsChangedEvents.collect {
                refreshInstalledModelAndAssets()
            }
        }
    }

    override fun onCreateInputView(): View {
        // Attach Compose tree owners to the IME window's decorView BEFORE returning ComposeView.
        window?.window?.let { w ->
            val decor = w.decorView
            decor.setViewTreeLifecycleOwner(this)
            decor.setViewTreeViewModelStoreOwner(this)
            decor.setViewTreeSavedStateRegistryOwner(this)
            configureWindowInsets(w)
        }

        val lmkSession = requireNotNull(session) { "LmkSession not initialized" }
        inputComposeView?.disposeComposition()
        val composeView = ComposeView(this).apply {
            setViewCompositionStrategy(ViewCompositionStrategy.DisposeOnViewTreeLifecycleDestroyed)
            setContent {
                val rootCallbacks = remember(lmkSession) {
                    ImeRootCallbacks(
                        keys = KeyboardKeyCallbacks(
                            onAction = { action -> dispatchAction(lmkSession, action) },
                            onOpenLanguagePicker = {
                                installedLexicons = app.assetRepository.installedLexiconCodes()
                                installedTinyModels = app.assetRepository.resolveInstalledTinyModels().keys
                                showLanguagePicker = true
                            },
                            onStartDictation = { startDictation() },
                            onQueryLongpress = { lyr, ch, up -> lmkSession.getLongpress(lyr, ch, up) },
                            onGlideStart = { key, x, y, tMs, aspect ->
                                lmkSession.glideStart(key, x, y, tMs, aspect)
                            },
                            onGlideMove = { x, y, tMs -> lmkSession.glideMove(x, y, tMs) },
                            onGlideMoveBatch = { samples -> lmkSession.glideMoveBatch(samples) },
                            onGlideEnd = { mode, held, aspect ->
                                submitDictationGuardedEdit {
                                    handleOutcome(lmkSession.glideEnd(mode, held, aspect))
                                }
                            },
                            onGlideCancel = { lmkSession.glideCancel() },
                            onLayoutMetricsChanged = { lyr, aspect, bar, centres ->
                                lmkSession.setLayoutMetrics(
                                    aspect = aspect,
                                    layer = lyr,
                                    spaceBar = bar,
                                    charCentres = centres,
                                )
                            },
                        ),
                        haptics = KeyboardHaptics(
                            onKey = { haptics.tickKey(currentSettings.hapticLevel) },
                            onLight = { haptics.tickLight(currentSettings.hapticLevel) },
                            onRepeat = { haptics.tickRepeatRateLimited(currentSettings.hapticLevel) },
                        ),
                        onDismissLanguagePicker = { showLanguagePicker = false },
                        onLayerChange = { activeLayer = it },
                        onLanguagesSelected = { langs ->
                            lmkSession.setLanguages(langs)
                            serviceScope.launch { app.settingsStore.setLanguages(langs) }
                        },
                        onEmojiModeChange = { mode ->
                            submitDictationGuardedEdit {
                                handleOutcome(lmkSession.setEmojiMode(mode))
                            }
                        },
                        onEmojiClearQuery = {
                            handleOutcome(lmkSession.emojiClearQuery())
                        },
                        onEmojiSetTone = { base, variant ->
                            lmkSession.emojiSetTone(base, variant)
                            serviceScope.launch { app.settingsStore.setEmojiTone(base, variant) }
                        },
                        onDictationStop = { stopDictation() },
                        onDictationCancel = { cancelDictation() },
                        onDismissDictationError = { lmkSession.dismissDictationError() },
                        onOpenSettings = { openSettingsActivity() },
                    )
                }
                LmkKeyboardRoot(
                    session = lmkSession,
                    layerName = activeLayer,
                    imeAction = currentImeAction,
                    enterIsAction = currentEnterIsAction,
                    debugOverlay = currentSettings.debugOverlay,
                    installedLexicons = installedLexicons,
                    showLanguagePicker = showLanguagePicker,
                    callbacks = rootCallbacks,
                    installedTinyModels = installedTinyModels,
                )
            }
        }
        inputComposeView = composeView
        return composeView
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        audioCapture.stop()
        dictationEditGate.clear()
        window?.window?.let { configureWindowInsets(it) }
        lifecycleRegistry.currentState = Lifecycle.State.RESUMED

        showLanguagePicker = false
        val lmkSession = session ?: return
        if (lmkSession.emojiPanelState.value.mode != EmojiMode.OFF) {
            lmkSession.setEmojiMode(EmojiMode.OFF)
        }

        val flags = InputConnectionApplier.extractEditorFlags(info)
        currentImeAction = (info?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
        currentEnterIsAction = flags.enterIsAction

        val typeClass = (info?.inputType ?: InputType.TYPE_CLASS_TEXT) and InputType.TYPE_MASK_CLASS
        activeLayer = if (typeClass == InputType.TYPE_CLASS_NUMBER || typeClass == InputType.TYPE_CLASS_PHONE) {
            "symbols"
        } else {
            "letters"
        }

        val ctx = InputConnectionApplier.readSurroundingSafe(
            ic = currentInputConnection,
            editorInfo = info,
            allowInitialSel = true,
        )
        val outcome = lmkSession.startInput(
            beforeCursor = ctx.beforeCursor,
            selected = ctx.selected,
            afterCursor = ctx.afterCursor,
            selStartUtf16 = ctx.selStartUtf16,
            selEndUtf16 = ctx.selEndUtf16,
            flags = flags,
        )
        editReconciler.onInputBoundary(outcome.inputGen)
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        val ic = currentInputConnection ?: return
        val lmkSession = session ?: return
        val info = currentInputEditorInfo
        if (InputConnectionApplier.isSensitiveField(info)) {
            handleOutcome(lmkSession.syncContext("", "", "", 0, 0))
            return
        }
        val ctx = InputConnectionApplier.readSurrounding(ic, info, allowInitialSel = false)
        handleOutcome(
            lmkSession.syncContext(
                beforeCursor = ctx.beforeCursor,
                selected = ctx.selected,
                afterCursor = ctx.afterCursor,
                selStartUtf16 = if (newSelStart >= 0) newSelStart else ctx.selStartUtf16,
                selEndUtf16 = if (newSelEnd >= 0) newSelEnd else ctx.selEndUtf16,
            ),
        )
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        audioCapture.stop()
        dictationEditGate.clear()
        showLanguagePicker = false
        session?.let { s ->
            val outcome = s.finishInput()
            editReconciler.onInputBoundary(outcome.inputGen)
            app.updateLiveDiagnostics(s.getDiagnostics())
        }
    }

    override fun onWindowShown() {
        super.onWindowShown()
        lifecycleRegistry.currentState = Lifecycle.State.RESUMED
    }

    override fun onWindowHidden() {
        super.onWindowHidden()
        if (session?.dictationState?.value?.isActive == true) {
            stopDictation()
        } else {
            audioCapture.stop()
        }
        lifecycleRegistry.currentState = Lifecycle.State.CREATED
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // Android 14+ deprecated legacy trim constants on the API surface while still delivering them to services.
        @Suppress("DEPRECATION")
        val shouldTrim = level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        if (shouldTrim) {
            session?.trimMemory()
        }
    }

    override fun onDestroy() {
        audioCapture.stop()
        if (::dictationEditGate.isInitialized) {
            dictationEditGate.clear()
        }
        serviceScope.cancel()
        inputComposeView?.disposeComposition()
        inputComposeView = null
        session?.close()
        session = null
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
        store.clear()
        super.onDestroy()
    }

    private fun dispatchAction(lmkSession: LmkSession, action: ImeAction) {
        submitDictationGuardedEdit {
            handleOutcome(lmkSession.act(action))
            if (action is ImeAction.EmojiInsert) {
                val editorInfo = currentInputEditorInfo
                val skipRecents = InputConnectionApplier.isSensitiveField(editorInfo) ||
                    ((editorInfo?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0
                if (!skipRecents) {
                    serviceScope.launch { app.settingsStore.recordEmojiRecent(action.emoji) }
                }
            }
        }
    }

    private fun handleOutcome(outcome: ActionOutcome) {
        if (outcome.inputGen != editReconciler.currentInputGen) return
        if (outcome.haptic != null) {
            haptics.tickCue(outcome.haptic, currentSettings.hapticLevel)
        }
        editReconciler.applyOutcome(outcome)
    }

    private fun syncCurrentEditor() {
        val lmkSession = session ?: return
        val info = currentInputEditorInfo
        if (InputConnectionApplier.isSensitiveField(info)) {
            lmkSession.syncContext("", "", "", 0, 0)
            return
        }
        val ic = currentInputConnection ?: return
        val ctx = InputConnectionApplier.readSurrounding(ic, info, allowInitialSel = false)
        lmkSession.syncContext(
            beforeCursor = ctx.beforeCursor,
            selected = ctx.selected,
            afterCursor = ctx.afterCursor,
            selStartUtf16 = ctx.selStartUtf16,
            selEndUtf16 = ctx.selEndUtf16,
        )
    }

    private fun startDictation() {
        val lmkSession = session ?: return
        if (!audioCapture.hasRecordPermission()) {
            lmkSession.setLocalDictationError("Microphone permission required — tap Settings")
            return
        }
        audioCapture.start(
            scope = serviceScope,
            onReady = { sampleRate ->
                lmkSession.dictationStart(sampleRate = sampleRate)
            },
            onPcm = { pcmLe16, rate ->
                lmkSession.pushAudioPcm(pcmLe16, rate)
            },
            onError = { message ->
                serviceScope.launch(Dispatchers.Main.immediate) {
                    lmkSession.dictationCancel()
                    lmkSession.setLocalDictationError(message)
                }
            },
        )
    }

    private fun stopDictation() {
        audioCapture.stop()
        session?.dictationStop()
    }

    private fun cancelDictation() {
        audioCapture.stop()
        dictationEditGate.clear()
        session?.dictationCancel()
    }

    private fun submitDictationGuardedEdit(action: () -> Unit) {
        val phase = session?.dictationState?.value?.phase ?: DictationPhase.IDLE
        dictationEditGate.submit(phase, action)
    }

    private fun refreshInstalledModelAndAssets() {
        val lmkSession = session ?: return
        installedLexicons = app.assetRepository.installedLexiconCodes()
        installedTinyModels = app.assetRepository.resolveInstalledTinyModels().keys
        lmkSession.setAssetDirs(
            lexiconsDir = app.assetRepository.lexiconsDir.absolutePath,
            emojiKeywordsDir = app.assetRepository.emojiKeywordsDir.absolutePath,
        )
        val newSource = resolveActiveModelSource(app.assetRepository, currentSettings)
        if (newSource != loadedModelSource) {
            loadedModelSource = newSource
            lmkSession.loadModel(newSource)
        }
    }

    private fun openSettingsActivity() {
        val intent = Intent(this, SettingsActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        startActivity(intent)
    }

    private fun configureWindowInsets(w: android.view.Window) {
        WindowCompat.setDecorFitsSystemWindows(w, false)
        // Required alongside edge-to-edge IME insets to prevent a solid navigation bar scrim on Android 13-14.
        @Suppress("DEPRECATION")
        w.navigationBarColor = Color.TRANSPARENT
        w.isNavigationBarContrastEnforced = false
        val isDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        WindowCompat.getInsetsController(w, w.decorView).isAppearanceLightNavigationBars = !isDark
    }

    companion object {
        private const val TAG = "LmkImeService"

        internal fun buildStartupSessionConfig(
            layoutJson: String,
            languagesJson: String,
            emojiCatalogJson: String?,
            lexiconsDir: String?,
            emojiKeywordsDir: String?,
            settings: LmkSettings,
            modelSource: ModelSource,
        ): SessionConfig = SessionConfig(
            layoutJson = layoutJson,
            languagesJson = languagesJson,
            languages = settings.languages,
            aspect = DEFAULT_KEYBOARD_ASPECT,
            emojiCatalogJson = emojiCatalogJson,
            lexiconsDir = lexiconsDir,
            emojiKeywordsDir = emojiKeywordsDir,
            emojiRecents = settings.emojiRecents,
            emojiTones = settings.emojiTones,
            model = modelSource,
            threads = settings.threads.coerceAtLeast(0).toUInt(),
            touchV2 = settings.touchV2,
            allowAcCompletions = settings.allowAcCompletions,
            debug = settings.debugOverlay,
        )
    }
}
