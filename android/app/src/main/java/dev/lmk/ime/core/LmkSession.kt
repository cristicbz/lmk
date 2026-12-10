package dev.lmk.ime.core

import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Idiomatic Kotlin coroutine/Flow facade over the UniFFI-generated typed [ImeSession].
 * Owns a single native [ImeSession] object and exposes reactive [StateFlow]/[SharedFlow] streams
 * driven by synchronous [ActionOutcome] returns and asynchronous [ImeListener.onEvent] callbacks.
 */
class LmkSession internal constructor(
    initialLanguages: List<String>,
    private val onError: ((String, Throwable?) -> Unit)?,
    createNative: (ImeListener) -> ImeSessionInterface,
) : Closeable {

    constructor(
        config: SessionConfig,
        onError: ((String, Throwable?) -> Unit)? = null,
    ) : this(
        initialLanguages = config.languages,
        onError = onError,
        createNative = { listener -> ImeSession(config, listener) },
    )

    private val closed = AtomicBoolean(false)
    private val stateLock = Any()
    private var latestInputGen: ULong = 0uL
    private var latestStateSeq: ULong = 0uL

    private val _inputGen = MutableStateFlow(0L)
    val inputGen: StateFlow<Long> = _inputGen.asStateFlow()

    private val _emojiCatalogVersion = MutableStateFlow(0L)
    val emojiCatalogVersion: StateFlow<Long> = _emojiCatalogVersion.asStateFlow()

    private val _stripState = MutableStateFlow(emptyStripState())
    val stripState: StateFlow<StripState> = _stripState.asStateFlow()

    private val _engineStatus = MutableStateFlow(EngineStatusState())
    val engineStatus: StateFlow<EngineStatusState> = _engineStatus.asStateFlow()

    private val _dictationState = MutableStateFlow(DictationState())
    val dictationState: StateFlow<DictationState> = _dictationState.asStateFlow()

    private val _emojiPanelState = MutableStateFlow(EmojiPanelState())
    val emojiPanelState: StateFlow<EmojiPanelState> = _emojiPanelState.asStateFlow()

    private val _languagesState = MutableStateFlow(
        LanguagesState(
            selected = initialLanguages.ifEmpty { listOf("en") },
            spaceLabel = initialLanguages.ifEmpty { listOf("en") }.map {
                SpaceLabelPart(code = it, text = it.uppercase(), on = false)
            },
        ),
    )
    val languagesState: StateFlow<LanguagesState> = _languagesState.asStateFlow()

    private val _autoShift = MutableStateFlow(false)
    val autoShift: StateFlow<Boolean> = _autoShift.asStateFlow()

    private val _lastTiming = MutableStateFlow<PredictTiming?>(null)
    val lastTiming: StateFlow<PredictTiming?> = _lastTiming.asStateFlow()

    private val _lastForegroundUs = MutableStateFlow(0)
    val lastForegroundUs: StateFlow<Int> = _lastForegroundUs.asStateFlow()

    private val _asyncEdits = MutableSharedFlow<ImeEvent.AsyncEdit>(
        replay = 0,
        extraBufferCapacity = 64,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    val asyncEdits: SharedFlow<ImeEvent.AsyncEdit> = _asyncEdits.asSharedFlow()

    val isClosed: Boolean get() = closed.get()

    private val listener = object : ImeListener {
        override fun onEvent(event: ImeEvent) {
            handleNativeEvent(event)
        }
    }

    val nativeSession: ImeSessionInterface = createNative(listener)

    init {
        if (!closed.get()) {
            val resp = nativeSession.languages()
            synchronized(stateLock) {
                _languagesState.update { current ->
                    current.copy(
                        catalog = resp.catalog,
                        selected = resp.selected.ifEmpty { current.selected },
                        detected = resp.detected ?: current.detected,
                        spaceLabel = resp.spaceLabel.ifEmpty { current.spaceLabel },
                    )
                }
            }
        }
    }

    private fun handleNativeEvent(event: ImeEvent) {
        when (event) {
            is ImeEvent.StripUpdated -> {
                synchronized(stateLock) {
                    if (event.inputGen != latestInputGen || event.stateSeq < latestStateSeq) {
                        return
                    }
                    latestStateSeq = event.stateSeq
                    _stripState.value = event.strip
                    if (event.timing != null) {
                        _lastTiming.value = event.timing
                    }
                    if (event.spaceLabel.isNotEmpty() || event.detectedLanguage != null) {
                        _languagesState.update {
                            it.copy(
                                detected = event.detectedLanguage ?: it.detected,
                                spaceLabel = event.spaceLabel.ifEmpty { it.spaceLabel },
                            )
                        }
                    }
                }
            }
            is ImeEvent.AsyncEdit -> {
                val sameGen = synchronized(stateLock) {
                    if (event.inputGen != latestInputGen) {
                        false
                    } else {
                        if (event.stateSeq >= latestStateSeq) {
                            latestStateSeq = event.stateSeq
                            _stripState.value = event.strip
                            _autoShift.value = event.autoShift
                        }
                        true
                    }
                }
                if (sameGen) {
                    _asyncEdits.tryEmit(event)
                }
            }
            is ImeEvent.EmojiResults -> {
                _emojiPanelState.update { state ->
                    if (event.forMessage) {
                        state.copy(
                            forMessageResults = event.results,
                            fromLm = event.fromLm,
                            timingMs = event.timingMs,
                        )
                    } else {
                        state.copy(
                            searchResults = event.results,
                            fromLm = event.fromLm,
                            timingMs = event.timingMs,
                        )
                    }
                }
            }
            is ImeEvent.Dictation -> {
                _dictationState.value = DictationState(
                    phase = event.phase,
                    partial = event.partial,
                    elapsedMs = event.elapsedMs.toLong(),
                    meter = event.meter,
                    loadingProgress = event.loadingProgress,
                    error = event.error,
                    timing = event.timing,
                )
            }
            is ImeEvent.EngineStatus -> {
                _engineStatus.value = EngineStatusState(
                    state = event.state,
                    stage = event.stage,
                    loadedBytes = event.loadedBytes.toLong(),
                    totalBytes = event.totalBytes.toLong(),
                    modelId = event.modelId,
                    loadedModels = event.loadedModels,
                    backend = event.backend,
                    threads = event.threads.toInt(),
                    keptTokens = event.keptTokens?.toInt(),
                    dictationAvailable = event.dictationAvailable,
                    memoryBytes = event.memoryBytes.toLong(),
                    error = event.error,
                )
            }
            is ImeEvent.LanguagesUpdated -> {
                synchronized(stateLock) {
                    _languagesState.update {
                        it.copy(
                            selected = event.selected.ifEmpty { it.selected },
                            detected = event.detected,
                            spaceLabel = event.spaceLabel.ifEmpty { it.spaceLabel },
                        )
                    }
                }
            }
        }
    }

    private fun applyOutcome(outcome: ActionOutcome): ActionOutcome {
        synchronized(stateLock) {
            if (outcome.inputGen < latestInputGen) return outcome
            if (outcome.inputGen > latestInputGen) {
                latestInputGen = outcome.inputGen
                latestStateSeq = outcome.stateSeq
                _inputGen.value = outcome.inputGen.toLong()
            } else {
                if (outcome.stateSeq < latestStateSeq) return outcome
                latestStateSeq = outcome.stateSeq
            }
            _stripState.value = outcome.strip
            _autoShift.value = outcome.autoShift
            _lastForegroundUs.value = outcome.foregroundUs.toInt()
            _emojiPanelState.update { state ->
                val nextQuery = when (outcome.emojiMode) {
                    EmojiMode.SEARCH -> outcome.emojiQuery ?: state.query
                    EmojiMode.OFF, EmojiMode.GRID -> EmojiQueryState(text = "", caretUtf16 = 0u)
                }
                val nextSearchResults = if (outcome.emojiMode == EmojiMode.OFF) emptyList() else state.searchResults
                state.copy(
                    mode = outcome.emojiMode,
                    query = nextQuery,
                    searchResults = nextSearchResults,
                )
            }
        }
        return outcome
    }

    private inline fun runOutcomeCall(label: String, block: () -> ActionOutcome): ActionOutcome {
        if (closed.get()) return emptyActionOutcome()
        val outcome = try {
            block()
        } catch (t: Throwable) {
            onError?.invoke("$label failed", t)
            return emptyActionOutcome()
        }
        return applyOutcome(outcome)
    }

    // ---- Editor sync ----

    fun startInput(
        beforeCursor: String,
        selected: String,
        afterCursor: String,
        selStartUtf16: Int,
        selEndUtf16: Int,
        flags: EditorFlags,
    ): ActionOutcome = runOutcomeCall("startInput") {
        nativeSession.startInput(
            snapshot = EditorSnapshot(
                beforeCursor = beforeCursor,
                selected = selected,
                afterCursor = afterCursor,
                selStartUtf16 = selStartUtf16.coerceAtLeast(0).toUInt(),
                selEndUtf16 = selEndUtf16.coerceAtLeast(0).toUInt(),
            ),
            flags = flags,
        )
    }

    fun syncContext(
        beforeCursor: String,
        selected: String,
        afterCursor: String,
        selStartUtf16: Int,
        selEndUtf16: Int,
    ): ActionOutcome = runOutcomeCall("syncContext") {
        nativeSession.syncContext(
            snapshot = EditorSnapshot(
                beforeCursor = beforeCursor,
                selected = selected,
                afterCursor = afterCursor,
                selStartUtf16 = selStartUtf16.coerceAtLeast(0).toUInt(),
                selEndUtf16 = selEndUtf16.coerceAtLeast(0).toUInt(),
            ),
        )
    }

    fun finishInput(): ActionOutcome = runOutcomeCall("finishInput") {
        nativeSession.finishInput()
    }

    fun ackAsyncEdit(asyncSeq: ULong) {
        if (!closed.get()) nativeSession.ackAsyncEdit(asyncSeq)
    }

    // ---- Typing & editing ----

    fun act(action: ImeAction): ActionOutcome = runOutcomeCall("act(${action::class.simpleName})") {
        val outcome = nativeSession.act(action)
        if (action is ImeAction.EmojiInsert) {
            _emojiCatalogVersion.update { it + 1L }
        }
        outcome
    }

    // ---- Glide (hot path) ----

    fun glideStart(startKey: String, x: Float, y: Float, tMs: Long, aspect: Float): Boolean {
        if (closed.get()) return false
        return nativeSession.glideStart(startKey, x, y, tMs, aspect)
    }

    fun glideMove(x: Float, y: Float, tMs: Long): Boolean {
        if (closed.get()) return false
        return nativeSession.glideMove(x, y, tMs)
    }

    fun glideMoveBatch(samples: List<GlideSample>): Boolean {
        if (closed.get() || samples.isEmpty()) return false
        return nativeSession.glideMoveBatch(samples)
    }

    fun glideEnd(shiftMode: ShiftMode, shiftHeld: Boolean, aspect: Float): ActionOutcome =
        runOutcomeCall("glideEnd") {
            nativeSession.glideEnd(shiftMode, shiftHeld, aspect)
        }

    fun glideCancel() {
        if (!closed.get()) nativeSession.glideCancel()
    }

    // ---- Layout & Config ----

    fun setLayoutMetrics(
        aspect: Float,
        layer: String = "letters",
        spaceBar: BarGeom? = null,
        charCentres: List<CharCentre>? = null,
    ) {
        if (closed.get()) return
        val isLetters = layer == "letters"
        nativeSession.setLayoutMetrics(
            LayoutMetrics(
                aspect = aspect,
                layer = layer,
                spaceBar = if (isLetters) spaceBar else null,
                charCentres = if (isLetters) charCentres else null,
            ),
        )
    }

    fun setLanguages(languages: List<String>) {
        if (closed.get()) return
        nativeSession.setLanguages(languages)
    }

    fun setConfig(
        touchV2: Boolean? = null,
        allowAcCompletions: Boolean? = null,
        debug: Boolean? = null,
        threads: Int? = null,
    ) {
        if (closed.get()) return
        nativeSession.setConfig(
            RuntimeConfig(
                touchV2 = touchV2,
                allowAcCompletions = allowAcCompletions,
                debug = debug,
                threads = threads?.coerceAtLeast(0)?.toUInt(),
            ),
        )
    }

    // ---- Emoji ----

    fun setEmojiMode(mode: EmojiMode): ActionOutcome {
        _emojiPanelState.update { state ->
            when (mode) {
                EmojiMode.OFF -> state.copy(mode = mode, query = EmojiQueryState("", 0u), searchResults = emptyList())
                EmojiMode.GRID -> state.copy(mode = mode)
                EmojiMode.SEARCH -> state.copy(mode = mode, query = EmojiQueryState("", 0u))
            }
        }
        return runOutcomeCall("setEmojiMode") { nativeSession.setEmojiMode(mode) }
    }

    fun emojiClearQuery(): ActionOutcome {
        _emojiPanelState.update { it.copy(query = EmojiQueryState("", 0u), searchResults = emptyList()) }
        return runOutcomeCall("emojiClearQuery") { nativeSession.emojiClearQuery() }
    }

    fun emojiSetTone(base: String, variant: String) {
        if (closed.get()) return
        nativeSession.emojiSetTone(base, variant)
        _emojiCatalogVersion.update { it + 1L }
    }

    // ---- Dictation ----

    fun dictationStart(
        sampleRate: Int = 16_000,
        partialS: Float? = null,
        finalPrefix: Boolean? = null,
    ) {
        if (closed.get()) return
        nativeSession.dictationStart(
            DictationOptions(
                sampleRate = sampleRate.coerceAtLeast(0).toUInt(),
                partialS = partialS,
                finalPrefix = finalPrefix,
            ),
        )
    }

    fun dictationStop() {
        if (closed.get()) return
        nativeSession.dictationStop()
    }

    fun dictationCancel() {
        if (closed.get()) return
        nativeSession.dictationCancel()
    }

    /** Surface a local platform dictation error (e.g., missing microphone permission). */
    fun setLocalDictationError(message: String) {
        _dictationState.value = DictationState(
            phase = DictationPhase.ERROR,
            error = message,
        )
    }

    fun dismissDictationError() {
        _dictationState.update { state ->
            if (state.phase == DictationPhase.ERROR) DictationState(phase = DictationPhase.IDLE) else state
        }
    }

    fun pushAudioPcm(pcmLe16: ByteArray, sampleRate: Int): Float {
        if (closed.get()) return 0f
        val rms = try {
            nativeSession.pushAudioPcm(pcmLe16, sampleRate.coerceAtLeast(0).toUInt())
        } catch (t: Throwable) {
            onError?.invoke("pushAudioPcm failed", t)
            return 0f
        }
        _dictationState.update { state ->
            if (state.phase == DictationPhase.RECORDING) state.copy(meter = rms) else state
        }
        return rms
    }

    // ---- Model & Assets ----

    fun loadModel(source: ModelSource) {
        if (!closed.get()) nativeSession.loadModel(source)
    }

    fun trimMemory() {
        if (!closed.get()) nativeSession.trimMemory()
    }

    fun setAssetDirs(lexiconsDir: String? = null, emojiKeywordsDir: String? = null) {
        if (!closed.get()) nativeSession.setAssetDirs(lexiconsDir, emojiKeywordsDir)
    }

    // ---- Synchronous queries ----

    fun getLayout(layer: String): LayoutResponse {
        if (closed.get()) return LayoutResponse(name = layer, rows = emptyList())
        return try {
            nativeSession.layout(layer)
        } catch (t: Throwable) {
            onError?.invoke("layout($layer) failed", t)
            LayoutResponse(name = layer, rows = emptyList())
        }
    }

    fun getLongpress(layer: String, ch: String, upper: Boolean = false): List<PopupEntry> =
        if (closed.get()) emptyList() else nativeSession.longpress(layer, ch, upper)

    fun getLanguages(): LanguagesResponse = if (closed.get()) {
        LanguagesResponse(
            catalog = emptyList(),
            selected = emptyList(),
            detected = null,
            spaceLabel = emptyList(),
        )
    } else {
        nativeSession.languages()
    }

    fun getEmojiCatalog(maxVersion: Float? = null): EmojiCatalogResponse = if (closed.get()) {
        EmojiCatalogResponse(groups = emptyList(), items = emptyList(), recents = emptyList())
    } else {
        nativeSession.emojiCatalog(maxVersion)
    }

    fun getEmojiTones(emoji: String): List<EmojiToneCell> =
        if (closed.get()) emptyList() else nativeSession.emojiTones(emoji)

    fun getDiagnostics(): DiagnosticsResponse = if (closed.get()) {
        DiagnosticsResponse(
            backend = "unloaded",
            threads = 0u,
            modelId = null,
            loadedModels = emptyList(),
            loadedLexicons = emptyList(),
            loadedGlideLexicons = emptyList(),
            dictationLoaded = false,
            memoryBytes = 0uL,
            predictP50Ms = 0.0,
            predictP95Ms = 0.0,
            foregroundP50Us = 0u,
            predictCount = 0uL,
        )
    } else {
        nativeSession.diagnostics()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            val _ = runCatching { nativeSession.shutdown() }
            val _ = runCatching { (nativeSession as? AutoCloseable)?.close() }
        }
    }

    companion object {
        val isNativeLoaded: Boolean by lazy {
            runCatching {
                uniffiEnsureInitialized()
                true
            }.getOrDefault(false)
        }
    }
}
