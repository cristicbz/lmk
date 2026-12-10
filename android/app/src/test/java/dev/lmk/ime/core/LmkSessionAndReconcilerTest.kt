package dev.lmk.ime.core

import dev.lmk.ime.service.LmkInputMethodService
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LmkSessionAndReconcilerTest {

    private class FakeNativeSession : ImeSessionInterface {
        val ackedSeqs = mutableListOf<ULong>()
        val receivedMetrics = mutableListOf<LayoutMetrics>()
        var nextOutcome: ActionOutcome = emptyActionOutcome()
        var throwOnAct: Throwable? = null

        override fun ackAsyncEdit(asyncSeq: ULong) {
            ackedSeqs.add(asyncSeq)
        }

        override fun act(action: ImeAction): ActionOutcome {
            throwOnAct?.let { throw it }
            return nextOutcome
        }

        override fun diagnostics(): DiagnosticsResponse = DiagnosticsResponse(
            backend = "fake",
            threads = 1u,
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

        override fun dictationCancel() = Unit
        override fun dictationStart(options: DictationOptions) = Unit
        override fun dictationStop() = Unit
        override fun emojiCatalog(maxVersion: Float?): EmojiCatalogResponse =
            EmojiCatalogResponse(emptyList(), emptyList(), emptyList())
        override fun emojiClearQuery(): ActionOutcome = nextOutcome
        override fun emojiSetTone(base: String, variant: String) = Unit
        override fun emojiTones(emoji: String): List<EmojiToneCell> = emptyList()
        override fun finishInput(): ActionOutcome = nextOutcome
        override fun glideCancel() = Unit
        override fun glideEnd(shiftMode: ShiftMode, shiftHeld: Boolean, aspect: Float): ActionOutcome = nextOutcome
        override fun glideMove(x: Float, y: Float, tMs: Long): Boolean = false
        override fun glideMoveBatch(samples: List<GlideSample>): Boolean = false
        override fun glideStart(startKey: String, x: Float, y: Float, tMs: Long, aspect: Float): Boolean = false
        override fun languages(): LanguagesResponse =
            LanguagesResponse(emptyList(), listOf("en", "ro"), null, listOf(SpaceLabelPart("en", "EN", false)))
        override fun layout(layer: String): LayoutResponse = LayoutResponse(layer, emptyList())
        override fun loadModel(source: ModelSource) = Unit
        override fun longpress(layer: String, ch: String, upper: Boolean): List<PopupEntry> = emptyList()
        override fun pushAudioPcm(pcmLe16: ByteArray, sampleRate: UInt): Float = 0f
        override fun setAssetDirs(lexiconsDir: String?, emojiKeywordsDir: String?) = Unit
        override fun setConfig(config: RuntimeConfig) = Unit
        override fun setEmojiMode(mode: EmojiMode): ActionOutcome = nextOutcome
        override fun setLanguages(languages: List<String>) = Unit
        override fun setLayoutMetrics(metrics: LayoutMetrics) {
            receivedMetrics.add(metrics)
        }
        override fun shutdown() = Unit
        override fun startInput(snapshot: EditorSnapshot, flags: EditorFlags): ActionOutcome = nextOutcome
        override fun syncContext(snapshot: EditorSnapshot): ActionOutcome = nextOutcome
        override fun trimMemory() = Unit
    }

    private fun replaceOp(insert: String, delBefore: UInt = 0u, expectedBefore: String? = null): EditOp =
        EditOp.ReplaceSurrounding(
            deleteBeforeUtf16 = delBefore,
            deleteAfterUtf16 = 0u,
            insert = insert,
            cursorDeltaUtf16 = 0,
            expectedBefore = expectedBefore,
        )

    private fun stripWithCenter(text: String, detected: String? = null): StripState = StripState(
        left = null,
        center = StripSlot(StripSlotKind.SUGGESTION, text, text, bold = false),
        right = null,
        stale = false,
        detectedLanguage = detected,
        mode = StripMode.WORDS,
    )

    @Test
    fun editReconcilerOrdersInterleavedPendingAsyncEditsBeforeSyncEditsAndDeduplicates() {
        val applied = mutableListOf<String>()
        val acked = mutableListOf<ULong>()
        var mismatches = 0

        val reconciler = EditReconciler(
            ackAsyncEdit = { acked.add(it) },
            applyEdits = { ops ->
                for (op in ops) {
                    if (op is EditOp.ReplaceSurrounding) applied.add(op.insert)
                }
                ApplyResult(appliedCount = ops.size, mismatch = false)
            },
            onMismatch = { mismatches++ },
        )
        reconciler.onInputBoundary(inputGen = 2uL)

        // Sync act() arrives carrying an unacked worker async edit (#1) that committed in Rust before act().
        val pendingEdit = SequencedAsyncEdit(
            asyncSeq = 1uL,
            edits = listOf(replaceOp("the ", delBefore = 4u, expectedBefore = "teh ")),
            reason = AsyncEditReason.LATE_AUTOCORRECT,
        )
        val syncOutcome = emptyActionOutcome().copy(
            edits = listOf(replaceOp("c")),
            stateSeq = 11uL,
            inputGen = 2uL,
            pendingAsyncEdits = listOf(pendingEdit),
        )
        assertTrue(reconciler.applyOutcome(syncOutcome))
        assertEquals(listOf("the ", "c"), applied)
        assertEquals(listOf(1uL), acked)

        // Delayed ImeEvent.AsyncEdit #1 arrives afterward on SharedFlow -> must be deduplicated!
        val delayedDup = ImeEvent.AsyncEdit(
            asyncSeq = 1uL,
            stateSeq = 10uL,
            inputGen = 2uL,
            edits = listOf(replaceOp("the ", delBefore = 4u, expectedBefore = "teh ")),
            strip = emptyStripState(),
            autoShift = false,
            undo = null,
            reason = AsyncEditReason.LATE_AUTOCORRECT,
        )
        assertFalse(reconciler.applyAsyncEdit(delayedDup))
        assertEquals(listOf("the ", "c"), applied)
        assertEquals(listOf(1uL), acked)

        // Stale outcome or async edit from old inputGen=1 is ignored
        assertFalse(reconciler.applyOutcome(syncOutcome.copy(inputGen = 1uL)))
        assertFalse(reconciler.applyAsyncEdit(delayedDup.copy(asyncSeq = 2uL, inputGen = 1uL)))
        assertEquals(0, mismatches)
    }

    @Test
    fun editReconcilerAbortsBeforeSyncEditsWhenPendingAsyncEditMismatches() {
        val applied = mutableListOf<String>()
        val acked = mutableListOf<ULong>()
        var mismatches = 0

        val reconciler = EditReconciler(
            ackAsyncEdit = { acked.add(it) },
            applyEdits = { ops ->
                val first = ops.firstOrNull() as? EditOp.ReplaceSurrounding
                if (first?.expectedBefore == "stale") {
                    ApplyResult(appliedCount = 0, mismatch = true)
                } else {
                    applied.add(first?.insert.orEmpty())
                    ApplyResult(appliedCount = ops.size, mismatch = false)
                }
            },
            onMismatch = { mismatches++ },
        )
        reconciler.onInputBoundary(inputGen = 3uL)

        val outcome = emptyActionOutcome().copy(
            edits = listOf(replaceOp("should_not_apply")),
            inputGen = 3uL,
            stateSeq = 20uL,
            pendingAsyncEdits = listOf(
                SequencedAsyncEdit(
                    asyncSeq = 5uL,
                    edits = listOf(replaceOp("late", delBefore = 4u, expectedBefore = "stale")),
                    reason = AsyncEditReason.LATE_AUTOCORRECT,
                ),
            ),
        )

        assertTrue(reconciler.applyOutcome(outcome))
        assertEquals(listOf(5uL), acked)
        assertEquals(1, mismatches)
        assertTrue("Sync edits must NOT run after a pending async edit mismatch", applied.isEmpty())
    }

    @Test
    fun lmkSessionRejectsStaleStripUpdatedAndClearsDetectedOnLanguagesUpdatedNull() {
        val fake = FakeNativeSession()
        lateinit var capturedListener: ImeListener
        val errors = mutableListOf<String>()

        val session = LmkSession(
            initialLanguages = listOf("en", "ro"),
            onError = { msg, _ -> errors.add(msg) },
            createNative = { listener ->
                capturedListener = listener
                fake
            },
        )

        // Start input advances inputGen -> 1, stateSeq -> 5
        fake.nextOutcome = emptyActionOutcome().copy(
            strip = stripWithCenter("fresh"),
            stateSeq = 5uL,
            inputGen = 1uL,
        )
        session.startInput("", "", "", 0, 0, defaultEditorFlags())
        assertEquals(1L, session.inputGen.value)
        assertEquals("fresh", session.stripState.value.center?.text)

        // Stale StripUpdated from older stateSeq (4 < 5) is rejected
        capturedListener.onEvent(
            ImeEvent.StripUpdated(
                stateSeq = 4uL,
                inputGen = 1uL,
                strip = stripWithCenter("stale_seq"),
                detectedLanguage = "de",
                spaceLabel = emptyList(),
                timing = null,
            ),
        )
        assertEquals("fresh", session.stripState.value.center?.text)

        // Stale StripUpdated from wrong inputGen (0 != 1) is rejected even with higher stateSeq
        capturedListener.onEvent(
            ImeEvent.StripUpdated(
                stateSeq = 99uL,
                inputGen = 0uL,
                strip = stripWithCenter("stale_gen"),
                detectedLanguage = "de",
                spaceLabel = emptyList(),
                timing = null,
            ),
        )
        assertEquals("fresh", session.stripState.value.center?.text)

        // Current StripUpdated (inputGen=1, stateSeq=6) is accepted and sets detected="ro"
        capturedListener.onEvent(
            ImeEvent.StripUpdated(
                stateSeq = 6uL,
                inputGen = 1uL,
                strip = stripWithCenter("buna", detected = "ro"),
                detectedLanguage = "ro",
                spaceLabel = listOf(SpaceLabelPart("en", "EN", false), SpaceLabelPart("ro", "RO", true)),
                timing = null,
            ),
        )
        assertEquals("buna", session.stripState.value.center?.text)
        assertEquals("ro", session.languagesState.value.detected)

        // ImeEvent.LanguagesUpdated(detected = null) clears detected to null
        capturedListener.onEvent(
            ImeEvent.LanguagesUpdated(
                selected = listOf("en", "ro"),
                detected = null,
                spaceLabel = listOf(SpaceLabelPart("en", "EN", false), SpaceLabelPart("ro", "RO", false)),
            ),
        )
        assertNull("LanguagesUpdated(detected=null) must clear detected", session.languagesState.value.detected)

        // ackAsyncEdit delegates to native session
        session.ackAsyncEdit(42uL)
        assertEquals(listOf(42uL), fake.ackedSeqs)
    }

    @Test
    fun lmkSessionRedactsErrorLogsBumpsEmojiCatalogVersionAndFiltersNonLettersMetrics() {
        val fake = FakeNativeSession()
        val errors = mutableListOf<String>()

        val session = LmkSession(
            initialLanguages = listOf("en"),
            onError = { msg, _ -> errors.add(msg) },
            createNative = { fake },
        )

        // act error log must NOT contain typed characters
        fake.throwOnAct = RuntimeException("boom")
        session.act(ImeAction.ExactChar("SuperSecretP@ssw0rd", 0L))
        assertEquals(1, errors.size)
        assertEquals("act(ExactChar) failed", errors[0])
        assertFalse(errors[0].contains("SuperSecret"))

        // emojiCatalogVersion bumps on successful emojiInsert and emojiSetTone
        fake.throwOnAct = null
        val v0 = session.emojiCatalogVersion.value
        session.act(ImeAction.EmojiInsert("🍕"))
        assertEquals(v0 + 1L, session.emojiCatalogVersion.value)
        session.emojiSetTone("👋", "👋🏽")
        assertEquals(v0 + 2L, session.emojiCatalogVersion.value)

        // setLayoutMetrics sends spaceBar/charCentres ONLY for "letters", not "symbols"
        val bar = BarGeom(2f, 7f, 3f, 4f)
        val centres = listOf(CharCentre("a", 1f, 1.5f))
        session.setLayoutMetrics(aspect = 1.4f, layer = "letters", spaceBar = bar, charCentres = centres)
        session.setLayoutMetrics(aspect = 1.4f, layer = "symbols", spaceBar = bar, charCentres = centres)

        assertEquals(2, fake.receivedMetrics.size)
        assertEquals(LayoutMetrics(aspect = 1.4f, layer = "letters", spaceBar = bar, charCentres = centres), fake.receivedMetrics[0])
        assertEquals(LayoutMetrics(aspect = 1.4f, layer = "symbols", spaceBar = null, charCentres = null), fake.receivedMetrics[1])
    }

    @Test
    fun startupSessionConfigCarriesPersistedAllowAcCompletions() {
        val cfgOn = LmkInputMethodService.buildStartupSessionConfig(
            layoutJson = "{}",
            languagesJson = "{}",
            emojiCatalogJson = null,
            lexiconsDir = null,
            emojiKeywordsDir = null,
            settings = LmkSettings(allowAcCompletions = true, touchV2 = false, debugOverlay = true),
            modelSource = ModelSource.LexiconOnly,
        )
        assertTrue(cfgOn.allowAcCompletions)
        assertFalse(cfgOn.touchV2)
        assertTrue(cfgOn.debug)

        val cfgOff = LmkInputMethodService.buildStartupSessionConfig(
            layoutJson = "{}",
            languagesJson = "{}",
            emojiCatalogJson = null,
            lexiconsDir = null,
            emojiKeywordsDir = null,
            settings = LmkSettings(allowAcCompletions = false),
            modelSource = ModelSource.LexiconOnly,
        )
        assertFalse(cfgOff.allowAcCompletions)
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @Test
    fun asyncEditStillEmitsWhenStateSeqAlreadyAdvancedBySyncContextOrStripUpdated() = runTest {
        val fake = FakeNativeSession()
        lateinit var capturedListener: ImeListener

        val session = LmkSession(
            initialLanguages = listOf("en"),
            onError = null,
            createNative = { listener ->
                capturedListener = listener
                fake
            },
        )

        val emitted = mutableListOf<ImeEvent.AsyncEdit>()
        val collectJob = launch(UnconfinedTestDispatcher(testScheduler)) {
            session.asyncEdits.collect { emitted.add(it) }
        }
        try {
            // Start input at inputGen = 1, stateSeq = 5
            fake.nextOutcome = emptyActionOutcome().copy(
                strip = stripWithCenter("init_5"),
                stateSeq = 5uL,
                inputGen = 1uL,
            )
            session.startInput("", "", "", 0, 0, defaultEditorFlags())

            // Echo-suppressed syncContext advances stateSeq -> 11 BEFORE AsyncEdit #1 (stateSeq = 10) arrives
            fake.nextOutcome = emptyActionOutcome().copy(
                strip = stripWithCenter("fresher_11"),
                autoShift = true,
                stateSeq = 11uL,
                inputGen = 1uL,
            )
            session.syncContext("hi ", "", "", 3, 3)
            assertEquals("fresher_11", session.stripState.value.center?.text)
            assertTrue(session.autoShift.value)

            // Worker's AsyncEdit #1 (DictationInsert, stateSeq = 10 < 11, same inputGen = 1) arrives late
            val async1 = ImeEvent.AsyncEdit(
                asyncSeq = 1uL,
                stateSeq = 10uL,
                inputGen = 1uL,
                edits = listOf(replaceOp("hello world")),
                strip = stripWithCenter("older_10"),
                autoShift = false,
                undo = UndoInfo(UndoKind.DICTATION),
                reason = AsyncEditReason.DICTATION_INSERT,
            )
            capturedListener.onEvent(async1)

            // Must STILL emit AsyncEdit #1 on asyncEdits while keeping fresher strip/autoShift from stateSeq=11!
            assertEquals(listOf(async1), emitted)
            assertEquals("fresher_11", session.stripState.value.center?.text)
            assertTrue("Older AsyncEdit must not clobber fresher autoShift", session.autoShift.value)

            // Also verify fresher StripUpdated (stateSeq = 13) followed by AsyncEdit #2 (stateSeq = 12)
            capturedListener.onEvent(
                ImeEvent.StripUpdated(
                    stateSeq = 13uL,
                    inputGen = 1uL,
                    strip = stripWithCenter("fresher_13"),
                    detectedLanguage = "en",
                    spaceLabel = emptyList(),
                    timing = null,
                ),
            )
            val async2 = ImeEvent.AsyncEdit(
                asyncSeq = 2uL,
                stateSeq = 12uL,
                inputGen = 1uL,
                edits = listOf(replaceOp("the ", delBefore = 4u, expectedBefore = "teh ")),
                strip = stripWithCenter("older_12"),
                autoShift = false,
                undo = UndoInfo(UndoKind.AUTOCORRECT),
                reason = AsyncEditReason.LATE_AUTOCORRECT,
            )
            capturedListener.onEvent(async2)
            assertEquals(listOf(async1, async2), emitted)
            assertEquals("fresher_13", session.stripState.value.center?.text)

            // Stale AsyncEdit from previous inputGen = 0 must STILL be dropped completely!
            val staleGenAsync = ImeEvent.AsyncEdit(
                asyncSeq = 3uL,
                stateSeq = 99uL,
                inputGen = 0uL,
                edits = listOf(replaceOp("stale_field_edit")),
                strip = stripWithCenter("stale_gen"),
                autoShift = false,
                undo = null,
                reason = AsyncEditReason.LATE_AUTOCORRECT,
            )
            capturedListener.onEvent(staleGenAsync)
            assertEquals(listOf(async1, async2), emitted)
            assertEquals("fresher_13", session.stripState.value.center?.text)
        } finally {
            collectJob.cancel()
        }
    }
}
