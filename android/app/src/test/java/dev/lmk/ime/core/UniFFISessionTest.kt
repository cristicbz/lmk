package dev.lmk.ime.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.sin

/**
 * Typed end-to-end Kotlin <-> UniFFI/JNA <-> Rust (`liblmk_ime.so`) tests replacing the Round 1
 * JSON/JNI contract tests. Runs live on the host JVM against `core/target/release/liblmk_ime.so`.
 */
class UniFFISessionTest {

    private fun sharedDir(): File {
        val prop = System.getProperty("lmk.shared.dir")
        val dir = if (prop != null) File(prop) else File("../shared")
        check(dir.isDirectory) { "Missing shared dir at ${dir.absolutePath}" }
        return dir
    }

    private fun baseConfig(
        layoutJson: String = File(sharedDir(), "layout.json").readText(),
        languagesJson: String = File(sharedDir(), "languages.json").readText(),
        languages: List<String> = listOf("en"),
        emojiCatalogJson: String = File(sharedDir(), "emoji/catalog.json").readText(),
    ): SessionConfig = SessionConfig(
        layoutJson = layoutJson,
        languagesJson = languagesJson,
        languages = languages,
        aspect = 1.35f,
        emojiCatalogJson = emojiCatalogJson,
        lexiconsDir = File(sharedDir(), "lexicon").absolutePath,
        emojiKeywordsDir = File(sharedDir(), "emoji/keywords").absolutePath,
        emojiRecents = emptyList(),
        emojiTones = emptyMap(),
        model = ModelSource.LexiconOnly,
        threads = 2u,
        touchV2 = true,
        debug = false,
    )

    private class EventCollector : ImeListener {
        private val events = CopyOnWriteArrayList<ImeEvent>()
        private val lock = ReentrantLock()
        private val updated = lock.newCondition()

        override fun onEvent(event: ImeEvent) {
            events.add(event)
            lock.withLock {
                updated.signalAll()
            }
        }

        fun clear() = events.clear()
        fun snapshot(): List<ImeEvent> = events.toList()

        fun waitFor(timeoutMs: Long = 5_000L, pred: (ImeEvent) -> Boolean): ImeEvent? {
            var remainingNanos = TimeUnit.MILLISECONDS.toNanos(timeoutMs)
            lock.withLock {
                while (true) {
                    val found = events.lastOrNull(pred)
                    if (found != null) return found
                    if (remainingNanos <= 0L) return null
                    remainingNanos = updated.awaitNanos(remainingNanos)
                }
            }
        }
    }

    private fun openReadySession(): Pair<ImeSession, EventCollector> {
        val collector = EventCollector()
        val session = ImeSession(baseConfig(), collector)
        val ready = collector.waitFor(5_000L) {
            it is ImeEvent.EngineStatus && it.state == EngineState.READY
        }
        assertNotNull("Expected EngineStatus.READY via UniFFI ImeListener callback", ready)
        return session to collector
    }

    private fun keyCentre(layout: LayoutResponse, ch: String): Pair<Float, Float> {
        val key = layout.rows.flatten().firstOrNull {
            val r = it.role
            r is LayoutKeyRole.Char && r.ch == ch
        } ?: error("Missing key '$ch' in ${layout.name}")
        return key.cx to key.cy
    }

    private fun snap(before: String): EditorSnapshot = EditorSnapshot(
        beforeCursor = before,
        selected = "",
        afterCursor = "",
        selStartUtf16 = before.length.toUInt(),
        selEndUtf16 = before.length.toUInt(),
    )

    private fun shortsToLeBytes(samples: ShortArray): ByteArray {
        val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) buf.putShort(s)
        return buf.array()
    }

    @Test
    fun typedErrorsPropagateCleanlyAcrossUniFFI() {
        val collector = EventCollector()

        // 1. InvalidLayout
        try {
            ImeSession(baseConfig(layoutJson = "{not valid json"), collector)
            fail("Expected ImeException.InvalidLayout")
        } catch (e: ImeException.InvalidLayout) {
            assertTrue("Expected non-empty reason", e.reason.isNotBlank())
        }

        // 2. InvalidLanguages
        try {
            ImeSession(baseConfig(languagesJson = "{not valid json"), collector)
            fail("Expected ImeException.InvalidLanguages")
        } catch (e: ImeException.InvalidLanguages) {
            assertTrue("Expected non-empty reason", e.reason.isNotBlank())
        }

        // 3. InvalidEmojiCatalog
        try {
            ImeSession(baseConfig(emojiCatalogJson = "{not valid json"), collector)
            fail("Expected ImeException.InvalidEmojiCatalog")
        } catch (e: ImeException.InvalidEmojiCatalog) {
            assertTrue("Expected non-empty reason", e.reason.isNotBlank())
        }

        val (session, _) = openReadySession()
        session.use { s ->
            // 3. UnknownLayer on layout()
            try {
                s.layout("nonexistent_layer")
                fail("Expected ImeException.UnknownLayer")
            } catch (e: ImeException.UnknownLayer) {
                assertEquals("nonexistent_layer", e.layer)
            }

            // 4. UnknownLayer on act(Touch)
            try {
                s.act(
                    ImeAction.Touch(
                        TouchInput(
                            layer = "missing_layer",
                            x = 1.0f,
                            y = 1.0f,
                            src = TapSrc.TOUCH,
                            upper = false,
                            onBar = false,
                            timestampMs = 0L,
                        ),
                    ),
                )
                fail("Expected ImeException.UnknownLayer on act(Touch)")
            } catch (e: ImeException.UnknownLayer) {
                assertEquals("missing_layer", e.layer)
            }

            // 5. InvalidAudio on odd-length PCM16 ByteArray
            try {
                s.pushAudioPcm(byteArrayOf(1, 2, 3), 16_000u)
                fail("Expected ImeException.InvalidAudio")
            } catch (e: ImeException.InvalidAudio) {
                assertTrue(e.reason.contains("even", ignoreCase = true))
            }

            s.shutdown()
        }
    }

    @Test
    fun typingAutocorrectSuggestionsUndoAndPrivacyWorkEndToEnd() {
        val (session, collector) = openReadySession()
        session.use { s ->
            val letters = s.layout("letters")
            assertEquals("letters", letters.name)
            assertEquals(4, letters.rows.size)

            fun tap(ch: String, tMs: Long): ActionOutcome {
                val (cx, cy) = keyCentre(letters, ch)
                return s.act(
                    ImeAction.Touch(
                        TouchInput(
                            layer = "letters",
                            x = cx,
                            y = cy,
                            src = TapSrc.TOUCH,
                            upper = false,
                            onBar = false,
                            timestampMs = tMs,
                        ),
                    ),
                )
            }

            // Fixed capital "i " -> "I " + Backspace undo
            s.startInput(snap("Hello "), defaultEditorFlags())
            collector.clear()
            tap("i", 100L)
            val sp = s.act(ImeAction.Space(200L))
            assertEquals(
                listOf(
                    EditOp.ReplaceSurrounding(
                        deleteBeforeUtf16 = 1u,
                        deleteAfterUtf16 = 0u,
                        insert = "I ",
                        cursorDeltaUtf16 = 0,
                        expectedBefore = null,
                    ),
                ),
                sp.edits,
            )
            assertEquals(UndoKind.AUTOCORRECT, sp.undo?.kind)

            val bs = s.act(ImeAction.Backspace)
            assertEquals(
                listOf(
                    EditOp.ReplaceSurrounding(
                        deleteBeforeUtf16 = 2u,
                        deleteAfterUtf16 = 0u,
                        insert = "i",
                        cursorDeltaUtf16 = 0,
                        expectedBefore = null,
                    ),
                ),
                bs.edits,
            )

            // Lexicon suggestions delivered asynchronously via ImeEvent.StripUpdated
            s.startInput(snap(""), defaultEditorFlags())
            collector.clear()
            tap("t", 300L)
            tap("h", 320L)
            val stripEvent = checkNotNull(
                collector.waitFor(5_000L) { ev ->
                    ev is ImeEvent.StripUpdated &&
                        ev.strip.slots.filterNotNull().any { it.text.startsWith("th") }
                } as? ImeEvent.StripUpdated,
            ) { "Expected StripUpdated for 'th'" }
            assertEquals("en", stripEvent.strip.detectedLanguage)
            assertNotNull("Expected center suggestion", stripEvent.strip.center)

            val picked = s.act(ImeAction.PickSuggestion(1u))
            assertEquals(1, picked.edits.size)

            // Password privacy mode disables predictions and autocorrect
            collector.clear()
            val pwFlags = EditorFlags(
                predictionsEnabled = false,
                autocorrectEnabled = false,
                autoCap = AutoCapMode.NONE,
                enterIsAction = true,
                smartSpace = false,
            )
            val pwStart = s.startInput(snap(""), pwFlags)
            assertFalse(pwStart.autoShift)
            assertNull(pwStart.strip.left)
            assertNull(pwStart.strip.center)
            assertNull(pwStart.strip.right)
            tap("i", 400L)
            val pwSpace = s.act(ImeAction.Space(410L))
            assertEquals(
                listOf(
                    EditOp.ReplaceSurrounding(
                        deleteBeforeUtf16 = 0u,
                        deleteAfterUtf16 = 0u,
                        insert = " ",
                        cursorDeltaUtf16 = 0,
                        expectedBefore = null,
                    ),
                ),
                pwSpace.edits,
            )
            val pwEnter = s.act(ImeAction.Enter)
            assertEquals(listOf(EditOp.PerformEditorAction), pwEnter.edits)
            Thread.sleep(80L)
            assertTrue(
                "Password field must emit zero LM events",
                collector.snapshot().none { it is ImeEvent.StripUpdated || it is ImeEvent.AsyncEdit },
            )

            s.shutdown()
        }
    }

    @Test
    fun swipeSingleAndBatchedHotPathsDecodeAndUndo() {
        val (session, _) = openReadySession()
        session.use { s ->
            val letters = s.layout("letters")
            s.startInput(snap("Hi."), defaultEditorFlags())

            fun runGlide(word: List<String>, batched: Boolean): ActionOutcome {
                val (x0, y0) = keyCentre(letters, word.first())
                assertTrue(s.glideStart(word.first(), x0, y0, 0L, 1.35f))
                var t = 0L
                var crossed = false
                val samples = ArrayList<GlideSample>()
                for (i in 0 until word.size - 1) {
                    val (ax, ay) = keyCentre(letters, word[i])
                    val (bx, by) = keyCentre(letters, word[i + 1])
                    for (step in 1..6) {
                        t += 15L
                        val f = step / 6f
                        val x = ax + (bx - ax) * f
                        val y = ay + (by - ay) * f
                        if (batched) {
                            samples.add(GlideSample(x, y, t))
                        } else if (s.glideMove(x, y, t)) {
                            crossed = true
                        }
                    }
                }
                if (batched) {
                    crossed = s.glideMoveBatch(samples)
                }
                assertTrue("Glide trajectory should cross threshold", crossed)
                return s.glideEnd(ShiftMode.OFF, false, 1.35f)
            }

            // 1. Single-sample 3-scalar glideMove(x, y, tMs)
            val out1 = runGlide(listOf("h", "e", "l", "o"), batched = false)
            assertEquals("Hello", out1.strip.center?.text)
            assertEquals(StripSlotKind.GLIDE, out1.strip.center?.kind)
            assertEquals(UndoKind.GLIDE, out1.undo?.kind)
            assertTrue(out1.strip.left != null || out1.strip.right != null)

            // Backspace undoes full glided word + lead space
            val undo1 = s.act(ImeAction.Backspace)
            assertTrue(undo1.edits.isNotEmpty())

            // 2. Batched glideMoveBatch(samples) produces identical commit
            val out2 = runGlide(listOf("h", "e", "l", "o"), batched = true)
            assertEquals("Hello", out2.strip.center?.text)
            assertEquals(UndoKind.GLIDE, out2.undo?.kind)

            s.shutdown()
        }
    }

    @Test
    fun languagesEmojiDictationAndLmkSessionFlowFacadeWorkEndToEnd() {
        LmkSession(baseConfig()).use { lmk ->
            // Wait for StateFlow<EngineStatusState> driven by UniFFI ImeListener callback
            val deadline = System.currentTimeMillis() + 5_000L
            while (lmk.engineStatus.value.state != EngineState.READY && System.currentTimeMillis() < deadline) {
                Thread.sleep(10L)
            }
            assertEquals(EngineState.READY, lmk.engineStatus.value.state)

            // Switch languages -> Romanian accents appear on longpress('s', upper=true)
            lmk.setLanguages(listOf("en", "ro"))
            val langDeadline = System.currentTimeMillis() + 2_000L
            while (lmk.languagesState.value.selected != listOf("en", "ro") && System.currentTimeMillis() < langDeadline) {
                Thread.sleep(10L)
            }
            assertEquals(listOf("en", "ro"), lmk.languagesState.value.selected)
            val lpRo = lmk.getLongpress("letters", "s", upper = true).map { it.text }
            assertEquals(listOf("#", "Ș"), lpRo)

            // Emoji tones & version filter & for-message recommendations
            lmk.startInput("Let's eat pizza ", "", "", 16, 16, defaultEditorFlags())
            lmk.setEmojiMode(EmojiMode.GRID)
            val emojiDeadline = System.currentTimeMillis() + 2_000L
            while (lmk.emojiPanelState.value.forMessageResults.isEmpty() && System.currentTimeMillis() < emojiDeadline) {
                Thread.sleep(10L)
            }
            assertTrue(lmk.emojiPanelState.value.forMessageResults.take(5).any { it.emoji == "🍕" })

            lmk.emojiSetTone("👋", "👋🏽")
            val catAll = lmk.getEmojiCatalog(null)
            val catV13 = lmk.getEmojiCatalog(13.0f)
            assertTrue(catV13.items.size < catAll.items.size)
            assertEquals("👋🏽", catAll.items.first { it.emoji == "👋" }.display)
            assertEquals(6, lmk.getEmojiTones("👋").size)
            assertEquals(26, lmk.getEmojiTones("🤝").size)

            // Dictation unavailable on LexiconOnly -> ERROR then cancel -> IDLE
            lmk.dictationStart(16_000)
            val errDeadline = System.currentTimeMillis() + 2_000L
            while (lmk.dictationState.value.phase != DictationPhase.ERROR && System.currentTimeMillis() < errDeadline) {
                Thread.sleep(10L)
            }
            assertEquals(DictationPhase.ERROR, lmk.dictationState.value.phase)
            assertNotNull(lmk.dictationState.value.error)

            lmk.dictationCancel()
            val idleDeadline = System.currentTimeMillis() + 2_000L
            while (lmk.dictationState.value.phase != DictationPhase.IDLE && System.currentTimeMillis() < idleDeadline) {
                Thread.sleep(10L)
            }
            assertEquals(DictationPhase.IDLE, lmk.dictationState.value.phase)

            // PCM LE16 ByteArray meter calibration
            assertEquals(0f, lmk.pushAudioPcm(ByteArray(0), 16_000), 1e-6f)
            assertTrue(lmk.pushAudioPcm(ByteArray(3200), 16_000) < 0.01f)
            val loud = ShortArray(1600) { i -> (sin(i * 0.2) * 12_000.0).toInt().toShort() }
            assertTrue(lmk.pushAudioPcm(shortsToLeBytes(loud), 16_000) > 0.7f)

            // Diagnostics check
            val diag = lmk.getDiagnostics()
            assertTrue(diag.backend.isNotEmpty())
            assertTrue(diag.loadedLexicons.contains("en"))
            assertTrue(diag.loadedGlideLexicons.contains("en"))

            // Entering EmojiMode.SEARCH then calling finishInput() transitions authoritatively to EmojiMode.OFF
            lmk.startInput("Hello ", "", "", 6, 6, defaultEditorFlags())
            lmk.setEmojiMode(EmojiMode.SEARCH)
            assertEquals(EmojiMode.SEARCH, lmk.emojiPanelState.value.mode)
            val enterOutcome = lmk.act(ImeAction.Enter)
            assertEquals(EmojiMode.GRID, enterOutcome.emojiMode)
            assertEquals(EmojiMode.GRID, lmk.emojiPanelState.value.mode)

            lmk.setEmojiMode(EmojiMode.SEARCH)
            assertEquals(EmojiMode.SEARCH, lmk.emojiPanelState.value.mode)
            val finishOutcome = lmk.finishInput()
            assertEquals(EmojiMode.OFF, finishOutcome.emojiMode)
            assertEquals(EmojiMode.OFF, lmk.emojiPanelState.value.mode)
        }
    }

    @Test
    fun tinyFamilyMultiLanguageRoutingAndTrimMemoryAcrossUniFFI() {
        val modelsRoot = File(System.getProperty("lmk.models.dir") ?: System.getenv("LMK_MODELS_DIR") ?: "../models")
        val tinyEn = File(modelsRoot, "tiny-en-10m")
        val tinyRo = File(modelsRoot, "tiny-ro-10m")
        if (!File(tinyEn, "model.lmq4").isFile || !File(tinyRo, "model.lmq4").isFile) {
            return
        }

        val cfg = baseConfig(languages = listOf("en", "ro")).copy(
            model = ModelSource.TinyFamily(
                langDirs = mapOf("en" to tinyEn.absolutePath, "ro" to tinyRo.absolutePath),
                dictationDir = null,
            ),
            threads = 0u,
        )
        LmkSession(cfg).use { lmk ->
            // Wait for primary tiny-en-10m Ready and idle prewarm of tiny-ro-10m.
            val prewarmDeadline = System.currentTimeMillis() + 15_000L
            while (lmk.engineStatus.value.loadedModels.size < 2 && System.currentTimeMillis() < prewarmDeadline) {
                Thread.sleep(20L)
            }
            assertEquals(EngineState.READY, lmk.engineStatus.value.state)
            assertEquals(listOf("tiny-en-10m", "tiny-ro-10m"), lmk.engineStatus.value.loadedModels)

            // Route English sentence -> tiny-en-10m + EN space bar highlight
            lmk.startInput("I want to eat ", "", "", 14, 14, defaultEditorFlags())
            val enDeadline = System.currentTimeMillis() + 5_000L
            while (lmk.languagesState.value.detected != "en" && System.currentTimeMillis() < enDeadline) {
                Thread.sleep(15L)
            }
            assertEquals("en", lmk.languagesState.value.detected)
            assertEquals("tiny-en-10m", lmk.getDiagnostics().modelId)

            // Route Romanian sentence -> tiny-ro-10m + RO space bar highlight
            lmk.startInput("Salut, ne vedem mâine la ", "", "", 25, 25, defaultEditorFlags())
            val roDeadline = System.currentTimeMillis() + 5_000L
            while (lmk.languagesState.value.detected != "ro" && System.currentTimeMillis() < roDeadline) {
                Thread.sleep(15L)
            }
            assertEquals("ro", lmk.languagesState.value.detected)
            assertEquals("tiny-ro-10m", lmk.getDiagnostics().modelId)
            assertTrue(lmk.languagesState.value.spaceLabel.any { it.code == "ro" && it.on })

            // trimMemory() evicts non-primary tiny-ro-10m and lowers resident memoryBytes.
            val memBeforeTrim = lmk.getDiagnostics().memoryBytes
            lmk.trimMemory()
            val trimDeadline = System.currentTimeMillis() + 5_000L
            while (lmk.engineStatus.value.loadedModels.size > 1 && System.currentTimeMillis() < trimDeadline) {
                Thread.sleep(15L)
            }
            assertEquals(listOf("tiny-en-10m"), lmk.engineStatus.value.loadedModels)
            assertTrue(
                "Expected trimmed memory < $memBeforeTrim, got ${lmk.getDiagnostics().memoryBytes}",
                lmk.getDiagnostics().memoryBytes < memBeforeTrim,
            )
        }
    }
}
