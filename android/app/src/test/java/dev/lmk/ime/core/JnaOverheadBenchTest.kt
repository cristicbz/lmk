package dev.lmk.ime.core

import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.sin

/**
 * Host JVM microbenchmark measuring UniFFI + JNA Direct-Mapping per-call overhead on the
 * hot paths (`glideMove`, `glideMoveBatch`, `pushAudioPcm`) and foreground actions/queries.
 */
class JnaOverheadBenchTest {

    private fun sharedDir(): File {
        val prop = System.getProperty("lmk.shared.dir")
        val dir = if (prop != null) File(prop) else File("../shared")
        check(dir.isDirectory) { "Missing shared dir at ${dir.absolutePath}" }
        return dir
    }

    private data class Stats(val meanUs: Double, val p50Us: Double, val p95Us: Double, val p99Us: Double)

    private fun measureUs(warmup: Int, iters: Int, block: (Int) -> Unit): Stats {
        for (i in 0 until warmup) block(i)
        val nanos = LongArray(iters)
        for (i in 0 until iters) {
            val t0 = System.nanoTime()
            block(i)
            nanos[i] = System.nanoTime() - t0
        }
        nanos.sort()
        val mean = nanos.average() / 1_000.0
        val p50 = nanos[iters / 2] / 1_000.0
        val p95 = nanos[((iters - 1) * 95) / 100] / 1_000.0
        val p99 = nanos[((iters - 1) * 99) / 100] / 1_000.0
        return Stats(mean, p50, p95, p99)
    }

    private fun makePcmLe16Bytes(samples: Int): ByteArray {
        val buf = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            val s = (sin(i * 0.15) * 8_000.0).toInt().toShort()
            buf.putShort(s)
        }
        return buf.array()
    }

    @Test
    fun measureHostUniFfiJnaHotPathOverhead() {
        val readyLatch = CountDownLatch(1)
        val cfg = SessionConfig(
            layoutJson = File(sharedDir(), "layout.json").readText(),
            languagesJson = File(sharedDir(), "languages.json").readText(),
            languages = listOf("en"),
            aspect = 1.35f,
            emojiCatalogJson = File(sharedDir(), "emoji/catalog.json").readText(),
            lexiconsDir = File(sharedDir(), "lexicon").absolutePath,
            emojiKeywordsDir = File(sharedDir(), "emoji/keywords").absolutePath,
            emojiRecents = emptyList(),
            emojiTones = emptyMap(),
            model = ModelSource.LexiconOnly,
            threads = 2u,
            touchV2 = true,
            debug = false,
        )
        val session = ImeSession(
            cfg,
            object : ImeListener {
                override fun onEvent(event: ImeEvent) {
                    if (event is ImeEvent.EngineStatus && event.state == EngineState.READY) {
                        readyLatch.countDown()
                    }
                }
            },
        )
        assertTrue("Engine failed to become READY", readyLatch.await(5, TimeUnit.SECONDS))

        session.use { s ->
            val letters = s.layout("letters")
            val keyH = letters.rows.flatten().first {
                val r = it.role
                r is LayoutKeyRole.Char && r.ch == "h"
            }
            val keyE = letters.rows.flatten().first {
                val r = it.role
                r is LayoutKeyRole.Char && r.ch == "e"
            }

            // 1. glideMove(x, y, tMs) — 3 scalar primitives (direct JNA, zero RustBuffer)
            s.glideStart("h", keyH.cx, keyH.cy, 0L, 1.35f)
            val glideSingle = measureUs(warmup = 1_000, iters = 5_000) { i ->
                val f = (i % 64) / 63f
                val x = keyH.cx + (keyE.cx - keyH.cx) * f
                val y = keyH.cy + (keyE.cy - keyH.cy) * f
                s.glideMove(x, y, (i + 1).toLong() * 8L)
            }
            s.glideCancel()

            // 2. glideMoveBatch(4 samples) & glideMoveBatch(16 samples)
            val batch4 = (0 until 4).map { idx ->
                val f = idx / 3f
                GlideSample(keyH.cx + (keyE.cx - keyH.cx) * f, keyH.cy + (keyE.cy - keyH.cy) * f, idx * 4L)
            }
            val batch16 = (0 until 16).map { idx ->
                val f = idx / 15f
                GlideSample(keyH.cx + (keyE.cx - keyH.cx) * f, keyH.cy + (keyE.cy - keyH.cy) * f, idx * 4L)
            }
            s.glideStart("h", keyH.cx, keyH.cy, 0L, 1.35f)
            val glideBatch4 = measureUs(warmup = 500, iters = 2_000) {
                s.glideMoveBatch(batch4)
            }
            s.glideCancel()

            s.glideStart("h", keyH.cx, keyH.cy, 0L, 1.35f)
            val glideBatch16 = measureUs(warmup = 500, iters = 2_000) {
                s.glideMoveBatch(batch16)
            }
            s.glideCancel()

            // 3. pushAudioPcm(ByteArray, sampleRate) — 50 ms @ 16 kHz, 200 ms @ 16 kHz, 200 ms @ 48 kHz
            val pcm50ms16k = makePcmLe16Bytes(800)   // 1,600 bytes (matches AudioCapture)
            val pcm200ms16k = makePcmLe16Bytes(3200) // 6,400 bytes
            val pcm200ms48k = makePcmLe16Bytes(9600) // 19,200 bytes

            val pcm50Stats = measureUs(warmup = 500, iters = 2_000) {
                s.pushAudioPcm(pcm50ms16k, 16_000u)
            }
            val pcm200_16kStats = measureUs(warmup = 500, iters = 2_000) {
                s.pushAudioPcm(pcm200ms16k, 16_000u)
            }
            val pcm200_48kStats = measureUs(warmup = 300, iters = 1_000) {
                s.pushAudioPcm(pcm200ms48k, 48_000u)
            }

            // 4. act(Touch) — full foreground typing round-trip (RustBuffer in + ActionOutcome out)
            s.startInput(
                EditorSnapshot("", "", "", 0u, 0u),
                EditorFlags(
                    predictionsEnabled = false, // isolate synchronous JNA + Rust Touch v2 + Editor path
                    autocorrectEnabled = false,
                    autoCap = AutoCapMode.NONE,
                    enterIsAction = false,
                    smartSpace = false,
                ),
            )
            val touchStats = measureUs(warmup = 200, iters = 1_000) { i ->
                if (i % 16 == 0) {
                    s.startInput(
                        EditorSnapshot("", "", "", 0u, 0u),
                        EditorFlags(false, false, AutoCapMode.NONE, false, false),
                    )
                }
                s.act(
                    ImeAction.Touch(
                        TouchInput("letters", keyE.cx, keyE.cy, TapSrc.TOUCH, false, false, i.toLong()),
                    ),
                )
            }

            // 5. Synchronous UI queries: longpress() and diagnostics()
            val longpressStats = measureUs(warmup = 500, iters = 2_000) {
                s.longpress("letters", "e", false)
            }
            val diagStats = measureUs(warmup = 500, iters = 2_000) {
                s.diagnostics()
            }

            val report = buildString {
                appendLine("=== UniFFI 0.33 + JNA Direct-Mapping Host Overhead (x86_64 JVM -> liblmk_ime.so) ===")
                appendLine(
                    "  glideMove(x, y, tMs) [3 scalars]       : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        glideSingle.meanUs, glideSingle.p50Us, glideSingle.p95Us, glideSingle.p99Us,
                    ),
                )
                appendLine(
                    "  glideMoveBatch(4 samples)              : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  (%.2f us/sample)".format(
                        glideBatch4.meanUs, glideBatch4.p50Us, glideBatch4.p95Us, glideBatch4.p50Us / 4.0,
                    ),
                )
                appendLine(
                    "  glideMoveBatch(16 samples)             : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  (%.2f us/sample)".format(
                        glideBatch16.meanUs, glideBatch16.p50Us, glideBatch16.p95Us, glideBatch16.p50Us / 16.0,
                    ),
                )
                appendLine(
                    "  pushAudioPcm(1.6 KB, 50ms @ 16 kHz)    : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        pcm50Stats.meanUs, pcm50Stats.p50Us, pcm50Stats.p95Us, pcm50Stats.p99Us,
                    ),
                )
                appendLine(
                    "  pushAudioPcm(6.4 KB, 200ms @ 16 kHz)   : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        pcm200_16kStats.meanUs, pcm200_16kStats.p50Us, pcm200_16kStats.p95Us, pcm200_16kStats.p99Us,
                    ),
                )
                appendLine(
                    "  pushAudioPcm(19.2 KB, 200ms @ 48 kHz)  : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        pcm200_48kStats.meanUs, pcm200_48kStats.p50Us, pcm200_48kStats.p95Us, pcm200_48kStats.p99Us,
                    ),
                )
                appendLine(
                    "  act(ImeAction.Touch) [full fg roundtrip]: mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        touchStats.meanUs, touchStats.p50Us, touchStats.p95Us, touchStats.p99Us,
                    ),
                )
                appendLine(
                    "  longpress(\"letters\", \"e\", false)       : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        longpressStats.meanUs, longpressStats.p50Us, longpressStats.p95Us, longpressStats.p99Us,
                    ),
                )
                appendLine(
                    "  diagnostics()                          : mean=%6.2f us  p50=%6.2f us  p95=%6.2f us  p99=%6.2f us".format(
                        diagStats.meanUs, diagStats.p50Us, diagStats.p95Us, diagStats.p99Us,
                    ),
                )
            }
            System.out.print(report)
            System.out.flush()

            assertTrue("glideMove p50 invalid: ${glideSingle.p50Us}", glideSingle.p50Us.isFinite() && glideSingle.p50Us > 0.0)
            assertTrue("pushAudioPcm(1.6KB) p50 invalid: ${pcm50Stats.p50Us}", pcm50Stats.p50Us.isFinite() && pcm50Stats.p50Us > 0.0)
            assertTrue("act(Touch) p50 invalid: ${touchStats.p50Us}", touchStats.p50Us.isFinite() && touchStats.p50Us > 0.0)

            s.shutdown()
        }
    }
}
