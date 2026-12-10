package dev.lmk.ime.core

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class ModelDownloaderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeHttpFetcher(private val routes: Map<String, ByteArray>) : HttpFetcher {
        val requestedUrls = mutableListOf<String>()

        override fun open(url: String): HttpStream {
            requestedUrls.add(url)
            val body = routes[url] ?: throw IOException("HTTP 404 for $url")
            return HttpStream(
                contentLength = body.size.toLong(),
                inputStream = ByteArrayInputStream(body),
            )
        }
    }

    private fun buildPackageRoutes(
        base: String,
        modelId: String,
        modelBytes: ByteArray = "fake-model-weights-lmq4".toByteArray(),
        tokBytes: ByteArray = "fake-tokenizer-bin".toByteArray(),
        keepAlwaysBytes: ByteArray = byteArrayOf(1, 2, 3, 4),
        keepEnBytes: ByteArray = byteArrayOf(5, 6, 7, 8),
        audioBytes: ByteArray = "fake-audio-encoder".toByteArray(),
        overrideModelHash: String? = null,
        overrideModelSize: Long? = null,
    ): Map<String, ByteArray> {
        val manifest = ModelManifest(
            modelId = modelId,
            format = "lmkm/1",
            files = mapOf(
                "model" to ModelManifestFile(
                    path = "model.lmq4",
                    bytes = overrideModelSize ?: modelBytes.size.toLong(),
                    sha256 = overrideModelHash ?: ModelDownloader.sha256Bytes(modelBytes),
                ),
                "tokenizer" to ModelManifestFile(
                    path = "tokenizer.bin",
                    bytes = tokBytes.size.toLong(),
                    sha256 = ModelDownloader.sha256Bytes(tokBytes),
                ),
                "keep/always" to ModelManifestFile(
                    path = "keep/always.bin",
                    bytes = keepAlwaysBytes.size.toLong(),
                    sha256 = ModelDownloader.sha256Bytes(keepAlwaysBytes),
                ),
                "keep/en" to ModelManifestFile(
                    path = "keep/en.bin",
                    bytes = keepEnBytes.size.toLong(),
                    sha256 = ModelDownloader.sha256Bytes(keepEnBytes),
                ),
                "audio" to ModelManifestFile(
                    path = "audio.lmq4",
                    bytes = audioBytes.size.toLong(),
                    sha256 = ModelDownloader.sha256Bytes(audioBytes),
                ),
            ),
        )
        val manifestJson = AppJson.encodeToString(ModelManifest.serializer(), manifest).toByteArray()
        return mapOf(
            "$base/${modelId}__manifest.json" to manifestJson,
            "$base/${modelId}__model.lmq4" to modelBytes,
            "$base/${modelId}__tokenizer.bin" to tokBytes,
            "$base/${modelId}__keep__always.bin" to keepAlwaysBytes,
            "$base/${modelId}__keep__en.bin" to keepEnBytes,
            "$base/${modelId}__audio.lmq4" to audioBytes,
        )
    }

    @Test
    fun downloadModelPackageVerifiesSha256AtomicallyAndIsIdempotent() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = "qwen3-asr-0.6b"
        val fetcher = FakeHttpFetcher(buildPackageRoutes(base, modelId))
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val destDir = File(tempFolder.root, "models/$modelId")

        downloader.downloadModelPackage(baseUrl = "$base/", modelId = modelId, destDir = destDir, includeAudio = false)

        assertTrue(File(destDir, "manifest.json").isFile)
        assertTrue(File(destDir, "model.lmq4").isFile)
        assertTrue(File(destDir, "tokenizer.bin").isFile)
        assertTrue(File(destDir, "keep/always.bin").isFile)
        assertTrue(File(destDir, "keep/en.bin").isFile)
        assertFalse("Audio should not be downloaded unless requested", File(destDir, "audio.lmq4").exists())
        // Zero leftover .tmp files
        val tmpFiles = destDir.walkTopDown().filter { it.name.endsWith(".tmp") }.toList()
        assertTrue("No .tmp files should remain", tmpFiles.isEmpty())
        assertTrue(downloader.state.value is DownloadState.Completed)

        // Independent verification succeeds
        val verify = downloader.verifyModelPackage(destDir)
        assertTrue(verify.ok)
        assertEquals(4, verify.verifiedFiles)

        // Re-running skips already-verified files (only fetches manifest.json)
        fetcher.requestedUrls.clear()
        downloader.downloadModelPackage(baseUrl = base, modelId = modelId, destDir = destDir, includeAudio = false)
        assertEquals(listOf("$base/${modelId}__manifest.json"), fetcher.requestedUrls)

        // Downloading audio encoder separately fetches only manifest + audio.lmq4
        fetcher.requestedUrls.clear()
        downloader.downloadAudioEncoder(baseUrl = base, modelId = modelId, destDir = destDir)
        assertTrue(File(destDir, "audio.lmq4").isFile)
        assertEquals(
            listOf("$base/${modelId}__manifest.json", "$base/${modelId}__audio.lmq4"),
            fetcher.requestedUrls,
        )
    }

    @Test
    fun downloadRejectsSha256MismatchWithoutCommittingCorruptFile() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = "qwen3-asr-0.6b"
        val fetcher = FakeHttpFetcher(
            buildPackageRoutes(base, modelId, overrideModelHash = "0".repeat(64)),
        )
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val destDir = File(tempFolder.root, "models/corrupt")

        var caught: Throwable? = null
        try {
            downloader.downloadModelPackage(base, modelId, destDir)
        } catch (t: Throwable) {
            caught = t
        }
        assertTrue("Expected IntegrityException, got $caught", caught is IntegrityException)
        assertFalse("Corrupt model.lmq4 must not be committed", File(destDir, "model.lmq4").exists())
        assertFalse("manifest.json must not be committed on failure", File(destDir, "manifest.json").exists())
        assertTrue(destDir.walkTopDown().none { it.name.endsWith(".tmp") })
        assertTrue(downloader.state.value is DownloadState.Error)
    }

    @Test
    fun downloadRejectsByteLengthMismatchAndPathTraversal() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = "qwen3-asr-0.6b"

        // Byte-size mismatch
        val sizeFetcher = FakeHttpFetcher(buildPackageRoutes(base, modelId, overrideModelSize = 9999L))
        val sizeDownloader = ModelDownloader(fetcher = sizeFetcher, ioDispatcher = dispatcher)
        val dir1 = File(tempFolder.root, "models/badsize")
        var err1: Throwable? = null
        try {
            sizeDownloader.downloadModelPackage(base, modelId, dir1)
        } catch (t: Throwable) {
            err1 = t
        }
        assertTrue(err1 is IntegrityException)
        assertFalse(File(dir1, "model.lmq4").exists())

        // Path traversal attempt in manifest
        val evilManifest = ModelManifest(
            modelId = modelId,
            files = mapOf(
                "model" to ModelManifestFile(path = "../escape.bin", bytes = 3, sha256 = ModelDownloader.sha256Bytes("abc".toByteArray())),
                "tokenizer" to ModelManifestFile(path = "tokenizer.bin", bytes = 3, sha256 = ModelDownloader.sha256Bytes("abc".toByteArray())),
            ),
        )
        val evilFetcher = FakeHttpFetcher(
            mapOf(
                "$base/${modelId}__manifest.json" to AppJson.encodeToString(ModelManifest.serializer(), evilManifest).toByteArray(),
                "$base/${modelId}__..__escape.bin" to "abc".toByteArray(),
            ),
        )
        val evilDownloader = ModelDownloader(fetcher = evilFetcher, ioDispatcher = dispatcher)
        val dir2 = File(tempFolder.root, "models/evil")
        var err2: Throwable? = null
        try {
            evilDownloader.downloadModelPackage(base, modelId, dir2)
        } catch (t: Throwable) {
            err2 = t
        }
        assertTrue("Expected path traversal IntegrityException, got $err2", err2 is IntegrityException)
        assertFalse(File(tempFolder.root, "models/escape.bin").exists())
    }

    @Test
    fun downloadLanguageAssetsVerifiesLexiconAndEmojiKeywords() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val lexBytes = "gzipped-ro-lexicon".toByteArray()
        val emojiBytes = """{"🍕":{"name":"pizza","keywords":["pizza"]}}""".toByteArray()
        val fetcher = FakeHttpFetcher(
            mapOf(
                "$base/lexicon__ro.tsv.gz" to lexBytes,
                "$base/emoji__keywords__ro.json" to emojiBytes,
            ),
        )
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val lexDir = File(tempFolder.root, "lexicon")
        val emojiDir = File(tempFolder.root, "emoji")

        downloader.downloadLanguageAssets(
            baseUrl = base,
            code = "ro",
            lexiconsDir = lexDir,
            lexiconSha256 = ModelDownloader.sha256Bytes(lexBytes),
            emojiKeywordsDir = emojiDir,
            emojiSha256 = ModelDownloader.sha256Bytes(emojiBytes),
        )

        assertEquals(lexBytes.toList(), File(lexDir, "ro.tsv.gz").readBytes().toList())
        assertEquals(emojiBytes.toList(), File(emojiDir, "ro.json").readBytes().toList())
        assertTrue(downloader.state.value is DownloadState.Completed)
    }

    @Test
    fun downloadTinyLanguagePackIncludesVocabMapLexiconAndEmoji() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = AssetRepository.tinyModelId("ro")
        val modelBytes = "tiny-ro-q8-weights-payload".toByteArray()
        val tokBytes = "shared-qwen3-tokenizer-bin".toByteArray()
        val vocabMapBytes = """{"student_vocab":12288,"other":12287}""".toByteArray()
        val lexBytes = "gzipped-ro-lexicon".toByteArray()
        val emojiBytes = """{"❤️":{"name":"inimă","keywords":["inimă","dragoste"]}}""".toByteArray()

        val manifest = ModelManifest(
            modelId = modelId,
            format = "lmkm/3",
            files = mapOf(
                "model" to ModelManifestFile("model.lmq4", modelBytes.size.toLong(), ModelDownloader.sha256Bytes(modelBytes)),
                "tokenizer" to ModelManifestFile("tokenizer.bin", tokBytes.size.toLong(), ModelDownloader.sha256Bytes(tokBytes)),
                "vocab_map" to ModelManifestFile("vocab_map.json", vocabMapBytes.size.toLong(), ModelDownloader.sha256Bytes(vocabMapBytes)),
            ),
        )
        val pkg = "$base/$modelId"
        val fetcher = FakeHttpFetcher(
            mapOf(
                "${pkg}__manifest.json" to AppJson.encodeToString(ModelManifest.serializer(), manifest).toByteArray(),
                "${pkg}__model.lmq4" to modelBytes,
                "${pkg}__tokenizer.bin" to tokBytes,
                "${pkg}__vocab_map.json" to vocabMapBytes,
                "$base/lexicon__ro.tsv.gz" to lexBytes,
                "$base/emoji__keywords__ro.json" to emojiBytes,
            ),
        )
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val modelDir = File(tempFolder.root, "models/$modelId")
        val lexDir = File(tempFolder.root, "lexicon")
        val emojiDir = File(tempFolder.root, "emoji")

        downloader.downloadTinyLanguagePack(
            baseUrl = base,
            code = "ro",
            modelDestDir = modelDir,
            lexiconsDir = lexDir,
            lexiconSha256 = ModelDownloader.sha256Bytes(lexBytes),
            emojiKeywordsDir = emojiDir,
            emojiSha256 = ModelDownloader.sha256Bytes(emojiBytes),
        )

        assertTrue(File(modelDir, "model.lmq4").isFile)
        assertTrue(File(modelDir, "tokenizer.bin").isFile)
        assertTrue(File(modelDir, "vocab_map.json").isFile)
        assertTrue(File(modelDir, "manifest.json").isFile)
        assertTrue(File(lexDir, "ro.tsv.gz").isFile)
        assertTrue(File(emojiDir, "ro.json").isFile)

        val verify = downloader.verifyModelPackage(modelDir)
        assertTrue("Tiny package verification failed: ${verify.errors}", verify.ok)
        assertEquals(3, verify.verifiedFiles)

        // Deleting vocab_map.json makes verifyModelPackage fail cleanly.
        assertTrue(File(modelDir, "vocab_map.json").delete())
        val badVerify = downloader.verifyModelPackage(modelDir)
        assertFalse(badVerify.ok)
        assertTrue(badVerify.errors.any { it.contains("vocab_map.json") })
    }

    @Test
    fun resumableHttpRangeRecoversFromInterruptedStreamAndHandles200Fallback() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val payload = ByteArray(100_000) { i -> ((i * 31 + 7) and 0xff).toByte() }
        val expectedSha = ModelDownloader.sha256Bytes(payload)
        val cutPoint = 40_000
        val rangeRequests = mutableListOf<Long>()
        var failFirstAttempt = true
        var honorRange = true

        val rangeFetcher = object : HttpFetcher {
            override fun open(url: String): HttpStream = openRange(url, 0L)

            override fun openRange(url: String, rangeStart: Long): HttpStream {
                rangeRequests.add(rangeStart)
                if (failFirstAttempt) {
                    failFirstAttempt = false
                    val truncated = object : java.io.InputStream() {
                        private var pos = 0
                        override fun read(): Int {
                            if (pos >= cutPoint) throw IOException("simulated connection drop")
                            return payload[pos++].toInt() and 0xff
                        }

                        override fun read(b: ByteArray, off: Int, len: Int): Int {
                            if (pos >= cutPoint) throw IOException("simulated connection drop")
                            val n = minOf(len, cutPoint - pos)
                            System.arraycopy(payload, pos, b, off, n)
                            pos += n
                            return n
                        }
                    }
                    return HttpStream(contentLength = payload.size.toLong(), inputStream = truncated, isPartial = false)
                }
                return if (honorRange && rangeStart > 0L) {
                    val start = rangeStart.toInt()
                    val tail = payload.copyOfRange(start, payload.size)
                    HttpStream(contentLength = tail.size.toLong(), inputStream = ByteArrayInputStream(tail), isPartial = true)
                } else {
                    HttpStream(contentLength = payload.size.toLong(), inputStream = ByteArrayInputStream(payload), isPartial = false)
                }
            }
        }

        val downloader = ModelDownloader(fetcher = rangeFetcher, ioDispatcher = dispatcher)
        val dest1 = File(tempFolder.root, "resume_206/model.lmq4")

        // First attempt drops at 40,000 bytes -> .tmp is preserved for resumption.
        var dropped: Throwable? = null
        try {
            downloader.streamVerifyAndCommit("https://example.test/model.lmq4", dest1, payload.size.toLong(), expectedSha) {}
        } catch (t: Throwable) {
            dropped = t
        }
        assertTrue("Expected IOException on dropped stream, got $dropped", dropped is IOException)
        val tmp1 = File(dest1.parentFile, "model.lmq4.tmp")
        assertTrue("Partial .tmp must be retained for HTTP Range resume", tmp1.isFile)
        assertEquals(cutPoint.toLong(), tmp1.length())
        assertFalse(dest1.exists())

        // Retry resumes from byte 40,000 (HTTP 206) and passes full SHA-256 verification.
        val bytes = downloader.streamVerifyAndCommit("https://example.test/model.lmq4", dest1, payload.size.toLong(), expectedSha) {}
        assertEquals(payload.size.toLong(), bytes)
        assertEquals(listOf(0L, cutPoint.toLong()), rangeRequests)
        assertTrue(dest1.isFile)
        assertFalse(tmp1.exists())
        assertEquals(expectedSha, ModelDownloader.sha256File(dest1))

        // HTTP 200 fallback: server ignores Range header -> restarts cleanly from byte 0 without corrupting file.
        val dest2 = File(tempFolder.root, "resume_200/model.lmq4")
        dest2.parentFile?.mkdirs()
        File(dest2.parentFile, "model.lmq4.tmp").writeBytes(payload.copyOfRange(0, cutPoint))
        honorRange = false
        rangeRequests.clear()
        val bytes2 = downloader.streamVerifyAndCommit("https://example.test/model.lmq4", dest2, payload.size.toLong(), expectedSha) {}
        assertEquals(payload.size.toLong(), bytes2)
        assertEquals(listOf(cutPoint.toLong()), rangeRequests)
        assertEquals(expectedSha, ModelDownloader.sha256File(dest2))
    }

    @Test
    fun downloadLanguageAssetsRejectsInvalidLanguageCodes() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val downloader = ModelDownloader(fetcher = FakeHttpFetcher(emptyMap()), ioDispatcher = dispatcher)
        val lexDir = File(tempFolder.root, "lex_invalid")
        val emojiDir = File(tempFolder.root, "emoji_invalid")

        for (bad in listOf("", "..", "../ro", "ro/x", "EN", "abcd", "1", "e1")) {
            val failed = runCatching {
                downloader.downloadLanguageAssets(
                    baseUrl = "https://example.test/lmk",
                    code = bad,
                    lexiconsDir = lexDir,
                    lexiconSha256 = null,
                    emojiKeywordsDir = emojiDir,
                    emojiSha256 = null,
                )
            }.isFailure
            assertTrue("Expected invalid language code '$bad' to be rejected", failed)
        }
    }

    @Test
    fun fetchSmallBytesCapsAt4MiBAndAbortsEarly() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val bytesServed = AtomicInteger(0)
        val endlessStream = object : InputStream() {
            override fun read(): Int {
                bytesServed.incrementAndGet()
                return 0x41
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                val n = minOf(len, 16 * 1024)
                bytesServed.addAndGet(n)
                return n
            }
        }
        val fetcher = HttpFetcher {
            HttpStream(contentLength = -1L, inputStream = endlessStream)
        }
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)

        var caught: Throwable? = null
        try {
            downloader.fetchSmallBytes("https://example.test/models/m/manifest.json")
        } catch (t: Throwable) {
            caught = t
        }
        assertTrue("Expected IOException when exceeding 4 MiB cap, got $caught", caught is IOException)
        assertTrue(
            "Should abort early near 4 MiB, read ${bytesServed.get()} bytes",
            bytesServed.get() <= (ModelDownloader.MAX_SMALL_BYTES + 64 * 1024L).toInt(),
        )
    }

    @Test
    fun streamVerifyAndCommitAbortsEarlyWhenStreamExceedsExpectedBytes() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val expected = 100_000L
        val bytesReadFromSource = AtomicInteger(0)
        val oversizedStream = object : InputStream() {
            override fun read(): Int {
                bytesReadFromSource.incrementAndGet()
                return 1
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                val n = minOf(len, 32 * 1024)
                bytesReadFromSource.addAndGet(n)
                return n
            }
        }
        val fetcher = HttpFetcher {
            HttpStream(contentLength = -1L, inputStream = oversizedStream)
        }
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val dest = File(tempFolder.root, "oversize/model.lmq4")

        var caught: Throwable? = null
        try {
            downloader.streamVerifyAndCommit("https://example.test/oversize", dest, expected, null) {}
        } catch (t: Throwable) {
            caught = t
        }
        assertTrue("Expected IntegrityException, got $caught", caught is IntegrityException)
        assertFalse(dest.exists())
        assertFalse(File(dest.parentFile, "model.lmq4.tmp").exists())
        assertTrue(
            "Should abort right past expectedBytes ($expected), read ${bytesReadFromSource.get()}",
            bytesReadFromSource.get() <= (expected + 64 * 1024L).toInt(),
        )
    }

    @Test
    fun cancellationInLanguageAssetsAndTinyPackRethrowsAndNeverEmitsCompleted() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = AssetRepository.tinyModelId("ro")
        val modelBytes = "tiny-weights".toByteArray()
        val tokBytes = "tok-bytes".toByteArray()
        val vmBytes = "{}".toByteArray()
        val lexBytes = "lex-bytes".toByteArray()
        val manifest = ModelManifest(
            modelId = modelId,
            files = mapOf(
                "model" to ModelManifestFile("model.lmq4", modelBytes.size.toLong(), ModelDownloader.sha256Bytes(modelBytes)),
                "tokenizer" to ModelManifestFile("tokenizer.bin", tokBytes.size.toLong(), ModelDownloader.sha256Bytes(tokBytes)),
                "vocab_map" to ModelManifestFile("vocab_map.json", vmBytes.size.toLong(), ModelDownloader.sha256Bytes(vmBytes)),
            ),
        )
        val pkg = "$base/$modelId"
        val routes = mapOf(
            "${pkg}__manifest.json" to AppJson.encodeToString(ModelManifest.serializer(), manifest).toByteArray(),
            "${pkg}__model.lmq4" to modelBytes,
            "${pkg}__tokenizer.bin" to tokBytes,
            "${pkg}__vocab_map.json" to vmBytes,
            "$base/lexicon__ro.tsv.gz" to lexBytes,
        )

        // 1. Cancellation during optional emoji keywords in downloadLanguageAssets must rethrow
        val cancelOnEmojiFetcher = HttpFetcher { url ->
            if (url.endsWith("/emoji__keywords__ro.json")) {
                throw CancellationException("simulated cancel during emoji keywords")
            }
            val body = routes[url] ?: throw IOException("HTTP 404 for $url")
            HttpStream(body.size.toLong(), ByteArrayInputStream(body))
        }
        val d1 = ModelDownloader(fetcher = cancelOnEmojiFetcher, ioDispatcher = dispatcher)
        var ce1: Throwable? = null
        try {
            d1.downloadLanguageAssets(
                baseUrl = base,
                code = "ro",
                lexiconsDir = File(tempFolder.root, "cancel_lex1"),
                lexiconSha256 = ModelDownloader.sha256Bytes(lexBytes),
                emojiKeywordsDir = File(tempFolder.root, "cancel_emoji1"),
                emojiSha256 = null,
            )
        } catch (t: Throwable) {
            ce1 = t
        }
        assertTrue("Expected CancellationException, got $ce1", ce1 is CancellationException)
        assertEquals(DownloadState.Idle, d1.state.value)

        // 2. Cancellation during lexicon/emoji step of downloadTinyLanguagePack must rethrow & stay Idle
        val d2 = ModelDownloader(fetcher = cancelOnEmojiFetcher, ioDispatcher = dispatcher)
        var ce2: Throwable? = null
        try {
            d2.downloadTinyLanguagePack(
                baseUrl = base,
                code = "ro",
                modelDestDir = File(tempFolder.root, "cancel_model2"),
                lexiconsDir = File(tempFolder.root, "cancel_lex2"),
                lexiconSha256 = ModelDownloader.sha256Bytes(lexBytes),
                emojiKeywordsDir = File(tempFolder.root, "cancel_emoji2"),
                emojiSha256 = null,
            )
        } catch (t: Throwable) {
            ce2 = t
        }
        assertTrue("Expected CancellationException in tiny pack, got $ce2", ce2 is CancellationException)
        assertEquals(DownloadState.Idle, d2.state.value)
    }

    @Test
    fun concurrentDownloadsAreSerializedByMutex() = runBlocking {
        val inFlight = AtomicInteger(0)
        val maxConcurrent = AtomicInteger(0)
        val lexBytes = "lex-data".toByteArray()
        val sha = ModelDownloader.sha256Bytes(lexBytes)

        val slowFetcher = HttpFetcher {
            val cur = inFlight.incrementAndGet()
            maxConcurrent.accumulateAndGet(cur, ::maxOf)
            try {
                Thread.sleep(40L)
                HttpStream(lexBytes.size.toLong(), ByteArrayInputStream(lexBytes))
            } finally {
                inFlight.decrementAndGet()
            }
        }
        val downloader = ModelDownloader(fetcher = slowFetcher, ioDispatcher = Dispatchers.IO)

        val jobs = listOf("ro", "de", "fr").map { code ->
            async {
                downloader.downloadLanguageAssets(
                    baseUrl = "https://example.test/lmk",
                    code = code,
                    lexiconsDir = File(tempFolder.root, "ser_lex"),
                    lexiconSha256 = sha,
                    emojiKeywordsDir = File(tempFolder.root, "ser_emoji"),
                    emojiSha256 = sha,
                )
            }
        }
        jobs.awaitAll()
        assertEquals("Concurrent downloads must be serialized by Mutex", 1, maxConcurrent.get())
    }

    @Test
    fun httpFetcherRejectsDowngradeAndNonHttpRedirectsAndValidatesContentRange() {
        // 1. Redirect scheme validation
        assertEquals(
            "https://example.test/b",
            HttpUrlConnectionFetcher.validateRedirectUrl("https://example.test/a", "/b"),
        )
        assertEquals(
            "https://other.test/b",
            HttpUrlConnectionFetcher.validateRedirectUrl("http://example.test/a", "https://other.test/b"),
        )
        assertTrue(
            "HTTPS -> HTTP downgrade must be rejected",
            runCatching {
                HttpUrlConnectionFetcher.validateRedirectUrl("https://example.test/a", "http://example.test/b")
            }.isFailure,
        )
        assertTrue(
            "file:// redirect must be rejected",
            runCatching {
                HttpUrlConnectionFetcher.validateRedirectUrl("http://example.test/a", "file:///etc/passwd")
            }.isFailure,
        )
        assertTrue(
            "ftp:// redirect must be rejected",
            runCatching {
                HttpUrlConnectionFetcher.validateRedirectUrl("https://example.test/a", "ftp://example.test/file")
            }.isFailure,
        )

        // 2. Content-Range parsing helper
        assertEquals(40L, HttpUrlConnectionFetcher.parseContentRangeStart("bytes 40-99/100"))
        assertEquals(0L, HttpUrlConnectionFetcher.parseContentRangeStart("bytes 0-9/*"))
        assertNull(HttpUrlConnectionFetcher.parseContentRangeStart(null))
        assertNull(HttpUrlConnectionFetcher.parseContentRangeStart("items 0-9/10"))

        // 3. Live local HTTP server tests for 206 Content-Range verification and file:// redirect rejection
        val fullPayload = "0123456789abcdefghij".toByteArray()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        try {
            // Matching 206 Content-Range
            server.createContext("/good206") { ex ->
                val tail = fullPayload.copyOfRange(10, fullPayload.size)
                ex.responseHeaders.add("Content-Range", "bytes 10-19/20")
                ex.sendResponseHeaders(206, tail.size.toLong())
                ex.responseBody.use { it.write(tail) }
            }
            // Mismatched 206 Content-Range on Range request -> must fall back to byte 0 (200)
            server.createContext("/bad206") { ex ->
                val range = ex.requestHeaders.getFirst("Range")
                if (range != null) {
                    ex.responseHeaders.add("Content-Range", "bytes 0-19/20")
                    ex.sendResponseHeaders(206, fullPayload.size.toLong())
                    ex.responseBody.use { it.write(fullPayload) }
                } else {
                    ex.sendResponseHeaders(200, fullPayload.size.toLong())
                    ex.responseBody.use { it.write(fullPayload) }
                }
            }
            // Missing Content-Range on 206 -> must fall back to byte 0 (200)
            server.createContext("/missing206") { ex ->
                val range = ex.requestHeaders.getFirst("Range")
                if (range != null) {
                    ex.sendResponseHeaders(206, fullPayload.size.toLong())
                    ex.responseBody.use { it.write(fullPayload) }
                } else {
                    ex.sendResponseHeaders(200, fullPayload.size.toLong())
                    ex.responseBody.use { it.write(fullPayload) }
                }
            }
            // Redirect to file:// -> rejected
            server.createContext("/evilredirect") { ex ->
                ex.responseHeaders.add("Location", "file:///etc/passwd")
                ex.sendResponseHeaders(302, -1)
                ex.close()
            }
            server.start()
            val port = server.address.port
            val fetcher = HttpUrlConnectionFetcher()

            fetcher.openRange("http://127.0.0.1:$port/good206", 10L).use { st ->
                assertTrue(st.isPartial)
                assertEquals("abcdefghij", st.inputStream.readBytes().toString(Charsets.UTF_8))
            }
            fetcher.openRange("http://127.0.0.1:$port/bad206", 10L).use { st ->
                assertFalse("Mismatched Content-Range must fall back to full non-partial stream", st.isPartial)
                assertEquals("0123456789abcdefghij", st.inputStream.readBytes().toString(Charsets.UTF_8))
            }
            fetcher.openRange("http://127.0.0.1:$port/missing206", 10L).use { st ->
                assertFalse("Missing Content-Range must fall back to full non-partial stream", st.isPartial)
                assertEquals("0123456789abcdefghij", st.inputStream.readBytes().toString(Charsets.UTF_8))
            }
            val evilErr = runCatching { fetcher.open("http://127.0.0.1:$port/evilredirect") }.exceptionOrNull()
            assertTrue("Expected IOException for file:// redirect, got $evilErr", evilErr is IOException)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun verifyModelPackageErrorsUpdateDownloadStateWithoutThrowing() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val downloader = ModelDownloader(fetcher = FakeHttpFetcher(emptyMap()), ioDispatcher = dispatcher)

        // 1. Missing manifest.json
        val emptyDir = File(tempFolder.root, "verify_missing_manifest").apply { mkdirs() }
        val rMissing = downloader.verifyModelPackage(emptyDir)
        assertFalse(rMissing.ok)
        assertTrue(downloader.state.value is DownloadState.Error)

        // 2. Corrupt JSON in manifest.json
        val badJsonDir = File(tempFolder.root, "verify_bad_json").apply { mkdirs() }
        File(badJsonDir, "manifest.json").writeText("{not-json")
        val rCorrupt = downloader.verifyModelPackage(badJsonDir)
        assertFalse(rCorrupt.ok)
        assertTrue(downloader.state.value is DownloadState.Error)

        // 3. Path traversal inside manifest.json returns VerificationResult(ok=false) without throwing
        val traversalDir = File(tempFolder.root, "verify_traversal").apply { mkdirs() }
        val traversalManifest = ModelManifest(
            modelId = "bad-path",
            files = mapOf("extra" to ModelManifestFile("../outside.bin", bytes = 4L)),
        )
        File(traversalDir, "manifest.json").writeText(
            AppJson.encodeToString(ModelManifest.serializer(), traversalManifest),
        )
        val rTraversal = downloader.verifyModelPackage(traversalDir)
        assertFalse(rTraversal.ok)
        assertTrue(downloader.state.value is DownloadState.Error)
    }

    @Test
    fun verifyModelPackageCancellationResetsStateToIdle() = runBlocking {
        val modelDir = File(tempFolder.root, "verify_cancel").apply { mkdirs() }
        val payload = ByteArray(512 * 1024) { i -> (i and 0xff).toByte() }
        val sha = ModelDownloader.sha256Bytes(payload)
        val filesMap = mutableMapOf<String, ModelManifestFile>()
        for (idx in 0 until 64) {
            val name = "shard_$idx.bin"
            File(modelDir, name).writeBytes(payload)
            filesMap["shard_$idx"] = ModelManifestFile(name, payload.size.toLong(), sha)
        }
        val manifest = ModelManifest(modelId = "verify-cancel", files = filesMap)
        File(modelDir, "manifest.json").writeText(AppJson.encodeToString(ModelManifest.serializer(), manifest))

        val downloader = ModelDownloader(fetcher = FakeHttpFetcher(emptyMap()), ioDispatcher = Dispatchers.IO)
        val verifyJob = launch(Dispatchers.IO) { downloader.verifyModelPackage(modelDir) }
        withTimeout(5_000L) {
            downloader.state.first { it is DownloadState.Verifying }
        }
        verifyJob.cancelAndJoin()
        assertEquals(DownloadState.Idle, downloader.state.value)
    }

    @Test
    fun downloadTinyLanguagePackReportsLexiconFailureClearly() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val modelId = "tiny-ro-10m"
        val modelBytes = byteArrayOf(1, 2, 3, 4)
        val tokBytes = byteArrayOf(5, 6, 7)
        val vocabMapBytes = "{}".toByteArray()
        val manifest = ModelManifest(
            modelId = modelId,
            format = "lmkm/3",
            files = mapOf(
                "model" to ModelManifestFile("model.lmq4", modelBytes.size.toLong(), ModelDownloader.sha256Bytes(modelBytes)),
                "tokenizer" to ModelManifestFile("tokenizer.bin", tokBytes.size.toLong(), ModelDownloader.sha256Bytes(tokBytes)),
                "vocab_map" to ModelManifestFile("vocab_map.json", vocabMapBytes.size.toLong(), ModelDownloader.sha256Bytes(vocabMapBytes)),
            ),
        )
        val pkg = "$base/$modelId"
        val fetcher = FakeHttpFetcher(
            mapOf(
                "${pkg}__manifest.json" to AppJson.encodeToString(ModelManifest.serializer(), manifest).toByteArray(),
                "${pkg}__model.lmq4" to modelBytes,
                "${pkg}__tokenizer.bin" to tokBytes,
                "${pkg}__vocab_map.json" to vocabMapBytes,
                // Note: lexicon__ro.tsv.gz intentionally omitted -> HTTP 404
            ),
        )
        val downloader = ModelDownloader(fetcher = fetcher, ioDispatcher = dispatcher)
        val modelDir = File(tempFolder.root, "models/$modelId")
        val lexDir = File(tempFolder.root, "lex_fail")
        val emojiDir = File(tempFolder.root, "emoji_fail")

        downloader.downloadTinyLanguagePack(
            baseUrl = base,
            code = "ro",
            modelDestDir = modelDir,
            lexiconsDir = lexDir,
            lexiconSha256 = null,
            emojiKeywordsDir = emojiDir,
            emojiSha256 = null,
        )

        val done = downloader.state.value as DownloadState.Completed
        assertTrue("Expected failure detail, got: ${done.detail}", done.detail.contains("lexicon download failed"))
        assertFalse(done.detail.contains("Model + lexicon verified"))
    }

    @Test
    fun subsequentDownloadFailureReplacesStaleErrorState() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val base = "https://example.test/lmk"
        val failingFetcher = FakeHttpFetcher(emptyMap())
        val downloader = ModelDownloader(fetcher = failingFetcher, ioDispatcher = dispatcher)

        val firstResult = runCatching {
            downloader.downloadModelPackage(
                baseUrl = base,
                modelId = "first-pack",
                destDir = File(tempFolder.root, "models/first-pack"),
                includeAudio = false,
            )
        }
        assertTrue(firstResult.isFailure)
        val firstErr = downloader.state.value as DownloadState.Error
        assertEquals("first-pack", firstErr.label)

        val secondResult = runCatching {
            downloader.downloadModelPackage(
                baseUrl = base,
                modelId = "second-pack",
                destDir = File(tempFolder.root, "models/second-pack"),
                includeAudio = false,
            )
        }
        assertTrue(secondResult.isFailure)
        val secondErr = downloader.state.value as DownloadState.Error
        assertEquals("second-pack", secondErr.label)
        assertTrue(secondErr.message.contains("second-pack"))
    }
}
