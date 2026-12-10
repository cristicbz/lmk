package dev.lmk.ime.core

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicReference

/**
 * Streaming downloader for model packages, dictation audio encoders, language lexicons,
 * and emoji keyword tables. Verifies SHA-256 incrementally while streaming and commits
 * files via atomic `.tmp` -> final rename.
 */
class ModelDownloader(
    private val fetcher: HttpFetcher = HttpUrlConnectionFetcher(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    private val _state = MutableStateFlow<DownloadState>(DownloadState.Idle)
    val state: StateFlow<DownloadState> = _state.asStateFlow()

    private val downloadMutex = Mutex()
    private val activeJob = AtomicReference<Job?>(null)

    fun cancel() {
        activeJob.getAndSet(null)?.cancel()
        _state.value = DownloadState.Idle
    }

    fun clearStatus() {
        if (_state.value !is DownloadState.Downloading && _state.value !is DownloadState.Verifying) {
            _state.value = DownloadState.Idle
        }
    }

    fun reportError(label: String, message: String) {
        _state.value = DownloadState.Error(label, message)
    }

    private suspend fun <T> withActiveDownload(
        label: String,
        defaultError: String,
        block: suspend () -> T,
    ): T = withContext(ioDispatcher) {
        downloadMutex.withLock {
            val job = currentCoroutineContext()[Job]
            activeJob.set(job)
            try {
                block()
            } catch (ce: CancellationException) {
                _state.value = DownloadState.Idle
                throw ce
            } catch (t: Throwable) {
                _state.value = DownloadState.Error(label, t.message ?: defaultError)
                throw t
            } finally {
                activeJob.compareAndSet(job, null)
            }
        }
    }

    suspend fun downloadModelPackage(
        baseUrl: String,
        modelId: String,
        destDir: File,
        includeAudio: Boolean = false,
    ): File {
        val label = if (includeAudio) "$modelId + dictation" else modelId
        return withActiveDownload(label, "Download failed") {
            downloadModelPackageCore(baseUrl, modelId, destDir, includeAudio, label)
        }
    }

    private suspend fun downloadModelPackageCore(
        baseUrl: String,
        modelId: String,
        destDir: File,
        includeAudio: Boolean,
        label: String,
    ): File {
        AssetRepository.validateModelId(modelId)
        val cleanBase = baseUrl.trimEnd('/')
        destDir.mkdirs()
        _state.value = DownloadState.Downloading(label, "manifest.json", 0L, 0L, 0, 1)

        val manifestBytes = fetchSmallBytes(assetUrl(cleanBase, modelId, "manifest.json"))
        val manifestText = manifestBytes.toString(Charsets.UTF_8)
        val manifest = AppJson.decodeFromString(ModelManifest.serializer(), manifestText)

        val requiredEntries = buildList {
            manifest.files["model"]?.let { add("model" to it) }
                ?: throw IOException("manifest.json missing 'model' entry")
            manifest.files["tokenizer"]?.let { add("tokenizer" to it) }
                ?: throw IOException("manifest.json missing 'tokenizer' entry")
            manifest.files["vocab_map"]?.let { add("vocab_map" to it) }
            manifest.files.entries
                .filter { it.key.startsWith("keep/") }
                .sortedBy { it.key }
                .forEach { add(it.key to it.value) }
            if (includeAudio) {
                manifest.files["audio"]?.let { add("audio" to it) }
            }
        }

        val totalBytes = requiredEntries.sumOf { it.second.bytes ?: 0L }
        var completedBytes = 0L
        var filesDone = 0

        for ((_, fileSpec) in requiredEntries) {
            currentCoroutineContext().ensureActive()
            val target = resolveSafeChild(destDir, fileSpec.path)
            if (isAlreadyVerified(target, fileSpec.bytes, fileSpec.sha256)) {
                completedBytes += fileSpec.bytes ?: target.length()
                filesDone++
                _state.value = DownloadState.Downloading(
                    label = label,
                    currentFile = fileSpec.path,
                    bytesDownloaded = completedBytes,
                    totalBytes = totalBytes,
                    filesDone = filesDone,
                    filesTotal = requiredEntries.size,
                )
                continue
            }

            val fileBaseOffset = completedBytes
            val downloaded = streamVerifyAndCommit(
                url = assetUrl(cleanBase, modelId, fileSpec.path),
                destFile = target,
                expectedBytes = fileSpec.bytes,
                expectedSha256 = fileSpec.sha256,
            ) { fileBytes ->
                _state.value = DownloadState.Downloading(
                    label = label,
                    currentFile = fileSpec.path,
                    bytesDownloaded = fileBaseOffset + fileBytes,
                    totalBytes = maxOf(totalBytes, fileBaseOffset + fileBytes),
                    filesDone = filesDone,
                    filesTotal = requiredEntries.size,
                )
            }
            completedBytes += downloaded
            filesDone++
        }

        // Write manifest.json atomically last so incomplete installs are never detected as ready.
        writeAtomic(File(destDir, "manifest.json"), manifestBytes)

        val mb = completedBytes / (1024.0 * 1024.0)
        _state.value = DownloadState.Completed(
            label = label,
            detail = "Verified $filesDone files (%.1f MB)".format(mb),
        )
        return destDir
    }

    suspend fun downloadAudioEncoder(
        baseUrl: String,
        modelId: String,
        destDir: File,
    ): File {
        val label = "Dictation encoder ($modelId)"
        return withActiveDownload(label, "Audio download failed") {
            AssetRepository.validateModelId(modelId)
            val cleanBase = baseUrl.trimEnd('/')
            destDir.mkdirs()
            val manifestBytes = fetchSmallBytes(assetUrl(cleanBase, modelId, "manifest.json"))
            val manifest = AppJson.decodeFromString(ModelManifest.serializer(), manifestBytes.toString(Charsets.UTF_8))
            val audioSpec = manifest.files["audio"]
                ?: throw IOException("Model package '$modelId' has no dictation audio encoder in manifest.json")
            val target = resolveSafeChild(destDir, audioSpec.path)

            if (!isAlreadyVerified(target, audioSpec.bytes, audioSpec.sha256)) {
                streamVerifyAndCommit(
                    url = assetUrl(cleanBase, modelId, audioSpec.path),
                    destFile = target,
                    expectedBytes = audioSpec.bytes,
                    expectedSha256 = audioSpec.sha256,
                ) { loaded ->
                    _state.value = DownloadState.Downloading(
                        label = label,
                        currentFile = audioSpec.path,
                        bytesDownloaded = loaded,
                        totalBytes = maxOf(audioSpec.bytes ?: 0L, loaded),
                        filesDone = 0,
                        filesTotal = 1,
                    )
                }
            }
            if (File(destDir, "manifest.json").exists()) {
                writeAtomic(File(destDir, "manifest.json"), manifestBytes)
            }
            val mb = target.length() / (1024.0 * 1024.0)
            _state.value = DownloadState.Completed(label, "Audio encoder verified (%.1f MB)".format(mb))
            target
        }
    }

    suspend fun downloadLanguageAssets(
        baseUrl: String,
        code: String,
        lexiconsDir: File,
        lexiconSha256: String?,
        emojiKeywordsDir: File,
        emojiSha256: String?,
    ) {
        val label = "Language pack (${code.uppercase()})"
        withActiveDownload(label, "Language download failed") {
            downloadLanguageAssetsCore(baseUrl, code, label, lexiconsDir, lexiconSha256, emojiKeywordsDir, emojiSha256)
        }
    }

    private suspend fun downloadLanguageAssetsCore(
        baseUrl: String,
        code: String,
        label: String,
        lexiconsDir: File,
        lexiconSha256: String?,
        emojiKeywordsDir: File,
        emojiSha256: String?,
    ) {
        val cleanBase = baseUrl.trimEnd('/')
        AssetRepository.validateLanguageCode(code)
        lexiconsDir.mkdirs()
        emojiKeywordsDir.mkdirs()

        val lexFile = resolveSafeChild(lexiconsDir, "$code.tsv.gz")
        if (!isAlreadyVerified(lexFile, null, lexiconSha256)) {
            streamVerifyAndCommit(
                url = assetUrl(cleanBase, "lexicon", "$code.tsv.gz"),
                destFile = lexFile,
                expectedBytes = null,
                expectedSha256 = lexiconSha256,
            ) { loaded ->
                _state.value = DownloadState.Downloading(
                    label = label,
                    currentFile = "$code.tsv.gz",
                    bytesDownloaded = loaded,
                    totalBytes = loaded,
                    filesDone = 0,
                    filesTotal = 2,
                )
            }
        }

        val emojiFile = resolveSafeChild(emojiKeywordsDir, "$code.json")
        if (!isAlreadyVerified(emojiFile, null, emojiSha256)) {
            try {
                streamVerifyAndCommit(
                    url = assetUrl(cleanBase, "emoji", "keywords", "$code.json"),
                    destFile = emojiFile,
                    expectedBytes = null,
                    expectedSha256 = emojiSha256,
                ) { loaded ->
                    _state.value = DownloadState.Downloading(
                        label = label,
                        currentFile = "$code.json",
                        bytesDownloaded = loaded,
                        totalBytes = loaded,
                        filesDone = 1,
                        filesTotal = 2,
                    )
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Exception) {
                // Optional emoji keywords failure is non-fatal.
            }
        }

        _state.value = DownloadState.Completed(label, "Installed ${code.uppercase()} lexicon")
    }

    /**
     * Downloads a per-language tiny model (`tiny-<lang>-10m`) plus its lexicon & emoji keywords
     * in one resumable, SHA-256-verified operation.
     */
    suspend fun downloadTinyLanguagePack(
        baseUrl: String,
        code: String,
        modelDestDir: File,
        lexiconsDir: File,
        lexiconSha256: String?,
        emojiKeywordsDir: File,
        emojiSha256: String?,
    ): File {
        val label = "Language pack (${code.uppercase()})"
        return withActiveDownload(label, "Tiny language pack download failed") {
            AssetRepository.validateLanguageCode(code)
            val modelId = AssetRepository.tinyModelId(code)
            downloadModelPackageCore(
                baseUrl = baseUrl,
                modelId = modelId,
                destDir = modelDestDir,
                includeAudio = false,
                label = modelId,
            )
            var lexiconOk = true
            try {
                downloadLanguageAssetsCore(
                    baseUrl = baseUrl,
                    code = code,
                    label = label,
                    lexiconsDir = lexiconsDir,
                    lexiconSha256 = lexiconSha256,
                    emojiKeywordsDir = emojiKeywordsDir,
                    emojiSha256 = emojiSha256,
                )
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Exception) {
                lexiconOk = false
            }
            val mb = modelDestDir.walkTopDown().filter { it.isFile }.sumOf { it.length() } / (1024.0 * 1024.0)
            _state.value = DownloadState.Completed(
                label = "$modelId (${code.uppercase()})",
                detail = if (lexiconOk) {
                    "Model + lexicon verified (%.1f MB)".format(mb)
                } else {
                    "Model verified (%.1f MB); lexicon download failed".format(mb)
                },
            )
            modelDestDir
        }
    }

    suspend fun verifyModelPackage(modelDir: File): VerificationResult = withContext(ioDispatcher) {
        downloadMutex.withLock {
            val job = currentCoroutineContext()[Job]
            activeJob.set(job)
            val label = "Verify ${modelDir.name}"
            var verified = 0
            val errors = mutableListOf<String>()
            try {
                currentCoroutineContext().ensureActive()
                val manifestFile = File(modelDir, "manifest.json")
                if (!manifestFile.isFile) {
                    val msg = "manifest.json missing"
                    _state.value = DownloadState.Error(label, msg)
                    return@withLock VerificationResult(false, 0, listOf(msg))
                }
                val manifest = runCatching {
                    AppJson.decodeFromString(ModelManifest.serializer(), manifestFile.readText())
                }.getOrElse { err ->
                    if (err is CancellationException) throw err
                    val msg = "Invalid manifest.json: ${err.message}"
                    _state.value = DownloadState.Error(label, msg)
                    return@withLock VerificationResult(false, 0, listOf(msg))
                }

                for ((key, spec) in manifest.files) {
                    currentCoroutineContext().ensureActive()
                    val file = resolveSafeChild(modelDir, spec.path)
                    if (!file.isFile) {
                        if (key == "model" || key == "tokenizer" || key == "vocab_map") {
                            errors.add("Missing required file: ${spec.path}")
                        }
                        continue
                    }
                    _state.value = DownloadState.Verifying(label, spec.path)
                    if (spec.bytes != null && file.length() != spec.bytes) {
                        errors.add("${spec.path}: size ${file.length()} != expected ${spec.bytes}")
                        continue
                    }
                    if (spec.sha256 != null) {
                        val digest = MessageDigest.getInstance("SHA-256")
                        val _ = hashFileInto(file, digest) { currentCoroutineContext().ensureActive() }
                        val got = digest.digest().toHexString()
                        if (!got.equals(spec.sha256, ignoreCase = true)) {
                            errors.add("${spec.path}: SHA-256 mismatch")
                            continue
                        }
                    }
                    verified++
                }

                val ok = errors.isEmpty() && verified > 0
                val resultErrors = if (ok) emptyList() else errors.ifEmpty { listOf("No verifiable files found") }
                _state.value = if (ok) {
                    DownloadState.Completed(label, "All $verified files verified OK")
                } else {
                    DownloadState.Error(label, resultErrors.joinToString("; "))
                }
                VerificationResult(ok = ok, verifiedFiles = verified, errors = resultErrors)
            } catch (ce: CancellationException) {
                _state.value = DownloadState.Idle
                throw ce
            } catch (e: Exception) {
                val msg = e.message ?: "Verification failed"
                _state.value = DownloadState.Error(label, msg)
                VerificationResult(ok = false, verifiedFiles = verified, errors = errors + msg)
            } finally {
                activeJob.compareAndSet(job, null)
            }
        }
    }

    internal suspend fun streamVerifyAndCommit(
        url: String,
        destFile: File,
        expectedBytes: Long?,
        expectedSha256: String?,
        onProgress: (Long) -> Unit,
    ): Long {
        destFile.parentFile?.mkdirs()
        val tmpFile = File(destFile.parentFile, "${destFile.name}.tmp")

        // Resume from an existing partial .tmp file if its size is plausible.
        var existingBytes = if (tmpFile.isFile) tmpFile.length() else 0L
        if (expectedBytes != null && existingBytes > expectedBytes) {
            tmpFile.delete()
            existingBytes = 0L
        }

        val digest = MessageDigest.getInstance("SHA-256")
        var totalRead = 0L
        var lastReported = 0L

        try {
            // If a prior interrupted run already finished writing all expected bytes into .tmp,
            // verify it before deciding whether to open a network stream.
            val alreadyCompleteTmp = expectedBytes != null && existingBytes == expectedBytes && existingBytes > 0L
            if (alreadyCompleteTmp) {
                totalRead = hashFileInto(tmpFile, digest)
                onProgress(totalRead)
            } else {
                fetcher.openRange(url, existingBytes).use { stream ->
                    val resume = existingBytes > 0L && stream.isPartial
                    if (resume) {
                        totalRead = hashFileInto(tmpFile, digest)
                        lastReported = totalRead
                        onProgress(totalRead)
                    } else if (existingBytes > 0L) {
                        // Server did not honor Range (HTTP 200): restart cleanly from byte 0.
                        tmpFile.delete()
                        totalRead = 0L
                    }

                    val buf = ByteArray(64 * 1024)
                    FileOutputStream(tmpFile, /* append = */ resume).use { out ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val read = stream.inputStream.read(buf)
                            if (read <= 0) break
                            if (expectedBytes != null && expectedBytes > 0L && totalRead + read > expectedBytes) {
                                throw IntegrityException("$url: exceeded expected $expectedBytes bytes")
                            }
                            out.write(buf, 0, read)
                            digest.update(buf, 0, read)
                            totalRead += read
                            if (totalRead - lastReported >= 256 * 1024L) {
                                lastReported = totalRead
                                onProgress(totalRead)
                            }
                        }
                        out.flush()
                    }
                }
                onProgress(totalRead)
            }

            if (expectedBytes != null && totalRead != expectedBytes) {
                throw IntegrityException("$url: expected $expectedBytes bytes, got $totalRead")
            }
            if (!expectedSha256.isNullOrBlank()) {
                val actualHex = digest.digest().toHexString()
                if (!actualHex.equals(expectedSha256, ignoreCase = true)) {
                    throw IntegrityException("$url: SHA-256 $actualHex != expected $expectedSha256")
                }
            }

            AssetRepository.atomicReplace(tmpFile, destFile)
            // Only corrupt partial files or SHA-256 mismatches delete .tmp; network/cancellation errors resume.
            return totalRead
        } catch (ie: IntegrityException) {
            tmpFile.delete()
            throw ie
        }
    }

    internal suspend fun fetchSmallBytes(url: String, maxBytes: Long = MAX_SMALL_BYTES): ByteArray {
        currentCoroutineContext().ensureActive()
        return fetcher.open(url).use { stream ->
            if (stream.contentLength > maxBytes) {
                throw IOException("$url: response Content-Length ${stream.contentLength} exceeds $maxBytes byte limit")
            }
            val out = ByteArrayOutputStream()
            val buf = ByteArray(16 * 1024)
            var total = 0L
            while (true) {
                currentCoroutineContext().ensureActive()
                val read = stream.inputStream.read(buf)
                if (read <= 0) break
                total += read
                if (total > maxBytes) {
                    throw IOException("$url: response exceeded $maxBytes byte limit")
                }
                out.write(buf, 0, read)
            }
            out.toByteArray()
        }
    }

    private fun isAlreadyVerified(file: File, expectedBytes: Long?, expectedSha256: String?): Boolean {
        if (!file.isFile || file.length() == 0L) return false
        if (expectedBytes != null && file.length() != expectedBytes) return false
        if (!expectedSha256.isNullOrBlank()) {
            return sha256File(file).equals(expectedSha256, ignoreCase = true)
        }
        return true
    }

    private fun writeAtomic(dest: File, bytes: ByteArray) {
        dest.parentFile?.mkdirs()
        val tmp = File(dest.parentFile, "${dest.name}.tmp")
        tmp.writeBytes(bytes)
        AssetRepository.atomicReplace(tmp, dest)
    }

    private fun resolveSafeChild(root: File, relativePath: String): File {
        return try {
            AssetRepository.resolveContainedChild(root, relativePath)
        } catch (e: IllegalArgumentException) {
            throw IntegrityException(e.message ?: "Unsafe path in manifest: $relativePath")
        }
    }

    companion object {
        const val MAX_SMALL_BYTES: Long = 4L * 1024L * 1024L

        /**
         * GitHub Releases serve flat asset names, so a package path is joined with `__`:
         * `tiny-en-10m/model.lmq4` becomes `tiny-en-10m__model.lmq4` and the manifest's nested
         * `keep/always.bin` becomes `keep__always.bin`. Lexicons and emoji keywords follow the
         * same scheme (`lexicon__en.tsv.gz`, `emoji__keywords__en.json`).
         */
        internal fun assetName(vararg parts: String): String =
            parts.joinToString("__") { it.replace("/", "__") }

        internal fun assetUrl(baseUrl: String, vararg parts: String): String =
            "${baseUrl.trimEnd('/')}/${assetName(*parts)}"

        private inline fun hashFileInto(
            file: File,
            digest: MessageDigest,
            onChunk: () -> Unit = {},
        ): Long {
            var total = 0L
            val buf = ByteArray(64 * 1024)
            file.inputStream().use { input ->
                while (true) {
                    onChunk()
                    val read = input.read(buf)
                    if (read <= 0) break
                    digest.update(buf, 0, read)
                    total += read
                }
            }
            return total
        }

        fun sha256File(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val _ = hashFileInto(file, digest)
            return digest.digest().toHexString()
        }

        fun sha256Bytes(bytes: ByteArray): String =
            MessageDigest.getInstance("SHA-256").digest(bytes).toHexString()

        private fun ByteArray.toHexString(): String =
            joinToString(separator = "") { b -> "%02x".format(b.toInt() and 0xff) }
    }
}
