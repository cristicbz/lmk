package dev.lmk.ime.core

import androidx.compose.runtime.Immutable
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.io.Closeable
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

@Serializable
data class ModelManifestFile(
    val path: String,
    val bytes: Long? = null,
    val sha256: String? = null,
    val ids: Int? = null,
)

@Serializable
data class ModelManifest(
    @SerialName("model_id") val modelId: String = "",
    val format: String? = null,
    val files: Map<String, ModelManifestFile> = emptyMap(),
)

@Immutable
sealed class DownloadState {
    data object Idle : DownloadState()

    @Immutable
    data class Downloading(
        val label: String,
        val currentFile: String,
        val bytesDownloaded: Long,
        val totalBytes: Long,
        val filesDone: Int,
        val filesTotal: Int,
    ) : DownloadState() {
        val progress: Float
            get() = if (totalBytes > 0L) (bytesDownloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
    }

    @Immutable
    data class Verifying(
        val label: String,
        val currentFile: String,
    ) : DownloadState()

    @Immutable
    data class Completed(
        val label: String,
        val detail: String,
    ) : DownloadState()

    @Immutable
    data class Error(
        val label: String,
        val message: String,
    ) : DownloadState()
}

data class VerificationResult(
    val ok: Boolean,
    val verifiedFiles: Int,
    val errors: List<String>,
)

class IntegrityException(message: String) : IOException(message)

data class HttpStream(
    val contentLength: Long,
    val inputStream: InputStream,
    val isPartial: Boolean = false,
    private val closer: () -> Unit = {},
) : Closeable {
    override fun close() {
        val _ = runCatching { inputStream.close() }
        val _ = runCatching { closer() }
    }
}

fun interface HttpFetcher {
    @Throws(IOException::class)
    fun open(url: String): HttpStream

    /**
     * Opens [url] optionally requesting `Range: bytes=<rangeStart>-` when [rangeStart] > 0.
     * Implementations returning HTTP 206 Partial Content set [HttpStream.isPartial] = true;
     * returning 200 OK with `isPartial = false` cleanly restarts from byte 0.
     */
    @Throws(IOException::class)
    fun openRange(url: String, rangeStart: Long): HttpStream = open(url)
}

class HttpUrlConnectionFetcher(
    private val connectTimeoutMs: Int = 15_000,
    private val readTimeoutMs: Int = 60_000,
) : HttpFetcher {
    override fun open(url: String): HttpStream = openRange(url, 0L)

    override fun openRange(url: String, rangeStart: Long): HttpStream {
        var currentUrl = validateInitialUrl(url)
        var redirects = 0
        while (true) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                useCaches = false
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                requestMethod = "GET"
                setRequestProperty("Cache-Control", "no-store")
                setRequestProperty("User-Agent", "lmk-ime-android")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in 300..399) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank() || ++redirects > 5) {
                    throw IOException("HTTP $code redirect error for $currentUrl")
                }
                currentUrl = validateRedirectUrl(currentUrl, loc)
                continue
            }
            if (code == 416 && rangeStart > 0L) {
                // Local .tmp was larger or stale; retry cleanly from byte 0.
                conn.disconnect()
                return openRange(currentUrl, 0L)
            }
            if (code !in 200..299) {
                conn.disconnect()
                throw IOException("HTTP $code for $currentUrl")
            }
            if (code == 206 && rangeStart > 0L) {
                val contentRange = conn.getHeaderField("Content-Range")
                val actualStart = parseContentRangeStart(contentRange)
                if (actualStart != rangeStart) {
                    conn.disconnect()
                    return openRange(currentUrl, 0L)
                }
            }
            val len = conn.contentLengthLong
            return HttpStream(
                contentLength = len,
                inputStream = conn.inputStream,
                isPartial = (code == 206 && rangeStart > 0L),
                closer = { conn.disconnect() },
            )
        }
    }

    companion object {
        private val CONTENT_RANGE_REGEX = Regex("^bytes\\s+(\\d+)-(\\d+)/(\\d+|\\*)$", RegexOption.IGNORE_CASE)

        internal fun validateInitialUrl(url: String): String {
            val parsed = URL(url)
            val scheme = parsed.protocol.lowercase()
            if (scheme != "http" && scheme != "https") {
                throw IOException("Disallowed URL scheme '$scheme' for $url")
            }
            return parsed.toString()
        }

        internal fun validateRedirectUrl(fromUrl: String, location: String): String {
            val base = URL(fromUrl)
            val next = URL(base, location)
            val fromScheme = base.protocol.lowercase()
            val nextScheme = next.protocol.lowercase()
            if (nextScheme != "http" && nextScheme != "https") {
                throw IOException("Disallowed redirect scheme '$nextScheme' from $fromUrl")
            }
            if (fromScheme == "https" && nextScheme == "http") {
                throw IOException("Refusing HTTPS -> HTTP downgrade redirect from $fromUrl to $next")
            }
            return next.toString()
        }

        internal fun parseContentRangeStart(header: String?): Long? {
            if (header.isNullOrBlank()) return null
            val match = CONTENT_RANGE_REGEX.matchEntire(header.trim()) ?: return null
            return match.groupValues[1].toLongOrNull()
        }
    }
}
