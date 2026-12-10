package dev.lmk.ime.core

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Abstraction over Android [AudioRecord] so [AudioCapture] lifecycle serialization
 * (`release()` before next `open()`) can be tested deterministically on the JVM.
 */
interface AudioSource {
    val sampleRate: Int
    fun startRecording()
    fun read(buffer: ByteArray, offset: Int, length: Int): Int
    fun stopRecording()
    fun release()
}

fun interface AudioSourceFactory {
    /** Opens and initializes an audio input source, or returns null if unavailable. */
    fun open(): AudioSource?
}

private class AndroidAudioRecordSource(
    private val record: AudioRecord,
    override val sampleRate: Int,
) : AudioSource {
    override fun startRecording() {
        record.startRecording()
    }

    override fun read(buffer: ByteArray, offset: Int, length: Int): Int =
        record.read(buffer, offset, length)

    override fun stopRecording() {
        if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
            record.stop()
        }
    }

    override fun release() {
        record.release()
    }
}

private object AndroidAudioSourceFactory : AudioSourceFactory {
    // Caller checks RECORD_AUDIO via AudioCapture.hasRecordPermission() before opening AudioRecord.
    @SuppressLint("MissingPermission")
    override fun open(): AudioSource? {
        val candidates = listOf(
            16_000 to MediaRecorder.AudioSource.VOICE_RECOGNITION,
            16_000 to MediaRecorder.AudioSource.MIC,
            48_000 to MediaRecorder.AudioSource.VOICE_RECOGNITION,
            48_000 to MediaRecorder.AudioSource.MIC,
        )
        for ((rate, source) in candidates) {
            val minBuf = AudioRecord.getMinBufferSize(
                rate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            if (minBuf <= 0) continue
            val bufferSize = maxOf(minBuf * 2, rate / 5 * 2) // >= 200 ms of PCM16
            val candidate = runCatching {
                AudioRecord(
                    source,
                    rate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize,
                )
            }.getOrNull()
            if (candidate != null && candidate.state == AudioRecord.STATE_INITIALIZED) {
                return AndroidAudioRecordSource(candidate, rate)
            } else {
                candidate?.release()
            }
        }
        return null
    }
}

/**
 * Streams 16 kHz (or 48 kHz fallback) mono little-endian PCM16 audio chunks from Android's
 * [AudioRecord] directly into [LmkSession.pushAudioPcm] as an unboxed [ByteArray] (zero
 * per-sample conversion or boxing across the UniFFI/JNA boundary).
 *
 * Strictly serializes teardown and restart: a new [start] always joins the previous reader/release
 * [Job] on [ioDispatcher] before opening the next [AudioSource], preventing races against Android's
 * exclusive microphone lock.
 */
class AudioCapture internal constructor(
    private val hasPermissionCheck: () -> Boolean,
    private val sourceFactory: AudioSourceFactory,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    constructor(context: Context) : this(
        hasPermissionCheck = {
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        },
        sourceFactory = AndroidAudioSourceFactory,
        ioDispatcher = Dispatchers.IO,
    )

    private val stateLock = Any()
    private var activeSource: AudioSource? = null
    private var lastJob: Job? = null
    private var generation: Long = 0L
    private val running = AtomicBoolean(false)

    val isRecording: Boolean get() = running.get()

    fun hasRecordPermission(): Boolean = hasPermissionCheck()

    /**
     * Starts microphone capture on [ioDispatcher], waiting for any prior capture job to finish
     * calling [AudioSource.release] before opening a new [AudioSource].
     */
    fun start(
        scope: CoroutineScope,
        onReady: (sampleRate: Int) -> Unit = {},
        onPcm: (pcmLe16: ByteArray, sampleRate: Int) -> Unit,
        onError: (String) -> Unit,
    ): Job? {
        if (!hasRecordPermission()) {
            onError("Microphone permission required (enable in lmk Settings)")
            return null
        }

        val previousJob: Job?
        val previousSource: AudioSource?
        val myGen: Long
        val job: Job

        synchronized(stateLock) {
            myGen = ++generation
            running.set(true)
            previousSource = activeSource
            activeSource = null
            previousJob = lastJob

            job = scope.launch(ioDispatcher, start = CoroutineStart.LAZY) {
                // Ensure the previous AudioRecord has fully released before opening a new one.
                previousJob?.join()

                val stillCurrent = synchronized(stateLock) { generation == myGen && running.get() }
                if (!stillCurrent || !isActive) return@launch

                val source = runCatching { sourceFactory.open() }.getOrNull()
                if (source == null) {
                    synchronized(stateLock) {
                        if (generation == myGen) running.set(false)
                    }
                    onError("Could not initialize microphone")
                    return@launch
                }

                val canStart = synchronized(stateLock) {
                    if (generation == myGen && running.get() && isActive) {
                        activeSource = source
                        true
                    } else {
                        false
                    }
                }
                if (!canStart) {
                    val _ = runCatching { source.release() }
                    return@launch
                }

                try {
                    source.startRecording()
                } catch (t: Throwable) {
                    synchronized(stateLock) {
                        if (activeSource === source) activeSource = null
                        if (generation == myGen) running.set(false)
                    }
                    val _ = runCatching { source.release() }
                    onError("Microphone unavailable: ${t.message ?: "start failed"}")
                    return@launch
                }

                val chosenRate = source.sampleRate
                try {
                    onReady(chosenRate)
                    val chunkBytes = ((chosenRate / 20).coerceAtLeast(320)) * 2 // 50 ms of LE16 mono PCM
                    val buf = ByteArray(chunkBytes)

                    while (isActive && synchronized(stateLock) { generation == myGen && running.get() }) {
                        val read = source.read(buf, 0, buf.size)
                        if (read > 0) {
                            val evenBytes = read and 1.inv()
                            if (evenBytes > 0) {
                                val chunk = if (evenBytes == buf.size) buf else buf.copyOf(evenBytes)
                                onPcm(chunk, chosenRate)
                            }
                        } else if (read < 0) {
                            val active = synchronized(stateLock) { generation == myGen && running.get() }
                            if (active) {
                                onError("Audio read error ($read)")
                            }
                            break
                        }
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (t: Throwable) {
                    val active = synchronized(stateLock) { generation == myGen && running.get() }
                    if (active) {
                        onError("Audio capture interrupted: ${t.message ?: "error"}")
                    }
                } finally {
                    synchronized(stateLock) {
                        if (activeSource === source) activeSource = null
                        if (generation == myGen) running.set(false)
                    }
                    val _ = runCatching { source.stopRecording() }
                    val _ = runCatching { source.release() }
                }
            }
            lastJob = job
        }

        if (previousSource != null) {
            val _ = runCatching { previousSource.stopRecording() }
        }
        previousJob?.cancel()
        job.start()
        return job
    }

    /**
     * Requests capture stop and returns the active reader/release [Job] (retained internally so a
     * subsequent [start] joins it before acquiring the microphone again).
     */
    fun stop(): Job? {
        val prevJob: Job?
        val prevSource: AudioSource?
        synchronized(stateLock) {
            generation++
            running.set(false)
            prevSource = activeSource
            activeSource = null
            prevJob = lastJob
        }
        if (prevSource != null) {
            val _ = runCatching { prevSource.stopRecording() }
        }
        prevJob?.cancel()
        return prevJob
    }
}
