package dev.lmk.ime.core

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class AudioCaptureTest {

    @Test
    fun rapidStopThenStartAlwaysCompletesReleaseBeforeNextOpen() = runBlocking {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val openCount = AtomicInteger(0)
        val liveOpen = AtomicInteger(0)
        val maxConcurrentOpen = AtomicInteger(0)
        val firstReadingStarted = CountDownLatch(1)
        val secondReady = CountDownLatch(1)

        val factory = AudioSourceFactory {
            val id = openCount.incrementAndGet()
            val nowLive = liveOpen.incrementAndGet()
            maxConcurrentOpen.accumulateAndGet(nowLive, ::maxOf)
            events.add("open#$id")

            val stopped = AtomicBoolean(false)
            object : AudioSource {
                override val sampleRate: Int = 16_000

                override fun startRecording() {
                    events.add("start#$id")
                }

                override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                    if (id == 1) firstReadingStarted.countDown()
                    // Block lightly until stopped so reader loop stays active until stop().
                    while (!stopped.get()) {
                        try {
                            Thread.sleep(5L)
                        } catch (_: InterruptedException) {
                            break
                        }
                    }
                    return 0
                }

                override fun stopRecording() {
                    if (stopped.compareAndSet(false, true)) {
                        events.add("stop#$id")
                    }
                }

                override fun release() {
                    events.add("release_begin#$id")
                    if (id == 1) {
                        // Simulate slow Android AudioRecord.release() teardown.
                        Thread.sleep(80L)
                    }
                    liveOpen.decrementAndGet()
                    events.add("release_end#$id")
                }
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val capture = AudioCapture(
                hasPermissionCheck = { true },
                sourceFactory = factory,
                ioDispatcher = Dispatchers.IO,
            )

            capture.start(
                scope = scope,
                onReady = { events.add("ready#1") },
                onPcm = { _, _ -> },
                onError = { events.add("error#1:$it") },
            )
            assertTrue("First capture never started reading", firstReadingStarted.await(3, TimeUnit.SECONDS))

            // Rapid stop() -> start() while source #1's release() takes 80 ms.
            capture.stop()
            val secondJob = capture.start(
                scope = scope,
                onReady = {
                    events.add("ready#2")
                    secondReady.countDown()
                },
                onPcm = { _, _ -> },
                onError = { events.add("error#2:$it") },
            )

            assertTrue("Second capture never became ready", secondReady.await(3, TimeUnit.SECONDS))
            capture.stop()?.join()
            secondJob?.join()

            assertEquals("Two AudioSources must never be open simultaneously", 1, maxConcurrentOpen.get())
            assertEquals("All opened AudioSources must be released", 0, liveOpen.get())

            val release1End = events.indexOf("release_end#1")
            val open2 = events.indexOf("open#2")
            assertTrue("Expected release_end#1 in $events", release1End >= 0)
            assertTrue("Expected open#2 in $events", open2 >= 0)
            assertTrue(
                "release_end#1 ($release1End) must strictly precede open#2 ($open2): $events",
                release1End < open2,
            )
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun onReadyExceptionStillReleasesAudioSourceAndAllowsRestart() = runBlocking {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val openCount = AtomicInteger(0)
        val liveOpen = AtomicInteger(0)
        val readyCalled = CountDownLatch(1)
        val errorReported = CountDownLatch(1)
        val secondReady = CountDownLatch(1)

        val factory = AudioSourceFactory {
            val id = openCount.incrementAndGet()
            liveOpen.incrementAndGet()
            events.add("open#$id")
            val stopped = AtomicBoolean(false)
            object : AudioSource {
                override val sampleRate: Int = 16_000

                override fun startRecording() {
                    events.add("start#$id")
                }

                override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                    while (!stopped.get()) {
                        try {
                            Thread.sleep(5L)
                        } catch (_: InterruptedException) {
                            break
                        }
                    }
                    return 0
                }

                override fun stopRecording() {
                    if (stopped.compareAndSet(false, true)) {
                        events.add("stop#$id")
                    }
                }

                override fun release() {
                    liveOpen.decrementAndGet()
                    events.add("release#$id")
                }
            }
        }

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        try {
            val capture = AudioCapture(
                hasPermissionCheck = { true },
                sourceFactory = factory,
                ioDispatcher = Dispatchers.IO,
            )

            val job1 = capture.start(
                scope = scope,
                onReady = {
                    events.add("ready_throw#1")
                    readyCalled.countDown()
                    throw IllegalStateException("simulated session closed")
                },
                onPcm = { _, _ -> },
                onError = {
                    events.add("error#1:$it")
                    errorReported.countDown()
                },
            )
            assertTrue("onReady was never called", readyCalled.await(3, TimeUnit.SECONDS))
            assertTrue("onError was never reported after onReady threw", errorReported.await(3, TimeUnit.SECONDS))
            job1?.join()

            assertEquals("Failed onReady must release AudioSource cleanly", 0, liveOpen.get())
            assertTrue("Expected stop#1 in $events", events.contains("stop#1"))
            assertTrue("Expected release#1 in $events", events.contains("release#1"))

            val job2 = capture.start(
                scope = scope,
                onReady = {
                    events.add("ready#2")
                    secondReady.countDown()
                },
                onPcm = { _, _ -> },
                onError = { events.add("error#2:$it") },
            )
            assertTrue("Subsequent start must recover after onReady failure", secondReady.await(3, TimeUnit.SECONDS))
            capture.stop()?.join()
            job2?.join()
            assertEquals("All AudioSources must be released on teardown", 0, liveOpen.get())
        } finally {
            scope.cancel()
        }
    }
}
