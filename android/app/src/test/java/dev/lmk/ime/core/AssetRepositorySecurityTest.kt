package dev.lmk.ime.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files

class AssetRepositorySecurityTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun validateModelIdAcceptsValidIdsAndRejectsTraversalAndSeparators() {
        assertEquals("qwen3-asr-0.6b", AssetRepository.validateModelId("qwen3-asr-0.6b"))
        assertEquals("tiny-en-10m", AssetRepository.validateModelId("tiny-en-10m"))
        assertEquals("model_v1.2-rc1", AssetRepository.validateModelId("model_v1.2-rc1"))

        val invalid = listOf(
            "",
            ".",
            "..",
            "../escape",
            "foo/bar",
            "foo\\bar",
            "/etc/passwd",
            "a..b",
            "-leadingdash",
            ".leadingdot",
            "a".repeat(65),
            "bad space",
        )
        for (id in invalid) {
            val failed = runCatching { AssetRepository.validateModelId(id) }.isFailure
            assertTrue("Expected validateModelId to reject '$id'", failed)
        }
    }

    @Test
    fun resolveContainedChildRejectsTraversalAbsolutePathsAndSymlinkEscapes() {
        val root = tempFolder.newFolder("models")
        val outside = tempFolder.newFile("secret.bin").apply { writeText("secret") }
        val inside = File(root, "ok.bin").apply { writeText("ok") }
        val symlinkEscape = File(root, "escape.bin")
        Files.createSymbolicLink(symlinkEscape.toPath(), outside.toPath())

        assertEquals(inside.canonicalFile, AssetRepository.resolveContainedChild(root, "ok.bin"))

        val badPaths = listOf("", "../secret.bin", "sub/../../secret.bin", outside.absolutePath, "/etc/passwd", "escape.bin", "a\\b")
        for (p in badPaths) {
            val failed = runCatching { AssetRepository.resolveContainedChild(root, p) }.isFailure
            assertTrue("Expected resolveContainedChild to reject '$p'", failed)
        }
    }

    @Test
    fun inspectModelDirectoryRejectsManifestTraversalAndEscapingSymlinks() {
        val outside = tempFolder.newFile("outside.bin").apply { writeText("outside-data") }

        fun makeDir(name: String, filesMap: Map<String, ModelManifestFile>, createDefaults: Boolean = true): File {
            val dir = tempFolder.newFolder(name)
            if (createDefaults) {
                File(dir, "model.lmq4").writeText("weights")
                File(dir, "tokenizer.bin").writeText("tok")
                File(dir, "vocab_map.json").writeText("{}")
                File(dir, "audio.lmq4").writeText("audio")
            }
            val manifest = ModelManifest(modelId = "tiny-en-10m", files = filesMap)
            File(dir, "manifest.json").writeText(AppJson.encodeToString(ModelManifest.serializer(), manifest))
            return dir
        }

        // Valid baseline passes
        val goodDir = makeDir(
            "good",
            mapOf(
                "model" to ModelManifestFile("model.lmq4"),
                "tokenizer" to ModelManifestFile("tokenizer.bin"),
                "vocab_map" to ModelManifestFile("vocab_map.json"),
                "audio" to ModelManifestFile("audio.lmq4"),
            ),
        )
        assertNotNull(AssetRepository.inspectModelDirectory("tiny-en-10m", goodDir, "App"))

        // Invalid modelId rejected
        assertNull(AssetRepository.inspectModelDirectory("../evil", goodDir, "App"))

        // Traversal in model path rejected
        val badModel = makeDir(
            "bad_model",
            mapOf(
                "model" to ModelManifestFile("../outside.bin"),
                "tokenizer" to ModelManifestFile("tokenizer.bin"),
            ),
        )
        assertNull(AssetRepository.inspectModelDirectory("tiny-en-10m", badModel, "App"))

        // Absolute tokenizer path rejected
        val badTok = makeDir(
            "bad_tok",
            mapOf(
                "model" to ModelManifestFile("model.lmq4"),
                "tokenizer" to ModelManifestFile(outside.absolutePath),
            ),
        )
        assertNull(AssetRepository.inspectModelDirectory("tiny-en-10m", badTok, "App"))

        // Symlink escape in vocab_map rejected
        val badVmap = makeDir(
            "bad_vmap",
            mapOf(
                "model" to ModelManifestFile("model.lmq4"),
                "tokenizer" to ModelManifestFile("tokenizer.bin"),
                "vocab_map" to ModelManifestFile("link_vmap.json"),
            ),
        )
        Files.createSymbolicLink(File(badVmap, "link_vmap.json").toPath(), outside.toPath())
        assertNull(AssetRepository.inspectModelDirectory("tiny-en-10m", badVmap, "App"))

        // Symlink escape in audio rejected
        val badAudio = makeDir(
            "bad_audio",
            mapOf(
                "model" to ModelManifestFile("model.lmq4"),
                "tokenizer" to ModelManifestFile("tokenizer.bin"),
                "audio" to ModelManifestFile("link_audio.lmq4"),
            ),
        )
        Files.createSymbolicLink(File(badAudio, "link_audio.lmq4").toPath(), outside.toPath())
        assertNull(AssetRepository.inspectModelDirectory("tiny-en-10m", badAudio, "App"))
    }

    @Test
    fun deleteModelUnderRejectsInvalidIdAndSymlinkEscapeWithoutTouchingOutsideFiles() {
        val modelsRoot = tempFolder.newFolder("models_root")
        val externalDir = tempFolder.newFolder("external_precious")
        val preciousFile = File(externalDir, "keep.txt").apply { writeText("do-not-delete") }

        val symlinkModel = File(modelsRoot, "symlink-model")
        Files.createSymbolicLink(symlinkModel.toPath(), externalDir.toPath())

        // Invalid traversal ID must throw and not delete anything
        assertTrue(runCatching { AssetRepository.deleteModelUnder(modelsRoot, "../external_precious") }.isFailure)
        assertTrue(preciousFile.isFile)

        // Symlinked model directory pointing outside root must throw and leave outside intact
        assertTrue(runCatching { AssetRepository.deleteModelUnder(modelsRoot, "symlink-model") }.isFailure)
        assertTrue(preciousFile.isFile)

        // Normal contained model directory deletes cleanly
        val realModel = File(modelsRoot, "tiny-ro-10m").apply {
            mkdirs()
            File(this, "model.lmq4").writeText("abc")
        }
        assertTrue(AssetRepository.deleteModelUnder(modelsRoot, "tiny-ro-10m"))
        assertFalse(realModel.exists())
    }

    @Test
    fun importSideloadedCopiesValidLanguageFilesOnlyAndSkipsUnchanged() {
        val src = tempFolder.newFolder("external", "lexicon")
        val dest = tempFolder.newFolder("internal", "lexicon")
        File(src, "ro.tsv.gz").writeBytes(byteArrayOf(1, 2, 3))
        File(src, "fr.tsv.gz").writeBytes(byteArrayOf(4, 5))
        File(src, "evil.tsv.gz").writeBytes(byteArrayOf(9))
        File(src, "not-a-code.tsv.gz").writeBytes(byteArrayOf(7))
        File(src, "es.json").writeBytes(byteArrayOf(8))
        File(src, "de.tsv.gz").writeBytes(ByteArray(0))

        val first = AssetRepository.importSideloaded(src, dest, ".tsv.gz")
        assertEquals(listOf("fr", "ro"), first)
        assertFalse(File(dest, "evil.tsv.gz").exists())
        assertTrue(File(dest, "ro.tsv.gz").readBytes().contentEquals(byteArrayOf(1, 2, 3)))
        assertFalse(File(dest, "not-a-code.tsv.gz").exists())
        assertFalse(File(dest, "es.json").exists())
        assertFalse(File(dest, "de.tsv.gz").exists())

        // unchanged files are not copied again; a changed one is
        assertEquals(emptyList<String>(), AssetRepository.importSideloaded(src, dest, ".tsv.gz"))
        File(src, "ro.tsv.gz").writeBytes(byteArrayOf(1, 2, 3, 4))
        assertEquals(listOf("ro"), AssetRepository.importSideloaded(src, dest, ".tsv.gz"))
        assertTrue(File(dest, "ro.tsv.gz").readBytes().contentEquals(byteArrayOf(1, 2, 3, 4)))
        // a missing source directory is not an error
        assertEquals(emptyList<String>(), AssetRepository.importSideloaded(File(src, "nope"), dest, ".tsv.gz"))
    }
}
