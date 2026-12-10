package dev.lmk.ime.core

import android.content.Context
import android.os.Environment
import android.util.Log
import androidx.compose.runtime.Immutable
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * JSON codec reserved strictly for app-side persistence (DataStore settings, HTTP package
 * `manifest.json`, bundled lexicon/emoji manifests). The Rust <-> Kotlin IME boundary uses
 * zero JSON (typed UniFFI bindings only).
 */
internal val AppJson: Json = Json {
    ignoreUnknownKeys = true
    encodeDefaults = true
}

@Serializable
data class LexiconManifestEntry(
    val entries: Int = 0,
    @SerialName("total_count") val totalCount: Long = 0L,
    val sha256: String? = null,
)

@Serializable
data class EmojiKeywordsManifest(
    val languages: Map<String, EmojiKeywordLangEntry> = emptyMap(),
)

@Serializable
data class EmojiKeywordLangEntry(
    val entries: Int = 0,
    val sha256: String? = null,
)

@Immutable
data class InstalledModelInfo(
    val modelId: String,
    val dir: File,
    val storageLabel: String,
    val modelBytes: Long,
    val totalBytes: Long,
    val hasAudioEncoder: Boolean,
    val audioBytes: Long,
    val keepLanguages: List<String>,
    val isBundled: Boolean = false,
    val isTiny: Boolean = false,
)

/**
 * Manages bundled assets (layout, languages, emoji catalog, English lexicon & keywords,
 * and optionally bundled `tiny-en-10m`) and discovers installed models across bundled storage,
 * app-internal storage (`filesDir/models/`), and app-specific external storage
 * (`getExternalFilesDir(null)/models/`, enabling rootless `adb push` on GrapheneOS / Pixel devices).
 */
class AssetRepository(private val context: Context) {

    val bundledModelsDir: File = File(context.filesDir, "bundled_models")
    val internalModelsDir: File = File(context.filesDir, "models")
    val externalModelsDir: File? = context.getExternalFilesDir(null)?.let { File(it, "models") }
    val lexiconsDir: File = File(context.filesDir, "lexicon")
    val emojiKeywordsDir: File = File(context.filesDir, "emoji_keywords")

    fun readLayoutJson(): String = readAssetText("layout.json")
    fun readLanguagesJson(): String = readAssetText("languages.json")
    fun readEmojiCatalogJson(): String = readAssetText("emoji/catalog.json")

    fun readLexiconManifest(): Map<String, LexiconManifestEntry> = try {
        val raw = readAssetText("lexicon/manifest.json")
        AppJson.decodeFromString(
            MapSerializer(String.serializer(), LexiconManifestEntry.serializer()),
            raw,
        )
    } catch (e: Exception) {
        val _ = Log.w(TAG, "Failed to read lexicon manifest", e)
        emptyMap()
    }

    fun readEmojiKeywordsManifest(): Map<String, EmojiKeywordLangEntry> = try {
        val raw = readAssetText("emoji/keywords/manifest.json")
        AppJson.decodeFromString(EmojiKeywordsManifest.serializer(), raw).languages
    } catch (e: Exception) {
        val _ = Log.w(TAG, "Failed to read emoji keywords manifest", e)
        emptyMap()
    }

    fun readLanguageCatalog(): List<LanguageCatalogEntry> = try {
        val raw = readLanguagesJson()
        val wrapper = AppJson.decodeFromString(LanguagesFileWrapper.serializer(), raw)
        wrapper.languages.map {
            LanguageCatalogEntry(
                code = it.code,
                name = it.name,
                native = it.native,
                short = it.short,
                hasLexicon = it.lexicon,
            )
        }
    } catch (e: Exception) {
        val _ = Log.w(TAG, "Failed to read language catalog", e)
        emptyList()
    }

    /**
     * Ensures bundled English lexicon, emoji keywords, and any APK-bundled tiny model
     * (`tiny-en-10m`) exist in writable directories where Rust can read bundled and downloaded
     * assets uniformly.
     */
    suspend fun ensureBundledAssetsExtracted() = withContext(Dispatchers.IO) {
        lexiconsDir.mkdirs()
        emojiKeywordsDir.mkdirs()
        bundledModelsDir.mkdirs()
        internalModelsDir.mkdirs()
        externalModelsDir?.mkdirs()

        extractAssetIfMissing("lexicon/en.tsv.gz.bin", File(lexiconsDir, "en.tsv.gz"))
        extractAssetIfMissing("emoji/keywords/en.json", File(emojiKeywordsDir, "en.json"))
        extractBundledTinyModelIfPresent("en")
        importSideloadedLanguageAssets()
    }

    /**
     * Lexicons and emoji keyword tables pushed with adb (`install.sh --push-tiny`) land in the
     * app-specific external directory (`/sdcard/Android/data/dev.lmk.ime/files/{lexicon,emoji_keywords}`),
     * the only app directory adb can write on a release build. They are copied into the internal
     * directories Rust reads from, so a sideloaded language works like a downloaded one.
     */
    private fun importSideloadedLanguageAssets() {
        val external = context.getExternalFilesDir(null) ?: return
        importSideloaded(File(external, "lexicon"), lexiconsDir, ".tsv.gz")
        importSideloaded(File(external, "emoji_keywords"), emojiKeywordsDir, ".json")
    }

    private fun extractBundledTinyModelIfPresent(lang: String) {
        val modelId = tinyModelId(lang)
        val assetPrefix = "models/$modelId"
        val assetManifest = runCatching { readAssetText("$assetPrefix/manifest.json") }.getOrNull() ?: return
        val destDir = File(bundledModelsDir, modelId)
        val destManifest = File(destDir, "manifest.json")
        if (destManifest.isFile && runCatching { destManifest.readText() == assetManifest }.getOrDefault(false)) {
            if (File(destDir, "model.lmq4").isFile &&
                File(destDir, "tokenizer.bin").isFile &&
                File(destDir, "vocab_map.json").isFile
            ) {
                return
            }
        }
        destDir.mkdirs()
        extractAssetAlways("$assetPrefix/model.lmq4", File(destDir, "model.lmq4"))
        extractAssetAlways("$assetPrefix/tokenizer.dat", File(destDir, "tokenizer.bin"))
        extractAssetAlways("$assetPrefix/vocab_map.json", File(destDir, "vocab_map.json"))
        // Write manifest.json last so incomplete extractions are never detected as ready.
        extractAssetAlways("$assetPrefix/manifest.json", destManifest)
    }

    private fun extractAssetIfMissing(assetPath: String, destFile: File) {
        if (destFile.isFile && destFile.length() > 0L) return
        extractAssetAlways(assetPath, destFile)
    }

    private fun extractAssetAlways(assetPath: String, destFile: File) {
        destFile.parentFile?.mkdirs()
        val tmp = File(destFile.parentFile, "${destFile.name}.tmp")
        context.assets.open(assetPath).use { input ->
            tmp.outputStream().use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        atomicReplace(tmp, destFile)
    }

    fun installedLexiconCodes(): Set<String> =
        lexiconsDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".tsv.gz") && it.length() > 0L }
            ?.map { it.name.removeSuffix(".tsv.gz") }
            ?.toSet()
            ?: emptySet()

    fun installedEmojiKeywordCodes(): Set<String> =
        emojiKeywordsDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".json") && it.length() > 0L }
            ?.map { it.name.removeSuffix(".json") }
            ?.toSet()
            ?: emptySet()

    fun bundledModelDir(modelId: String): File =
        resolveContainedChild(bundledModelsDir, validateModelId(modelId))

    fun internalModelDir(modelId: String): File =
        resolveContainedChild(internalModelsDir, validateModelId(modelId))

    fun externalModelDir(modelId: String): File? {
        val valid = validateModelId(modelId)
        return externalModelsDir?.let { resolveContainedChild(it, valid) }
    }

    fun resolveTinyModel(lang: String): InstalledModelInfo? =
        resolveModelPackage(tinyModelId(lang))

    /**
     * Returns all installed per-language tiny models (`lang -> info`) among [TINY_MODEL_LANGUAGES],
     * combining APK-bundled, internal downloaded, and external `adb push` installs.
     */
    fun resolveInstalledTinyModels(): Map<String, InstalledModelInfo> = buildMap {
        for (lang in TINY_MODEL_LANGUAGES) {
            resolveTinyModel(lang)?.let { put(lang, it) }
        }
    }

    /**
     * Locates a valid installed model directory for [modelId], scanning internal storage
     * (`filesDir/models/<id>`), external storage (`/sdcard/Android/data/dev.lmk.ime/files/models/<id>`),
     * and APK-bundled extracted storage (`filesDir/bundled_models/<id>`).
     * User-installed copies (internal/external) take precedence over bundled copies; when both
     * internal and external exist, prefers the one with the newer `manifest.json`.
     */
    fun resolveModelPackage(modelId: String): InstalledModelInfo? {
        if (runCatching { validateModelId(modelId) }.isFailure) return null
        val userCandidates = buildList {
            runCatching { internalModelDir(modelId) }.getOrNull()?.let { internal ->
                inspectModelDirectory(modelId, internal, "App storage", isBundled = false)?.let { add(it) }
            }
            runCatching { externalModelDir(modelId) }.getOrNull()?.let { ext ->
                inspectModelDirectory(modelId, ext, "External (adb push)", isBundled = false)?.let { add(it) }
            }
        }
        if (userCandidates.isNotEmpty()) {
            return userCandidates.maxByOrNull { File(it.dir, "manifest.json").lastModified() }
        }
        val bundled = runCatching { bundledModelDir(modelId) }.getOrNull() ?: return null
        return inspectModelDirectory(modelId, bundled, "Bundled in APK", isBundled = true)
    }

    fun deleteModel(modelId: String): Boolean {
        validateModelId(modelId)
        var deleted = deleteModelUnder(internalModelsDir, modelId)
        externalModelsDir?.let { extRoot ->
            deleted = deleteModelUnder(extRoot, modelId) || deleted
        }
        return deleted
    }

    fun adbPushPathHint(modelId: String): String {
        val baseDir = externalModelsDir?.absolutePath
            ?: "${Environment.getExternalStorageDirectory().path}/Android/data/${context.packageName}/files/models"
        return "$baseDir/$modelId/"
    }

    private fun readAssetText(path: String): String =
        context.assets.open(path).bufferedReader(Charsets.UTF_8).use { it.readText() }

    companion object {
        private const val TAG = "AssetRepository"

        /** Languages with trained `tiny-<lang>-10m` distilled models (primary order). */
        val TINY_MODEL_LANGUAGES: List<String> = listOf("en", "es", "fr", "de", "pt", "it", "ro")

        private val MODEL_ID_REGEX = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
        private val LANG_CODE_REGEX = Regex("^[a-z]{2,3}$")

        fun validateModelId(modelId: String): String {
            require(MODEL_ID_REGEX.matches(modelId) && !modelId.contains("..")) {
                "Invalid modelId: '$modelId'"
            }
            return modelId
        }

        /**
         * Copies `<code><suffix>` files from [srcDir] into [destDir] when missing there or different
         * in size; names that are not a valid language code are ignored. Returns the codes copied.
         */
        fun importSideloaded(srcDir: File, destDir: File, suffix: String): List<String> {
            val files = srcDir.listFiles() ?: return emptyList()
            val copied = mutableListOf<String>()
            for (src in files.sortedBy { it.name }) {
                if (!src.isFile || src.length() == 0L || !src.name.endsWith(suffix)) continue
                val code = src.name.removeSuffix(suffix)
                if (runCatching { validateLanguageCode(code) }.isFailure) continue
                val dest = resolveContainedChild(destDir, src.name)
                if (dest.isFile && dest.length() == src.length()) continue
                destDir.mkdirs()
                val tmp = File(destDir, "${src.name}.tmp")
                src.copyTo(tmp, overwrite = true)
                atomicReplace(tmp, dest)
                copied += code
            }
            return copied
        }

        fun validateLanguageCode(code: String): String {
            require(LANG_CODE_REGEX.matches(code)) {
                "Invalid language code: '$code'"
            }
            return code
        }

        internal fun atomicReplace(tmp: File, dest: File) {
            try {
                Files.move(tmp.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmp.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        }

        fun resolveContainedChild(parent: File, relativePath: String): File {
            require(
                relativePath.isNotEmpty() &&
                    !File(relativePath).isAbsolute &&
                    !relativePath.contains('\u0000') &&
                    !relativePath.contains('\\'),
            ) {
                "Unsafe path: '$relativePath'"
            }
            val canonicalParent = parent.canonicalFile
            val child = File(canonicalParent, relativePath).canonicalFile
            val parentPrefix = canonicalParent.path.trimEnd(File.separatorChar) + File.separatorChar
            require(child.path.startsWith(parentPrefix)) {
                "Path escapes root directory: '$relativePath'"
            }
            return child
        }

        fun inspectModelDirectory(
            modelId: String,
            dir: File,
            storageLabel: String,
            isBundled: Boolean = false,
        ): InstalledModelInfo? {
            if (runCatching { validateModelId(modelId) }.isFailure) return null
            if (!dir.isDirectory) return null
            val manifestFile = runCatching { resolveContainedChild(dir, "manifest.json") }.getOrNull() ?: return null
            if (!manifestFile.isFile) return null
            val manifest = runCatching {
                AppJson.decodeFromString(ModelManifest.serializer(), manifestFile.readText())
            }.getOrNull() ?: return null

            val modelPath = manifest.files["model"]?.path ?: "model.lmq4"
            val tokPath = manifest.files["tokenizer"]?.path ?: "tokenizer.bin"
            val modelFile = runCatching { resolveContainedChild(dir, modelPath) }.getOrNull() ?: return null
            val tokFile = runCatching { resolveContainedChild(dir, tokPath) }.getOrNull() ?: return null
            if (!modelFile.isFile || modelFile.length() == 0L || !tokFile.isFile || tokFile.length() == 0L) {
                return null
            }

            val vocabMapSpec = manifest.files["vocab_map"]
            val isTiny = vocabMapSpec != null || File(dir, "vocab_map.json").isFile
            if (vocabMapSpec != null) {
                val vmFile = runCatching { resolveContainedChild(dir, vocabMapSpec.path) }.getOrNull() ?: return null
                if (!vmFile.isFile || vmFile.length() == 0L) {
                    return null
                }
            }

            val audioSpec = manifest.files["audio"]
            val audioFile = if (audioSpec != null) {
                runCatching { resolveContainedChild(dir, audioSpec.path) }.getOrNull() ?: return null
            } else {
                runCatching { resolveContainedChild(dir, "audio.lmq4") }.getOrNull()
            }
            val audioBytes = if (audioFile != null && audioFile.isFile && audioFile.length() > 0L) {
                audioFile.length()
            } else {
                0L
            }
            val hasAudio = audioBytes > 0L

            val keepDir = runCatching { resolveContainedChild(dir, "keep") }.getOrNull()
            val keepLangs = keepDir?.listFiles()
                ?.filter { f ->
                    f.isFile && f.name.endsWith(".bin") &&
                        runCatching { resolveContainedChild(dir, "keep/${f.name}") }.isSuccess
                }
                ?.map { it.name.removeSuffix(".bin") }
                ?.filter { it != "always" }
                ?.sorted()
                ?: emptyList()

            val totalBytes = dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }

            return InstalledModelInfo(
                modelId = manifest.modelId.ifBlank { modelId },
                dir = dir,
                storageLabel = storageLabel,
                modelBytes = modelFile.length(),
                totalBytes = totalBytes,
                hasAudioEncoder = hasAudio,
                audioBytes = audioBytes,
                keepLanguages = keepLangs,
                isBundled = isBundled,
                isTiny = isTiny,
            )
        }

        internal fun deleteModelUnder(root: File, modelId: String): Boolean {
            val validId = validateModelId(modelId)
            val rawTarget = File(root, validId)
            if (Files.isSymbolicLink(rawTarget.toPath())) {
                throw IllegalArgumentException("Refusing to delete symlinked model directory: '$modelId'")
            }
            val target = resolveContainedChild(root, validId)
            if (!target.exists()) return false
            return deleteRecursivelyNoFollow(target)
        }

        private fun deleteRecursivelyNoFollow(file: File): Boolean {
            val path = file.toPath()
            if (Files.isSymbolicLink(path)) {
                return file.delete()
            }
            if (file.isDirectory) {
                file.listFiles()?.forEach { child ->
                    deleteRecursivelyNoFollow(child)
                }
            }
            return file.delete()
        }

        fun tinyModelId(lang: String): String {
            val norm = validateLanguageCode(lang.trim().lowercase())
            return "tiny-$norm-10m"
        }
    }
}

internal fun resolveActiveModelSource(assets: AssetRepository, settings: LmkSettings): ModelSource =
    when (settings.engineTier) {
        EngineTier.TINY -> {
            val tinyDirs = assets.resolveInstalledTinyModels().mapValues { it.value.dir.absolutePath }
            val dictationDir = assets.resolveModelPackage(settings.modelId)
                ?.takeIf { it.hasAudioEncoder }
                ?.dir
                ?.absolutePath
            if (tinyDirs.isNotEmpty()) {
                ModelSource.TinyFamily(langDirs = tinyDirs, dictationDir = dictationDir)
            } else {
                val fallbackLarge = assets.resolveModelPackage(settings.modelId)
                if (fallbackLarge != null) {
                    ModelSource.PackageDir(fallbackLarge.dir.absolutePath)
                } else {
                    ModelSource.LexiconOnly
                }
            }
        }

        EngineTier.LARGE -> {
            val installed = assets.resolveModelPackage(settings.modelId)
            if (installed != null) ModelSource.PackageDir(installed.dir.absolutePath) else ModelSource.LexiconOnly
        }
    }

@Serializable
private data class LanguagesFileWrapper(
    val languages: List<LanguageFileItem> = emptyList(),
)

@Serializable
private data class LanguageFileItem(
    val code: String,
    val name: String,
    val native: String,
    val short: String,
    val lexicon: Boolean = false,
)
