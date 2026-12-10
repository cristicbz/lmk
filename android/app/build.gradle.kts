import org.gradle.api.DefaultTask
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputDirectory
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.ReturnValueCheckerMode
import javax.inject.Inject

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

abstract class SyncLmkBundledAssetsTask : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val sharedDir: DirectoryProperty

    @get:Input
    abstract val bundleTinyEn: Property<Boolean>

    @get:InputDirectory
    @get:Optional
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val tinyEnDir: DirectoryProperty

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val legalFiles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun sync() {
        val src = sharedDir.get().asFile
        val dst = outputDir.get().asFile
        dst.deleteRecursively()
        dst.mkdirs()

        val files = listOf(
            "layout.json" to "layout.json",
            "languages.json" to "languages.json",
            "lexicon/manifest.json" to "lexicon/manifest.json",
            // Append .bin so AAPT2 does not auto-gunzip and rename .gz assets.
            "lexicon/en.tsv.gz" to "lexicon/en.tsv.gz.bin",
            "emoji/catalog.json" to "emoji/catalog.json",
            "emoji/keywords/manifest.json" to "emoji/keywords/manifest.json",
            "emoji/keywords/en.json" to "emoji/keywords/en.json",
        )
        for ((srcRel, dstRel) in files) {
            val from = src.resolve(srcRel)
            require(from.isFile) { "Missing required shared asset: ${from.absolutePath}" }
            val to = dst.resolve(dstRel)
            to.parentFile?.mkdirs()
            from.copyTo(to, overwrite = true)
        }

        val licensesDir = dst.resolve("licenses")
        licensesDir.mkdirs()
        for (legal in legalFiles.files) {
            require(legal.isFile) { "Missing required license file: ${legal.absolutePath}" }
            legal.copyTo(licensesDir.resolve(legal.name), overwrite = true)
        }
        val sharedLegalFiles = listOf(
            "emoji/keywords/LICENSE" to "LICENSE-UNICODE",
            "lexicon/CREDITS.md" to "LEXICON-CREDITS.md",
            "emoji/CREDITS.md" to "EMOJI-CREDITS.md",
            "emoji/keywords/CREDITS.md" to "EMOJI-KEYWORDS-CREDITS.md",
        )
        for ((srcRel, dstName) in sharedLegalFiles) {
            val from = src.resolve(srcRel)
            require(from.isFile) { "Missing required shared legal file: ${from.absolutePath}" }
            from.copyTo(licensesDir.resolve(dstName), overwrite = true)
        }

        if (bundleTinyEn.get() && tinyEnDir.isPresent) {
            val tinySrc = tinyEnDir.get().asFile
            val tinyFiles = listOf(
                "manifest.json" to "models/tiny-en-10m/manifest.json",
                "model.lmq4" to "models/tiny-en-10m/model.lmq4",
                // Store as .dat (not .bin) so APK Deflate compresses the 2.5 MB tokenizer (~60% smaller).
                "tokenizer.bin" to "models/tiny-en-10m/tokenizer.dat",
                "vocab_map.json" to "models/tiny-en-10m/vocab_map.json",
            )
            for ((srcRel, dstRel) in tinyFiles) {
                val from = tinySrc.resolve(srcRel)
                require(from.isFile) { "Missing required tiny-en-10m file: ${from.absolutePath}" }
                val to = dst.resolve(dstRel)
                to.parentFile?.mkdirs()
                from.copyTo(to, overwrite = true)
            }
        }
    }
}

abstract class GenerateUniffiBindingsTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val libraryFile: RegularFileProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val configFile: RegularFileProperty

    @get:Internal
    abstract val coreDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun generate() {
        val lib = libraryFile.get().asFile
        require(lib.isFile) {
            "Missing native library for UniFFI codegen: ${lib.absolutePath}. " +
                "Run android/scripts/build-native.sh first."
        }
        val cfg = configFile.get().asFile
        val out = outputDir.get().asFile
        val workDir = coreDir.get().asFile

        out.deleteRecursively()
        out.mkdirs()

        val prebuiltRelease = workDir.resolve("target/release/uniffi-bindgen")
        val prebuiltDebug = workDir.resolve("target/debug/uniffi-bindgen")
        val args = listOf(
            "generate",
            lib.absolutePath,
            "--language", "kotlin",
            "--no-format",
            "--config", cfg.absolutePath,
            "--out-dir", out.absolutePath,
        )

        execOperations.exec {
            workingDir = workDir
            when {
                prebuiltRelease.isFile && prebuiltRelease.canExecute() -> {
                    commandLine(listOf(prebuiltRelease.absolutePath) + args)
                }
                prebuiltDebug.isFile && prebuiltDebug.canExecute() -> {
                    commandLine(listOf(prebuiltDebug.absolutePath) + args)
                }
                else -> {
                    commandLine(
                        listOf(
                            "cargo", "run",
                            "-p", "uniffi-bindgen",
                            "--bin", "uniffi-bindgen",
                            "--",
                        ) + args,
                    )
                }
            }
        }
    }
}

val bundleTinyEnProp = (findProperty("bundleTinyEn")?.toString()?.toBooleanStrictOrNull()) ?: true
val tinyEnSourceDir = file(
    findProperty("tinyEnDir")?.toString() ?: rootProject.file("../models/tiny-en-10m").absolutePath,
)
val effectiveBundleTinyEn = bundleTinyEnProp && tinyEnSourceDir.resolve("model.lmq4").isFile

val syncBundledAssets = tasks.register<SyncLmkBundledAssetsTask>("syncBundledAssets") {
    sharedDir.set(rootProject.layout.projectDirectory.dir("../shared"))
    legalFiles.from(
        rootProject.file("../LICENSE-APACHE"),
        rootProject.file("../LICENSE-MIT"),
        rootProject.file("../LICENSE-MODELS"),
        rootProject.file("../NOTICE"),
        rootProject.file("../CREDITS.md"),
    )
    bundleTinyEn.set(effectiveBundleTinyEn)
    if (effectiveBundleTinyEn) {
        tinyEnDir.set(tinyEnSourceDir)
    }
    outputDir.set(layout.buildDirectory.dir("generated/lmkAssets"))
}

val generateUniffiBindings = tasks.register<GenerateUniffiBindingsTask>("generateUniffiBindings") {
    libraryFile.set(layout.projectDirectory.file("src/main/jniLibs/arm64-v8a/liblmk_ime.so"))
    configFile.set(rootProject.layout.projectDirectory.file("../core/crates/lmk-ime/uniffi.toml"))
    coreDir.set(rootProject.layout.projectDirectory.dir("../core"))
    outputDir.set(layout.buildDirectory.dir("generated/uniffi/kotlin"))
}

android {
    namespace = "dev.lmk.ime"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }

    defaultConfig {
        applicationId = "dev.lmk.ime"
        minSdk = 33
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0"
        buildConfigField("boolean", "BUNDLED_TINY_EN", effectiveBundleTinyEn.toString())

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            // Sign local release builds with the debug keystore so `adb install -r` works directly
            // on Pixel / GrapheneOS while keeping full R8 shrinking & minification enabled.
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    androidResources {
        noCompress += "bin"
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.all { test ->
            // Load the host release `liblmk_ime.so` via JNA for live typed Kotlin <-> Rust JVM tests,
            // and register it as a task input so Rust-only rebuilds invalidate Gradle's test cache.
            val hostLibDir = rootProject.file("../core/target/release")
            test.systemProperty("jna.library.path", hostLibDir.absolutePath)
            test.inputs
                .files(
                    fileTree(hostLibDir) {
                        include("liblmk_ime.so", "liblmk_ime.dylib", "lmk_ime.dll")
                    },
                ).withPropertyName("hostNativeLib")
                .withPathSensitivity(PathSensitivity.NONE)
            test.systemProperty("lmk.shared.dir", rootProject.file("../shared").absolutePath)
            test.systemProperty(
                "lmk.models.dir",
                findProperty("lmkModelsDir")?.toString()
                    ?: System.getenv("LMK_MODELS_DIR")
                    ?: rootProject.file("../models").absolutePath,
            )
        }
    }

    lint {
        abortOnError = true
        warningsAsErrors = true
        disable += setOf(
            "GradleDependency",
            "NewerVersionAvailable",
            "ChromeOsAbiSupport",
        )
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
        allWarningsAsErrors.set(true)
    }

    @OptIn(ExperimentalKotlinGradlePluginApi::class)
    returnValueCheckerMode = ReturnValueCheckerMode.Full
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(
            syncBundledAssets,
            SyncLmkBundledAssetsTask::outputDir,
        )
        variant.sources.kotlin?.addGeneratedSourceDirectory(
            generateUniffiBindings,
            GenerateUniffiBindingsTask::outputDir,
        )
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.service)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.savedstate)
    implementation(libs.androidx.datastore.preferences)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.core)

    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)

    // JNA AAR for UniFFI Direct Mapping on Android (16 KB ELF aligned; arm64-v8a filtered by abiFilters).
    implementation(libs.jna) {
        artifact {
            type = "aar"
        }
    }

    debugImplementation(libs.androidx.compose.ui.tooling)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    // JNA JVM JAR for host-side Kotlin <-> Rust liblmk_ime.so tests & JNA overhead benchmarks.
    testImplementation(libs.jna)
}
