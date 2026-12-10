package dev.lmk.ime.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.TextObfuscationMode
import androidx.compose.foundation.text.input.clearText
import androidx.compose.foundation.text.input.rememberTextFieldState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedSecureTextField
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.lmk.ime.LmkApplication
import dev.lmk.ime.core.AssetRepository
import dev.lmk.ime.core.DownloadState
import dev.lmk.ime.core.HapticLevel
import dev.lmk.ime.core.InstalledModelInfo
import dev.lmk.ime.core.LanguageCatalogEntry
import dev.lmk.ime.core.LmkSettings
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Companion launcher/settings activity for configuring languages, downloading tiny/large models
 * and lexicons, tuning keyboard preferences, and testing input behavior.
 */
class SettingsActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val app = application as LmkApplication

        setContent {
            LmkTheme {
                SettingsScreen(app = app)
            }
        }
    }
}

@Immutable
private data class DeviceAssetSnapshot(
    val model: InstalledModelInfo?,
    val tinyModels: Map<String, InstalledModelInfo>,
    val lexicons: Set<String>,
)

private fun launchAssetTask(
    scope: CoroutineScope,
    app: LmkApplication,
    onComplete: () -> Unit,
    block: suspend () -> Unit,
) {
    scope.launch {
        app.modelDownloader.clearStatus()
        try {
            block()
            app.notifyAssetsChanged()
            onComplete()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (app.modelDownloader.state.value !is DownloadState.Error) {
                app.modelDownloader.reportError("Download failed", e.message ?: "Operation failed")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SettingsScreen(app: LmkApplication) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    val settings by app.settingsStore.settingsFlow.collectAsState(initial = LmkSettings())
    val downloadState by app.modelDownloader.state.collectAsState()
    val engineStatus by app.liveEngineStatus.collectAsState()
    val diagnostics by app.liveDiagnostics.collectAsState()

    var refreshTick by remember { mutableIntStateOf(0) }
    var imeEnabled by remember { mutableStateOf(false) }
    var imeSelected by remember { mutableStateOf(false) }
    var micGranted by remember { mutableStateOf(false) }

    var installedModel by remember { mutableStateOf<InstalledModelInfo?>(null) }
    var installedTinyModels by remember { mutableStateOf<Map<String, InstalledModelInfo>>(emptyMap()) }
    var installedLexicons by remember { mutableStateOf(emptySet<String>()) }
    var showAllLanguages by remember { mutableStateOf(false) }

    val testFieldState = rememberTextFieldState()
    var testPasswordMode by remember { mutableStateOf(false) }

    var baseUrlDraft by remember { mutableStateOf(settings.modelBaseUrl) }
    var modelIdDraft by remember { mutableStateOf(settings.modelId) }
    LaunchedEffect(settings.modelBaseUrl) { baseUrlDraft = settings.modelBaseUrl }
    LaunchedEffect(settings.modelId) { modelIdDraft = settings.modelId }

    val catalog = remember { app.assetRepository.readLanguageCatalog() }
    val lexiconManifest = remember { app.assetRepository.readLexiconManifest() }
    val emojiManifest = remember { app.assetRepository.readEmojiKeywordsManifest() }

    val notifyUpdated: () -> Unit = {
        app.notifyAssetsChanged()
        refreshTick++
    }
    val runAssetTask: (suspend () -> Unit) -> Unit = { block ->
        launchAssetTask(scope = app.appScope, app = app, onComplete = { refreshTick++ }, block = block)
    }

    suspend fun refreshDeviceState(importSideloaded: Boolean = false) {
        val imm = context.getSystemService(InputMethodManager::class.java)
        val pkg = context.packageName
        imeEnabled = imm?.enabledInputMethodList?.any { it.packageName == pkg } == true
        val defaultIme = Settings.Secure.getString(context.contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)
        imeSelected = defaultIme?.startsWith("$pkg/") == true
        micGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        val snapshot = withContext(Dispatchers.IO) {
            if (importSideloaded) {
                app.assetRepository.ensureBundledAssetsExtracted()
            }
            DeviceAssetSnapshot(
                model = app.assetRepository.resolveModelPackage(settings.modelId),
                tinyModels = app.assetRepository.resolveInstalledTinyModels(),
                lexicons = app.assetRepository.installedLexiconCodes(),
            )
        }
        (val model, val tinyModels, val lexicons) = snapshot
        installedModel = model
        installedTinyModels = tinyModels
        installedLexicons = lexicons
    }

    val terminalDownloadKey = when (downloadState) {
        is DownloadState.Completed, is DownloadState.Error, DownloadState.Idle -> downloadState
        is DownloadState.Downloading, is DownloadState.Verifying -> null
    }

    LaunchedEffect(refreshTick, settings.modelId, terminalDownloadKey) {
        refreshDeviceState(importSideloaded = refreshTick > 0 || terminalDownloadKey == DownloadState.Idle)
    }

    DisposableEffect(lifecycleOwner) {
        val obs = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                refreshTick++
            }
        }
        lifecycleOwner.lifecycle.addObserver(obs)
        onDispose { lifecycleOwner.lifecycle.removeObserver(obs) }
    }

    val micPermLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        micGranted = granted
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Icon(
                            imageVector = LmkIcons.Keyboard,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                        )
                        Column {
                            Text("lmk Keyboard", fontWeight = FontWeight.SemiBold, fontSize = 18.sp)
                            Text(
                                text = "On-device neural predictive IME",
                                fontSize = 12.sp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                },
            )
        },
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .imePadding(),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            item(key = "test_box") {
                SectionCard(title = "Test Typing") {
                    if (testPasswordMode) {
                        OutlinedSecureTextField(
                            state = testFieldState,
                            placeholder = { Text("Tap here to test password input behavior…") },
                            textObfuscationMode = TextObfuscationMode.Hidden,
                            keyboardOptions = testBenchKeyboardOptions(true),
                            modifier = Modifier.fillMaxWidth(),
                        )
                    } else {
                        OutlinedTextField(
                            state = testFieldState,
                            placeholder = { Text("Tap here to test lmk Keyboard, swipe, emoji & dictation…") },
                            keyboardOptions = testBenchKeyboardOptions(false),
                            lineLimits = TextFieldLineLimits.MultiLine(minHeightInLines = 2, maxHeightInLines = 5),
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(
                                checked = testPasswordMode,
                                onCheckedChange = { testPasswordMode = it },
                            )
                            Text("Password field test", fontSize = 13.sp)
                        }
                        if (testFieldState.text.isNotEmpty()) {
                            TextButton(onClick = { testFieldState.clearText() }) {
                                Text("Clear")
                            }
                        }
                    }
                }
            }

            item(key = "onboarding") {
                SectionCard(title = "Setup Checklist") {
                    ChecklistRow(
                        done = imeEnabled,
                        title = "1. Enable lmk Keyboard",
                        subtitle = if (imeEnabled) "Enabled in Android Input Methods" else "Turn on lmk Keyboard in System Settings",
                        actionLabel = "Open Settings",
                        onAction = {
                            context.startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
                        },
                    )
                    HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
                    ChecklistRow(
                        done = imeSelected,
                        title = "2. Select lmk Keyboard",
                        subtitle = if (imeSelected) "Active system keyboard" else "Choose lmk Keyboard as your input method",
                        actionLabel = "Switch IME",
                        onAction = {
                            val imm = context.getSystemService(InputMethodManager::class.java)
                            imm?.showInputMethodPicker()
                        },
                    )
                    HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
                    ChecklistRow(
                        done = micGranted,
                        title = "3. Microphone (optional, for dictation)",
                        subtitle = if (micGranted) "Granted for on-device Qwen3-ASR dictation" else "Only used when you hold ',' and pick 🎤",
                        actionLabel = if (micGranted) "Granted" else "Grant Mic",
                        actionEnabled = !micGranted,
                        onAction = { micPermLauncher.launch(Manifest.permission.RECORD_AUDIO) },
                    )
                }
            }

            item(key = "tiny_models") {
                TinyModelsSection(
                    app = app,
                    settings = settings,
                    downloadState = downloadState,
                    catalog = catalog,
                    installedTinyModels = installedTinyModels,
                    installedLexicons = installedLexicons,
                    lexiconManifest = lexiconManifest,
                    emojiManifest = emojiManifest,
                    baseUrlDraft = baseUrlDraft,
                    onLaunchAssetTask = runAssetTask,
                    onAssetsUpdated = notifyUpdated,
                )
            }

            item(key = "model_manager") {
                LargeModelSection(
                    app = app,
                    downloadState = downloadState,
                    installedModel = installedModel,
                    baseUrlDraft = baseUrlDraft,
                    onBaseUrlDraftChange = { baseUrlDraft = it },
                    modelIdDraft = modelIdDraft,
                    onModelIdDraftChange = { modelIdDraft = it },
                    onLaunchAssetTask = runAssetTask,
                    onAssetsUpdated = notifyUpdated,
                )
            }

            item(key = "languages") {
                val isBusy = downloadState is DownloadState.Downloading || downloadState is DownloadState.Verifying
                val primaryCode = settings.languages.firstOrNull()
                val visibleCatalog: List<LanguageCatalogEntry> =
                    if (showAllLanguages) catalog else catalog.filter { it.code in settings.languages || it.code in AssetRepository.TINY_MODEL_LANGUAGES }

                SectionCard(title = "Languages & Lexicons") {
                    Text(
                        text = "Selected (priority order): ${settings.languages.joinToString(" · ") { it.uppercase() }} (hold Space bar in keyboard to switch anytime)",
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(8.dp))

                    visibleCatalog.forEach { lang ->
                        val isSelected = lang.code in settings.languages
                        val isPrimary = lang.code == primaryCode
                        val hasLex = lang.code in installedLexicons
                        val hasTiny = lang.code in installedTinyModels
                        val supportsTiny = lang.code in AssetRepository.TINY_MODEL_LANGUAGES

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    val next = toggleLanguageSelection(settings.languages, lang.code)
                                    scope.launch { app.settingsStore.setLanguages(next) }
                                }
                                .padding(vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Checkbox(
                                checked = isSelected,
                                onCheckedChange = {
                                    val next = toggleLanguageSelection(settings.languages, lang.code)
                                    scope.launch { app.settingsStore.setLanguages(next) }
                                },
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${lang.native} (${lang.short})",
                                    fontSize = 14.sp,
                                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                                )
                                Text(
                                    text = buildString {
                                        append(lang.name)
                                        if (hasTiny) append(" · tiny model")
                                        if (hasLex) append(" · lexicon")
                                        else if (lang.hasLexicon) append(" · downloadable")
                                    },
                                    fontSize = 12.sp,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }

                            if ((supportsTiny && !hasTiny) || (lang.hasLexicon && !hasLex)) {
                                TextButton(
                                    enabled = !isBusy,
                                    onClick = {
                                        runAssetTask {
                                            if (supportsTiny && !hasTiny) {
                                                val modelId = AssetRepository.tinyModelId(lang.code)
                                                app.modelDownloader.downloadTinyLanguagePack(
                                                    baseUrl = settings.modelBaseUrl,
                                                    code = lang.code,
                                                    modelDestDir = app.assetRepository.internalModelDir(modelId),
                                                    lexiconsDir = app.assetRepository.lexiconsDir,
                                                    lexiconSha256 = lexiconManifest[lang.code]?.sha256,
                                                    emojiKeywordsDir = app.assetRepository.emojiKeywordsDir,
                                                    emojiSha256 = emojiManifest[lang.code]?.sha256,
                                                )
                                            } else {
                                                app.modelDownloader.downloadLanguageAssets(
                                                    baseUrl = settings.modelBaseUrl,
                                                    code = lang.code,
                                                    lexiconsDir = app.assetRepository.lexiconsDir,
                                                    lexiconSha256 = lexiconManifest[lang.code]?.sha256,
                                                    emojiKeywordsDir = app.assetRepository.emojiKeywordsDir,
                                                    emojiSha256 = emojiManifest[lang.code]?.sha256,
                                                )
                                            }
                                        }
                                    },
                                ) {
                                    Text("Get")
                                }
                            }

                            if (isSelected) {
                                IconButton(
                                    onClick = {
                                        if (!isPrimary) {
                                            val promoted = promotePrimaryLanguage(settings.languages, lang.code)
                                            scope.launch { app.settingsStore.setLanguages(promoted) }
                                        }
                                    },
                                ) {
                                    Icon(
                                        imageVector = if (isPrimary) Icons.Rounded.Star else LmkIcons.StarOutline,
                                        contentDescription = "Make primary",
                                        tint = if (isPrimary) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }

                    TextButton(
                        onClick = { showAllLanguages = !showAllLanguages },
                        contentPadding = PaddingValues(0.dp),
                    ) {
                        Text(if (showAllLanguages) "Show fewer languages" else "Show all ${catalog.size} languages")
                    }
                }
            }

            item(key = "preferences") {
                SectionCard(title = "Keyboard Preferences") {
                    Text("Haptic feedback", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(6.dp))
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        HapticLevel.entries.forEachIndexed { idx, level ->
                            SegmentedButton(
                                selected = settings.hapticLevel == level,
                                onClick = { scope.launch { app.settingsStore.setHapticLevel(level) } },
                                shape = SegmentedButtonDefaults.itemShape(idx, HapticLevel.entries.size),
                                label = { Text(level.displayName, fontSize = 12.sp) },
                            )
                        }
                    }

                    Spacer(Modifier.height(12.dp))
                    Text("Inference worker threads", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(6.dp))
                    val threadOptions = listOf(0, 1, 2, 3, 4)
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        threadOptions.forEachIndexed { idx, count ->
                            SegmentedButton(
                                selected = settings.threads == count,
                                onClick = { scope.launch { app.settingsStore.setThreads(count) } },
                                shape = SegmentedButtonDefaults.itemShape(idx, threadOptions.size),
                                label = { Text(if (count == 0) "Auto" else "$count", fontSize = 12.sp) },
                            )
                        }
                    }

                    Spacer(Modifier.height(10.dp))
                    PreferenceSwitchRow(
                        title = "Touch model v2",
                        subtitle = "Bivariate Gaussian spatial keys + space-bar MERGE/SPLIT typo recovery",
                        checked = settings.touchV2,
                        onCheckedChange = { scope.launch { app.settingsStore.setTouchV2(it) } },
                    )
                    PreferenceSwitchRow(
                        title = "Autocorrect completions",
                        subtitle = "Allow autocorrect to apply prefix completions on space",
                        checked = settings.allowAcCompletions,
                        onCheckedChange = { scope.launch { app.settingsStore.setAllowAcCompletions(it) } },
                    )
                    PreferenceSwitchRow(
                        title = "Debug latency overlay",
                        subtitle = "Show 1-line backend/latency/cache strip above suggestions",
                        checked = settings.debugOverlay,
                        onCheckedChange = { scope.launch { app.settingsStore.setDebugOverlay(it) } },
                    )
                }
            }

            item(key = "diagnostics") {
                DiagnosticsCard(
                    engineStatus = engineStatus,
                    diagnostics = diagnostics,
                )
            }

            item(key = "licenses") {
                var showLicenses by remember { mutableStateOf(false) }
                SectionCard(title = "Licenses & credits") {
                    Text(
                        text = "Source code: Apache-2.0 or MIT · model packages: CC BY-SA 4.0 · lexicons, emoji and training corpora: see the notices.",
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(8.dp))
                    TextButton(onClick = { showLicenses = true }) {
                        Text("Open licenses & credits")
                    }
                }
                if (showLicenses) {
                    LicensesDialog(onDismiss = { showLicenses = false })
                }
            }

            item { Spacer(Modifier.height(24.dp)) }
        }
    }
}

@Immutable
private data class LegalDocumentSpec(
    val label: String,
    val assetName: String,
)

@Immutable
private data class LoadedLegalDocument(
    val label: String,
    val assetName: String,
    val body: String,
)

private val LEGAL_ASSETS = listOf(
    LegalDocumentSpec("MIT", "LICENSE-MIT"),
    LegalDocumentSpec("Apache-2.0", "LICENSE-APACHE"),
    LegalDocumentSpec("Models (CC BY-SA 4.0)", "LICENSE-MODELS"),
    LegalDocumentSpec("Unicode v3", "LICENSE-UNICODE"),
    LegalDocumentSpec("NOTICE", "NOTICE"),
    LegalDocumentSpec("Credits", "CREDITS.md"),
    LegalDocumentSpec("Lexicon credits", "LEXICON-CREDITS.md"),
    LegalDocumentSpec("Emoji credits", "EMOJI-CREDITS.md"),
    LegalDocumentSpec("Emoji keyword credits", "EMOJI-KEYWORDS-CREDITS.md"),
)

/** Scrollable dialog rendering all license and attribution files bundled under assets/licenses/. */
@Composable
private fun LicensesDialog(onDismiss: () -> Unit) {
    val context = LocalContext.current
    val documents = remember {
        LEGAL_ASSETS.mapNotNull { spec ->
            val body = runCatching {
                context.assets.open("licenses/${spec.assetName}").bufferedReader().use { it.readText() }
            }.getOrNull()
            if (body.isNullOrBlank()) null else LoadedLegalDocument(spec.label, spec.assetName, body)
        }
    }
    var selectedIndex by remember { mutableIntStateOf(0) }
    val scrollState = rememberScrollState()
    LaunchedEffect(selectedIndex) {
        scrollState.scrollTo(0)
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("Close") }
        },
        title = { Text("Licenses & credits") },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 460.dp),
            ) {
                if (documents.isNotEmpty()) {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        itemsIndexed(documents, key = { _, doc -> doc.assetName }) { index, doc ->
                            FilterChip(
                                selected = index == selectedIndex,
                                onClick = { selectedIndex = index },
                                label = { Text(doc.label, fontSize = 11.sp) },
                            )
                        }
                    }
                    HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
                    val active = documents[selectedIndex.coerceIn(0, documents.lastIndex)]
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f, fill = false)
                            .verticalScroll(scrollState),
                    ) {
                        Text(active.assetName, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = active.body,
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        },
    )
}
