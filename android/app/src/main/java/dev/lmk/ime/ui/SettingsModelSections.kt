package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.LmkApplication
import dev.lmk.ime.core.AssetRepository
import dev.lmk.ime.core.DownloadState
import dev.lmk.ime.core.EmojiKeywordLangEntry
import dev.lmk.ime.core.EngineTier
import dev.lmk.ime.core.InstalledModelInfo
import dev.lmk.ime.core.LanguageCatalogEntry
import dev.lmk.ime.core.LexiconManifestEntry
import dev.lmk.ime.core.LmkSettings
import kotlinx.coroutines.launch

@Composable
internal fun TinyModelsSection(
    app: LmkApplication,
    settings: LmkSettings,
    downloadState: DownloadState,
    catalog: List<LanguageCatalogEntry>,
    installedTinyModels: Map<String, InstalledModelInfo>,
    installedLexicons: Set<String>,
    lexiconManifest: Map<String, LexiconManifestEntry>,
    emojiManifest: Map<String, EmojiKeywordLangEntry>,
    baseUrlDraft: String,
    onLaunchAssetTask: (suspend () -> Unit) -> Unit,
    onAssetsUpdated: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scope = rememberCoroutineScope()
    val isBusy = downloadState is DownloadState.Downloading || downloadState is DownloadState.Verifying
    val catalogByCode = remember(catalog) { catalog.associateBy { it.code } }
    var showTinyAdbHelp by remember { mutableStateOf(false) }

    SectionCard(title = "Neural Prediction Engine", modifier = modifier) {
        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
            EngineTier.entries.forEachIndexed { idx, tier ->
                SegmentedButton(
                    selected = settings.engineTier == tier,
                    onClick = {
                        scope.launch {
                            app.settingsStore.setEngineTier(tier)
                            app.notifyAssetsChanged()
                        }
                    },
                    shape = SegmentedButtonDefaults.itemShape(idx, EngineTier.entries.size),
                    label = { Text(tier.displayName, fontSize = 12.sp) },
                )
            }
        }

        Spacer(Modifier.height(8.dp))
        Text(
            text = if (settings.engineTier == EngineTier.TINY) {
                "Per-language tiny students (~11 MB each) load only selected languages and switch automatically with hysteresis."
            } else {
                "Using optional large model (${settings.modelId}) for typing and dictation."
            },
            fontSize = 12.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        DownloadStatusBanner(
            downloadState = downloadState,
            onCancel = { app.modelDownloader.cancel() },
        )

        Spacer(Modifier.height(10.dp))
        Text(
            text = "Per-Language Tiny Models (tiny-<lang>-10m)",
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(6.dp))

        AssetRepository.TINY_MODEL_LANGUAGES.forEach { code ->
            val cat = catalogByCode[code]
            val info = installedTinyModels[code]
            val isSelected = code in settings.languages
            val hasLex = code in installedLexicons
            val modelId = AssetRepository.tinyModelId(code)

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = if (info != null) Icons.Rounded.CheckCircle else LmkIcons.UncheckedCircle,
                    contentDescription = null,
                    tint = if (info != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(18.dp),
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = buildString {
                            append(cat?.native ?: code.uppercase())
                            append(" (${code.uppercase()})")
                            if (isSelected) append(" · active")
                        },
                        fontSize = 13.sp,
                        fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium,
                    )
                    Text(
                        text = if (info != null) {
                            val mb = info.totalBytes / (1024.0 * 1024.0)
                            buildString {
                                append("%.1f MB · %s".format(mb, info.storageLabel))
                                if (!hasLex) append(" · lexicon missing")
                            }
                        } else {
                            "Not installed · downloadable (~12 MB)"
                        },
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                if (info == null) {
                    FilledTonalButton(
                        enabled = !isBusy,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                        onClick = {
                            onLaunchAssetTask {
                                app.settingsStore.setModelBaseUrl(baseUrlDraft)
                                app.modelDownloader.downloadTinyLanguagePack(
                                    baseUrl = baseUrlDraft,
                                    code = code,
                                    modelDestDir = app.assetRepository.internalModelDir(modelId),
                                    lexiconsDir = app.assetRepository.lexiconsDir,
                                    lexiconSha256 = lexiconManifest[code]?.sha256,
                                    emojiKeywordsDir = app.assetRepository.emojiKeywordsDir,
                                    emojiSha256 = emojiManifest[code]?.sha256,
                                )
                            }
                        },
                    ) {
                        Text("Get", fontSize = 12.sp)
                    }
                } else {
                    if (!hasLex) {
                        FilledTonalButton(
                            enabled = !isBusy,
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                            onClick = {
                                onLaunchAssetTask {
                                    app.settingsStore.setModelBaseUrl(baseUrlDraft)
                                    app.modelDownloader.downloadLanguageAssets(
                                        baseUrl = baseUrlDraft,
                                        code = code,
                                        lexiconsDir = app.assetRepository.lexiconsDir,
                                        lexiconSha256 = lexiconManifest[code]?.sha256,
                                        emojiKeywordsDir = app.assetRepository.emojiKeywordsDir,
                                        emojiSha256 = emojiManifest[code]?.sha256,
                                    )
                                }
                            },
                        ) {
                            Text("Get Lex", fontSize = 12.sp)
                        }
                    }
                    TextButton(
                        enabled = !isBusy,
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp),
                        onClick = {
                            onLaunchAssetTask {
                                app.modelDownloader.verifyModelPackage(info.dir)
                            }
                        },
                    ) {
                        Text("Verify", fontSize = 11.sp)
                    }
                    if (!info.isBundled) {
                        IconButton(
                            enabled = !isBusy,
                            modifier = Modifier.size(30.dp),
                            onClick = {
                                app.assetRepository.deleteModel(modelId)
                                app.modelDownloader.clearStatus()
                                onAssetsUpdated()
                            },
                        ) {
                            Icon(
                                Icons.Rounded.Delete,
                                contentDescription = "Delete $modelId",
                                modifier = Modifier.size(18.dp),
                            )
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(6.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TextButton(
                onClick = { showTinyAdbHelp = !showTinyAdbHelp },
                contentPadding = PaddingValues(0.dp),
            ) {
                Text(if (showTinyAdbHelp) "Hide tiny adb push help" else "Offline tiny install via adb push")
            }
            OutlinedButton(
                onClick = onAssetsUpdated,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("Rescan", fontSize = 12.sp)
            }
        }
        if (showTinyAdbHelp) {
            val destHint = app.assetRepository.adbPushPathHint("tiny-ro-10m")
            Text(
                text = "adb shell mkdir -p $destHint\n" +
                    "adb push models/tiny-ro-10m/. $destHint\n" +
                    "Or use android/scripts/install.sh --push-tiny <models_root>",
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .padding(10.dp),
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun LargeModelSection(
    app: LmkApplication,
    downloadState: DownloadState,
    installedModel: InstalledModelInfo?,
    baseUrlDraft: String,
    onBaseUrlDraftChange: (String) -> Unit,
    modelIdDraft: String,
    onModelIdDraftChange: (String) -> Unit,
    onLaunchAssetTask: (suspend () -> Unit) -> Unit,
    onAssetsUpdated: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scope = rememberCoroutineScope()
    val isBusy = downloadState is DownloadState.Downloading || downloadState is DownloadState.Verifying
    var showAdbHelp by remember { mutableStateOf(false) }

    SectionCard(title = "Large Model & Dictation (Optional)", modifier = modifier) {
        val info = installedModel
        if (info != null) {
            val mb = info.totalBytes / (1024.0 * 1024.0)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(20.dp),
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "${info.modelId} installed (%.1f MB)".format(mb),
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                    )
                    Text(
                        text = buildString {
                            append(info.storageLabel)
                            append(" · ")
                            if (info.hasAudioEncoder) {
                                append("Dictation audio ready (%.0f MB)".format(info.audioBytes / (1024.0 * 1024.0)))
                            } else {
                                append("Dictation audio not downloaded")
                            }
                        },
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        } else {
            Text(
                text = "Not installed — optional for typing (Tiny models are default), required together with the audio encoder for on-device dictation.",
                fontSize = 13.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        Spacer(Modifier.height(10.dp))

        OutlinedTextField(
            value = baseUrlDraft,
            onValueChange = onBaseUrlDraftChange,
            label = { Text("Package Base URL") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OutlinedTextField(
                value = modelIdDraft,
                onValueChange = onModelIdDraftChange,
                label = { Text("Large Model ID") },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
            FilledTonalButton(
                onClick = {
                    scope.launch {
                        val validId = try {
                            AssetRepository.validateModelId(modelIdDraft)
                        } catch (e: IllegalArgumentException) {
                            app.modelDownloader.reportError("Model ID", e.message ?: "Invalid model ID")
                            return@launch
                        }
                        app.settingsStore.setModelBaseUrl(baseUrlDraft)
                        app.settingsStore.setModelId(validId)
                        onAssetsUpdated()
                    }
                },
            ) {
                Text("Save")
            }
        }

        Spacer(Modifier.height(10.dp))

        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Button(
                enabled = !isBusy,
                onClick = {
                    onLaunchAssetTask {
                        val validId = AssetRepository.validateModelId(modelIdDraft)
                        val destDir = app.assetRepository.internalModelDir(validId)
                        app.settingsStore.setModelBaseUrl(baseUrlDraft)
                        app.settingsStore.setModelId(validId)
                        app.modelDownloader.downloadModelPackage(
                            baseUrl = baseUrlDraft,
                            modelId = validId,
                            destDir = destDir,
                            includeAudio = false,
                        )
                    }
                },
            ) {
                Icon(LmkIcons.Download, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Download Model")
            }

            FilledTonalButton(
                enabled = !isBusy,
                onClick = {
                    onLaunchAssetTask {
                        val validId = AssetRepository.validateModelId(modelIdDraft)
                        val targetDir = installedModel?.takeIf { it.modelId == validId }?.dir
                            ?: app.assetRepository.internalModelDir(validId)
                        app.modelDownloader.downloadAudioEncoder(
                            baseUrl = baseUrlDraft,
                            modelId = validId,
                            destDir = targetDir,
                        )
                    }
                },
            ) {
                Icon(LmkIcons.Mic, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Download Audio")
            }

            if (info != null) {
                OutlinedButton(
                    enabled = !isBusy,
                    onClick = {
                        onLaunchAssetTask {
                            app.modelDownloader.verifyModelPackage(info.dir)
                        }
                    },
                ) {
                    Icon(LmkIcons.Verified, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Verify")
                }

                OutlinedButton(
                    enabled = !isBusy,
                    onClick = {
                        val _ = runCatching { app.assetRepository.deleteModel(info.modelId) }
                        app.modelDownloader.clearStatus()
                        onAssetsUpdated()
                    },
                ) {
                    Icon(Icons.Rounded.Delete, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Delete")
                }
            }

            OutlinedButton(onClick = onAssetsUpdated) {
                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(4.dp))
                Text("Rescan")
            }
        }

        Spacer(Modifier.height(6.dp))
        TextButton(
            onClick = { showAdbHelp = !showAdbHelp },
            contentPadding = PaddingValues(0.dp),
        ) {
            Text(if (showAdbHelp) "Hide adb push instructions" else "Offline install via adb push (no root)")
        }
        if (showAdbHelp) {
            val destHint = app.assetRepository.adbPushPathHint(modelIdDraft)
            Text(
                text = "adb shell mkdir -p ${destHint}keep\n" +
                    "adb push models/$modelIdDraft/. $destHint\n" +
                    "Then tap Rescan above.",
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .padding(10.dp),
            )
        }
    }
}
