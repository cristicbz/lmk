package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.DiagnosticsResponse
import dev.lmk.ime.core.DownloadState
import dev.lmk.ime.core.EngineStatusState
import dev.lmk.ime.core.LmkSession

@Composable
internal fun SectionCard(
    title: String,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    ElevatedCard(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.elevatedCardColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        ),
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(10.dp))
            content()
        }
    }
}

@Composable
internal fun ChecklistRow(
    done: Boolean,
    title: String,
    subtitle: String,
    actionLabel: String,
    onAction: () -> Unit,
    modifier: Modifier = Modifier,
    actionEnabled: Boolean = true,
) {
    Row(
        modifier = modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(
            imageVector = if (done) Icons.Rounded.CheckCircle else LmkIcons.UncheckedCircle,
            contentDescription = null,
            tint = if (done) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(22.dp),
        )
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 14.sp, fontWeight = FontWeight.Medium)
            Text(subtitle, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        FilledTonalButton(
            onClick = onAction,
            enabled = actionEnabled,
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
        ) {
            Text(actionLabel, fontSize = 12.sp)
        }
    }
}

@Composable
internal fun PreferenceSwitchRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clickable { onCheckedChange(!checked) }
            .padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 14.sp, fontWeight = FontWeight.Medium)
            Text(subtitle, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@Composable
internal fun DownloadStatusBanner(
    downloadState: DownloadState,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    when (downloadState) {
        is DownloadState.Downloading -> {
            Spacer(Modifier.height(10.dp))
            Column(
                modifier = modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .padding(10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "${downloadState.label}: ${downloadState.currentFile}",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.weight(1f),
                    )
                    IconButton(
                        onClick = onCancel,
                        modifier = Modifier.size(28.dp),
                    ) {
                        Icon(Icons.Rounded.Close, contentDescription = "Cancel download", modifier = Modifier.size(18.dp))
                    }
                }
                if (downloadState.totalBytes > 0L) {
                    LinearProgressIndicator(
                        progress = { downloadState.progress },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    val doneMb = downloadState.bytesDownloaded / (1024.0 * 1024.0)
                    val totalMb = downloadState.totalBytes / (1024.0 * 1024.0)
                    Text(
                        text = "%.1f / %.1f MB (file %d/%d)".format(
                            doneMb,
                            totalMb,
                            downloadState.filesDone + 1,
                            downloadState.filesTotal,
                        ),
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                } else {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
            }
        }

        is DownloadState.Verifying -> {
            Spacer(Modifier.height(10.dp))
            Column(
                modifier = modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .padding(10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Verifying SHA-256: ${downloadState.currentFile}",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.weight(1f),
                    )
                    IconButton(
                        onClick = onCancel,
                        modifier = Modifier.size(28.dp),
                    ) {
                        Icon(
                            Icons.Rounded.Close,
                            contentDescription = "Cancel verification",
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
        }

        is DownloadState.Completed -> {
            Spacer(Modifier.height(8.dp))
            Text(
                text = "✓ ${downloadState.label}: ${downloadState.detail}",
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.primary,
                modifier = modifier,
            )
        }

        is DownloadState.Error -> {
            Spacer(Modifier.height(8.dp))
            Text(
                text = "Error (${downloadState.label}): ${downloadState.message}",
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.error,
                modifier = modifier,
            )
        }

        DownloadState.Idle -> Unit
    }
}

@Composable
internal fun DiagnosticsCard(
    engineStatus: EngineStatusState,
    diagnostics: DiagnosticsResponse?,
    modifier: Modifier = Modifier,
) {
    SectionCard(title = "Diagnostics", modifier = modifier) {
        val loadedModels = diagnostics?.loadedModels?.takeIf { it.isNotEmpty() } ?: engineStatus.loadedModels
        val rows = buildList {
            add("Native library" to if (LmkSession.isNativeLoaded) "liblmk_ime.so (UniFFI)" else "Not loaded")
            add("Engine state" to engineStatus.state.name)
            add("Backend" to (diagnostics?.backend ?: engineStatus.backend ?: "—"))
            add("Threads" to "${diagnostics?.threads?.toInt() ?: engineStatus.threads}")
            add("Active model" to (diagnostics?.modelId ?: engineStatus.modelId ?: "lexicon-only"))
            add("Loaded models" to if (loadedModels.isEmpty()) "—" else loadedModels.joinToString(", "))
            add("Kept tokens" to (engineStatus.keptTokens?.toString() ?: "—"))
            add("Dictation" to if (engineStatus.dictationAvailable) "Available" else "Unavailable")
            val memBytes = diagnostics?.memoryBytes?.toLong() ?: engineStatus.memoryBytes
            add("Memory" to if (memBytes > 0L) "%.1f MB".format(memBytes / (1024.0 * 1024.0)) else "—")
            diagnostics?.let { d ->
                if (d.predictCount > 0uL) {
                    add("Predict p50 / p95" to "%.1f / %.1f ms".format(d.predictP50Ms, d.predictP95Ms))
                }
                add("Foreground p50" to "${d.foregroundP50Us} µs")
                if (d.predictCount > 0uL) {
                    add("Predictions run" to "${d.predictCount}")
                }
            }
            engineStatus.error?.let { add("Error" to it) }
        }

        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            rows.forEach { (k, v) ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(k, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(v, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                }
            }
        }
    }
}

fun testBenchKeyboardOptions(passwordMode: Boolean): KeyboardOptions =
    if (passwordMode) {
        KeyboardOptions(
            keyboardType = KeyboardType.Password,
            autoCorrectEnabled = false,
        )
    } else {
        KeyboardOptions.Default
    }
