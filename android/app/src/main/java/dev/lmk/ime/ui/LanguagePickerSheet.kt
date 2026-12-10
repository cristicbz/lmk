package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material3.Checkbox
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.LanguageCatalogEntry

/**
 * In-IME multi-select language picker opened by holding the space bar for 450 ms.
 * Allows toggling languages (always keeping at least one) and promoting any selected
 * language to primary (★).
 */
@Composable
fun LanguagePickerSheet(
    catalog: List<LanguageCatalogEntry>,
    selected: List<String>,
    installedLexicons: Set<String>,
    panelHeight: Dp,
    onSelectionChanged: (List<String>) -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
    installedTinyModels: Set<String> = emptySet(),
) {
    val palette = LocalLmkPalette.current
    val primaryCode = selected.firstOrNull()

    Column(
        modifier = modifier
            .fillMaxWidth()
            .height(panelHeight)
            .background(palette.keyboardBg),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(palette.stripBg)
                .padding(horizontal = 14.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column {
                Text(
                    text = "Languages",
                    color = palette.keyFg,
                    fontSize = 15.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    text = "Primary language marked ★",
                    color = palette.hintFg,
                    fontSize = 11.sp,
                )
            }
            TextButton(onClick = onDismiss) {
                Text(text = "Done", fontWeight = FontWeight.SemiBold)
            }
        }
        HorizontalDivider(color = palette.divider)

        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            items(catalog, key = { it.code }) { item ->
                val isSelected = item.code in selected
                val isPrimary = item.code == primaryCode
                val hasLocalLex = item.code in installedLexicons
                val hasTiny = item.code in installedTinyModels

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable {
                            val next = toggleLanguageSelection(selected, item.code)
                            if (next != selected) onSelectionChanged(next)
                        }
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Checkbox(
                        checked = isSelected,
                        onCheckedChange = {
                            val next = toggleLanguageSelection(selected, item.code)
                            if (next != selected) onSelectionChanged(next)
                        },
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Text(
                                text = item.native,
                                color = palette.keyFg,
                                fontSize = 15.sp,
                                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                            )
                            Text(
                                text = item.short,
                                color = palette.hintFg,
                                fontSize = 11.sp,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(palette.actionKeyBg)
                                    .padding(horizontal = 5.dp, vertical = 1.dp),
                            )
                        }
                        val sub = buildString {
                            append(item.name)
                            if (hasTiny) append(" · tiny model")
                            if (hasLocalLex) append(" · lexicon")
                        }
                        Text(
                            text = sub,
                            color = palette.hintFg,
                            fontSize = 12.sp,
                        )
                    }

                    if (isSelected) {
                        IconButton(
                            onClick = {
                                if (!isPrimary) {
                                    onSelectionChanged(promotePrimaryLanguage(selected, item.code))
                                }
                            },
                            modifier = Modifier.size(36.dp),
                        ) {
                            Icon(
                                imageVector = if (isPrimary) Icons.Rounded.Star else LmkIcons.StarOutline,
                                contentDescription = if (isPrimary) "Primary language" else "Make primary",
                                tint = if (isPrimary) MaterialTheme.colorScheme.primary else palette.hintFg,
                            )
                        }
                    }
                }
            }
        }
    }
}

internal fun toggleLanguageSelection(current: List<String>, code: String): List<String> {
    return if (code in current) {
        if (current.size <= 1) current else current.filterNot { it == code }
    } else {
        current + code
    }
}

internal fun promotePrimaryLanguage(current: List<String>, code: String): List<String> {
    return listOf(code) + current.filterNot { it == code }
}
