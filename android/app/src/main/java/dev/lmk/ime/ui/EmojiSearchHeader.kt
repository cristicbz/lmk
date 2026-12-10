package dev.lmk.ime.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyHorizontalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.EmojiPanelState
import dev.lmk.ime.core.EmojiResultItem

/**
 * Emoji Search header shown above the letter keyboard:
 * - 2 sideways-scrolling result rows (from search results or "for this message")
 * - Search bar with <- (back to grid), query text + caret, x clear
 */
@Composable
fun EmojiSearchHeader(
    panelState: EmojiPanelState,
    onBackToGrid: () -> Unit,
    onClearQuery: () -> Unit,
    onInsertEmoji: (String) -> Unit,
    onHapticKey: () -> Unit,
    onHapticLight: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val results: List<EmojiResultItem> =
        if (panelState.query.text.isEmpty()) panelState.forMessageResults else panelState.searchResults

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(palette.stripBg),
    ) {
        // 2 sideways-scrolling result rows
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(82.dp)
                .background(palette.keyboardBg),
            contentAlignment = Alignment.CenterStart,
        ) {
            if (results.isEmpty()) {
                Text(
                    text = if (panelState.query.text.isEmpty()) "Type to search emojis…" else "No matching emojis",
                    color = palette.hintFg,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(horizontal = 14.dp),
                )
            } else {
                LazyHorizontalGrid(
                    rows = GridCells.Fixed(2),
                    contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp),
                    modifier = Modifier.fillMaxSize(),
                ) {
                    items(results, key = { "sr_${it.emoji}" }) { item ->
                        Box(
                            modifier = Modifier
                                .width(44.dp)
                                .fillMaxHeight()
                                .clip(RoundedCornerShape(8.dp))
                                .clickable {
                                    onHapticLight()
                                    onInsertEmoji(item.emoji)
                                },
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(text = item.emoji, fontSize = 24.sp)
                        }
                    }
                }
            }
        }

        HorizontalDivider(color = palette.divider)

        // Query strip: <- | query text + caret | x
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(42.dp)
                .padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            IconButton(
                onClick = {
                    onHapticKey()
                    onBackToGrid()
                },
                modifier = Modifier.size(34.dp),
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                    contentDescription = "Back to emoji grid",
                    tint = palette.keyFg,
                    modifier = Modifier.size(20.dp),
                )
            }

            Row(
                modifier = Modifier
                    .weight(1f)
                    .height(32.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .background(palette.keyBg)
                    .padding(horizontal = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val queryText = panelState.query.text
                if (queryText.isEmpty()) {
                    Text(
                        text = "Search emojis",
                        color = palette.hintFg,
                        fontSize = 14.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                } else {
                    val caret = panelState.query.caretUtf16.toInt().coerceIn(0, queryText.length)
                    val before = queryText.substring(0, caret)
                    val after = queryText.substring(caret)
                    Text(
                        text = "$before│$after",
                        color = palette.keyFg,
                        fontSize = 14.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }

            if (panelState.query.text.isNotEmpty()) {
                IconButton(
                    onClick = {
                        onHapticKey()
                        onClearQuery()
                    },
                    modifier = Modifier.size(34.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Close,
                        contentDescription = "Clear emoji query",
                        tint = palette.hintFg,
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
        }
    }
}
