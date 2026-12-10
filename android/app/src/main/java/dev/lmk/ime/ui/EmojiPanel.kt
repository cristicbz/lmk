package dev.lmk.ime.ui

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectTapGestures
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyHorizontalGrid
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.EmojiCatalogResponse
import dev.lmk.ime.core.EmojiPanelState
import dev.lmk.ime.core.EmojiToneCell
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

private const val SECTION_RECENTS = "_recents"
private const val SECTION_FOR_MESSAGE = "_for_message"

private data class ActiveTonePopup(
    val baseEmoji: String,
    val cells: List<EmojiToneCell>,
)

/**
 * Emoji Grid panel replacing the strip + keyboard area while preserving IME height:
 * - Top "Search emojis" bar
 * - Scrollable 8-column grid (Recents, fixed-height ✨ For this message, 9 Unicode 16.0 groups)
 * - Long-press skin-tone popup (1×6 row or 1 + 5×5 two-person grid)
 * - Bottom bar: ABC, section tabs (tracking scroll), auto-repeating ⌫
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun EmojiGridPanel(
    catalog: EmojiCatalogResponse,
    panelState: EmojiPanelState,
    totalPanelHeight: Dp,
    onEnterSearch: () -> Unit,
    onExitToKeyboard: () -> Unit,
    onInsertEmoji: (String) -> Unit,
    onQueryTones: (String) -> List<EmojiToneCell>,
    onSelectTone: (base: String, variant: String) -> Unit,
    onBackspace: () -> Unit,
    onHapticKey: () -> Unit,
    onHapticLight: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val scope = rememberCoroutineScope()
    val gridState = rememberLazyGridState()
    var tonePopup by remember { mutableStateOf<ActiveTonePopup?>(null) }

    val groupedItems = remember(catalog.items) {
        catalog.items.groupBy { it.group }
    }
    val itemByBase = remember(catalog.items) {
        catalog.items.associateBy { it.emoji }
    }

    // Build deterministic section-index mapping so bottom tabs scroll accurately and track position.
    val sectionAnchors = remember(catalog.groups, catalog.recents, groupedItems) {
        val anchors = linkedMapOf<String, Int>()
        var idx = 0
        if (catalog.recents.isNotEmpty()) {
            anchors[SECTION_RECENTS] = idx
            idx += 1 + catalog.recents.size
        }
        anchors[SECTION_FOR_MESSAGE] = idx
        idx += 2 // header + fixed-height 2-row box
        for (group in catalog.groups) {
            val list = groupedItems[group.id].orEmpty()
            if (list.isNotEmpty()) {
                anchors[group.id] = idx
                idx += 1 + list.size
            }
        }
        anchors
    }

    val activeSectionId by remember(sectionAnchors) {
        derivedStateOf {
            val first = gridState.firstVisibleItemIndex
            var active = sectionAnchors.keys.firstOrNull() ?: SECTION_FOR_MESSAGE
            for ((secId, startIdx) in sectionAnchors) {
                if (first >= startIdx) active = secId else break
            }
            active
        }
    }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(totalPanelHeight)
            .background(palette.keyboardBg),
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            // "Search emojis" bar replacing the suggestion strip
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(44.dp)
                    .background(palette.stripBg)
                    .padding(horizontal = 8.dp, vertical = 5.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .clip(RoundedCornerShape(18.dp))
                        .background(palette.keyBg)
                        .clickable {
                            onHapticKey()
                            onEnterSearch()
                        }
                        .padding(horizontal = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Search,
                        contentDescription = null,
                        tint = palette.hintFg,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = "Search emojis",
                        color = palette.hintFg,
                        fontSize = 14.sp,
                    )
                }
            }

            // Scrollable lazily-populated emoji grid
            LazyVerticalGrid(
                columns = GridCells.Fixed(8),
                state = gridState,
                contentPadding = PaddingValues(horizontal = 4.dp, vertical = 4.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
            ) {
                if (catalog.recents.isNotEmpty()) {
                    item(span = { GridItemSpan(maxLineSpan) }, key = "hdr_recents") {
                        SectionHeader("Recently used")
                    }
                    items(catalog.recents, key = { "rec_$it" }) { recentEmoji ->
                        EmojiCell(
                            display = recentEmoji,
                            hasTones = false,
                            onTap = {
                                onHapticLight()
                                onInsertEmoji(recentEmoji)
                            },
                            onLongPress = null,
                        )
                    }
                }

                // Fixed-height 2-row "For this message" section so late LM answers never shift scroll
                item(span = { GridItemSpan(maxLineSpan) }, key = "hdr_for_msg") {
                    SectionHeader("✨ For this message")
                }
                item(span = { GridItemSpan(maxLineSpan) }, key = "box_for_msg") {
                    val recs = panelState.forMessageResults
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(84.dp),
                        contentAlignment = Alignment.CenterStart,
                    ) {
                        if (recs.isEmpty()) {
                            Text(
                                text = "Context-aware emoji suggestions appear here",
                                color = palette.hintFg,
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 10.dp),
                            )
                        } else {
                            LazyHorizontalGrid(
                                rows = GridCells.Fixed(2),
                                contentPadding = PaddingValues(horizontal = 4.dp),
                                modifier = Modifier.fillMaxSize(),
                            ) {
                                items(recs, key = { "fm_${it.emoji}" }) { res ->
                                    val catalogEntry = itemByBase[res.emoji]
                                    val display = catalogEntry?.display ?: res.emoji
                                    EmojiCell(
                                        display = display,
                                        hasTones = catalogEntry?.hasTones == true,
                                        onTap = {
                                            onHapticLight()
                                            onInsertEmoji(display)
                                        },
                                        onLongPress = if (catalogEntry?.hasTones == true) {
                                            {
                                                val cells = onQueryTones(res.emoji)
                                                if (cells.size > 1) {
                                                    onHapticLight()
                                                    tonePopup = ActiveTonePopup(res.emoji, cells)
                                                }
                                            }
                                        } else {
                                            null
                                        },
                                        modifier = Modifier.width(44.dp),
                                    )
                                }
                            }
                        }
                    }
                }

                // Standard Unicode 16.0 catalog groups
                for (group in catalog.groups) {
                    val itemsInGroup = groupedItems[group.id].orEmpty()
                    if (itemsInGroup.isEmpty()) continue
                    item(span = { GridItemSpan(maxLineSpan) }, key = "hdr_${group.id}") {
                        SectionHeader(group.name)
                    }
                    items(itemsInGroup, key = { "${group.id}_${it.emoji}" }) { item ->
                        EmojiCell(
                            display = item.display,
                            hasTones = item.hasTones,
                            onTap = {
                                onHapticLight()
                                onInsertEmoji(item.display)
                            },
                            onLongPress = if (item.hasTones) {
                                {
                                    val cells = onQueryTones(item.emoji)
                                    if (cells.size > 1) {
                                        onHapticLight()
                                        tonePopup = ActiveTonePopup(item.emoji, cells)
                                    }
                                }
                            } else {
                                null
                            },
                        )
                    }
                }
            }

            HorizontalDivider(color = palette.divider)

            // Bottom category tab bar: ABC | tabs | Backspace (repeating)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(44.dp)
                    .background(palette.stripBg)
                    .padding(horizontal = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .height(34.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(palette.actionKeyBg)
                        .clickable {
                            onHapticKey()
                            onExitToKeyboard()
                        }
                        .padding(horizontal = 12.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "ABC",
                        color = palette.keyFg,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                }

                LazyRow(
                    modifier = Modifier
                        .weight(1f)
                        .padding(horizontal = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    if (SECTION_RECENTS in sectionAnchors) {
                        item(key = "tab_recents") {
                            val selected = activeSectionId == SECTION_RECENTS
                            Box(
                                modifier = Modifier
                                    .size(34.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(if (selected) palette.keyPressedBg else palette.stripBg)
                                    .clickable {
                                        onHapticLight()
                                        sectionAnchors[SECTION_RECENTS]?.let { idx ->
                                            scope.launch { gridState.animateScrollToItem(idx) }
                                        }
                                    },
                                contentAlignment = Alignment.Center,
                            ) {
                                Icon(
                                    imageVector = LmkIcons.History,
                                    contentDescription = "Recents",
                                    tint = if (selected) palette.spaceActiveLang else palette.hintFg,
                                    modifier = Modifier.size(18.dp),
                                )
                            }
                        }
                    }

                    item(key = "tab_for_msg") {
                        val selected = activeSectionId == SECTION_FOR_MESSAGE
                        TabGlyph(
                            glyph = "✨",
                            selected = selected,
                            onClick = {
                                onHapticLight()
                                sectionAnchors[SECTION_FOR_MESSAGE]?.let { idx ->
                                    scope.launch { gridState.animateScrollToItem(idx) }
                                }
                            },
                        )
                    }

                    items(catalog.groups, key = { "tab_${it.id}" }) { group ->
                        if (group.id in sectionAnchors) {
                            val selected = activeSectionId == group.id
                            TabGlyph(
                                glyph = group.icon,
                                selected = selected,
                                onClick = {
                                    onHapticLight()
                                    sectionAnchors[group.id]?.let { idx ->
                                        scope.launch { gridState.animateScrollToItem(idx) }
                                    }
                                },
                            )
                        }
                    }
                }

                // Backspace with press + hold auto-repeat
                var bsPressed by remember { mutableStateOf(false) }
                val latestOnBackspace by rememberUpdatedState(onBackspace)
                val latestOnHapticKey by rememberUpdatedState(onHapticKey)
                val latestOnHapticLight by rememberUpdatedState(onHapticLight)
                LaunchedEffect(bsPressed) {
                    if (!bsPressed) return@LaunchedEffect
                    delay(380L)
                    while (isActive && bsPressed) {
                        latestOnBackspace()
                        latestOnHapticLight()
                        delay(70L)
                    }
                }
                Box(
                    modifier = Modifier
                        .size(width = 44.dp, height = 34.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (bsPressed) palette.actionKeyPressedBg else palette.actionKeyBg)
                        .pointerInput(Unit) {
                            detectTapGestures(
                                onPress = {
                                    bsPressed = true
                                    try {
                                        latestOnHapticKey()
                                        latestOnBackspace()
                                        tryAwaitRelease()
                                    } finally {
                                        bsPressed = false
                                    }
                                },
                            )
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = LmkIcons.Backspace,
                        contentDescription = "Backspace",
                        tint = palette.keyFg,
                        modifier = Modifier.size(19.dp),
                    )
                }
            }
        }

        // Skin-tone selector overlay (1×6 row or 1 + 5×5 two-person grid)
        tonePopup?.let { popup ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(palette.keyboardBg.copy(alpha = 0.65f))
                    .clickable { tonePopup = null },
                contentAlignment = Alignment.Center,
            ) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = palette.popupBg,
                    shadowElevation = 10.dp,
                    modifier = Modifier.padding(16.dp),
                ) {
                    val rowsMap = popup.cells.groupBy { it.row }.toSortedMap(compareByDescending { it })
                    Column(
                        modifier = Modifier.padding(10.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        for ((_, rowCells) in rowsMap) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                rowCells.sortedBy { it.col }.forEach { cell ->
                                    Box(
                                        modifier = Modifier
                                            .size(44.dp)
                                            .clip(RoundedCornerShape(10.dp))
                                            .clickable {
                                                onHapticKey()
                                                onSelectTone(popup.baseEmoji, cell.emoji)
                                                onInsertEmoji(cell.emoji)
                                                tonePopup = null
                                            },
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Text(text = cell.emoji, fontSize = 24.sp)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SectionHeader(title: String) {
    val palette = LocalLmkPalette.current
    Text(
        text = title,
        color = palette.hintFg,
        fontSize = 11.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(start = 8.dp, top = 6.dp, bottom = 3.dp),
    )
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun EmojiCell(
    display: String,
    hasTones: Boolean,
    onTap: () -> Unit,
    onLongPress: (() -> Unit)?,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    Box(
        modifier = modifier
            .height(42.dp)
            .clip(RoundedCornerShape(8.dp))
            .combinedClickable(
                onClick = onTap,
                onLongClick = onLongPress,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = display, fontSize = 24.sp)
        if (hasTones) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(end = 5.dp, bottom = 5.dp)
                    .size(4.dp)
                    .clip(CircleShape)
                    .background(palette.hintFg.copy(alpha = 0.7f)),
            )
        }
    }
}

@Composable
private fun TabGlyph(
    glyph: String,
    selected: Boolean,
    onClick: () -> Unit,
) {
    val palette = LocalLmkPalette.current
    Box(
        modifier = Modifier
            .size(34.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(if (selected) palette.keyPressedBg else palette.stripBg)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = glyph, fontSize = 16.sp)
    }
}
