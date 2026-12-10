package dev.lmk.ime.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.LayoutKeyInfo
import dev.lmk.ime.core.PopupEntry
import kotlin.math.roundToInt

@Immutable
internal data class TrailSample(
    val x: Float,
    val y: Float,
    val timeMs: Long,
)

@Immutable
internal data class ActiveLongPressPopup(
    val pointerId: PointerId,
    val key: LayoutKeyInfo,
    val entries: List<PopupEntry>,
    val selectedIndex: Int,
    val anchorXPx: Float,
    val anchorTopYPx: Float,
    val popupLeftPx: Float,
    val cellWidthPx: Float,
)

@Immutable
internal data class ActiveKeyPreview(
    val pointerId: PointerId,
    val label: String,
    val anchorXPx: Float,
    val anchorTopYPx: Float,
)

@Composable
internal fun GlideTrailOverlay(
    trailSamples: List<TrailSample>,
    nowMs: Long,
    trailLifetimeMs: Long,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    Canvas(modifier = modifier.fillMaxSize()) {
        val glowWidth = 14.dp.toPx()
        val coreWidth = 6.dp.toPx()
        for (i in 1 until trailSamples.size) {
            val a = trailSamples[i - 1]
            val b = trailSamples[i]
            val age = (nowMs - b.timeMs).coerceAtLeast(0L)
            val life = (1f - age.toFloat() / trailLifetimeMs).coerceIn(0f, 1f)
            if (life <= 0f) continue
            val start = Offset(a.x, a.y)
            val end = Offset(b.x, b.y)
            drawLine(
                color = palette.trailColor.copy(alpha = life * 0.28f),
                start = start,
                end = end,
                strokeWidth = glowWidth * (0.35f + 0.65f * life),
                cap = StrokeCap.Round,
            )
            drawLine(
                color = palette.trailColor.copy(alpha = life * 0.88f),
                start = start,
                end = end,
                strokeWidth = coreWidth * (0.35f + 0.65f * life),
                cap = StrokeCap.Round,
            )
        }
    }
}

@Composable
internal fun KeyPreviewBubble(
    preview: ActiveKeyPreview,
    gridWidth: Int,
    density: Density,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val bubbleW = 46.dp
    val bubbleH = 52.dp
    val bubbleWPx = with(density) { bubbleW.toPx() }
    val bubbleHPx = with(density) { bubbleH.toPx() }
    val xPx = (preview.anchorXPx - bubbleWPx / 2f)
        .coerceIn(0f, (gridWidth - bubbleWPx).coerceAtLeast(0f))
    val yPx = (preview.anchorTopYPx - bubbleHPx - with(density) { 6.dp.toPx() })
        .coerceAtLeast(-with(density) { 40.dp.toPx() })

    Surface(
        shape = RoundedCornerShape(10.dp),
        color = palette.popupBg,
        shadowElevation = 6.dp,
        modifier = modifier
            .offset { IntOffset(xPx.roundToInt(), yPx.roundToInt()) }
            .size(bubbleW, bubbleH),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = preview.label,
                color = palette.popupFg,
                fontSize = 24.sp,
                fontWeight = FontWeight.Medium,
            )
        }
    }
}

@Composable
internal fun LongPressPopupBar(
    popup: ActiveLongPressPopup,
    density: Density,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val popupH = 48.dp
    val popupHPx = with(density) { popupH.toPx() }
    val yPx = (popup.anchorTopYPx - popupHPx - with(density) { 8.dp.toPx() })
        .coerceAtLeast(-with(density) { 44.dp.toPx() })

    Surface(
        shape = RoundedCornerShape(12.dp),
        color = palette.popupBg,
        shadowElevation = 8.dp,
        modifier = modifier
            .offset { IntOffset(popup.popupLeftPx.roundToInt(), yPx.roundToInt()) }
            .height(popupH),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            popup.entries.forEachIndexed { idx, entry ->
                val selected = idx == popup.selectedIndex
                Box(
                    modifier = Modifier
                        .width(42.dp)
                        .fillMaxHeight()
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (selected) palette.popupSelectedBg else palette.popupBg),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = entry.text,
                        color = if (selected) palette.popupSelectedFg else palette.popupFg,
                        fontSize = 20.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
        }
    }
}
