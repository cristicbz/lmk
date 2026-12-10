package dev.lmk.ime.ui

import android.view.inputmethod.EditorInfo
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.lmk.ime.core.BarGeom
import dev.lmk.ime.core.CharCentre
import dev.lmk.ime.core.DEFAULT_KEYBOARD_ASPECT
import dev.lmk.ime.core.KeyAction
import dev.lmk.ime.core.LayoutKeyInfo
import dev.lmk.ime.core.LayoutKeyRole
import dev.lmk.ime.core.LayoutMetrics
import dev.lmk.ime.core.LayoutResponse
import dev.lmk.ime.core.ShiftMode
import dev.lmk.ime.core.SpaceLabelPart

@Composable
internal fun KeyCap(
    key: LayoutKeyInfo,
    upper: Boolean,
    shiftMode: ShiftMode,
    spaceLabel: List<SpaceLabelPart>,
    imeAction: Int,
    enterIsAction: Boolean,
    inEmojiSearch: Boolean,
    pressed: Boolean,
    modifier: Modifier = Modifier,
) {
    val palette = LocalLmkPalette.current
    val role = key.role
    val action = (role as? LayoutKeyRole.Action)?.action
    val isEnter = action == KeyAction.ENTER
    val isSpace = action == KeyAction.SPACE
    val isShift = action == KeyAction.SHIFT
    val isChar = role is LayoutKeyRole.Char

    val bg = when {
        isEnter -> if (pressed) palette.enterKeyBg.copy(alpha = 0.8f) else palette.enterKeyBg
        isShift && shiftMode == ShiftMode.CAPS -> palette.enterKeyBg
        isChar || isSpace -> if (pressed) palette.keyPressedBg else palette.keyBg
        else -> if (pressed) palette.actionKeyPressedBg else palette.actionKeyBg
    }

    val fg = when {
        isEnter -> palette.enterKeyFg
        isShift && shiftMode == ShiftMode.CAPS -> palette.enterKeyFg
        isShift && shiftMode == ShiftMode.ON -> palette.spaceActiveLang
        else -> palette.keyFg
    }

    val keyDesc = keyContentDescription(
        key = key,
        upper = upper,
        shiftMode = shiftMode,
        spaceLabel = spaceLabel,
        imeAction = imeAction,
        enterIsAction = enterIsAction,
        inEmojiSearch = inEmojiSearch,
    )

    Box(
        modifier = modifier
            .shadow(elevation = if (pressed) 0.dp else 1.dp, shape = RoundedCornerShape(7.dp), clip = false)
            .clip(RoundedCornerShape(7.dp))
            .background(bg)
            .semantics(mergeDescendants = true) {
                contentDescription = keyDesc
                this.role = Role.Button
            },
        contentAlignment = Alignment.Center,
    ) {
        when (role) {
            is LayoutKeyRole.Char -> {
                val ch = role.ch
                val display = formatCharLabel(ch, upper)

                // Top-left accent dot when selected languages have accents on this key
                if (role.hasAlts && ch.length == 1 && ch[0].isLetter()) {
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(start = 4.dp, top = 4.dp)
                            .size(4.dp)
                            .clip(CircleShape)
                            .background(palette.accentDot),
                    )
                }

                // Top-right symbol/dictation corner hint
                if (!role.hint.isNullOrEmpty()) {
                    Text(
                        text = role.hint,
                        color = palette.hintFg,
                        fontSize = 9.sp,
                        lineHeight = 10.sp,
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(end = 3.dp, top = 2.dp),
                    )
                } else if (role.hasAlts && (ch.length != 1 || !ch[0].isLetter())) {
                    // Non-letter keys with long-press lists (e.g. '.') show a subtle dot top-right
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(end = 4.dp, top = 4.dp)
                            .size(4.dp)
                            .clip(CircleShape)
                            .background(palette.hintFg),
                    )
                }

                Text(
                    text = display,
                    color = fg,
                    fontSize = 21.sp,
                    fontWeight = FontWeight.Normal,
                )
            }

            is LayoutKeyRole.Action -> when (role.action) {
                KeyAction.SHIFT -> {
                    Icon(
                        imageVector = if (shiftMode == ShiftMode.CAPS) {
                            LmkIcons.CapsLock
                        } else {
                            LmkIcons.Shift
                        },
                        contentDescription = null,
                        tint = fg,
                        modifier = Modifier.size(21.dp),
                    )
                }

                KeyAction.BACKSPACE -> {
                    Icon(
                        imageVector = LmkIcons.Backspace,
                        contentDescription = null,
                        tint = fg,
                        modifier = Modifier.size(20.dp),
                    )
                }

                KeyAction.ENTER -> {
                    val icon = if (enterIsAction) {
                        when (imeAction) {
                            EditorInfo.IME_ACTION_SEARCH -> Icons.Rounded.Search
                            EditorInfo.IME_ACTION_SEND -> Icons.AutoMirrored.Rounded.Send
                            EditorInfo.IME_ACTION_GO, EditorInfo.IME_ACTION_NEXT -> Icons.AutoMirrored.Rounded.ArrowForward
                            EditorInfo.IME_ACTION_DONE -> Icons.Rounded.Check
                            else -> LmkIcons.KeyboardReturn
                        }
                    } else {
                        LmkIcons.KeyboardReturn
                    }
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = fg,
                        modifier = Modifier.size(21.dp),
                    )
                }

                KeyAction.SPACE -> {
                    val annotated = buildAnnotatedString {
                        if (spaceLabel.isEmpty()) {
                            withStyle(SpanStyle(color = palette.spaceInactiveLang)) {
                                append("EN")
                            }
                        } else {
                            spaceLabel.forEachIndexed { idx, part ->
                                if (idx > 0) {
                                    withStyle(SpanStyle(color = palette.spaceInactiveLang)) {
                                        append(spaceLabelSeparator(part))
                                    }
                                }
                                withStyle(
                                    SpanStyle(
                                        color = if (part.on) palette.spaceActiveLang else palette.spaceInactiveLang,
                                        fontWeight = if (part.on) FontWeight.Bold else FontWeight.Normal,
                                    ),
                                ) {
                                    append(part.text)
                                }
                            }
                        }
                    }
                    Text(
                        text = annotated,
                        fontSize = 13.sp,
                        maxLines = 1,
                    )
                }

                KeyAction.EMOJI -> {
                    Text(
                        text = if (inEmojiSearch) "ABC" else (role.label ?: "😊"),
                        color = fg,
                        fontSize = if (inEmojiSearch) 13.sp else 18.sp,
                        fontWeight = if (inEmojiSearch) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }

                KeyAction.LAYER -> {
                    Text(
                        text = role.label ?: role.to.orEmpty(),
                        color = fg,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            LayoutKeyRole.Gap -> Unit
        }
    }
}

internal fun buildLayoutMetrics(layer: LayoutResponse, widthPx: Int, heightPx: Int): LayoutMetrics? {
    if (widthPx <= 0 || heightPx <= 0 || layer.rows.isEmpty()) return null
    val unitW = widthPx / 10f
    val rowH = heightPx.toFloat() / layer.rows.size
    val aspect = if (unitW > 0f) rowH / unitW else DEFAULT_KEYBOARD_ASPECT
    if (layer.name != "letters") {
        return LayoutMetrics(
            aspect = aspect,
            layer = layer.name,
            spaceBar = null,
            charCentres = null,
        )
    }
    var spaceBar: BarGeom? = null
    val centres = mutableListOf<CharCentre>()
    layer.rows.forEachIndexed { rIdx, row ->
        row.forEach { k ->
            when (val role = k.role) {
                is LayoutKeyRole.Action -> {
                    if (role.action == KeyAction.SPACE) {
                        spaceBar = BarGeom(k.x0, k.x1, rIdx.toFloat(), (rIdx + 1).toFloat())
                    }
                }
                is LayoutKeyRole.Char -> centres.add(CharCentre(role.ch, k.cx, k.cy))
                LayoutKeyRole.Gap -> Unit
            }
        }
    }
    return LayoutMetrics(
        aspect = aspect,
        layer = layer.name,
        spaceBar = spaceBar,
        charCentres = centres,
    )
}

internal fun spaceLabelSeparator(part: SpaceLabelPart): String =
    if (part.code == "+" || part.text.startsWith("+")) " " else " · "

fun formatSpaceLabel(parts: List<SpaceLabelPart>): String {
    if (parts.isEmpty()) return "EN"
    return buildString {
        parts.forEachIndexed { idx, part ->
            if (idx > 0) append(spaceLabelSeparator(part))
            append(part.text)
        }
    }
}

fun keyContentDescription(
    key: LayoutKeyInfo,
    upper: Boolean = false,
    shiftMode: ShiftMode = ShiftMode.OFF,
    spaceLabel: List<SpaceLabelPart> = emptyList(),
    imeAction: Int = EditorInfo.IME_ACTION_NONE,
    enterIsAction: Boolean = false,
    inEmojiSearch: Boolean = false,
): String = when (val role = key.role) {
    LayoutKeyRole.Gap -> ""
    is LayoutKeyRole.Char -> {
        val ch = role.ch
        when {
            ch == "," && role.hint == "🎤" -> "Comma, hold for voice dictation"
            ch == "," -> "Comma"
            ch == "." -> "Period"
            else -> formatCharLabel(ch, upper)
        }
    }
    is LayoutKeyRole.Action -> when (role.action) {
        KeyAction.SHIFT -> when (shiftMode) {
            ShiftMode.CAPS -> "Caps Lock on"
            ShiftMode.ON -> "Shift on"
            ShiftMode.OFF -> "Shift"
        }
        KeyAction.BACKSPACE -> "Backspace"
        KeyAction.SPACE -> {
            val langText = formatSpaceLabel(spaceLabel)
            if (langText.isNotEmpty()) "Space, $langText" else "Space"
        }
        KeyAction.ENTER -> if (enterIsAction) {
            when (imeAction) {
                EditorInfo.IME_ACTION_SEARCH -> "Search"
                EditorInfo.IME_ACTION_SEND -> "Send"
                EditorInfo.IME_ACTION_GO -> "Go"
                EditorInfo.IME_ACTION_NEXT -> "Next"
                EditorInfo.IME_ACTION_DONE -> "Done"
                EditorInfo.IME_ACTION_PREVIOUS -> "Previous"
                else -> "Enter"
            }
        } else {
            "Enter"
        }
        KeyAction.EMOJI -> if (inEmojiSearch) "Back to letters" else "Emoji"
        KeyAction.LAYER -> when (role.to) {
            "symbols" -> "Symbols"
            "symbols2" -> "More symbols"
            "letters" -> "Letters"
            else -> role.label ?: "Switch keyboard layer"
        }
    }
}
