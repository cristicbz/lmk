package dev.lmk.ime.ui

import android.view.inputmethod.EditorInfo
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.text.input.KeyboardType
import dev.lmk.ime.core.BarGeom
import dev.lmk.ime.core.CharCentre
import dev.lmk.ime.core.KeyAction
import dev.lmk.ime.core.LayoutKeyInfo
import dev.lmk.ime.core.LayoutKeyRole
import dev.lmk.ime.core.LayoutResponse
import dev.lmk.ime.core.ShiftMode
import dev.lmk.ime.core.SpaceLabelPart
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UiHelpersTest {

    private fun charKey(ch: String, cx: Float = 0.5f, cy: Float = 0.5f, hint: String? = null): LayoutKeyInfo =
        LayoutKeyInfo(
            role = LayoutKeyRole.Char(ch = ch, hint = hint, hasAlts = false),
            width = 1f,
            x0 = cx - 0.5f,
            x1 = cx + 0.5f,
            cx = cx,
            cy = cy,
        )

    private fun actionKey(
        action: KeyAction,
        to: String? = null,
        label: String? = null,
        x0: Float = 0f,
        x1: Float = 1f,
    ): LayoutKeyInfo = LayoutKeyInfo(
        role = LayoutKeyRole.Action(action = action, to = to, label = label),
        width = x1 - x0,
        x0 = x0,
        x1 = x1,
        cx = (x0 + x1) / 2f,
        cy = 3.5f,
    )

    @Test
    fun buildLayoutMetricsOnlyEmitsSpaceBarAndCentresForLettersLayer() {
        val letters = LayoutResponse(
            name = "letters",
            rows = listOf(
                listOf(charKey("q", 0.5f, 0.5f)),
                listOf(actionKey(KeyAction.SPACE, x0 = 2f, x1 = 7f)),
            ),
        )
        val mLetters = checkNotNull(buildLayoutMetrics(letters, widthPx = 1000, heightPx = 260)) {
            "Expected letters LayerMetrics"
        }
        assertEquals("letters", mLetters.layer)
        assertEquals(BarGeom(2f, 7f, 1f, 2f), mLetters.spaceBar)
        assertEquals(listOf(CharCentre("q", 0.5f, 0.5f)), mLetters.charCentres)

        val symbols = LayoutResponse(
            name = "symbols",
            rows = listOf(
                listOf(charKey("1", 0.5f, 0.5f)),
                listOf(actionKey(KeyAction.SPACE, x0 = 2f, x1 = 7f)),
            ),
        )
        val mSymbols = checkNotNull(buildLayoutMetrics(symbols, widthPx = 1000, heightPx = 260)) {
            "Expected symbols LayerMetrics"
        }
        assertEquals("symbols", mSymbols.layer)
        assertNull("Non-letters layer must not overwrite spaceBar", mSymbols.spaceBar)
        assertNull("Non-letters layer must not overwrite charCentres", mSymbols.charCentres)
    }

    @Test
    fun testBenchKeyboardOptionsSetsPasswordTypeAndDisablesAutoCorrect() {
        val pw = testBenchKeyboardOptions(passwordMode = true)
        assertEquals(KeyboardType.Password, pw.keyboardType)
        assertEquals(false, pw.autoCorrectEnabled)

        val normal = testBenchKeyboardOptions(passwordMode = false)
        assertEquals(KeyboardOptions.Default, normal)
    }

    @Test
    fun formatSpaceLabelUsesSpaceBeforeOverflowBadgeAndMiddleDotBetweenLanguages() {
        assertEquals("EN", formatSpaceLabel(emptyList()))
        assertEquals(
            "EN · RO",
            formatSpaceLabel(
                listOf(
                    SpaceLabelPart("en", "EN", on = true),
                    SpaceLabelPart("ro", "RO", on = false),
                ),
            ),
        )
        assertEquals(
            "EN · RO +2",
            formatSpaceLabel(
                listOf(
                    SpaceLabelPart("en", "EN", on = true),
                    SpaceLabelPart("ro", "RO", on = false),
                    SpaceLabelPart("+", "+2", on = false),
                ),
            ),
        )
        assertEquals(
            "EN · RO · FR +3",
            formatSpaceLabel(
                listOf(
                    SpaceLabelPart("en", "EN", on = false),
                    SpaceLabelPart("ro", "RO", on = true),
                    SpaceLabelPart("fr", "FR", on = false),
                    SpaceLabelPart("+", "+3", on = false),
                ),
            ),
        )
    }

    @Test
    fun keyContentDescriptionCoversCharKeysAndAllSpecialActions() {
        assertEquals("a", keyContentDescription(charKey("a"), upper = false))
        assertEquals("A", keyContentDescription(charKey("a"), upper = true))
        assertEquals("ẞ", keyContentDescription(charKey("ß"), upper = true))
        assertEquals("Comma", keyContentDescription(charKey(",")))
        assertEquals("Comma, hold for voice dictation", keyContentDescription(charKey(",", hint = "🎤")))
        assertEquals("Period", keyContentDescription(charKey(".")))

        assertEquals("Shift", keyContentDescription(actionKey(KeyAction.SHIFT), shiftMode = ShiftMode.OFF))
        assertEquals("Shift on", keyContentDescription(actionKey(KeyAction.SHIFT), shiftMode = ShiftMode.ON))
        assertEquals("Caps Lock on", keyContentDescription(actionKey(KeyAction.SHIFT), shiftMode = ShiftMode.CAPS))
        assertEquals("Backspace", keyContentDescription(actionKey(KeyAction.BACKSPACE)))
        assertEquals(
            "Space, EN · RO +1",
            keyContentDescription(
                actionKey(KeyAction.SPACE),
                spaceLabel = listOf(
                    SpaceLabelPart("en", "EN", true),
                    SpaceLabelPart("ro", "RO", false),
                    SpaceLabelPart("+", "+1", false),
                ),
            ),
        )
        assertEquals("Enter", keyContentDescription(actionKey(KeyAction.ENTER), enterIsAction = false))
        assertEquals(
            "Search",
            keyContentDescription(actionKey(KeyAction.ENTER), imeAction = EditorInfo.IME_ACTION_SEARCH, enterIsAction = true),
        )
        assertEquals(
            "Send",
            keyContentDescription(actionKey(KeyAction.ENTER), imeAction = EditorInfo.IME_ACTION_SEND, enterIsAction = true),
        )
        assertEquals("Emoji", keyContentDescription(actionKey(KeyAction.EMOJI), inEmojiSearch = false))
        assertEquals("Back to letters", keyContentDescription(actionKey(KeyAction.EMOJI), inEmojiSearch = true))
        assertEquals("Symbols", keyContentDescription(actionKey(KeyAction.LAYER, to = "symbols")))
        assertEquals("More symbols", keyContentDescription(actionKey(KeyAction.LAYER, to = "symbols2")))
        assertEquals("Letters", keyContentDescription(actionKey(KeyAction.LAYER, to = "letters")))
    }

    @Test
    fun resolveShiftModeOnSyncResetsCapsAndManualUnshiftWhenInputGenChanges() {
        // Within same input field, CAPS stays sticky
        assertEquals(
            ShiftMode.CAPS,
            resolveShiftModeOnSync(current = ShiftMode.CAPS, autoShift = false, inputGenChanged = false),
        )
        assertEquals(
            ShiftMode.ON,
            resolveShiftModeOnSync(current = ShiftMode.OFF, autoShift = true, inputGenChanged = false),
        )
        assertEquals(
            ShiftMode.OFF,
            resolveShiftModeOnSync(current = ShiftMode.ON, autoShift = false, inputGenChanged = false),
        )

        // New input field (inputGenChanged = true): breaks CAPS lock and restores autoShift
        assertEquals(
            ShiftMode.OFF,
            resolveShiftModeOnSync(current = ShiftMode.CAPS, autoShift = false, inputGenChanged = true),
        )
        assertEquals(
            ShiftMode.ON,
            resolveShiftModeOnSync(current = ShiftMode.CAPS, autoShift = true, inputGenChanged = true),
        )
        // Prior manual unshift in Field A (OFF) resets to ON in empty Field B (autoShift = true)
        assertEquals(
            ShiftMode.ON,
            resolveShiftModeOnSync(current = ShiftMode.OFF, autoShift = true, inputGenChanged = true),
        )
        assertTrue(
            resolveShiftModeOnSync(current = ShiftMode.ON, autoShift = false, inputGenChanged = true) == ShiftMode.OFF,
        )
    }
}
