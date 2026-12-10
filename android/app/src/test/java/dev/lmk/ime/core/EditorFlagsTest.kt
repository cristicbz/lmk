package dev.lmk.ime.core

import android.text.InputType
import android.view.inputmethod.EditorInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorFlagsTest {

    private fun editorInfo(inputType: Int, imeOptions: Int = EditorInfo.IME_ACTION_NONE): EditorInfo =
        EditorInfo().apply {
            this.inputType = inputType
            this.imeOptions = imeOptions
        }

    @Test
    fun plainSentenceFieldEnablesAllFeatures() {
        val info = editorInfo(
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES,
            imeOptions = EditorInfo.IME_ACTION_NONE,
        )
        val flags = InputConnectionApplier.extractEditorFlags(info)
        assertTrue(flags.predictionsEnabled)
        assertTrue(flags.autocorrectEnabled)
        assertTrue(flags.smartSpace)
        assertEquals(AutoCapMode.SENTENCES, flags.autoCap)
        assertFalse(flags.enterIsAction)
    }

    @Test
    fun passwordFieldsDisablePredictionsAutocorrectSmartSpaceAndAutoCap() {
        val passwordTypes = listOf(
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD,
        )
        for (type in passwordTypes) {
            val flags = InputConnectionApplier.extractEditorFlags(
                editorInfo(type or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES),
            )
            assertFalse("predictions should be off for $type", flags.predictionsEnabled)
            assertFalse("autocorrect should be off for $type", flags.autocorrectEnabled)
            assertFalse("smartSpace should be off for $type", flags.smartSpace)
            assertEquals("autoCap should be NONE for $type", AutoCapMode.NONE, flags.autoCap)
        }
    }

    @Test
    fun noSuggestionsKeepsTheStripButStopsAutomaticCorrections() {
        val info = editorInfo(
            InputType.TYPE_CLASS_TEXT or
                InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS or
                InputType.TYPE_TEXT_FLAG_CAP_WORDS,
        )
        val flags = InputConnectionApplier.extractEditorFlags(info)
        assertTrue(flags.predictionsEnabled)
        assertFalse(flags.autocorrectEnabled)
        assertTrue(flags.smartSpace)
        assertEquals(AutoCapMode.WORDS, flags.autoCap)
    }

    @Test
    fun noSuggestionsWithAutocorrectGetsEverything() {
        // Google Keep's note body (inputType 0x2ac001) and title (0x280001) on a Pixel 10
        val keepBody = InputConnectionApplier.extractEditorFlags(editorInfo(0x2ac001))
        assertTrue(keepBody.predictionsEnabled)
        assertTrue(keepBody.autocorrectEnabled)
        assertTrue(keepBody.smartSpace)
        assertEquals(AutoCapMode.SENTENCES, keepBody.autoCap)
        val keepTitle = InputConnectionApplier.extractEditorFlags(editorInfo(0x280001))
        assertTrue(keepTitle.predictionsEnabled)
        assertFalse(keepTitle.autocorrectEnabled)
    }

    @Test
    fun uriAndEmailDisableAutocorrectAndSmartSpace() {
        val types = listOf(
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
        )
        for (type in types) {
            val flags = InputConnectionApplier.extractEditorFlags(editorInfo(type))
            assertFalse("autocorrect off for $type", flags.autocorrectEnabled)
            assertFalse("smartSpace off for $type", flags.smartSpace)
            assertEquals(AutoCapMode.NONE, flags.autoCap)
        }
    }

    @Test
    fun autoCapModesMapAccurately() {
        assertEquals(
            AutoCapMode.CHARACTERS,
            InputConnectionApplier.extractEditorFlags(
                editorInfo(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS),
            ).autoCap,
        )
        assertEquals(
            AutoCapMode.WORDS,
            InputConnectionApplier.extractEditorFlags(
                editorInfo(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS),
            ).autoCap,
        )
        assertEquals(
            AutoCapMode.SENTENCES,
            InputConnectionApplier.extractEditorFlags(
                editorInfo(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES),
            ).autoCap,
        )
        assertEquals(
            AutoCapMode.NONE,
            InputConnectionApplier.extractEditorFlags(editorInfo(InputType.TYPE_CLASS_TEXT)).autoCap,
        )
    }

    @Test
    fun enterIsActionRespectsMultilineAndNoEnterActionFlags() {
        val singleLineSend = editorInfo(
            inputType = InputType.TYPE_CLASS_TEXT,
            imeOptions = EditorInfo.IME_ACTION_SEND,
        )
        assertTrue(InputConnectionApplier.extractEditorFlags(singleLineSend).enterIsAction)

        val singleLineNoEnter = editorInfo(
            inputType = InputType.TYPE_CLASS_TEXT,
            imeOptions = EditorInfo.IME_ACTION_SEND or EditorInfo.IME_FLAG_NO_ENTER_ACTION,
        )
        assertFalse(InputConnectionApplier.extractEditorFlags(singleLineNoEnter).enterIsAction)

        val multilineSend = editorInfo(
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE,
            imeOptions = EditorInfo.IME_ACTION_SEND,
        )
        assertFalse(InputConnectionApplier.extractEditorFlags(multilineSend).enterIsAction)

        val unspecified = editorInfo(
            inputType = InputType.TYPE_CLASS_TEXT,
            imeOptions = EditorInfo.IME_ACTION_UNSPECIFIED,
        )
        assertFalse(InputConnectionApplier.extractEditorFlags(unspecified).enterIsAction)
    }
}
