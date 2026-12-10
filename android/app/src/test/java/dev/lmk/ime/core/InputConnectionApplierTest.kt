package dev.lmk.ime.core

import android.text.InputType
import android.view.KeyEvent
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedText
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnectionWrapper
import android.view.inputmethod.SurroundingText
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class InputConnectionApplierTest {

    private class FakeInputConnection(initial: String = "", selStart: Int = initial.length, selEnd: Int = selStart) :
        InputConnectionWrapper(null, false) {

        private val buf = StringBuilder(initial)
        var selectionStart: Int = selStart
            private set
        var selectionEnd: Int = selEnd
            private set

        var batchDepth: Int = 0
            private set
        var batchCalls: Int = 0
            private set
        val performedActions = mutableListOf<Int>()
        val keyEventsSent = mutableListOf<KeyEvent>()

        val text: String get() = buf.toString()

        override fun beginBatchEdit(): Boolean {
            batchDepth++
            batchCalls++
            return true
        }

        override fun endBatchEdit(): Boolean {
            batchDepth--
            return true
        }

        override fun getSurroundingText(beforeLength: Int, afterLength: Int, flags: Int): SurroundingText? {
            // Return null so JVM tests exercise the standard InputConnection getters + ExtractedText cleanly.
            return null
        }

        override fun getTextBeforeCursor(n: Int, flags: Int): CharSequence {
            val lo = minOf(selectionStart, selectionEnd)
            val start = (lo - n).coerceAtLeast(0)
            return buf.substring(start, lo)
        }

        override fun getTextAfterCursor(n: Int, flags: Int): CharSequence {
            val hi = maxOf(selectionStart, selectionEnd)
            val end = (hi + n).coerceAtMost(buf.length)
            return buf.substring(hi, end)
        }

        override fun getSelectedText(flags: Int): CharSequence? {
            val lo = minOf(selectionStart, selectionEnd)
            val hi = maxOf(selectionStart, selectionEnd)
            return if (lo == hi) null else buf.substring(lo, hi)
        }

        override fun getExtractedText(request: ExtractedTextRequest?, flags: Int): ExtractedText {
            return ExtractedText().apply {
                this.text = buf.toString()
                this.startOffset = 0
                this.selectionStart = this@FakeInputConnection.selectionStart
                this.selectionEnd = this@FakeInputConnection.selectionEnd
            }
        }

        override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean {
            val lo = minOf(selectionStart, selectionEnd)
            val hi = maxOf(selectionStart, selectionEnd)
            val delAfterEnd = (hi + afterLength).coerceAtMost(buf.length)
            buf.delete(hi, delAfterEnd)
            val delBeforeStart = (lo - beforeLength).coerceAtLeast(0)
            val removedBefore = lo - delBeforeStart
            buf.delete(delBeforeStart, lo)
            selectionStart = lo - removedBefore
            selectionEnd = hi - removedBefore
            return true
        }

        override fun commitText(text: CharSequence?, newCursorPosition: Int): Boolean {
            val ins = text?.toString().orEmpty()
            val lo = minOf(selectionStart, selectionEnd)
            val hi = maxOf(selectionStart, selectionEnd)
            buf.replace(lo, hi, ins)
            val newPos = if (newCursorPosition > 0) {
                (lo + ins.length + newCursorPosition - 1).coerceIn(0, buf.length)
            } else {
                (lo + newCursorPosition).coerceIn(0, buf.length)
            }
            selectionStart = newPos
            selectionEnd = newPos
            return true
        }

        override fun setSelection(start: Int, end: Int): Boolean {
            selectionStart = start.coerceIn(0, buf.length)
            selectionEnd = end.coerceIn(0, buf.length)
            return true
        }

        override fun performEditorAction(editorAction: Int): Boolean {
            performedActions.add(editorAction)
            return true
        }

        override fun sendKeyEvent(event: KeyEvent?): Boolean {
            if (event != null) keyEventsSent.add(event)
            return true
        }
    }

    @Test
    fun replaceSurroundingAutocorrectRunsInsideBalancedBatchEdit() {
        val ic = FakeInputConnection("Hello teh")
        val res = InputConnectionApplier.applyEdits(
            ic = ic,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 3u,
                    deleteAfterUtf16 = 0u,
                    insert = "the ",
                    cursorDeltaUtf16 = 0,
                    expectedBefore = null,
                ),
            ),
        )
        assertFalse(res.mismatch)
        assertEquals(1, res.appliedCount)
        assertEquals(0, ic.batchDepth)
        assertEquals(1, ic.batchCalls)
        assertEquals("Hello the ", ic.text)
        assertEquals(10, ic.selectionStart)
    }

    @Test
    fun replaceSurroundingExpectedBeforeGuardMatchesAndAbortsOnMismatch() {
        val icMatch = FakeInputConnection("Hello teh ")
        val resMatch = InputConnectionApplier.applyEdits(
            ic = icMatch,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 4u,
                    deleteAfterUtf16 = 0u,
                    insert = "the ",
                    cursorDeltaUtf16 = 0,
                    expectedBefore = "teh ",
                ),
            ),
        )
        assertFalse(resMatch.mismatch)
        assertEquals("Hello the ", icMatch.text)

        val icMismatch = FakeInputConnection("Hello teX ")
        val resMismatch = InputConnectionApplier.applyEdits(
            ic = icMismatch,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 4u,
                    deleteAfterUtf16 = 0u,
                    insert = "the ",
                    cursorDeltaUtf16 = 0,
                    expectedBefore = "teh ",
                ),
            ),
        )
        assertTrue(resMismatch.mismatch)
        assertEquals(0, resMismatch.appliedCount)
        assertEquals(0, icMismatch.batchDepth)
        assertEquals("Hello teX ", icMismatch.text)
    }

    @Test
    fun replaceSurroundingSupportsCursorDeltaOverExistingSpace() {
        // Cursor sits right before existing space: "hi| world"
        val ic = FakeInputConnection("hi world", selStart = 2, selEnd = 2)
        val res = InputConnectionApplier.applyEdits(
            ic = ic,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 2u,
                    deleteAfterUtf16 = 0u,
                    insert = "hello",
                    cursorDeltaUtf16 = 1, // step over existing space
                    expectedBefore = null,
                ),
            ),
        )
        assertFalse(res.mismatch)
        assertEquals("hello world", ic.text)
        assertEquals(6, ic.selectionStart)
        assertEquals(6, ic.selectionEnd)
    }

    @Test
    fun replaceSurroundingDeletesActiveSelectionWithEmptyInsert() {
        val ic = FakeInputConnection("hello world", selStart = 6, selEnd = 11)
        val res = InputConnectionApplier.applyEdits(
            ic = ic,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 0u,
                    deleteAfterUtf16 = 0u,
                    insert = "",
                    cursorDeltaUtf16 = 0,
                    expectedBefore = null,
                ),
            ),
        )
        assertFalse(res.mismatch)
        assertEquals("hello ", ic.text)
        assertEquals(6, ic.selectionStart)
    }

    @Test
    fun moveCursorMovesAndClampsCorrectly() {
        val ic = FakeInputConnection("abcdef", selStart = 3, selEnd = 3)
        InputConnectionApplier.applyEdits(ic, null, listOf(EditOp.MoveCursor(-2)))
        assertEquals(1, ic.selectionStart)

        InputConnectionApplier.applyEdits(ic, null, listOf(EditOp.MoveCursor(-50)))
        assertEquals(0, ic.selectionStart)

        InputConnectionApplier.applyEdits(ic, null, listOf(EditOp.MoveCursor(100)))
        assertEquals(6, ic.selectionStart)
    }

    @Test
    fun performEditorActionAndSendKeyDispatchProperly() {
        val ic = FakeInputConnection("")
        val infoSend = EditorInfo().apply { imeOptions = EditorInfo.IME_ACTION_SEND }
        InputConnectionApplier.applyEdits(ic, infoSend, listOf(EditOp.PerformEditorAction))
        assertEquals(listOf(EditorInfo.IME_ACTION_SEND), ic.performedActions)

        val infoNone = EditorInfo().apply { imeOptions = EditorInfo.IME_ACTION_NONE }
        InputConnectionApplier.applyEdits(ic, infoNone, listOf(EditOp.PerformEditorAction))
        assertEquals(2, ic.keyEventsSent.size) // DOWN + UP

        InputConnectionApplier.applyEdits(ic, infoNone, listOf(EditOp.SendKey(FallbackKey.BACKSPACE)))
        assertEquals(4, ic.keyEventsSent.size)
    }

    @Test
    fun readSurroundingHandlesSurrogatePairUtf16Offsets() {
        val text = "Hi 🍕 there"
        // "Hi " = 3, "🍕" = 2 UTF-16 code units, " " = 1 => cursor at index 6 before "there"
        val ic = FakeInputConnection(text, selStart = 6, selEnd = 6)
        val info = EditorInfo().apply {
            initialSelStart = 6
            initialSelEnd = 6
        }
        val ctx = InputConnectionApplier.readSurrounding(ic, info)
        assertEquals("Hi 🍕 ", ctx.beforeCursor)
        assertEquals("", ctx.selected)
        assertEquals("there", ctx.afterCursor)
        assertEquals(6, ctx.selStartUtf16)
        assertEquals(6, ctx.selEndUtf16)
    }

    @Test
    fun expectedBeforeGuardAbortsWithoutWipingActiveSelection() {
        // User selected "world" right after "teh " — late autocorrect with expectedBefore != null MUST NOT wipe it.
        val ic = FakeInputConnection("teh world", selStart = 4, selEnd = 9)
        val res = InputConnectionApplier.applyEdits(
            ic = ic,
            editorInfo = null,
            edits = listOf(
                EditOp.ReplaceSurrounding(
                    deleteBeforeUtf16 = 4u,
                    deleteAfterUtf16 = 0u,
                    insert = "the ",
                    cursorDeltaUtf16 = 0,
                    expectedBefore = "teh ",
                ),
            ),
        )
        assertTrue("Active selection must trigger mismatch when expectedBefore != null", res.mismatch)
        assertEquals(0, res.appliedCount)
        assertEquals(0, ic.batchDepth)
        assertEquals("teh world", ic.text)
        assertEquals(4, ic.selectionStart)
        assertEquals(9, ic.selectionEnd)
    }

    @Test
    fun readSurroundingPrefersExtractedTextAndRestrictsInitialSelFallback() {
        // 1. ExtractedText wins over stale EditorInfo.initialSelStart/End
        val icWithEt = FakeInputConnection("hello world", selStart = 11, selEnd = 11)
        val staleInfo = EditorInfo().apply {
            initialSelStart = 2
            initialSelEnd = 5
        }
        val ctxEt = InputConnectionApplier.readSurrounding(icWithEt, staleInfo, allowInitialSel = true)
        assertEquals(11, ctxEt.selStartUtf16)
        assertEquals(11, ctxEt.selEndUtf16)

        // 2. When getSurroundingText and getExtractedText both return null:
        //    - allowInitialSel = false MUST ignore stale EditorInfo.initialSel and use before.length / before+selected
        //    - allowInitialSel = true uses EditorInfo.initialSelStart/End
        val icNoEt = object : InputConnectionWrapper(null, false) {
            override fun getSurroundingText(beforeLength: Int, afterLength: Int, flags: Int): SurroundingText? = null
            override fun getExtractedText(request: ExtractedTextRequest?, flags: Int): ExtractedText? = null
            override fun getTextBeforeCursor(n: Int, flags: Int): CharSequence = "hello "
            override fun getSelectedText(flags: Int): CharSequence = "world"
            override fun getTextAfterCursor(n: Int, flags: Int): CharSequence = "!"
        }
        val infoWithOffset = EditorInfo().apply {
            initialSelStart = 100
            initialSelEnd = 105
        }

        val withoutInitial = InputConnectionApplier.readSurrounding(icNoEt, infoWithOffset, allowInitialSel = false)
        assertEquals(6, withoutInitial.selStartUtf16)
        assertEquals(11, withoutInitial.selEndUtf16)

        val withInitial = InputConnectionApplier.readSurrounding(icNoEt, infoWithOffset, allowInitialSel = true)
        assertEquals(100, withInitial.selStartUtf16)
        assertEquals(105, withInitial.selEndUtf16)
    }

    @Test
    fun sensitiveFieldSkipsReadingSurroundingTextAndReturnsEmptySnapshot() {
        var readCalls = 0
        val spyIc = object : InputConnectionWrapper(null, false) {
            override fun getSurroundingText(beforeLength: Int, afterLength: Int, flags: Int): SurroundingText? {
                readCalls++
                return null
            }

            override fun getTextBeforeCursor(n: Int, flags: Int): CharSequence {
                readCalls++
                return "hunter2"
            }

            override fun getSelectedText(flags: Int): CharSequence {
                readCalls++
                return "secret"
            }

            override fun getTextAfterCursor(n: Int, flags: Int): CharSequence {
                readCalls++
                return "tail"
            }

            override fun getExtractedText(request: ExtractedTextRequest?, flags: Int): ExtractedText? {
                readCalls++
                return null
            }
        }

        val pwInfo = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        assertTrue(InputConnectionApplier.isSensitiveField(pwInfo))
        val snap = InputConnectionApplier.readSurroundingSafe(spyIc, pwInfo, allowInitialSel = true)
        assertEquals(0, readCalls)
        assertEquals(InputConnectionApplier.emptySurroundingContext(), snap)

        val normalInfo = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT
        }
        assertFalse(InputConnectionApplier.isSensitiveField(normalInfo))
        val normalSnap = InputConnectionApplier.readSurroundingSafe(spyIc, normalInfo, allowInitialSel = false)
        assertTrue(readCalls > 0)
        assertEquals("hunter2", normalSnap.beforeCursor)
    }
}
