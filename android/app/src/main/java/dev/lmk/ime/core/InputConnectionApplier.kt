package dev.lmk.ime.core

import android.text.InputType
import android.view.KeyEvent
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import kotlin.math.abs

data class SurroundingContext(
    val beforeCursor: String,
    val selected: String,
    val afterCursor: String,
    val selStartUtf16: Int,
    val selEndUtf16: Int,
)

data class ApplyResult(
    val appliedCount: Int,
    val mismatch: Boolean = false,
)

/**
 * Translates Rust [EditOp]s safely onto Android's [InputConnection] and extracts privacy-aware
 * [EditorFlags] and UTF-16 [SurroundingContext] from [EditorInfo] / [InputConnection].
 */
object InputConnectionApplier {
    const val DEFAULT_BEFORE_CHARS = 2000
    const val DEFAULT_AFTER_CHARS = 256

    private val VALID_EDITOR_ACTIONS = setOf(
        EditorInfo.IME_ACTION_GO,
        EditorInfo.IME_ACTION_SEARCH,
        EditorInfo.IME_ACTION_SEND,
        EditorInfo.IME_ACTION_NEXT,
        EditorInfo.IME_ACTION_DONE,
        EditorInfo.IME_ACTION_PREVIOUS,
    )

    fun isSensitiveField(editorInfo: EditorInfo?): Boolean {
        if (editorInfo == null) return false
        val inputType = editorInfo.inputType
        val typeClass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        return (typeClass == InputType.TYPE_CLASS_TEXT && (
            variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
            )) || (typeClass == InputType.TYPE_CLASS_NUMBER &&
            variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD)
    }

    fun emptySurroundingContext(): SurroundingContext = SurroundingContext(
        beforeCursor = "",
        selected = "",
        afterCursor = "",
        selStartUtf16 = 0,
        selEndUtf16 = 0,
    )

    fun extractEditorFlags(editorInfo: EditorInfo?): EditorFlags {
        if (editorInfo == null) return defaultEditorFlags()
        val inputType = editorInfo.inputType
        val typeClass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        val flags = inputType and InputType.TYPE_MASK_FLAGS

        val isPassword = isSensitiveField(editorInfo)

        val isNoSuggestions = typeClass == InputType.TYPE_CLASS_TEXT &&
            (flags and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0

        val isNonTextClass = typeClass == InputType.TYPE_CLASS_NUMBER ||
            typeClass == InputType.TYPE_CLASS_PHONE ||
            typeClass == InputType.TYPE_CLASS_DATETIME

        val isUriOrEmail = typeClass == InputType.TYPE_CLASS_TEXT && (
            variation == InputType.TYPE_TEXT_VARIATION_URI ||
                variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS ||
                variation == InputType.TYPE_TEXT_VARIATION_FILTER
            )

        // TYPE_TEXT_FLAG_NO_SUGGESTIONS is set by many apps on ordinary prose fields (Google Keep's
        // note title and body both carry it; the body also asks for AUTO_CORRECT), so it does not
        // hide the suggestion strip. It only stops automatic corrections, unless the field also
        // asks for AUTO_CORRECT: the user still picks suggestions, nothing is replaced unasked.
        val autoCorrectRequested = typeClass == InputType.TYPE_CLASS_TEXT &&
            (flags and InputType.TYPE_TEXT_FLAG_AUTO_CORRECT) != 0
        val predictionsEnabled = !isPassword && !isNonTextClass
        val autocorrectEnabled = predictionsEnabled && !isUriOrEmail && (!isNoSuggestions || autoCorrectRequested)
        val smartSpace = predictionsEnabled && !isUriOrEmail

        val autoCap = when {
            isPassword || isUriOrEmail || isNonTextClass -> AutoCapMode.NONE
            typeClass != InputType.TYPE_CLASS_TEXT -> AutoCapMode.NONE
            (flags and InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS) != 0 -> AutoCapMode.CHARACTERS
            (flags and InputType.TYPE_TEXT_FLAG_CAP_WORDS) != 0 -> AutoCapMode.WORDS
            (flags and InputType.TYPE_TEXT_FLAG_CAP_SENTENCES) != 0 -> AutoCapMode.SENTENCES
            else -> AutoCapMode.NONE
        }

        val imeOptions = editorInfo.imeOptions
        val action = imeOptions and EditorInfo.IME_MASK_ACTION
        val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        val isMultiline = typeClass == InputType.TYPE_CLASS_TEXT &&
            (flags and InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0
        val hasRealAction = action != EditorInfo.IME_ACTION_NONE &&
            action != EditorInfo.IME_ACTION_UNSPECIFIED
        val enterIsAction = !noEnterAction && !isMultiline && hasRealAction

        return EditorFlags(
            predictionsEnabled = predictionsEnabled,
            autocorrectEnabled = autocorrectEnabled,
            autoCap = autoCap,
            enterIsAction = enterIsAction,
            smartSpace = smartSpace,
        )
    }

    fun readSurrounding(
        ic: InputConnection,
        editorInfo: EditorInfo? = null,
        beforeChars: Int = DEFAULT_BEFORE_CHARS,
        afterChars: Int = DEFAULT_AFTER_CHARS,
        allowInitialSel: Boolean = false,
    ): SurroundingContext {
        val st = runCatching { ic.getSurroundingText(beforeChars, afterChars, 0) }.getOrNull()
        val stText = st?.text?.toString()
        if (st != null && stText != null) {
            val rawStart = st.selectionStart.coerceIn(0, stText.length)
            val rawEnd = st.selectionEnd.coerceIn(0, stText.length)
            val lo = minOf(rawStart, rawEnd)
            val hi = maxOf(rawStart, rawEnd)
            val before = stText.substring(0, lo)
            val selected = stText.substring(lo, hi)
            val after = stText.substring(hi)
            val baseOffset = if (st.offset >= 0) st.offset else 0
            return SurroundingContext(
                beforeCursor = before,
                selected = selected,
                afterCursor = after,
                selStartUtf16 = baseOffset + lo,
                selEndUtf16 = baseOffset + hi,
            )
        }

        val before = ic.getTextBeforeCursor(beforeChars, 0)?.toString().orEmpty()
        val selected = ic.getSelectedText(0)?.toString().orEmpty()
        val after = ic.getTextAfterCursor(afterChars, 0)?.toString().orEmpty()
        val et = runCatching { ic.getExtractedText(ExtractedTextRequest(), 0) }.getOrNull()
        val etOffset = et?.startOffset?.coerceAtLeast(0) ?: 0
        val etStart = et?.selectionStart?.takeIf { it >= 0 }?.let { etOffset + it }
        val etEnd = et?.selectionEnd?.takeIf { it >= 0 }?.let { etOffset + it }
        val selStart = etStart
            ?: (if (allowInitialSel) editorInfo?.initialSelStart?.takeIf { it >= 0 } else null)
            ?: before.length
        val selEnd = etEnd
            ?: (if (allowInitialSel) editorInfo?.initialSelEnd?.takeIf { it >= 0 } else null)
            ?: (before.length + selected.length)
        return SurroundingContext(
            beforeCursor = before,
            selected = selected,
            afterCursor = after,
            selStartUtf16 = minOf(selStart, selEnd),
            selEndUtf16 = maxOf(selStart, selEnd),
        )
    }

    fun readSurroundingSafe(
        ic: InputConnection?,
        editorInfo: EditorInfo?,
        allowInitialSel: Boolean = false,
    ): SurroundingContext {
        if (ic == null || isSensitiveField(editorInfo)) {
            return emptySurroundingContext()
        }
        return readSurrounding(ic, editorInfo, allowInitialSel = allowInitialSel)
    }

    fun applyEdits(
        ic: InputConnection,
        editorInfo: EditorInfo?,
        edits: List<EditOp>,
    ): ApplyResult {
        if (edits.isEmpty()) return ApplyResult(appliedCount = 0, mismatch = false)

        var applied = 0
        ic.beginBatchEdit()
        try {
            for (op in edits) {
                when (op) {
                    is EditOp.ReplaceSurrounding -> {
                        val delBefore = op.deleteBeforeUtf16.toInt()
                        val delAfter = op.deleteAfterUtf16.toInt()
                        val hadSelection = !ic.getSelectedText(0).isNullOrEmpty()
                        if (op.expectedBefore != null) {
                            if (hadSelection) {
                                return ApplyResult(appliedCount = applied, mismatch = true)
                            }
                            val checkLen = if (delBefore > 0) {
                                delBefore
                            } else {
                                op.expectedBefore.length
                            }
                            val actualBefore = if (checkLen == 0) {
                                ""
                            } else {
                                ic.getTextBeforeCursor(checkLen, 0)?.toString()
                            }
                            if (actualBefore != op.expectedBefore) {
                                return ApplyResult(appliedCount = applied, mismatch = true)
                            }
                        }

                        if (delBefore > 0 || delAfter > 0) {
                            ic.deleteSurroundingText(delBefore, delAfter)
                        }
                        if (op.insert.isNotEmpty() || hadSelection) {
                            ic.commitText(op.insert, 1)
                        }
                        if (op.cursorDeltaUtf16 != 0) {
                            moveCursorRelative(ic, op.cursorDeltaUtf16)
                        }
                        applied++
                    }

                    is EditOp.MoveCursor -> {
                        if (op.deltaUtf16 != 0) {
                            moveCursorRelative(ic, op.deltaUtf16)
                        }
                        applied++
                    }

                    is EditOp.PerformEditorAction -> {
                        val action = (editorInfo?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
                        if (action in VALID_EDITOR_ACTIONS) {
                            ic.performEditorAction(action)
                        } else {
                            sendKeyDownUp(ic, KeyEvent.KEYCODE_ENTER)
                        }
                        applied++
                    }

                    is EditOp.SendKey -> {
                        val keyCode = when (op.key) {
                            FallbackKey.BACKSPACE -> KeyEvent.KEYCODE_DEL
                            FallbackKey.ENTER -> KeyEvent.KEYCODE_ENTER
                        }
                        sendKeyDownUp(ic, keyCode)
                        applied++
                    }
                }
            }
        } finally {
            ic.endBatchEdit()
        }
        return ApplyResult(appliedCount = applied, mismatch = false)
    }

    private fun moveCursorRelative(ic: InputConnection, deltaUtf16: Int) {
        val beforeReq = if (deltaUtf16 < 0) -deltaUtf16 else 0
        val afterReq = if (deltaUtf16 > 0) deltaUtf16 else 0
        val st = runCatching { ic.getSurroundingText(beforeReq, afterReq, 0) }.getOrNull()
        if (st != null && st.offset >= 0) {
            val cur = st.offset + st.selectionEnd
            val target = if (deltaUtf16 > 0) {
                (cur + deltaUtf16).coerceAtMost(st.offset + st.text.length)
            } else {
                (cur + deltaUtf16).coerceAtLeast(0)
            }
            ic.setSelection(target, target)
            return
        }

        val et = runCatching { ic.getExtractedText(ExtractedTextRequest(), 0) }.getOrNull()
        if (et != null && et.selectionEnd >= 0) {
            val cur = et.startOffset + et.selectionEnd
            val maxPos = et.startOffset + (et.text?.length ?: 0)
            val target = (cur + deltaUtf16).coerceIn(0, maxPos)
            ic.setSelection(target, target)
            return
        }

        val keyCode = if (deltaUtf16 < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
        repeat(abs(deltaUtf16)) {
            sendKeyDownUp(ic, keyCode)
        }
    }

    private fun sendKeyDownUp(ic: InputConnection, keyCode: Int) {
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
    }
}
