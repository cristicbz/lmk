package dev.lmk.ime.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

@Immutable
data class LmkKeyboardPalette(
    val keyboardBg: Color,
    val stripBg: Color,
    val keyBg: Color,
    val keyPressedBg: Color,
    val actionKeyBg: Color,
    val actionKeyPressedBg: Color,
    val enterKeyBg: Color,
    val enterKeyFg: Color,
    val keyFg: Color,
    val hintFg: Color,
    val accentDot: Color,
    val divider: Color,
    val popupBg: Color,
    val popupSelectedBg: Color,
    val popupFg: Color,
    val popupSelectedFg: Color,
    val trailColor: Color,
    val spaceActiveLang: Color,
    val spaceInactiveLang: Color,
    val stripBoldFg: Color,
    val dictationRed: Color,
)

val LocalLmkPalette = staticCompositionLocalOf {
    LmkKeyboardPalette(
        keyboardBg = Color(0xFF1B1D21),
        stripBg = Color(0xFF16181C),
        keyBg = Color(0xFF2D3138),
        keyPressedBg = Color(0xFF434954),
        actionKeyBg = Color(0xFF23262C),
        actionKeyPressedBg = Color(0xFF393E47),
        enterKeyBg = Color(0xFF5A9BFF),
        enterKeyFg = Color(0xFF0A1B33),
        keyFg = Color(0xFFF0F3F8),
        hintFg = Color(0xFF9AA3B2),
        accentDot = Color(0xFF7CB4FF),
        divider = Color(0xFF32363E),
        popupBg = Color(0xFF343942),
        popupSelectedBg = Color(0xFF5A9BFF),
        popupFg = Color(0xFFF0F3F8),
        popupSelectedFg = Color(0xFF0A1B33),
        trailColor = Color(0xFF66B2FF),
        spaceActiveLang = Color(0xFF7CB4FF),
        spaceInactiveLang = Color(0xFF9AA3B2),
        stripBoldFg = Color(0xFF8CC2FF),
        dictationRed = Color(0xFFFF5C5C),
    )
}

@Composable
fun LmkTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val colorScheme = if (darkTheme) {
        dynamicDarkColorScheme(context)
    } else {
        dynamicLightColorScheme(context)
    }

    val palette = if (darkTheme) {
        LmkKeyboardPalette(
            keyboardBg = colorScheme.surfaceContainerLowest,
            stripBg = colorScheme.surfaceContainerLow,
            keyBg = colorScheme.surfaceContainerHigh,
            keyPressedBg = colorScheme.primaryContainer,
            actionKeyBg = colorScheme.surfaceContainer,
            actionKeyPressedBg = colorScheme.secondaryContainer,
            enterKeyBg = colorScheme.primary,
            enterKeyFg = colorScheme.onPrimary,
            keyFg = colorScheme.onSurface,
            hintFg = colorScheme.onSurfaceVariant.copy(alpha = 0.75f),
            accentDot = colorScheme.primary.copy(alpha = 0.85f),
            divider = colorScheme.outlineVariant.copy(alpha = 0.5f),
            popupBg = colorScheme.surfaceContainerHighest,
            popupSelectedBg = colorScheme.primary,
            popupFg = colorScheme.onSurface,
            popupSelectedFg = colorScheme.onPrimary,
            trailColor = colorScheme.primary,
            spaceActiveLang = colorScheme.primary,
            spaceInactiveLang = colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
            stripBoldFg = colorScheme.primary,
            dictationRed = colorScheme.error,
        )
    } else {
        LmkKeyboardPalette(
            keyboardBg = colorScheme.surfaceContainerLow,
            stripBg = colorScheme.surfaceContainer,
            keyBg = colorScheme.surfaceBright,
            keyPressedBg = colorScheme.primaryContainer,
            actionKeyBg = colorScheme.surfaceContainerHighest,
            actionKeyPressedBg = colorScheme.secondaryContainer,
            enterKeyBg = colorScheme.primary,
            enterKeyFg = colorScheme.onPrimary,
            keyFg = colorScheme.onSurface,
            hintFg = colorScheme.onSurfaceVariant.copy(alpha = 0.78f),
            accentDot = colorScheme.primary.copy(alpha = 0.85f),
            divider = colorScheme.outlineVariant.copy(alpha = 0.65f),
            popupBg = colorScheme.surfaceBright,
            popupSelectedBg = colorScheme.primary,
            popupFg = colorScheme.onSurface,
            popupSelectedFg = colorScheme.onPrimary,
            trailColor = colorScheme.primary,
            spaceActiveLang = colorScheme.primary,
            spaceInactiveLang = colorScheme.onSurfaceVariant.copy(alpha = 0.75f),
            stripBoldFg = colorScheme.primary,
            dictationRed = colorScheme.error,
        )
    }

    CompositionLocalProvider(LocalLmkPalette provides palette) {
        MaterialTheme(
            colorScheme = colorScheme,
            content = content,
        )
    }
}
