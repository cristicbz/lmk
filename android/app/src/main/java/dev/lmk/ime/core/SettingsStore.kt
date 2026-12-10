package dev.lmk.ime.core

import android.content.Context
import androidx.compose.runtime.Immutable
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer

private val Context.lmkSettingsDataStore: DataStore<Preferences> by preferencesDataStore(name = "lmk_settings")

enum class HapticLevel(
    val displayName: String,
    val pulseMs: Long,
    val amplitude: Int,
) {
    OFF("Off", 0L, 0),
    SUBTLE("Subtle", 3L, 55),
    MEDIUM("Medium", 6L, 115),
    STRONG("Strong", 10L, 195),
    ;

    companion object {
        fun fromName(name: String?): HapticLevel =
            entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: SUBTLE
    }
}

enum class EngineTier(val displayName: String) {
    TINY("Tiny (default)"),
    LARGE("Large (0.6B)"),
    ;

    companion object {
        fun fromName(name: String?): EngineTier =
            entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: TINY
    }
}

@Immutable
data class LmkSettings(
    val languages: List<String> = listOf("en"),
    val engineTier: EngineTier = EngineTier.TINY,
    val modelBaseUrl: String = DEFAULT_MODEL_BASE_URL,
    val modelId: String = DEFAULT_MODEL_ID,
    val hapticLevel: HapticLevel = HapticLevel.SUBTLE,
    val touchV2: Boolean = true,
    val threads: Int = 0,
    val debugOverlay: Boolean = false,
    val allowAcCompletions: Boolean = false,
    val emojiRecents: List<String> = emptyList(),
    val emojiTones: Map<String, String> = emptyMap(),
) {
    companion object {
        const val DEFAULT_MODEL_BASE_URL =
            "https://github.com/cristicbz/lmk/releases/download/models-v1"
        const val DEFAULT_MODEL_ID = "qwen3-asr-0.6b"
        const val MAX_EMOJI_RECENTS = 40
    }
}

/**
 * Persistent preferences backed by Jetpack DataStore.
 */
class SettingsStore(private val dataStore: DataStore<Preferences>) {

    constructor(context: Context) : this(context.applicationContext.lmkSettingsDataStore)

    private object Keys {
        val LANGUAGES = stringPreferencesKey("languages_json")
        val ENGINE_TIER = stringPreferencesKey("engine_tier")
        // Versioned key so pre-release installs migrate cleanly to the GitHub Releases base URL.
        val MODEL_BASE_URL = stringPreferencesKey("model_base_url_v2")
        val MODEL_ID = stringPreferencesKey("model_id")
        val HAPTIC_LEVEL = stringPreferencesKey("haptic_level")
        val TOUCH_V2 = booleanPreferencesKey("touch_v2")
        val THREADS = intPreferencesKey("threads")
        val DEBUG_OVERLAY = booleanPreferencesKey("debug_overlay")
        val ALLOW_AC_COMPLETIONS = booleanPreferencesKey("allow_ac_completions")
        val EMOJI_RECENTS = stringPreferencesKey("emoji_recents_json")
        val EMOJI_TONES = stringPreferencesKey("emoji_tones_json")
    }

    private val listSerializer = ListSerializer(String.serializer())
    private val mapSerializer = MapSerializer(String.serializer(), String.serializer())

    val settingsFlow: Flow<LmkSettings> = dataStore.data.map { prefs ->
        val languages = prefs[Keys.LANGUAGES]?.let { raw ->
            runCatching { AppJson.decodeFromString(listSerializer, raw) }.getOrNull()
        }?.filter { it.isNotBlank() }?.ifEmpty { null } ?: listOf("en")

        val emojiRecents = prefs[Keys.EMOJI_RECENTS]?.let { raw ->
            runCatching { AppJson.decodeFromString(listSerializer, raw) }.getOrNull()
        }.orEmpty()

        val emojiTones = prefs[Keys.EMOJI_TONES]?.let { raw ->
            runCatching { AppJson.decodeFromString(mapSerializer, raw) }.getOrNull()
        }.orEmpty()

        LmkSettings(
            languages = languages,
            engineTier = EngineTier.fromName(prefs[Keys.ENGINE_TIER]),
            modelBaseUrl = prefs[Keys.MODEL_BASE_URL]?.ifBlank { null } ?: LmkSettings.DEFAULT_MODEL_BASE_URL,
            modelId = prefs[Keys.MODEL_ID]?.ifBlank { null } ?: LmkSettings.DEFAULT_MODEL_ID,
            hapticLevel = HapticLevel.fromName(prefs[Keys.HAPTIC_LEVEL]),
            touchV2 = prefs[Keys.TOUCH_V2] ?: true,
            threads = (prefs[Keys.THREADS] ?: 0).coerceIn(0, 8),
            debugOverlay = prefs[Keys.DEBUG_OVERLAY] ?: false,
            allowAcCompletions = prefs[Keys.ALLOW_AC_COMPLETIONS] ?: false,
            emojiRecents = emojiRecents,
            emojiTones = emojiTones,
        )
    }

    suspend fun setLanguages(languages: List<String>) {
        val cleaned = languages.map { it.trim().lowercase() }.filter { it.isNotEmpty() }.distinct().ifEmpty { listOf("en") }
        dataStore.edit { it[Keys.LANGUAGES] = AppJson.encodeToString(listSerializer, cleaned) }
    }

    suspend fun setEngineTier(tier: EngineTier) {
        dataStore.edit { it[Keys.ENGINE_TIER] = tier.name }
    }

    suspend fun setModelBaseUrl(url: String) {
        val trimmed = url.trim().ifEmpty { LmkSettings.DEFAULT_MODEL_BASE_URL }
        dataStore.edit { it[Keys.MODEL_BASE_URL] = trimmed }
    }

    suspend fun setModelId(modelId: String) {
        val trimmed = modelId.trim().ifEmpty { LmkSettings.DEFAULT_MODEL_ID }
        dataStore.edit { it[Keys.MODEL_ID] = trimmed }
    }

    suspend fun setHapticLevel(level: HapticLevel) {
        dataStore.edit { it[Keys.HAPTIC_LEVEL] = level.name }
    }

    suspend fun setTouchV2(enabled: Boolean) {
        dataStore.edit { it[Keys.TOUCH_V2] = enabled }
    }

    suspend fun setThreads(threads: Int) {
        dataStore.edit { it[Keys.THREADS] = threads.coerceIn(0, 8) }
    }

    suspend fun setDebugOverlay(enabled: Boolean) {
        dataStore.edit { it[Keys.DEBUG_OVERLAY] = enabled }
    }

    suspend fun setAllowAcCompletions(enabled: Boolean) {
        dataStore.edit { it[Keys.ALLOW_AC_COMPLETIONS] = enabled }
    }

    suspend fun recordEmojiRecent(emoji: String) {
        if (emoji.isEmpty()) return
        val baseKey = stripEmojiToneAndVs16(emoji)
        dataStore.edit { prefs ->
            val current = prefs[Keys.EMOJI_RECENTS]?.let { raw ->
                runCatching { AppJson.decodeFromString(listSerializer, raw) }.getOrNull()
            }.orEmpty()
            val updated = (listOf(emoji) + current.filterNot { stripEmojiToneAndVs16(it) == baseKey })
                .take(LmkSettings.MAX_EMOJI_RECENTS)
            prefs[Keys.EMOJI_RECENTS] = AppJson.encodeToString(listSerializer, updated)
        }
    }

    suspend fun setEmojiTone(base: String, variant: String) {
        if (base.isEmpty() || variant.isEmpty()) return
        dataStore.edit { prefs ->
            val current = prefs[Keys.EMOJI_TONES]?.let { raw ->
                runCatching { AppJson.decodeFromString(mapSerializer, raw) }.getOrNull()
            }.orEmpty().toMutableMap()
            if (base == variant) {
                current.remove(base)
            } else {
                current[base] = variant
            }
            prefs[Keys.EMOJI_TONES] = AppJson.encodeToString(mapSerializer, current)
        }
    }
}

internal fun stripEmojiToneAndVs16(emoji: String): String {
    val sb = StringBuilder(emoji.length)
    var i = 0
    while (i < emoji.length) {
        val cp = emoji.codePointAt(i)
        val count = Character.charCount(cp)
        if (cp !in 0x1F3FB..0x1F3FF && cp != 0xFE0F) {
            sb.appendCodePoint(cp)
        }
        i += count
    }
    return sb.toString()
}
