package dev.lmk.ime.core

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import dev.lmk.ime.ui.promotePrimaryLanguage
import dev.lmk.ime.ui.toggleLanguageSelection
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SettingsAndMultiLangTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun defaultSettingsUseTinyTierAndGitHubReleaseBaseUrl() {
        val defaults = LmkSettings()
        assertEquals(EngineTier.TINY, defaults.engineTier)
        assertEquals(listOf("en"), defaults.languages)
        assertEquals("https://github.com/cristicbz/lmk/releases/download/models-v1", defaults.modelBaseUrl)
        assertEquals("qwen3-asr-0.6b", defaults.modelId)
        assertEquals(listOf("en", "es", "fr", "de", "pt", "it", "ro"), AssetRepository.TINY_MODEL_LANGUAGES)
        assertEquals("tiny-ro-10m", AssetRepository.tinyModelId("RO"))
    }

    @Test
    fun multiLanguageSelectionPreservesOrderAndPreventsEmptySelection() {
        var sel = listOf("en")
        // Cannot deselect the sole language
        assertEquals(listOf("en"), toggleLanguageSelection(sel, "en"))
        // Adding Romanian appends at priority 2
        sel = toggleLanguageSelection(sel, "ro")
        assertEquals(listOf("en", "ro"), sel)
        // Adding German appends at priority 3
        sel = toggleLanguageSelection(sel, "de")
        assertEquals(listOf("en", "ro", "de"), sel)
        // Promoting Romanian moves it to priority 1 while preserving order of others
        sel = promotePrimaryLanguage(sel, "ro")
        assertEquals(listOf("ro", "en", "de"), sel)
        // Deselecting primary shifts next language to primary
        sel = toggleLanguageSelection(sel, "ro")
        assertEquals(listOf("en", "de"), sel)
    }

    @Test
    fun settingsStorePersistsEngineTierAndMultiLanguageOrder() = runTest {
        val dsFile = File(tempFolder.root, "lmk_test_settings.preferences_pb")
        val dataStore = PreferenceDataStoreFactory.create(scope = backgroundScope) { dsFile }
        val store = SettingsStore(dataStore)

        // Fresh store defaults to TINY tier and ["en"]
        val initial = store.settingsFlow.first()
        assertEquals(EngineTier.TINY, initial.engineTier)
        assertEquals(listOf("en"), initial.languages)

        // Update languages (normalises case, deduplicates, preserves priority order)
        store.setLanguages(listOf("EN", "ro", "en", "DE"))
        store.setEngineTier(EngineTier.LARGE)

        val updated = store.settingsFlow.first()
        assertEquals(listOf("en", "ro", "de"), updated.languages)
        assertEquals(EngineTier.LARGE, updated.engineTier)

        // Empty list falls back safely to ["en"]
        store.setLanguages(emptyList())
        store.setEngineTier(EngineTier.TINY)
        val reset = store.settingsFlow.first()
        assertEquals(listOf("en"), reset.languages)
        assertEquals(EngineTier.TINY, reset.engineTier)
        assertTrue(EngineTier.fromName("unknown") == EngineTier.TINY)

        // Autocorrect completion opt-in persists across reads
        store.setAllowAcCompletions(true)
        assertTrue(store.settingsFlow.first().allowAcCompletions)

        // Emoji recents deduplicate by base emoji (stripping Fitzpatrick tones and VS16)
        store.recordEmojiRecent("👋🏻")
        store.recordEmojiRecent("🍕")
        store.recordEmojiRecent("👋🏽")
        assertEquals(listOf("👋🏽", "🍕"), store.settingsFlow.first().emojiRecents)

        store.recordEmojiRecent("❤️") // U+2764 U+FE0F
        store.recordEmojiRecent("❤")   // U+2764 without VS16
        assertEquals(listOf("❤", "👋🏽", "🍕"), store.settingsFlow.first().emojiRecents)
    }

    @Test
    fun legacyModelBaseUrlKeyFallsBackToCurrentDefaultAndSupportsCustomOverrides() = runTest {
        val dsFile = File(tempFolder.root, "lmk_legacy_url_settings.preferences_pb")
        val dataStore = PreferenceDataStoreFactory.create(scope = backgroundScope) { dsFile }
        dataStore.edit { it[stringPreferencesKey("model_base_url")] = "https://legacy.example.test/lmk/" }

        val store = SettingsStore(dataStore)
        assertEquals(LmkSettings.DEFAULT_MODEL_BASE_URL, store.settingsFlow.first().modelBaseUrl)

        store.setModelBaseUrl("https://mirror.example.test/releases")
        assertEquals("https://mirror.example.test/releases", store.settingsFlow.first().modelBaseUrl)

        store.setModelBaseUrl("   ")
        assertEquals(LmkSettings.DEFAULT_MODEL_BASE_URL, store.settingsFlow.first().modelBaseUrl)
    }
}
