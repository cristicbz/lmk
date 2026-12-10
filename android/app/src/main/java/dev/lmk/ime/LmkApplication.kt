package dev.lmk.ime

import android.app.Application
import dev.lmk.ime.core.AssetRepository
import dev.lmk.ime.core.DiagnosticsResponse
import dev.lmk.ime.core.EngineStatusState
import dev.lmk.ime.core.ModelDownloader
import dev.lmk.ime.core.SettingsStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Process-wide runtime shared between [dev.lmk.ime.service.LmkInputMethodService]
 * and [dev.lmk.ime.ui.SettingsActivity].
 */
class LmkApplication : Application() {
    lateinit var settingsStore: SettingsStore
        private set
    lateinit var assetRepository: AssetRepository
        private set
    lateinit var modelDownloader: ModelDownloader
        private set
    val appScope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private val _liveEngineStatus = MutableStateFlow(EngineStatusState())
    val liveEngineStatus: StateFlow<EngineStatusState> = _liveEngineStatus.asStateFlow()

    private val _liveDiagnostics = MutableStateFlow<DiagnosticsResponse?>(null)
    val liveDiagnostics: StateFlow<DiagnosticsResponse?> = _liveDiagnostics.asStateFlow()

    private val _assetsChangedEvents = MutableSharedFlow<Unit>(
        replay = 0,
        extraBufferCapacity = 4,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    val assetsChangedEvents: SharedFlow<Unit> = _assetsChangedEvents.asSharedFlow()

    override fun onCreate() {
        super.onCreate()
        settingsStore = SettingsStore(this)
        assetRepository = AssetRepository(this)
        modelDownloader = ModelDownloader()
    }

    fun updateLiveEngineStatus(status: EngineStatusState) {
        _liveEngineStatus.value = status
    }

    fun updateLiveDiagnostics(diagnostics: DiagnosticsResponse) {
        _liveDiagnostics.value = diagnostics
    }

    fun notifyAssetsChanged() {
        _assetsChangedEvents.tryEmit(Unit)
    }
}
