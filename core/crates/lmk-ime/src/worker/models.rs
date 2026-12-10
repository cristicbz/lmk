//! Model, lexicon, kept-token bitmap, and foreground asset loading for the worker thread.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lmk_core::Lexicons;
use lmk_search::emoji::{EmojiData, EmojiLangKeywords};
use lmk_search::{
    EmojiReply, EmojiRequest, Engine, EngineError, LexiconLm, PredictReply, PredictRequest, RankReply, RankRequest,
    SearchMode, lexicon_engine, qwen3,
};
use serde::Deserialize;

use super::dictation::{ActiveDictation, AsrBundle};
use super::{EngineStatusSnapshot, LoadedAssets, WorkerSink};
use crate::lang_router::LanguageRouter;
use crate::protocol::{EngineState, ModelSource};

macro_rules! dispatch_engine {
    ($self:expr, $eng:ident => $body:expr) => {
        match $self {
            LoadedEngine::Lexicon($eng) => $body,
            LoadedEngine::Full($eng) => $body,
            LoadedEngine::Family($eng) => $body,
        }
    };
}

// Concrete active search engine variant owned by the worker thread.
pub(super) enum LoadedEngine {
    Lexicon(Box<Engine<LexiconLm>>),
    Full(Box<Engine<qwen3::Timed<lmk_model::Qwen3Model>>>),
    Family(Box<Engine<qwen3::TinyFamilyModel>>),
}

impl LoadedEngine {
    pub(super) fn from_lexicons(lex: Lexicons) -> Self {
        Self::Lexicon(Box::new(lexicon_engine(lex)))
    }

    pub(super) fn is_neural(&self) -> bool {
        !matches!(self, Self::Lexicon(_))
    }

    pub(super) fn active_model_id(&self) -> Option<String> {
        match self {
            Self::Lexicon(_) => None,
            Self::Full(eng) => Some(eng.model_name.clone()),
            Self::Family(eng) => eng.model.active_model_id().map(str::to_owned),
        }
    }

    pub(super) fn loaded_models(&self, selected: &[String]) -> Vec<String> {
        match self {
            Self::Lexicon(_) => Vec::new(),
            Self::Full(eng) => vec![eng.model_name.clone()],
            Self::Family(eng) => eng.model.loaded_models_in_order(selected),
        }
    }

    pub(super) fn lex(&self) -> &Lexicons {
        dispatch_engine!(self, eng => &eng.lex)
    }

    pub(super) fn lexicons(&self) -> Vec<String> {
        dispatch_engine!(self, eng => eng.lexicons())
    }

    pub(super) fn add_lexicon(&mut self, code: &str, bytes: &[u8]) -> Result<(), String> {
        dispatch_engine!(self, eng => eng.add_lexicon(code, bytes))
    }

    pub(super) fn set_kept(&mut self, kept: Option<&[u32]>) {
        dispatch_engine!(self, eng => eng.set_kept(kept));
    }

    pub(super) fn set_emoji_data(&mut self, data: EmojiData) {
        dispatch_engine!(self, eng => eng.set_emoji_data(data));
    }

    pub(super) fn idle(&mut self) -> bool {
        dispatch_engine!(self, eng => eng.idle())
    }

    pub(super) fn predict_with(
        &mut self,
        req: &PredictRequest,
        cancel_l2: &dyn Fn() -> bool,
        cancel_l1: &dyn Fn() -> bool,
    ) -> Result<PredictReply, EngineError> {
        dispatch_engine!(self, eng => eng.predict_with(req, cancel_l2, cancel_l1))
    }

    pub(super) fn rank(&mut self, req: &RankRequest, cancel: &dyn Fn() -> bool) -> Result<RankReply, EngineError> {
        dispatch_engine!(self, eng => eng.rank(req, cancel))
    }

    pub(super) fn emoji(&mut self, req: &EmojiRequest, cancel: &dyn Fn() -> bool) -> Result<EmojiReply, EngineError> {
        dispatch_engine!(self, eng => eng.emoji(req, cancel))
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        match self {
            Self::Lexicon(_) => 0,
            Self::Full(eng) => u64::try_from(eng.model.model.resident_bytes()).unwrap_or(u64::MAX),
            Self::Family(eng) => eng.model.resident_bytes(),
        }
    }

    pub(super) fn set_threads(&mut self, threads: usize) {
        let effective = threads.max(1);
        match self {
            Self::Lexicon(_) => {}
            Self::Full(eng) => eng.model.model.set_threads(threads),
            Self::Family(eng) => eng.model.set_threads(effective),
        }
    }

    pub(super) fn full_qwen3_mut(&mut self) -> Option<&mut lmk_model::Qwen3Model> {
        match self {
            Self::Full(eng) => Some(&mut eng.model.model),
            _ => None,
        }
    }

    pub(super) fn family(&self) -> Option<&Engine<qwen3::TinyFamilyModel>> {
        match self {
            Self::Family(eng) => Some(eng),
            _ => None,
        }
    }

    pub(super) fn family_mut(&mut self) -> Option<&mut Engine<qwen3::TinyFamilyModel>> {
        match self {
            Self::Family(eng) => Some(eng),
            _ => None,
        }
    }
}

pub(super) struct FamilyState {
    pub(super) dirs: HashMap<String, PathBuf>,
    pub(super) failed_langs: HashSet<String>,
    pub(super) dictation_dir: Option<PathBuf>,
    pub(super) prewarm_suppressed: bool,
}

pub(super) struct PackageKeepState {
    pub(super) dir: PathBuf,
    pub(super) files: HashMap<String, String>,
    pub(super) cache: HashMap<String, Vec<u8>>,
    pub(super) kept_key: Option<String>,
    pub(super) kept_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct ManifestFileEntry {
    path: String,
}

#[derive(Deserialize)]
struct PackageManifest {
    model_id: Option<String>,
    files: Option<HashMap<String, ManifestFileEntry>>,
}

enum LoadedVariant {
    Full(Box<lmk_model::Qwen3Model>),
    Remapped(Box<lmk_model::RemappedModel>),
}

struct LoadedPackageCore {
    model_id: String,
    variant: LoadedVariant,
    tokenizer: Arc<lmk_model::Tokenizer>,
    manifest_files: Option<HashMap<String, ManifestFileEntry>>,
    total_bytes: u64,
}

struct LoadedRemapped {
    model_id: String,
    model: lmk_model::RemappedModel,
    tokenizer: Arc<lmk_model::Tokenizer>,
    total_bytes: u64,
}

struct LoadedPackage {
    engine: LoadedEngine,
    tokenizer: Arc<lmk_model::Tokenizer>,
    is_tiny: bool,
    keep_files: HashMap<String, String>,
    audio_path: Option<PathBuf>,
    total_bytes: u64,
}

pub(super) fn should_drop_asr_on_tiny_load(
    had_family: bool,
    prev_dict_dir: Option<&Path>,
    next_dict_dir: Option<&Path>,
    asr_borrows_engine: bool,
) -> bool {
    next_dict_dir.is_none() || asr_borrows_engine || (had_family && prev_dict_dir != next_dict_dir)
}

pub(super) fn release_allocator_pages() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: glibc exports `malloc_trim(usize) -> c_int` with standard C ABI.
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> libc::c_int;
        }
        // SAFETY: `malloc_trim(0)` is a process-wide glibc heap trim hook with no preconditions.
        let _ = unsafe { malloc_trim(0) };
    }
}

pub(super) struct WorkerState {
    pub(super) sink: Arc<dyn WorkerSink>,
    pub(super) engine: LoadedEngine,
    pub(super) family: Option<FamilyState>,
    pub(super) base_lexicons: Lexicons,
    pub(super) lexicon_codes: Vec<String>,
    pub(super) selected_languages: Vec<String>,
    pub(super) lexicons_dir: Option<PathBuf>,
    pub(super) router: LanguageRouter,
    pub(super) emoji_order: Vec<String>,
    pub(super) emoji_keywords_dir: Option<PathBuf>,
    pub(super) emoji_tables: Vec<(String, Arc<EmojiLangKeywords>)>,
    pub(super) emoji_installed: bool,
    pub(super) loaded_emoji_langs: HashSet<String>,
    pub(super) glide_lexicons: crate::glide::GlideLexicons,
    pub(super) delivered_glide_langs: HashSet<String>,
    pub(super) parsed_emoji_keywords: HashMap<String, Arc<crate::emoji_client::ParsedEmojiKeywords>>,
    pub(super) delivered_emoji_langs: HashSet<String>,
    pub(super) package_keep: Option<PackageKeepState>,
    pub(super) tokenizer_cache: HashMap<(usize, u64, u64), Arc<lmk_model::Tokenizer>>,
    pub(super) active_tokenizer: Option<Arc<lmk_model::Tokenizer>>,
    pub(super) package_audio_path: Option<PathBuf>,
    pub(super) asr: Option<Box<AsrBundle>>,
    pub(super) active_dictation: Option<ActiveDictation>,
    pub(super) threads: usize,
    pub(super) dictation_available: bool,
    pub(super) dictation_loaded: bool,
    pub(super) idle_has_more: bool,
    pub(super) backend_name: String,
}

impl WorkerState {
    pub(super) fn emit_ready(&self) {
        self.sink.on_engine_status(self.snapshot(EngineState::Ready, None, 0, 0, None));
    }

    pub(super) fn resident_memory_bytes(&self) -> u64 {
        let lm_bytes = self.engine.resident_bytes();
        let asr_bytes = self.asr.as_ref().map_or(0u64, |a| {
            let enc = u64::try_from(a.enc.bytes()).unwrap_or(u64::MAX);
            let dec = a.decoder.as_ref().map_or(0u64, |d| u64::try_from(d.resident_bytes()).unwrap_or(u64::MAX));
            enc + dec
        });
        lm_bytes + asr_bytes
    }

    pub(super) fn has_active_dictation(&self) -> bool {
        self.active_dictation.is_some()
    }

    pub(super) fn dictation_partial_due(&self) -> bool {
        self.active_dictation.as_ref().is_some_and(|d| d.stream.partial_due())
    }

    pub(super) fn has_dictation_assets_on_disk(&self) -> bool {
        if let Some(ref fam) = self.family {
            fam.dictation_dir.as_ref().is_some_and(|d| d.join("audio.lmq4").is_file())
        } else {
            self.package_audio_path.as_ref().is_some_and(|p| p.is_file())
        }
    }

    pub(super) fn apply_threads_to_model(&mut self) {
        self.engine.set_threads(self.threads);
        if let Some(asr) = self.asr.as_mut()
            && let Some(dec) = asr.decoder.as_mut()
        {
            dec.set_threads(self.threads);
        }
    }

    pub(super) fn snapshot(
        &self,
        state: EngineState,
        stage: Option<String>,
        loaded: u64,
        total: u64,
        error: Option<String>,
    ) -> EngineStatusSnapshot {
        let mut loaded_lexicons = self.engine.lexicons();
        loaded_lexicons.sort();
        let loaded_models = self.engine.loaded_models(&self.selected_languages);
        let thread_count =
            if matches!(self.engine, LoadedEngine::Family(_)) { self.threads.max(1) } else { self.threads };
        let reported_threads = u32::try_from(thread_count).unwrap_or(u32::MAX);
        EngineStatusSnapshot {
            state,
            stage,
            loaded_bytes: loaded,
            total_bytes: total,
            model_id: self.engine.active_model_id(),
            has_neural_lm: self.engine.is_neural(),
            loaded_models,
            backend: self.backend_name.clone(),
            threads: reported_threads,
            kept_tokens: self.package_keep.as_ref().and_then(|k| k.kept_tokens),
            dictation_available: self.dictation_available,
            dictation_loaded: self.dictation_loaded,
            memory_bytes: self.resident_memory_bytes(),
            loaded_lexicons,
            error,
        }
    }

    pub(super) fn ensure_lexicons(&mut self, langs: &[String]) {
        let Some(dir) = self.lexicons_dir.clone() else {
            return;
        };
        let want: Vec<String> = if langs.is_empty() {
            self.lexicon_codes.clone()
        } else {
            langs.iter().filter(|c| self.lexicon_codes.contains(c)).cloned().collect()
        };
        for code in want {
            if self.engine.lex().counts(&code).is_some() {
                continue;
            }
            let path = dir.join(format!("{code}.tsv.gz"));
            match fs::read(&path) {
                Ok(bytes) => {
                    if let Err(e) = self.engine.add_lexicon(&code, &bytes) {
                        log::warn!("failed to load lexicon {code} from {}: {e}", path.display());
                    } else {
                        self.idle_has_more = true;
                    }
                }
                Err(e) => {
                    log::debug!("lexicon {code} not found at {}: {e}", path.display());
                }
            }
        }
    }

    pub(super) fn ensure_kept(&mut self, langs: &[String]) {
        let Some(pkg) = &mut self.package_keep else {
            return;
        };
        let mut all_langs: Vec<String> = pkg
            .files
            .keys()
            .filter_map(|k| k.strip_prefix("keep/"))
            .filter(|&k| k != "always")
            .map(str::to_owned)
            .collect();
        all_langs.sort();
        let mut codes: Vec<String> = if langs.is_empty() {
            all_langs
        } else {
            let mut v = langs.to_vec();
            v.sort();
            v.dedup();
            v
        };
        codes.sort();
        let full = !pkg.files.contains_key("keep/always")
            || codes.iter().any(|c| !pkg.files.contains_key(&format!("keep/{c}")));
        let key = if full { String::new() } else { codes.join(",") };
        if pkg.kept_key.as_deref() == Some(key.as_str()) {
            return;
        }
        if full {
            self.engine.set_kept(None);
            pkg.kept_tokens = None;
            pkg.kept_key = Some(key);
            self.idle_has_more = true;
            return;
        }
        let mut names = Vec::with_capacity(1 + codes.len());
        names.push("always".to_string());
        names.extend(codes);
        match load_kept_ids(pkg, &names) {
            Ok(ids) => {
                let count = ids.as_ref().and_then(|v| u32::try_from(v.len()).ok());
                self.engine.set_kept(ids.as_deref());
                pkg.kept_tokens = count;
                pkg.kept_key = Some(key);
                self.idle_has_more = true;
            }
            Err(e) => {
                log::warn!("kept bitmap error for key {key:?}: {e}; using full vocab");
                self.engine.set_kept(None);
                pkg.kept_tokens = None;
                pkg.kept_key = Some(key);
            }
        }
    }

    fn install_emoji_data(&mut self) {
        if !self.emoji_order.is_empty() || !self.emoji_tables.is_empty() {
            self.emoji_installed = true;
            let data = EmojiData::from_catalog_order(&self.emoji_order, self.emoji_tables.clone());
            self.engine.set_emoji_data(data);
        }
    }

    pub(super) fn ensure_emoji_data(&mut self, langs: &[String]) {
        let mut changed = false;
        if let Some(dir) = self.emoji_keywords_dir.clone() {
            let mut want: Vec<String> = langs.to_vec();
            if !want.iter().any(|c| c == "en") {
                want.push("en".to_string());
            }
            for code in want {
                if self.loaded_emoji_langs.contains(&code) {
                    continue;
                }
                let path = dir.join(format!("{code}.json"));
                if let Ok(raw) = fs::read_to_string(&path)
                    && let Ok(table) = serde_json::from_str::<EmojiLangKeywords>(&raw)
                {
                    let parsed = Arc::new(crate::emoji_client::ParsedEmojiKeywords::from_keywords(&table));
                    self.parsed_emoji_keywords.insert(code.clone(), parsed);
                    self.emoji_tables.retain(|t| t.0 != code);
                    self.emoji_tables.push((code.clone(), Arc::new(table)));
                    self.loaded_emoji_langs.insert(code);
                    changed = true;
                }
            }
        }
        if changed || (!self.emoji_installed && !self.emoji_order.is_empty()) {
            self.install_emoji_data();
        }
    }

    pub(super) fn ensure_foreground_assets(&mut self, langs: &[String]) {
        let mut assets = LoadedAssets::default();

        if self.glide_lexicons.dir().is_some() {
            let want: Vec<String> = langs.iter().filter(|c| self.lexicon_codes.contains(c)).cloned().collect();
            for code in want {
                if self.delivered_glide_langs.contains(&code) {
                    continue;
                }
                if let Ok(idx) = self.glide_lexicons.load_one_arc(&code) {
                    self.delivered_glide_langs.insert(code);
                    assets.glide_lexicons.push(idx);
                }
            }
        }

        if let Some(dir) = self.emoji_keywords_dir.clone() {
            let mut want: Vec<String> = langs.to_vec();
            if !want.iter().any(|c| c == "en") {
                want.push("en".to_string());
            }
            for code in want {
                if self.delivered_emoji_langs.contains(&code) {
                    continue;
                }
                let parsed = if let Some(p) = self.parsed_emoji_keywords.get(&code) {
                    Some(Arc::clone(p))
                } else {
                    let path = dir.join(format!("{code}.json"));
                    fs::read_to_string(&path)
                        .ok()
                        .and_then(|raw| crate::emoji_client::ParsedEmojiKeywords::from_json(&raw))
                        .map(Arc::new)
                };
                if let Some(p) = parsed {
                    self.parsed_emoji_keywords.insert(code.clone(), Arc::clone(&p));
                    self.delivered_emoji_langs.insert(code.clone());
                    assets.emoji_keywords.push((code, p));
                }
            }
        }

        if !assets.glide_lexicons.is_empty() || !assets.emoji_keywords.is_empty() {
            self.sink.on_assets_loaded(assets);
        }
    }

    fn stream_model_file(
        &mut self,
        model_path: &Path,
        model_id: &str,
        model_bytes_total: u64,
        total_bytes: u64,
        emit_progress: bool,
    ) -> Result<(lmk_model::Qwen3Model, u64), String> {
        let file = File::open(model_path).map_err(|e| format!("open {}: {e}", model_path.display()))?;
        let mut loaded: u64 = 0;
        let mut last_reported: u64 = 0;
        let model = lmk_model::Qwen3Model::from_reader(BufReader::new(file), qwen3::CAPACITY, &mut |bytes| {
            loaded = bytes as u64;
            if emit_progress
                && (loaded == model_bytes_total || loaded.saturating_sub(last_reported) >= 16 * 1024 * 1024)
            {
                last_reported = loaded;
                let mut snap = self.snapshot(EngineState::Loading, Some("model".into()), loaded, total_bytes, None);
                snap.model_id = Some(model_id.to_owned());
                self.sink.on_engine_status(snap);
            }
            true
        })
        .map_err(|e| e.to_string())?;
        Ok((model, loaded.max(model_bytes_total)))
    }

    fn load_package_core(
        &mut self,
        dir: &Path,
        fallback_id: &str,
        require_vocab_map: bool,
        emit_progress: bool,
    ) -> Result<LoadedPackageCore, String> {
        let (model_id, manifest) = read_package_manifest(dir, fallback_id)?;
        let manifest_files = manifest.and_then(|m| m.files);
        let (model_path, tok_path, vm_opt) = resolve_package_paths(dir, manifest_files.as_ref())?;
        if require_vocab_map && vm_opt.is_none() {
            return Err(format!("tiny package {} is missing vocab_map.json", dir.display()));
        }

        let model_bytes_total = file_len(&model_path, "model file")?;
        let tok_bytes_total = file_len(&tok_path, "tokenizer file")?;
        let vm_bytes_total = vm_opt.as_ref().and_then(|p| fs::metadata(p).ok()).map_or(0, |m| m.len());
        let total_bytes = model_bytes_total + tok_bytes_total + vm_bytes_total;

        if emit_progress {
            let mut loading_snap = self.snapshot(EngineState::Loading, Some("model".into()), 0, total_bytes, None);
            loading_snap.model_id = Some(model_id.clone());
            self.sink.on_engine_status(loading_snap);
        }

        let (mut model, mut loaded) =
            self.stream_model_file(&model_path, &model_id, model_bytes_total, total_bytes, emit_progress)?;
        let (tokenizer, tok_len) = self.get_or_parse_tokenizer(&tok_path)?;
        loaded += tok_len;
        if emit_progress {
            let mut snap = self.snapshot(EngineState::Loading, Some("tokenizer".into()), loaded, total_bytes, None);
            snap.model_id = Some(model_id.clone());
            self.sink.on_engine_status(snap);
        }

        let variant = if let Some(vmp) = vm_opt {
            let vm_bytes = fs::read(&vmp).map_err(|e| format!("read {}: {e}", vmp.display()))?;
            let vm = lmk_model::VocabMap::from_bytes(&vm_bytes)
                .map_err(|e| format!("invalid vocab_map {}: {e}", vmp.display()))?;
            let mut remapped =
                lmk_model::RemappedModel::new(model, vm).map_err(|e| format!("vocab_map mismatch: {e}"))?;
            remapped.set_threads(self.threads.max(1));
            LoadedVariant::Remapped(Box::new(remapped))
        } else {
            model.set_threads(self.threads);
            LoadedVariant::Full(Box::new(model))
        };

        Ok(LoadedPackageCore { model_id, variant, tokenizer, manifest_files, total_bytes })
    }

    fn load_remapped_model(&mut self, dir: &Path, emit_progress: bool) -> Result<LoadedRemapped, String> {
        let core = self.load_package_core(dir, "tiny", true, emit_progress)?;
        let LoadedVariant::Remapped(remapped) = core.variant else {
            return Err(format!("tiny package {} did not load a remapped model", dir.display()));
        };
        Ok(LoadedRemapped {
            model_id: core.model_id,
            model: *remapped,
            tokenizer: core.tokenizer,
            total_bytes: core.total_bytes,
        })
    }

    pub(super) fn get_or_parse_tokenizer(
        &mut self,
        tok_path: &Path,
    ) -> Result<(Arc<lmk_model::Tokenizer>, u64), String> {
        let tok_bytes = fs::read(tok_path).map_err(|e| format!("read {}: {e}", tok_path.display()))?;
        let len = tok_bytes.len() as u64;
        let fp = qwen3::bytes_fingerprint(&tok_bytes);
        if let Some(cached) = self.tokenizer_cache.get(&fp) {
            return Ok((Arc::clone(cached), len));
        }
        let tok = Arc::new(lmk_model::Tokenizer::from_bytes(&tok_bytes).map_err(|e| e.to_string())?);
        self.tokenizer_cache.insert(fp, Arc::clone(&tok));
        Ok((tok, len))
    }

    fn load_package_engine(&mut self, dir: &Path, emit_progress: bool) -> Result<LoadedPackage, String> {
        let core = self.load_package_core(dir, "qwen3", false, emit_progress)?;
        let lex = self.base_lexicons.clone();
        let (engine, is_tiny) = match core.variant {
            LoadedVariant::Remapped(remapped) => {
                let family = qwen3::TinyFamilyModel::new("default".into(), core.model_id.clone(), *remapped);
                let eng = configure_neural_engine(family, Arc::clone(&core.tokenizer), lex, core.model_id.clone());
                (LoadedEngine::Family(Box::new(eng)), true)
            }
            LoadedVariant::Full(model) => {
                let eng = configure_neural_engine(
                    qwen3::Timed::new(*model),
                    Arc::clone(&core.tokenizer),
                    lex,
                    core.model_id.clone(),
                );
                (LoadedEngine::Full(Box::new(eng)), false)
            }
        };

        let mut keep_files = HashMap::new();
        if !is_tiny {
            if let Some(files) = core.manifest_files.as_ref() {
                for (k, entry) in files {
                    if k.starts_with("keep/") {
                        let _ = resolve_contained_path(dir, &entry.path)?;
                        keep_files.insert(k.clone(), entry.path.clone());
                    }
                }
            } else if let Ok(entries) = fs::read_dir(dir.join("keep")) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("bin")
                        && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    {
                        keep_files.insert(format!("keep/{stem}"), format!("keep/{stem}.bin"));
                    }
                }
            }
        }

        let audio_rel =
            core.manifest_files.as_ref().and_then(|f| f.get("audio")).map_or("audio.lmq4", |a| a.path.as_str());
        let audio_path = resolve_contained_path(dir, audio_rel)?;
        let audio_path = audio_path.is_file().then_some(audio_path);

        Ok(LoadedPackage {
            engine,
            tokenizer: core.tokenizer,
            is_tiny,
            keep_files,
            audio_path,
            total_bytes: core.total_bytes,
        })
    }

    pub(super) fn load_model(&mut self, source: ModelSource) {
        match source {
            ModelSource::LexiconOnly => {
                self.abort_active_dictation("Switched to lexicon-only mode");
                self.engine = LoadedEngine::from_lexicons(self.base_lexicons.clone());
                self.family = None;
                self.package_keep = None;
                self.active_tokenizer = None;
                self.package_audio_path = None;
                self.asr = None;
                release_allocator_pages();
                self.dictation_available = false;
                self.dictation_loaded = false;
                self.install_emoji_data();
                let langs = self.selected_languages.clone();
                self.ensure_lexicons(&langs);
                self.ensure_emoji_data(&langs);
                self.idle_has_more = false;
                self.emit_ready();
            }
            ModelSource::PackageDir { path } => {
                if let Err(e) = self.load_package_dir(Path::new(&path)) {
                    log::error!("failed to load model package from {path}: {e}");
                    if !self.engine.is_neural() {
                        let langs = self.selected_languages.clone();
                        self.ensure_lexicons(&langs);
                        self.ensure_emoji_data(&langs);
                    }
                    let snap = self.snapshot(EngineState::Failed, Some("model".into()), 0, 0, Some(e));
                    self.sink.on_engine_status(snap);
                }
            }
            ModelSource::TinyFamily { lang_dirs, dictation_dir } => {
                if let Err(e) = self.load_tiny_family(lang_dirs, dictation_dir) {
                    log::error!("failed to load tiny model family: {e}");
                    let snap = self.snapshot(EngineState::Failed, Some("model".into()), 0, 0, Some(e));
                    self.sink.on_engine_status(snap);
                }
            }
        }
    }

    fn load_package_dir(&mut self, dir: &Path) -> Result<(), String> {
        let pkg = self.load_package_engine(dir, true)?;

        self.abort_active_dictation("Switched active model package");
        self.family = None;
        self.engine = pkg.engine;
        self.active_tokenizer = Some(pkg.tokenizer);
        self.package_audio_path = if pkg.is_tiny { None } else { pkg.audio_path };
        self.asr = None;
        self.dictation_available = self.package_audio_path.is_some();
        self.dictation_loaded = false;
        self.package_keep = if pkg.keep_files.is_empty() {
            None
        } else {
            Some(PackageKeepState {
                dir: dir.to_path_buf(),
                files: pkg.keep_files,
                cache: HashMap::new(),
                kept_key: None,
                kept_tokens: None,
            })
        };

        self.install_emoji_data();
        let langs = self.selected_languages.clone();
        self.ensure_lexicons(&langs);
        self.ensure_kept(&langs);
        self.ensure_emoji_data(&langs);
        self.idle_has_more = true;

        let ready_snap = self.snapshot(EngineState::Ready, None, pkg.total_bytes, pkg.total_bytes, None);
        self.sink.on_engine_status(ready_snap);
        Ok(())
    }

    pub(super) fn load_tiny_family(
        &mut self,
        lang_dirs: HashMap<String, String>,
        dictation_dir: Option<String>,
    ) -> Result<(), String> {
        let new_dirs: HashMap<String, PathBuf> = lang_dirs
            .into_iter()
            .filter_map(|(k, v)| {
                let code = k.trim().to_lowercase();
                let p = PathBuf::from(v);
                (!code.is_empty() && p.join("model.lmq4").is_file()).then_some((code, p))
            })
            .collect();

        let valid_dict_dir = dictation_dir.map(PathBuf::from).filter(|d| {
            d.join("model.lmq4").is_file() && d.join("audio.lmq4").is_file() && d.join("tokenizer.bin").is_file()
        });

        let had_family = self.family.is_some();
        let prev_dict_dir = self.family.as_ref().and_then(|f| f.dictation_dir.clone());
        let asr_borrows_engine = self.asr.as_ref().is_some_and(|a| a.decoder.is_none());

        self.package_keep = None;
        if let Some(fam) = self.family.as_mut() {
            let keep: Vec<String> = self
                .selected_languages
                .iter()
                .filter(|lang| new_dirs.contains_key(*lang) && new_dirs.get(*lang) == fam.dirs.get(*lang))
                .cloned()
                .collect();
            fam.dirs = new_dirs;
            fam.failed_langs.clear();
            fam.dictation_dir.clone_from(&valid_dict_dir);
            fam.prewarm_suppressed = false;
            let _ = self.retain_tiny_langs(&keep, false);
        } else {
            self.engine = LoadedEngine::from_lexicons(self.base_lexicons.clone());
            self.active_tokenizer = None;
            self.install_emoji_data();
            self.family = Some(FamilyState {
                dirs: new_dirs,
                failed_langs: HashSet::new(),
                dictation_dir: valid_dict_dir.clone(),
                prewarm_suppressed: false,
            });
        }

        self.package_audio_path = valid_dict_dir.as_ref().map(|d| d.join("audio.lmq4"));
        if should_drop_asr_on_tiny_load(
            had_family,
            prev_dict_dir.as_deref(),
            valid_dict_dir.as_deref(),
            asr_borrows_engine,
        ) {
            let reason =
                if valid_dict_dir.is_none() { "Dictation model unavailable" } else { "Dictation model changed" };
            self.abort_active_dictation(reason);
            self.asr = None;
            self.dictation_loaded = false;
        }
        self.dictation_available = valid_dict_dir.is_some();

        let langs = self.selected_languages.clone();
        self.router.sync_selected(&langs);

        let primary_target =
            langs.iter().find(|c| self.family.as_ref().is_some_and(|f| f.dirs.contains_key(*c))).cloned();
        let mut loaded_bytes = 0u64;
        if let Some(target_lang) = primary_target {
            let already_loaded = self.engine.family().is_some_and(|e| e.model.contains(&target_lang));
            if !already_loaded {
                loaded_bytes = self.load_family_slot(&target_lang, true)?;
            }
            self.activate_family_lang(&target_lang);
            self.ensure_lexicons(&langs);
            self.ensure_emoji_data(&langs);
        } else {
            self.reset_to_lexicon_fallback();
        }

        release_allocator_pages();
        self.idle_has_more = true;
        let ready_snap = self.snapshot(EngineState::Ready, None, loaded_bytes, loaded_bytes, None);
        self.sink.on_engine_status(ready_snap);
        Ok(())
    }

    pub(super) fn load_family_slot(&mut self, lang: &str, emit_progress: bool) -> Result<u64, String> {
        let dir = self
            .family
            .as_ref()
            .and_then(|f| f.dirs.get(lang))
            .cloned()
            .ok_or_else(|| format!("no tiny model directory registered for language '{lang}'"))?;
        let loaded = self.load_remapped_model(&dir, emit_progress)?;

        if self.engine.family().is_some()
            && let Some(expected_tok) = self.active_tokenizer.as_ref()
            && !Arc::ptr_eq(expected_tok, &loaded.tokenizer)
        {
            return Err(format!(
                "tiny model '{}' for '{lang}' uses a different tokenizer than the active family engine",
                loaded.model_id
            ));
        }

        if let Some(eng) = self.engine.family_mut() {
            eng.insert_slot(lang.to_owned(), loaded.model_id, loaded.model)?;
        } else {
            self.active_tokenizer = Some(Arc::clone(&loaded.tokenizer));
            let family = qwen3::TinyFamilyModel::new(lang.to_owned(), loaded.model_id.clone(), loaded.model);
            let eng = configure_neural_engine(family, loaded.tokenizer, self.base_lexicons.clone(), loaded.model_id);
            self.engine = LoadedEngine::Family(Box::new(eng));
            self.install_emoji_data();
            let langs = self.selected_languages.clone();
            self.ensure_lexicons(&langs);
        }
        Ok(loaded.total_bytes)
    }

    pub(super) fn activate_family_lang(&mut self, lang: &str) -> bool {
        if self.family.is_none() {
            return false;
        }
        let Some(eng) = self.engine.family_mut() else {
            return false;
        };
        let prev_id = eng.model.active_model_id().map(str::to_owned);
        if !eng.activate_slot(lang) {
            return false;
        }
        eng.model.active_model_id().is_some_and(|next| prev_id.as_deref() != Some(next))
    }

    pub(super) fn resolve_family_slot(&mut self, routed_lang: &str) {
        let candidate = self.family.as_ref().and_then(|fam| {
            if !fam.failed_langs.contains(routed_lang)
                && fam.dirs.contains_key(routed_lang)
                && self.selected_languages.iter().any(|c| c == routed_lang)
            {
                Some(routed_lang.to_owned())
            } else {
                self.selected_languages
                    .iter()
                    .find(|c| !fam.failed_langs.contains(*c) && fam.dirs.contains_key(*c))
                    .cloned()
            }
        });
        let Some(lang) = candidate else {
            return;
        };
        let mut status_changed = false;
        if !self.engine.family().is_some_and(|e| e.model.contains(&lang)) {
            match self.load_family_slot(&lang, false) {
                Ok(_) => status_changed = true,
                Err(e) => {
                    log::warn!("failed to lazily load tiny model for {lang}: {e}");
                    if let Some(fam) = self.family.as_mut() {
                        fam.failed_langs.insert(lang);
                    }
                    return;
                }
            }
        }
        if self.activate_family_lang(&lang) {
            status_changed = true;
        }
        if status_changed {
            self.emit_ready();
        }
    }

    pub(super) fn route_lang(&mut self, context: &str, word: &str, languages: &[String]) -> String {
        let lex = self.engine.lex();
        self.router.route(context, word, languages, lex)
    }

    pub(super) fn peek_lang(&self, context: &str, word: &str, languages: &[String]) -> String {
        let lex = self.engine.lex();
        self.router.peek(context, word, languages, lex)
    }

    pub(super) fn abort_active_dictation(&mut self, reason: &str) {
        if let Some(active) = self.active_dictation.take() {
            self.sink.on_dictation_error(active.id, active.input_gen, reason.to_string());
        }
    }

    fn reset_to_lexicon_fallback(&mut self) {
        if !matches!(self.engine, LoadedEngine::Lexicon(_)) {
            self.engine = LoadedEngine::from_lexicons(self.base_lexicons.clone());
            self.active_tokenizer = None;
            self.install_emoji_data();
        }
        let langs = self.selected_languages.clone();
        self.ensure_lexicons(&langs);
        self.ensure_emoji_data(&langs);
    }

    fn retain_tiny_langs(&mut self, keep: &[String], drop_unkept_lexicons: bool) -> bool {
        if self.family.is_none() || !matches!(self.engine, LoadedEngine::Family(_)) {
            return false;
        }
        let LoadedEngine::Family(mut eng) =
            std::mem::replace(&mut self.engine, LoadedEngine::from_lexicons(self.base_lexicons.clone()))
        else {
            unreachable!("checked LoadedEngine::Family above");
        };
        let mut evicted_any = false;
        if drop_unkept_lexicons {
            let drop_lex: Vec<String> = eng.lexicons().into_iter().filter(|c| !keep.iter().any(|s| s == c)).collect();
            for c in drop_lex {
                if eng.remove_lexicon(&c) {
                    evicted_any = true;
                }
            }
        }
        let (retained, slot_evicted) = eng.retain_slots(keep);
        evicted_any |= slot_evicted;
        if let Some(retained_eng) = retained {
            self.engine = LoadedEngine::Family(retained_eng);
        } else {
            self.active_tokenizer = None;
            self.install_emoji_data();
        }
        evicted_any
    }

    pub(super) fn handle_set_languages(&mut self, langs: &[String]) {
        self.selected_languages = langs.to_vec();
        self.router.sync_selected(langs);
        if let Some(fam) = self.family.as_mut() {
            fam.failed_langs.clear();
            fam.prewarm_suppressed = false;
            let evicted_any = self.retain_tiny_langs(langs, true);
            let primary_dir_match =
                langs.iter().find(|c| self.family.as_ref().is_some_and(|f| f.dirs.contains_key(*c))).cloned();
            if let Some(primary) = primary_dir_match {
                if !self.engine.family().is_some_and(|e| e.model.contains(&primary))
                    && let Err(e) = self.load_family_slot(&primary, false)
                {
                    log::warn!("failed to load tiny model for {primary}: {e}");
                    if let Some(fam) = self.family.as_mut() {
                        fam.failed_langs.insert(primary.clone());
                    }
                }
                self.activate_family_lang(&primary);
                if !self.engine.is_neural() {
                    self.reset_to_lexicon_fallback();
                }
            } else {
                self.reset_to_lexicon_fallback();
            }
            if evicted_any {
                release_allocator_pages();
            }
            self.idle_has_more = true;
        }
        self.ensure_lexicons(langs);
        self.ensure_kept(langs);
        self.ensure_emoji_data(langs);
        self.ensure_foreground_assets(langs);
        self.emit_ready();
    }

    pub(super) fn trim_memory(&mut self) {
        self.abort_active_dictation("Dictation interrupted by memory trim");
        self.asr = None;
        self.dictation_available = self.has_dictation_assets_on_disk();
        if self.family.is_some()
            && let Some(primary) = self.selected_languages.first().cloned()
        {
            let _ = self.retain_tiny_langs(std::slice::from_ref(&primary), false);
            if !self.engine.is_neural() {
                self.reset_to_lexicon_fallback();
            }
            if let Some(fam) = self.family.as_mut() {
                fam.prewarm_suppressed = true;
            }
        }
        self.dictation_loaded = false;
        release_allocator_pages();
        self.emit_ready();
    }

    pub(super) fn run_idle_step(&mut self) {
        let _ = qwen3::take_stats();
        let second_to_prewarm = self.family.as_ref().and_then(|fam| {
            if !fam.prewarm_suppressed && self.selected_languages.len() >= 2 {
                let cand = &self.selected_languages[1];
                let already = self.engine.family().is_some_and(|e| e.model.contains(cand));
                (!fam.failed_langs.contains(cand) && fam.dirs.contains_key(cand) && !already).then(|| cand.clone())
            } else {
                None
            }
        });
        if let Some(second) = second_to_prewarm {
            match self.load_family_slot(&second, false) {
                Ok(_) => {
                    self.emit_ready();
                    self.idle_has_more = true;
                }
                Err(e) => {
                    log::warn!("idle prewarm for {second} failed: {e}");
                    if let Some(fam) = self.family.as_mut() {
                        fam.failed_langs.insert(second);
                    }
                    self.idle_has_more = true;
                }
            }
        } else {
            self.idle_has_more = self.engine.idle();
        }
        let _ = qwen3::take_stats();
    }
}

fn load_kept_ids(pkg: &mut PackageKeepState, names: &[String]) -> Result<Option<Vec<u32>>, String> {
    for name in names {
        if !pkg.cache.contains_key(name) {
            let rel = &pkg.files[&format!("keep/{name}")];
            let path = resolve_contained_path(&pkg.dir, rel)?;
            let bytes = fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            pkg.cache.insert(name.clone(), bytes);
        }
    }
    let slices: Vec<&[u8]> = names.iter().map(|n| pkg.cache[n].as_slice()).collect();
    qwen3::kept_union_slices(&slices)
}

fn configure_neural_engine<M: lmk_search::LanguageModel>(
    model: M,
    tokenizer: Arc<lmk_model::Tokenizer>,
    lex: Lexicons,
    model_id: String,
) -> Engine<M> {
    let vocab_size = model.vocab_size();
    let vocab = qwen3::vocab_from_tokenizer(tokenizer, vocab_size);
    let mut eng = Engine::with_config(
        model,
        vocab,
        lex,
        qwen3::device_config(),
        SearchMode::Fused(Box::new(qwen3::device_fused_knobs())),
    );
    eng.model_name = model_id;
    eng
}

// Rejects empty, absolute, backslash, NUL, or `..` manifest paths and symlink escapes outside `dir`.
pub(super) fn resolve_contained_path(dir: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\\') || rel.contains('\0') {
        return Err(format!("invalid manifest relative path {rel:?}"));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(format!("manifest path must be relative, got {rel:?}"));
    }
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            std::path::Component::Normal(_) => has_normal = true,
            std::path::Component::CurDir => {}
            _ => return Err(format!("manifest path escapes package directory: {rel:?}")),
        }
    }
    if !has_normal {
        return Err(format!("invalid manifest relative path {rel:?}"));
    }
    let joined = dir.join(rel_path);
    if let (Ok(canon_dir), Ok(canon_target)) = (fs::canonicalize(dir), fs::canonicalize(&joined))
        && !canon_target.starts_with(&canon_dir)
    {
        return Err(format!("manifest path symlink escapes package directory: {rel:?}"));
    }
    Ok(joined)
}

fn read_package_manifest(dir: &Path, fallback_id: &str) -> Result<(String, Option<PackageManifest>), String> {
    let manifest_path = dir.join("manifest.json");
    let manifest: Option<PackageManifest> = if manifest_path.exists() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
        Some(serde_json::from_str(&raw).map_err(|e| format!("invalid manifest.json: {e}"))?)
    } else {
        None
    };
    let model_id = manifest
        .as_ref()
        .and_then(|m| m.model_id.as_deref())
        .map(str::to_owned)
        .or_else(|| dir.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .unwrap_or_else(|| fallback_id.to_string());
    Ok((model_id, manifest))
}

fn resolve_package_paths(
    dir: &Path,
    files: Option<&HashMap<String, ManifestFileEntry>>,
) -> Result<(PathBuf, PathBuf, Option<PathBuf>), String> {
    let model_rel = files.and_then(|f| f.get("model")).map_or("model.lmq4", |m| m.path.as_str());
    let tok_rel = files.and_then(|f| f.get("tokenizer")).map_or("tokenizer.bin", |t| t.path.as_str());
    let vm_path = if let Some(entry) = files.and_then(|f| f.get("vocab_map")) {
        Some(resolve_contained_path(dir, &entry.path)?)
    } else {
        let p_json = dir.join("vocab_map.json");
        p_json.is_file().then_some(p_json)
    };
    Ok((resolve_contained_path(dir, model_rel)?, resolve_contained_path(dir, tok_rel)?, vm_path))
}

fn file_len(path: &Path, label: &str) -> Result<u64, String> {
    fs::metadata(path).map_err(|e| format!("missing {label} {}: {e}", path.display())).map(|m| m.len())
}
