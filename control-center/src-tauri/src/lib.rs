#[cfg(test)]
use gary4local_core::dataset::parse_carey_ace_sidecar_content;
use gary4local_core::training::{sanitize_lora_name,resolve_sa3_lora_layer_scope};
use gary4local_core::dataset::{
    canonical_carey_ace_dataset_root, canonical_sa3_dataset_root, check_writable_sidecar,
    collect_sa3_dataset_audio_files, is_carey_ace_dataset_audio_file, is_sa3_dataset_audio_file,
    read_carey_ace_dataset_sidecars, read_dir_sorted, read_sa3_dataset_sidecars,
    render_carey_ace_sidecar, resolve_dataset_audio_entry, user_facing_windows_path,
    CareyAceDatasetSidecarEntry, CareyAceSidecarFields, Sa3DatasetSidecarEntry,
};
mod ace_client;
mod acemusic_audio;
mod darius_audio;
mod carey_migration;
mod carey_caption;
mod carey_models;
mod carey_training;
mod audiocraft_migration;
mod foundation_migration;
mod foundation_models;
mod manifest;
mod migration;
mod migration_cleanup;
mod migration_code;
mod migration_inventory;
mod migration_verify;
mod model_manager;
mod native_models;
mod native_runtime;
mod runtime_activity;
mod sa3_adapter;
mod sa3_analysis;
mod sa3_decoder;
// SA3's cleanup tests, over the shared engine the generic commands call.
#[cfg(test)]
mod sa3_cleanup;
mod sa3_loras;
mod sa3_gguf;
mod sa3_migration;
mod sa3_models;
mod sa3_prompts;
mod sa3_registry;
mod sa3_share;
mod sa3_runtime;
mod sa3_training;
mod yuey_loras;
mod yuey_tokenizer;
mod yuey_training;
mod native_start;
mod service_manager;
mod stable_audio_migration;
mod stable_audio_models;
mod storage;
mod storage_transfer;
mod update;
mod workload_job;
#[cfg(target_os = "linux")]
mod linux_desktop;

use model_manager::{carey_component_required_files, ModelManager};
use serde::{Deserialize, Serialize};
use service_manager::ServiceManager;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tauri::image::Image;
use tauri::menu::{IconMenuItemBuilder, MenuBuilder, MenuItemBuilder, PredefinedMenuItem};
use tauri::tray::{TrayIconBuilder, TrayIconId};
use tauri::{Emitter, Manager};
use tokio::sync::Mutex;

type ManagerState = Arc<Mutex<ServiceManager>>;
type ModelState = Arc<Mutex<ModelManager>>;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoudnessSettings {
    #[serde(default = "default_sa3_peak_normalize_db")]
    peak_normalize_db: String,
    #[serde(default = "default_sa3_limiter_ceiling_db")]
    limiter_ceiling_db: String,
    #[serde(default = "default_sa3_latent_rescale")]
    latent_rescale: String,
    #[serde(default = "default_sa3_latent_shift")]
    latent_shift: String,
    #[serde(default)]
    latent_target_std: String,
    #[serde(default = "default_sa3_continuation_tail_pad")]
    continuation_tail_pad: String,
    #[serde(default = "default_sa3_continuation_splice_source")]
    continuation_splice_source: bool,
    #[serde(default = "default_sa3_continuation_splice_xfade")]
    continuation_splice_xfade: String,
    #[serde(default = "default_sa3_continuation_splice_gain_match")]
    continuation_splice_gain_match: bool,
    #[serde(default = "default_sa3_continuation_mask_overlap")]
    continuation_mask_overlap: String,
}

impl Default for Sa3LoudnessSettings {
    fn default() -> Self {
        Self {
            peak_normalize_db: default_sa3_peak_normalize_db(),
            limiter_ceiling_db: default_sa3_limiter_ceiling_db(),
            latent_rescale: default_sa3_latent_rescale(),
            latent_shift: default_sa3_latent_shift(),
            latent_target_std: String::new(),
            continuation_tail_pad: default_sa3_continuation_tail_pad(),
            continuation_splice_source: default_sa3_continuation_splice_source(),
            continuation_splice_xfade: default_sa3_continuation_splice_xfade(),
            continuation_splice_gain_match: default_sa3_continuation_splice_gain_match(),
            continuation_mask_overlap: default_sa3_continuation_mask_overlap(),
        }
    }
}

fn default_sa3_peak_normalize_db() -> String {
    "2.0".to_string()
}

fn default_sa3_limiter_ceiling_db() -> String {
    "-0.3".to_string()
}

fn default_sa3_latent_rescale() -> String {
    "1.0".to_string()
}

fn default_sa3_latent_shift() -> String {
    "0.0".to_string()
}

fn default_sa3_continuation_tail_pad() -> String {
    "6".to_string()
}

fn default_sa3_continuation_splice_source() -> bool {
    true
}

fn default_sa3_continuation_splice_xfade() -> String {
    "0.03".to_string()
}

fn default_sa3_continuation_splice_gain_match() -> bool {
    true
}

fn default_sa3_continuation_mask_overlap() -> String {
    "0.2".to_string()
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoudnessSettingsPatch {
    #[serde(default)]
    peak_normalize_db: Option<String>,
    #[serde(default)]
    limiter_ceiling_db: Option<String>,
    #[serde(default)]
    latent_rescale: Option<String>,
    #[serde(default)]
    latent_shift: Option<String>,
    #[serde(default)]
    latent_target_std: Option<String>,
    #[serde(default)]
    continuation_tail_pad: Option<String>,
    #[serde(default)]
    continuation_splice_source: Option<bool>,
    #[serde(default)]
    continuation_splice_xfade: Option<String>,
    #[serde(default)]
    continuation_splice_gain_match: Option<bool>,
    #[serde(default)]
    continuation_mask_overlap: Option<String>,
}

/// How much of a source one darius render accompanies. Passed to darius-server as
/// MRT_MAX_SECONDS at launch, so it applies to every client: a longer source is
/// accompanied up to this many seconds, and gary4juce says so.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct DariusGenerationSettings {
    #[serde(default = "default_darius_max_seconds")]
    max_seconds: u32,
}

impl Default for DariusGenerationSettings {
    fn default() -> Self {
        Self { max_seconds: default_darius_max_seconds() }
    }
}

/// darius-server's own ceiling, so nothing is cut short unless someone asks for it.
/// The remote backend holds renders to less, because its GPU is shared.
fn default_darius_max_seconds() -> u32 {
    600
}

const DARIUS_MAX_SECONDS: std::ops::RangeInclusive<u32> = 10..=600;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DariusGenerationSettingsPatch {
    #[serde(default)]
    max_seconds: Option<u32>,
}

use gary4local_core::runtime::ACEMUSIC_NATURAL_MAX_SECONDS;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct AceMusicGenerationSettings {
    natural_max_seconds: u32,
}

impl Default for AceMusicGenerationSettings {
    fn default() -> Self {
        Self { natural_max_seconds: *ACEMUSIC_NATURAL_MAX_SECONDS.start() }
    }
}

impl AceMusicGenerationSettings {
    fn new(natural_max_seconds: u32) -> Self {
        Self {
            natural_max_seconds: natural_max_seconds.clamp(
                *ACEMUSIC_NATURAL_MAX_SECONDS.start(),
                *ACEMUSIC_NATURAL_MAX_SECONDS.end(),
            ),
        }
    }
}

/// What yuey does with instrumental requests that leave these out, and how long
/// a song it may plan on its own. Passed to the server as YUE2_* env at launch,
/// so they apply to every client, gary4juce included; a request that sets a
/// field itself still wins.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct YueyGenerationSettings {
    /// "transfer" moves the sung or planned melody to an instrument; "rest"
    /// silences it and keeps only the instrument lane.
    #[serde(default = "default_yuey_instrumental_method")]
    instrumental_method: String,
    /// Stack the instrumental LoRA on instrumental requests when it is installed.
    #[serde(default = "default_yuey_instrumental_adapter")]
    instrumental_adapter: bool,
    /// Ceiling on the length yuey picks when a request names no bar count.
    #[serde(default = "default_yuey_natural_max_seconds")]
    natural_max_seconds: u32,
    /// How yuey reads a recording it continues. The optional one is used only
    /// while it is downloaded; see `yuey_tokenizer::launch_name`.
    #[serde(default = "default_yuey_semantic_tokenizer")]
    semantic_tokenizer: String,
    /// Put the recording back over the opening of a continuation, instead of
    /// yuey's own version of it.
    #[serde(default)]
    splice_source: bool,
    /// Which natural-length default this file was written under. Absent means
    /// the 0.4.0 pre-releases, whose 180 was saved into every settings file
    /// on any save, so a new default would otherwise never reach anyone who
    /// had saved a setting. See `migrate`.
    #[serde(default)]
    natural_default_revision: u32,
}

impl Default for YueyGenerationSettings {
    fn default() -> Self {
        Self {
            instrumental_method: default_yuey_instrumental_method(),
            instrumental_adapter: default_yuey_instrumental_adapter(),
            natural_max_seconds: default_yuey_natural_max_seconds(),
            semantic_tokenizer: default_yuey_semantic_tokenizer(),
            splice_source: false,
            natural_default_revision: YUEY_NATURAL_DEFAULT_REVISION,
        }
    }
}

/// Bumped when the natural-length default changes.
/// 1: 180 → 96, matching the remote backend.
const YUEY_NATURAL_DEFAULT_REVISION: u32 = 1;

impl YueyGenerationSettings {
    /// Moves a ceiling still at the previous default onto the current one. A
    /// value someone chose stays put; 180 is the one ambiguous case, and in
    /// 0.4.0's pre-releases it was almost always the default.
    fn migrate(&mut self) {
        if self.natural_default_revision < 1 && self.natural_max_seconds == 180 {
            self.natural_max_seconds = default_yuey_natural_max_seconds();
        }
        self.natural_default_revision = YUEY_NATURAL_DEFAULT_REVISION;
    }
}

fn default_yuey_instrumental_method() -> String {
    "transfer".to_string()
}

fn default_yuey_instrumental_adapter() -> bool {
    true
}

fn default_yuey_semantic_tokenizer() -> String {
    yuey_tokenizer::DEFAULT.to_string()
}

/// The remote backend's ceiling. A natural continuation is held to it by the
/// bars it adds, so at the server's own 180 a 25-second clip came back as
/// three and a half minutes, and Vulkan users waited minutes for it.
fn default_yuey_natural_max_seconds() -> u32 {
    96
}

/// Long enough for a short loop, short enough that one runaway plan cannot tie
/// up the GPU for a quarter of an hour; the server itself accepts up to 900.
const YUEY_NATURAL_MAX_SECONDS: std::ops::RangeInclusive<u32> = 30..=600;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct YueyGenerationSettingsPatch {
    #[serde(default)]
    instrumental_method: Option<String>,
    #[serde(default)]
    instrumental_adapter: Option<bool>,
    #[serde(default)]
    natural_max_seconds: Option<u32>,
    #[serde(default)]
    semantic_tokenizer: Option<String>,
    #[serde(default)]
    splice_source: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AppSettings {
    #[serde(default)]
    melodyflow_use_flash_attn: bool,
    #[serde(default)]
    gary_use_fp16: bool,
    #[serde(default)]
    carey_use_xl_models: bool,
    #[serde(default)]
    carey_use_scrag_vae: bool,
    #[serde(default)]
    sa3_use_decoder_lora: bool,
    #[serde(default)]
    sa3_loudness: Sa3LoudnessSettings,
    /// Per native service: "cuda", "vulkan", or absent for automatic.
    #[serde(default)]
    native_backends: BTreeMap<String, String>,
    /// The yuey generation tier to launch with; empty means the one the
    /// runtime check recommended, if it is downloaded.
    #[serde(default)]
    yuey_encoding: String,
    #[serde(default)]
    yuey_generation: YueyGenerationSettings,
    #[serde(default)]
    darius_generation: DariusGenerationSettings,
    #[serde(default)]
    acemusic_generation: AceMusicGenerationSettings,
    #[serde(default)]
    close_action_on_x: CloseActionOnX,
    #[serde(default = "default_auto_check_updates")]
    auto_check_updates: bool,
    #[serde(default)]
    skipped_update_version: Option<String>,
    #[serde(default)]
    last_update_check_epoch_ms: Option<u64>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            melodyflow_use_flash_attn: false,
            gary_use_fp16: false,
            carey_use_xl_models: false,
            carey_use_scrag_vae: false,
            sa3_use_decoder_lora: false,
            sa3_loudness: Sa3LoudnessSettings::default(),
            native_backends: BTreeMap::new(),
            yuey_encoding: String::new(),
            yuey_generation: YueyGenerationSettings::default(),
            darius_generation: DariusGenerationSettings::default(),
            acemusic_generation: AceMusicGenerationSettings::default(),
            close_action_on_x: CloseActionOnX::Ask,
            auto_check_updates: default_auto_check_updates(),
            skipped_update_version: None,
            last_update_check_epoch_ms: None,
        }
    }
}

fn default_auto_check_updates() -> bool {
    true
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum CloseActionOnX {
    Ask,
    Tray,
    Quit,
}

impl Default for CloseActionOnX {
    fn default() -> Self {
        Self::Ask
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AppSettingsPatch {
    #[serde(default)]
    melodyflow_use_flash_attn: Option<bool>,
    #[serde(default)]
    gary_use_fp16: Option<bool>,
    #[serde(default)]
    carey_use_xl_models: Option<bool>,
    #[serde(default)]
    carey_use_scrag_vae: Option<bool>,
    #[serde(default)]
    sa3_use_decoder_lora: Option<bool>,
    #[serde(default)]
    sa3_loudness: Option<Sa3LoudnessSettingsPatch>,
    /// Merged per service; "auto" or an empty value removes the preference.
    #[serde(default)]
    native_backends: Option<BTreeMap<String, String>>,
    #[serde(default)]
    yuey_encoding: Option<String>,
    #[serde(default)]
    yuey_generation: Option<YueyGenerationSettingsPatch>,
    #[serde(default)]
    darius_generation: Option<DariusGenerationSettingsPatch>,
    #[serde(default)]
    acemusic_generation: Option<AceMusicGenerationSettings>,
    #[serde(default)]
    close_action_on_x: Option<CloseActionOnX>,
    #[serde(default)]
    auto_check_updates: Option<bool>,
    #[serde(default)]
    skipped_update_version: Option<Option<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CareyTrainingCheckpoint {
    id: String,
    label: String,
    #[serde(default)]
    epoch: Option<u32>,
    path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CareyLoraCatalogEntry {
    path: String,
    #[serde(default)]
    captions_path: Option<String>,
    #[serde(default = "default_lora_scale")]
    scale: f64,
    #[serde(default = "default_lora_backends")]
    backends: Vec<String>,
    #[serde(default = "default_lora_model_family")]
    model_family: String,
    #[serde(default)]
    training_job_id: Option<String>,
    #[serde(default)]
    training_checkpoints: Vec<CareyTrainingCheckpoint>,
    #[serde(default)]
    selected_training_checkpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct CareyLoraEntry {
    name: String,
    path: String,
    captions_path: Option<String>,
    resolved_captions_path: Option<String>,
    caption_count: usize,
    scale: f64,
    backends: Vec<String>,
    model_family: String,
    checkpoint_exists: bool,
    registered: bool,
    training_job_id: Option<String>,
    training_checkpoints: Vec<CareyTrainingCheckpoint>,
    selected_training_checkpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct CareyLoraState {
    entries: Vec<CareyLoraEntry>,
    pools: HashMap<String, usize>,
    catalog_path: String,
    registry_path: String,
    captions_path: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct CareyCaptionsBuildResult {
    state: CareyLoraState,
    output: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CareyAceDatasetSidecarUpdate {
    audio_path: String,
    fields: CareyAceSidecarFields,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct CareyAceDatasetSidecarSaveResult {
    saved: usize,
    removed: usize,
    entries: Vec<CareyAceDatasetSidecarEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CareyAceTrainingState {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    status: String,
    #[serde(default)]
    phase: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    owner_pid: Option<u32>,
    #[serde(default)]
    launcher_pid: Option<u32>,
    #[serde(default)]
    child_pid: Option<u32>,
    #[serde(default)]
    run_dir: Option<String>,
    #[serde(default)]
    log_path: Option<String>,
    #[serde(default)]
    cancel_path: Option<String>,
    #[serde(default)]
    final_checkpoint_path: Option<String>,
    #[serde(default)]
    current_step: Option<u32>,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    current_file: Option<u32>,
    #[serde(default)]
    total_files: Option<u32>,
    #[serde(default)]
    sample_count: Option<u32>,
    #[serde(default)]
    captioned_count: Option<u32>,
    #[serde(default)]
    caption_lm_model: Option<String>,
    #[serde(default)]
    model_family: Option<String>,
    #[serde(default)]
    adapter_type: Option<String>,
    #[serde(default)]
    captions_path: Option<String>,
    #[serde(default)]
    dataset_json_path: Option<String>,
    #[serde(default)]
    training_plan_path: Option<String>,
    #[serde(default)]
    result_path: Option<String>,
    #[serde(default)]
    registered_lora_name: Option<String>,
    /// "acestep.cpp" for a native job; Python jobs leave it unset.
    #[serde(default)]
    runtime: Option<String>,
    /// The dataset-relative path a native caption job is on.
    #[serde(default)]
    current_track: Option<String>,
    #[serde(default)]
    log_tail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3TrainingCheckpoint {
    step: u32,
    epoch: u32,
    path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoraCatalogEntry {
    path: String,
    #[serde(default)]
    prompts_path: Option<String>,
    #[serde(default = "default_lora_scale")]
    strength: f64,
    #[serde(default)]
    training_job_id: Option<String>,
    #[serde(default)]
    training_checkpoints: Vec<Sa3TrainingCheckpoint>,
    #[serde(default)]
    selected_training_step: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoraEntry {
    name: String,
    path: String,
    prompts_path: Option<String>,
    resolved_prompts_path: Option<String>,
    prompt_file_path: String,
    prompt_file_exists: bool,
    prompt_count: usize,
    caption_count: usize,
    strength: f64,
    checkpoint_exists: bool,
    registered: bool,
    training_job_id: Option<String>,
    training_checkpoints: Vec<Sa3TrainingCheckpoint>,
    selected_training_step: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoraState {
    entries: Vec<Sa3LoraEntry>,
    pools: HashMap<String, usize>,
    catalog_path: String,
    registry_path: String,
    prompts_dir: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LoraNameAvailability {
    normalized_name: String,
    available_name: String,
    available: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3PromptsBuildResult {
    state: Sa3LoraState,
    output: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LegacyStorageCleanupItem {
    id: String,
    label: String,
    path: String,
    bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LegacyLoraMigrationCandidate {
    service: String,
    name: String,
    source_path: String,
    target_path: String,
    bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LegacyStorageMaintenanceInfo {
    active_root: String,
    pending_root: String,
    legacy_root: String,
    default_hf_cache_root: String,
    cleanup_items: Vec<LegacyStorageCleanupItem>,
    lora_candidates: Vec<LegacyLoraMigrationCandidate>,
    storage_move_lora_candidates: Vec<LegacyLoraMigrationCandidate>,
    total_cleanup_bytes: u64,
    total_lora_bytes: u64,
    total_storage_move_lora_bytes: u64,
    can_cleanup: bool,
    can_migrate_loras: bool,
    can_migrate_storage_loras: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct LegacyStorageMaintenanceResult {
    info: LegacyStorageMaintenanceInfo,
    migrated_loras: usize,
    cleaned_items: usize,
    warnings: Vec<String>,
    errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeCacheInfo {
    uv_cache_path: String,
    uv_cache_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ServiceEnvInfo {
    service_id: String,
    display_name: String,
    /// "python" for a venv, "native" for a downloaded runtime, "shared" for a
    /// runtime several native services use (the CUDA pack), whose
    /// `service_id` is `runtime:<name>`.
    kind: String,
    env_path: String,
    env_bytes: u64,
    present: bool,
    /// None when the environment can be removed right now, otherwise why not.
    blocked_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ServiceEnvRemovalResult {
    service_id: String,
    removed_bytes: u64,
    environments: Vec<ServiceEnvInfo>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeCacheClearResult {
    info: RuntimeCacheInfo,
    cleared_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelRemovalResult {
    model_id: String,
    removed_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3DatasetSidecarUpdate {
    audio_path: String,
    content: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3DatasetSidecarSaveResult {
    saved: usize,
    removed: usize,
    entries: Vec<Sa3DatasetSidecarEntry>,
}

use sa3_analysis::Suggestion as Sa3TrackMetadataSuggestion;

// Mirrors the status.json that services/carey/sa3_autolabel.py writes via update_status.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3AutolabelState {
    #[serde(default)]
    status: String, // "" (idle) | starting | running | completed | cancelled | failed
    #[serde(default)]
    phase: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    total: u32,
    #[serde(default)]
    done: u32,
    #[serde(default)]
    current_path: String,
    #[serde(default)]
    style: String,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    owner_pid: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3AutolabelAvailability {
    available: bool,
    carey_built: bool,
    captioner_downloaded: bool,
    blocker: Option<String>,
}

#[cfg(test)]
mod caption_preflight_tests;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Sa3LoraTrainingState {
    #[serde(default)]
    runtime: Option<String>,
    #[serde(default)]
    resume_checkpoint_path: Option<String>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    status: String,
    #[serde(default)]
    phase: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    owner_pid: Option<u32>,
    #[serde(default)]
    launcher_pid: Option<u32>,
    #[serde(default)]
    child_pid: Option<u32>,
    #[serde(default)]
    run_dir: Option<String>,
    #[serde(default)]
    log_path: Option<String>,
    #[serde(default)]
    cancel_path: Option<String>,
    #[serde(default)]
    final_checkpoint_path: Option<String>,
    #[serde(default)]
    current_step: Option<u32>,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    log_tail: String,
}

fn default_lora_scale() -> f64 {
    1.0
}

fn default_lora_backends() -> Vec<String> {
    vec!["base".to_string(), "turbo".to_string()]
}

fn default_lora_model_family() -> String {
    "standard".to_string()
}

/// Get the path to the stored HF token file.
fn hf_token_path() -> std::path::PathBuf {
    gary4juce_runtime_root().join("hf_token.txt")
}

fn legacy_hf_token_path() -> std::path::PathBuf {
    storage::legacy_runtime_root().join("hf_token.txt")
}

fn app_settings_path() -> std::path::PathBuf {
    gary4juce_runtime_root().join("app_settings.json")
}

fn legacy_app_settings_path() -> std::path::PathBuf {
    storage::legacy_runtime_root().join("app_settings.json")
}

fn gary4juce_runtime_root() -> PathBuf {
    storage::active_runtime_root()
}

fn gary4local_local_data_root() -> PathBuf {
    storage::local_data_root()
}

fn startup_diagnostic_log_path() -> PathBuf {
    gary4local_local_data_root()
        .join("logs")
        .join("startup-panic.log")
}

fn append_startup_diagnostic(message: &str) {
    let path = startup_diagnostic_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs().to_string())
        .unwrap_or_else(|_| "unknown-time".to_string());

    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };

    let _ = std::io::Write::write_all(
        &mut file,
        format!("\n===== {} =====\n{}\n", timestamp, message).as_bytes(),
    );
}

fn install_panic_diagnostics() {
    std::panic::set_hook(Box::new(|panic_info| {
        let backtrace = std::backtrace::Backtrace::force_capture();
        let message = format!("gary4local panic: {}\n\n{}", panic_info, backtrace);
        append_startup_diagnostic(&message);
        eprintln!("{}", message);
    }));
}

#[cfg(target_os = "windows")]
fn webview2_user_data_folder() -> PathBuf {
    gary4local_local_data_root().join("WebView2-v2")
}

#[cfg(target_os = "windows")]
fn configure_webview2_user_data_folder() -> Option<PathBuf> {
    if std::env::var_os("WEBVIEW2_USER_DATA_FOLDER").is_some() {
        return None;
    }

    let folder = webview2_user_data_folder();
    if let Err(error) = std::fs::create_dir_all(&folder) {
        eprintln!(
            "Failed to create WebView2 user data folder {}: {}",
            folder.display(),
            error
        );
        return None;
    }

    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &folder);
    Some(folder)
}

#[cfg(not(target_os = "windows"))]
fn configure_webview2_user_data_folder() -> Option<PathBuf> {
    None
}

fn runtime_services_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("services")
}

fn carey_runtime_dir() -> PathBuf {
    gary4juce_runtime_root().join("carey")
}

fn carey_lora_catalog_path() -> PathBuf {
    carey_runtime_dir().join("lora_catalog.json")
}

fn carey_lora_registry_path() -> PathBuf {
    carey_runtime_dir().join("lora_registry.json")
}

fn carey_captions_path() -> PathBuf {
    carey_runtime_dir().join("captions.json")
}

fn carey_training_dir() -> PathBuf {
    carey_runtime_dir().join("training")
}

fn carey_training_jobs_dir() -> PathBuf {
    carey_training_dir().join("jobs")
}

fn carey_training_logs_dir() -> PathBuf {
    carey_training_dir().join("logs")
}

fn carey_training_current_job_path() -> PathBuf {
    carey_training_dir().join("current_job.json")
}

fn carey_checkpoint_dir(runtime_root: &Path) -> PathBuf {
    runtime_root
        .join("services")
        .join("carey")
        .join("checkpoints")
}

fn sa3_runtime_dir() -> PathBuf {
    gary4juce_runtime_root().join("sa3")
}

fn sa3_lora_catalog_path() -> PathBuf {
    sa3_runtime_dir().join("lora_catalog.json")
}

fn sa3_lora_registry_path() -> PathBuf {
    sa3_runtime_dir().join("lora_registry.json")
}

fn sa3_prompts_dir() -> PathBuf {
    sa3_runtime_dir().join("prompts")
}

fn sa3_lora_dir() -> PathBuf {
    sa3_runtime_dir().join("loras")
}

fn sa3_training_dir() -> PathBuf {
    sa3_runtime_dir().join("training")
}

fn sa3_training_models_dir() -> PathBuf {
    sa3_training_dir().join("models")
}

fn sa3_training_jobs_dir() -> PathBuf {
    sa3_training_dir().join("jobs")
}

fn sa3_training_logs_dir() -> PathBuf {
    sa3_training_dir().join("logs")
}

fn sa3_training_current_job_path() -> PathBuf {
    sa3_training_dir().join("current_job.json")
}

fn sa3_autolabel_dir() -> PathBuf {
    sa3_runtime_dir().join("autolabel")
}

fn sa3_autolabel_status_path() -> PathBuf {
    sa3_autolabel_dir().join("status.json")
}

fn sa3_autolabel_cancel_path() -> PathBuf {
    sa3_autolabel_dir().join("cancel.requested")
}

fn sa3_autolabel_log_path() -> PathBuf {
    sa3_autolabel_dir().join("autolabel.log")
}

fn sa3_autolabel_current_job_path() -> PathBuf {
    sa3_autolabel_dir().join("current_job.json")
}

fn bundled_sa3_default_prompts_path(runtime_root: &Path) -> PathBuf {
    runtime_root
        .join("services")
        .join("sa3")
        .join("prompts")
        .join("defaults.json")
}

fn bundled_default_captions_path(runtime_root: &Path) -> PathBuf {
    runtime_root
        .join("services")
        .join("carey")
        .join("default_captions.json")
}

fn resolve_bundle_root_from_resource_dir(resource_dir: &Path) -> Result<PathBuf, String> {
    let nested_root = resource_dir.join("resources");
    if nested_root.join("services").is_dir() {
        return Ok(nested_root);
    }

    let direct_root = resource_dir.to_path_buf();
    if direct_root.join("services").is_dir() {
        return Ok(direct_root);
    }

    Err(format!(
        "Bundled services not found under {} or {}",
        direct_root.join("services").display(),
        nested_root.join("services").display()
    ))
}

#[cfg(test)]
mod native_backend_key_tests {
    #[test]
    fn services_sharing_a_runtime_share_its_backend_choice() {
        // Foundation-1 launches the sa3 bundle, so SA3's choice is its choice.
        assert_eq!(super::native_backend_key("foundation"), "sa3");
        assert_eq!(super::native_backend_key("sa3"), "sa3");
        assert_eq!(super::native_backend_key("yuey"), "yuey");
        assert_eq!(super::native_backend_key("gary"), "audiocraft");
        assert_eq!(super::native_backend_key("melodyflow"), "audiocraft");
    }
}

#[cfg(test)]
mod bundle_root_tests {
    use super::{compute_bundle_sync_stamp, resolve_bundle_root_from_resource_dir};

    fn temp_root(label: &str) -> std::path::PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("gary4local-{label}-{}-{nonce}", std::process::id()))
    }

    #[test]
    fn bundled_resources_win_when_runtime_services_share_the_install_dir() {
        let root = temp_root("nested-bundle-root-test");
        let runtime_services = root.join("services");
        let bundled_services = root.join("resources").join("services");
        std::fs::create_dir_all(&runtime_services).unwrap();
        std::fs::create_dir_all(&bundled_services).unwrap();

        let resolved = resolve_bundle_root_from_resource_dir(&root).unwrap();

        assert_eq!(resolved, root.join("resources"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_resource_root_remains_supported() {
        let root = temp_root("direct-bundle-root-test");
        std::fs::create_dir_all(root.join("services")).unwrap();

        let resolved = resolve_bundle_root_from_resource_dir(&root).unwrap();

        assert_eq!(resolved, root);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn service_content_stamp_refreshes_same_version_bundles() {
        let root = temp_root("bundle-content-stamp-test");
        let services = root.join("services");
        std::fs::create_dir_all(&services).unwrap();
        std::fs::write(services.join("bundle-stamp.txt"), "0.3.1:content-hash\n").unwrap();

        let stamp = compute_bundle_sync_stamp(&root).unwrap();

        assert_eq!(stamp, "0.3.1:content-hash");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cleaned_sa3_profiles_skip_python_bundle_refresh_and_preserve_custom_assets() {
        let root = temp_root("retired-sa3-sync-test");
        let bundle = root.join("bundle");
        let runtime = root.join("runtime");
        let source = bundle.join("services/sa3");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(bundle.join("services/manifests")).unwrap();
        std::fs::write(bundle.join("services/manifests/services.json"), "{}").unwrap();
        std::fs::write(source.join("api.py"), b"new bundled code").unwrap();
        let installed = runtime.join("services/sa3");
        std::fs::create_dir_all(installed.join("native")).unwrap();
        std::fs::write(installed.join("native/sa3-server.exe"), b"native runtime").unwrap();
        let selection = crate::sa3_runtime::Selection {
            schema_version: 1,
            encoding: "F16".into(),
            verified_release: "0.1.2".into(),
            backend: "cuda".into(),
            activated_at: 1,
            cleanup_complete: false,
            cleanup_errors: vec![],
            runtime_fingerprint: None,
        };
        crate::sa3_runtime::save(&runtime, &selection).unwrap();
        // Before cleanup, retain normal Python resource refresh for optional
        // legacy trainer use while its environment is still present.
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        assert_eq!(
            std::fs::read(installed.join("api.py")).unwrap(),
            b"new bundled code"
        );
        // An upgrade from before ownership inventories can have an identical
        // bundle stamp. Seed its manifest without recopying edited source.
        let inventory = runtime.join("sa3/legacy-code-inventory.json");
        std::fs::remove_file(&inventory).unwrap();
        std::fs::write(installed.join("api.py"), b"user-edited source").unwrap();
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        assert_eq!(
            std::fs::read(installed.join("api.py")).unwrap(),
            b"user-edited source"
        );
        assert_eq!(crate::migration_code::status(crate::sa3_runtime::target(), &runtime, None).retained.len(), 1);
        let ownership = std::fs::read(&inventory).unwrap();
        std::fs::remove_file(&inventory).unwrap();
        std::fs::remove_file(installed.join("api.py")).unwrap();
        std::fs::write(installed.join("custom-notes.txt"), b"user asset").unwrap();
        let mut selection = selection;
        selection.cleanup_errors = vec!["interrupted cleanup".into()];
        crate::sa3_runtime::save(&runtime, &selection).unwrap();
        std::fs::write(
            bundle.join("services/bundle-stamp.txt"),
            "changed-after-cleanup",
        )
        .unwrap();
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        assert!(!installed.join("api.py").exists());
        assert_eq!(
            std::fs::read(installed.join("custom-notes.txt")).unwrap(),
            b"user asset"
        );
        assert_eq!(
            std::fs::read(installed.join("native/sa3-server.exe")).unwrap(),
            b"native runtime"
        );
        selection.cleanup_complete = true;
        selection.cleanup_errors.clear();
        crate::sa3_runtime::save(&runtime, &selection).unwrap();
        // A later release can omit the legacy resource directory completely.
        std::fs::remove_dir_all(source).unwrap();
        std::fs::write(
            bundle.join("services/bundle-stamp.txt"),
            "no-python-directory",
        )
        .unwrap();
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        assert!(installed.join("custom-notes.txt").is_file());
        assert_eq!(std::fs::read(inventory).unwrap(), ownership);
        assert!(runtime.join("services/manifests/services.json").is_file());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn each_retired_service_keeps_its_folder_while_the_others_refresh() {
        let root = temp_root("retired-foundation-sync-test");
        let bundle = root.join("bundle");
        let runtime = root.join("runtime");
        std::fs::create_dir_all(bundle.join("services/manifests")).unwrap();
        std::fs::write(bundle.join("services/manifests/services.json"), "{}").unwrap();
        for service in ["foundation", "sa3"] {
            std::fs::create_dir_all(bundle.join("services").join(service)).unwrap();
            std::fs::write(bundle.join("services").join(service).join("api.py"), b"bundled v2").unwrap();
            std::fs::create_dir_all(runtime.join("services").join(service)).unwrap();
            std::fs::write(runtime.join("services").join(service).join("api.py"), b"bundled v1").unwrap();
        }
        std::fs::write(runtime.join("services/foundation/notes.txt"), b"user asset").unwrap();
        let foundation = crate::migration::Target::of(
            crate::manifest::bundled().services.iter().find(|service| service.id == "foundation").unwrap(),
        )
        .unwrap();
        let retired = crate::migration::Selection {
            schema_version: 1,
            encoding: "Q5_K_M".into(),
            verified_release: "v0.1.5".into(),
            backend: "cuda".into(),
            activated_at: 1,
            cleanup_complete: true,
            cleanup_errors: vec![],
            runtime_fingerprint: None,
        };
        crate::migration::save(&runtime, foundation.def, &retired, |_| Ok(())).unwrap();
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        // Foundation's Python is retired: nothing is recopied or cleared.
        assert_eq!(std::fs::read(runtime.join("services/foundation/api.py")).unwrap(), b"bundled v1");
        assert!(runtime.join("services/foundation/notes.txt").is_file());
        // SA3 has not migrated, so its bundle still refreshes.
        assert_eq!(std::fs::read(runtime.join("services/sa3/api.py")).unwrap(), b"bundled v2");
        // A later release without Foundation's Python folder keeps the retired one.
        std::fs::remove_dir_all(bundle.join("services/foundation")).unwrap();
        std::fs::write(bundle.join("services/bundle-stamp.txt"), "no-foundation-python").unwrap();
        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();
        assert!(runtime.join("services/foundation/notes.txt").is_file());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_app_update_keeps_a_native_runtime_and_refreshes_the_rest() {
        let root = temp_root("native-sync-test");
        let bundle = root.join("bundle");
        let runtime = root.join("runtime");
        let bundle_services = bundle.join("services");
        std::fs::create_dir_all(bundle_services.join("manifests")).unwrap();
        std::fs::create_dir_all(bundle_services.join("yuey")).unwrap();
        std::fs::write(
            bundle_services.join("manifests").join("services.json"),
            "{}",
        )
        .unwrap();
        std::fs::write(bundle_services.join("bundle-stamp.txt"), "0.4.0:new\n").unwrap();
        std::fs::write(bundle_services.join("yuey").join("README.md"), "native").unwrap();

        let installed = runtime.join("services").join("yuey");
        std::fs::create_dir_all(installed.join("native")).unwrap();
        std::fs::write(installed.join("native").join("yue2-server.exe"), b"exe").unwrap();
        std::fs::write(installed.join("stale.txt"), "from an older bundle").unwrap();
        std::fs::create_dir_all(installed.join(".venv/Scripts")).unwrap();
        std::fs::write(installed.join(".venv/Scripts/python.exe"), b"alternate Python environment").unwrap();
        let shared_runtime = runtime.join("services/audiocraft/native");
        std::fs::create_dir_all(&shared_runtime).unwrap();
        std::fs::write(shared_runtime.join("musicgen-server.exe"), b"shared exe").unwrap();
        let manifest = crate::manifest::bundled();
        for id in ["darius", "acemusic"] {
            let service = manifest.services.iter().find(|service| service.id == id).unwrap();
            let native = service.native.as_ref().unwrap();
            let dir = runtime.join(&service.working_dir).join(crate::native_runtime::NATIVE_DIR);
            let exe = dir.join(gary4local_core::runtime::executable_name(&native.executable));
            std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
            std::fs::write(exe, b"downloaded exe").unwrap();
            std::fs::write(dir.join("gary-native.json"), serde_json::to_vec(&serde_json::json!({
                "version": native.version,
                "platform": crate::native_runtime::current_platform(),
                "backend": "cuda",
                "requestedBackend": "cuda",
            })).unwrap()).unwrap();
        }
        let obsolete = runtime.join("services/old-bundled-service");
        std::fs::create_dir_all(&obsolete).unwrap();

        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();

        assert!(installed.join("native").join("yue2-server.exe").is_file());
        assert!(shared_runtime.join("musicgen-server.exe").is_file());
        let manager = crate::ServiceManager::new(manifest.services.clone(), runtime.clone());
        for id in ["darius", "acemusic"] {
            assert!(manager.native_runtime_current(id), "{id} runtime must survive a bundle refresh");
        }
        assert!(!obsolete.exists());
        assert!(installed.join("README.md").is_file());
        assert_eq!(std::fs::read(installed.join(".venv/Scripts/python.exe")).unwrap(), b"alternate Python environment");
        assert!(!installed.join("stale.txt").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_unreadable_sa3_selection_still_refreshes_every_other_service() {
        let root = temp_root("bad-sa3-selection-sync-test");
        let bundle = root.join("bundle");
        let runtime = root.join("runtime");
        let services = bundle.join("services");
        std::fs::create_dir_all(services.join("manifests")).unwrap();
        std::fs::create_dir_all(services.join("sa3")).unwrap();
        std::fs::create_dir_all(services.join("carey")).unwrap();
        std::fs::write(services.join("manifests/services.json"), "{}").unwrap();
        std::fs::write(services.join("bundle-stamp.txt"), "new-release").unwrap();
        std::fs::write(services.join("sa3/api.py"), b"bundled python").unwrap();
        std::fs::write(services.join("carey/api.py"), b"new carey code").unwrap();
        let carey = runtime.join("services/carey");
        std::fs::create_dir_all(&carey).unwrap();
        std::fs::write(carey.join("api.py"), b"old carey code").unwrap();
        let sa3 = runtime.join("services/sa3");
        std::fs::create_dir_all(sa3.join("native")).unwrap();
        std::fs::write(sa3.join("native/sa3-server.exe"), b"native runtime").unwrap();
        // Valid JSON naming an encoding this release no longer accepts, the
        // shape a dropped tier would leave behind.
        let selection = runtime.join("sa3/native-runtime.json");
        std::fs::create_dir_all(selection.parent().unwrap()).unwrap();
        let recorded = br#"{"schemaVersion":1,"encoding":"Q3_K_S","verifiedRelease":"0.1.2","backend":"cuda","activatedAt":1,"cleanupComplete":true,"cleanupErrors":[]}"#;
        std::fs::write(&selection, recorded).unwrap();
        assert!(crate::sa3_runtime::read(&runtime).is_err());

        super::sync_bundled_services_to_runtime(&bundle, &runtime).unwrap();

        assert_eq!(std::fs::read(carey.join("api.py")).unwrap(), b"new carey code");
        assert!(!sa3.join("api.py").exists(), "SA3's Python must not be recreated");
        assert!(sa3.join("native/sa3-server.exe").is_file());
        assert_eq!(std::fs::read(&selection).unwrap(), recorded);
        std::fs::remove_dir_all(root).unwrap();
    }
}

fn hide_console_window(cmd: &mut tokio::process::Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn apply_runtime_env(cmd: &mut tokio::process::Command, runtime_root: &Path) {
    for (key, value) in storage::runtime_env_vars(runtime_root) {
        cmd.env(key, value);
    }
}

fn hide_std_console_window(cmd: &mut std::process::Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn compute_bundle_sync_stamp(bundle_root: &Path) -> Result<String, String> {
    let services_dir = bundle_root.join("services");
    if !services_dir.is_dir() {
        return Err(format!(
            "Bundled services directory is missing: {}",
            services_dir.display()
        ));
    }

    // Release staging hashes service contents once at build time. Reading the
    // tiny stamp here keeps startup fast while allowing same-version QA builds
    // to refresh corrected service code.
    let content_stamp_path = services_dir.join("bundle-stamp.txt");
    if let Ok(content_stamp) = std::fs::read_to_string(&content_stamp_path) {
        let content_stamp = content_stamp.trim();
        if !content_stamp.is_empty() {
            return Ok(content_stamp.to_string());
        }
    }

    // Compatibility fallback for older development resource trees.
    Ok(env!("CARGO_PKG_VERSION").to_string())
}

fn remove_path(path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }

    if path.is_dir() {
        std::fs::remove_dir_all(path)
            .map_err(|e| format!("Cannot remove directory {}: {}", path.display(), e))?;
    } else {
        std::fs::remove_file(path)
            .map_err(|e| format!("Cannot remove file {}: {}", path.display(), e))?;
    }

    Ok(())
}

fn clear_dir_except(dir: &Path, preserve_names: &[&str]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Cannot create {}: {}", dir.display(), e))?;

    for entry in read_dir_sorted(dir)? {
        let name = entry
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();

        if preserve_names.iter().any(|preserve| *preserve == name) {
            continue;
        }

        remove_path(&entry)?;
    }

    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("Cannot create {}: {}", dst.display(), e))?;

    for entry in read_dir_sorted(src)? {
        let name = entry.file_name().unwrap_or_default().to_os_string();
        let dst_entry = dst.join(name);

        if entry.is_dir() {
            copy_dir_recursive(&entry, &dst_entry)?;
        } else if entry.is_file() {
            if let Some(parent) = dst_entry.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
            }
            std::fs::copy(&entry, &dst_entry).map_err(|e| {
                format!(
                    "Cannot copy {} to {}: {}",
                    entry.display(),
                    dst_entry.display(),
                    e
                )
            })?;
        }
    }

    Ok(())
}

fn sync_bundled_services_to_runtime(bundle_root: &Path, runtime_root: &Path) -> Result<(), String> {
    // `native` holds a native service's downloaded runtime, the counterpart
    // of a Python service's `env`.
    const PRESERVED_RUNTIME_NAMES: &[&str] = &[
        "env",
        ".venv",
        native_runtime::NATIVE_DIR,
        "checkpoints",
        ".cache",
        "gradio_outputs",
        "riffs",
    ];

    let bundle_services = bundle_root.join("services");
    let runtime_services = runtime_services_dir(runtime_root);
    let stamp_path = runtime_root.join(".services_bundle_stamp");
    let desired_stamp = compute_bundle_sync_stamp(bundle_root)?;
    let current_stamp = std::fs::read_to_string(&stamp_path).ok();

    // Once cleanup begins, future bundles must not recreate retired Python
    // code or clear native/custom assets, including after interrupted cleanup.
    // Before cleanup, retain Python resource refresh for optional legacy training.
    let retired = retired_for_sync(runtime_root);
    // Earlier native profiles may have retired their environment before code
    // ownership was recorded. Seeding metadata never recopies code.
    record_code_ownership(bundle_root, runtime_root, true, |id| retired.contains(id));

    if current_stamp.as_deref() == Some(desired_stamp.as_str())
        && runtime_services
            .join("manifests")
            .join("services.json")
            .exists()
    {
        record_code_ownership(bundle_root, runtime_root, true, |id| !retired.contains(id));
        log::info!("Runtime services already match bundled resources");
        return Ok(());
    }

    log::info!(
        "Refreshing runtime services at {} from bundled resources {}",
        runtime_services.display(),
        bundle_services.display()
    );

    std::fs::create_dir_all(runtime_root).map_err(|e| {
        format!(
            "Cannot create runtime root {}: {}",
            runtime_root.display(),
            e
        )
    })?;
    std::fs::create_dir_all(&runtime_services).map_err(|e| {
        format!(
            "Cannot create runtime services dir {}: {}",
            runtime_services.display(),
            e
        )
    })?;

    let bundle_entries = read_dir_sorted(&bundle_services)?;
    let bundle_names: std::collections::HashSet<String> = bundle_entries
        .iter()
        .filter_map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().to_string())
        })
        .collect();

    let native_bundles = &manifest::bundled().native_bundles;
    for existing in read_dir_sorted(&runtime_services)? {
        let name = existing
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        // Downloaded standalone and shared runtimes can have no bundled source.
        if !bundle_names.contains(&name)
            && !retired.contains(&name)
            && !native_bundles.contains_key(&name)
            && !existing.join(native_runtime::NATIVE_DIR).is_dir()
        {
            remove_path(&existing)?;
        }
    }

    for src in bundle_entries {
        let name = src.file_name().unwrap_or_default().to_os_string();
        if retired.contains(name.to_string_lossy().as_ref()) {
            log::info!(
                "Preserving retired {} native service folder without copying Python resources",
                name.to_string_lossy()
            );
            continue;
        }
        let dst = runtime_services.join(name);

        if src.is_dir() {
            let preserve = if src.file_name().unwrap_or_default() == "manifests" {
                &[][..]
            } else {
                PRESERVED_RUNTIME_NAMES
            };
            clear_dir_except(&dst, preserve)?;
            copy_dir_recursive(&src, &dst)?;
        } else if src.is_file() {
            std::fs::copy(&src, &dst).map_err(|e| {
                format!("Cannot copy {} to {}: {}", src.display(), dst.display(), e)
            })?;
        }
    }

    record_code_ownership(bundle_root, runtime_root, false, |id| !retired.contains(id));

    std::fs::write(&stamp_path, desired_stamp)
        .map_err(|e| format!("Cannot write {}: {}", stamp_path.display(), e))?;

    Ok(())
}

/// The migrating services whose folders are past the point where a bundle may
/// refresh them. This runs during the sync that refreshes every service, so no
/// service's own state may abort it. An unreadable or invalid selection means
/// a migration was at least started; preserve the folder and let the service
/// report the problem itself (ServiceManager keeps it as a start blocker).
fn retired_for_sync(runtime_root: &Path) -> std::collections::HashSet<String> {
    let mut retired = std::collections::HashSet::new();
    for service in &manifest::bundled().services {
        let Some(target) = migration::Target::of(service) else { continue };
        let started = match migration::read(runtime_root, target.def, |selection| {
            migration::check_for(service, selection)
        }) {
            Ok(selection) => selection.is_some_and(|selection| selection.cleanup_started()),
            Err(error) => {
                let message = format!(
                    "Preserving the {} service folder: cannot read its native selection: {error}",
                    target.label()
                );
                log::warn!("{message}");
                append_startup_diagnostic(&message);
                true
            }
        };
        if started {
            retired.insert(service.id.clone());
        }
    }
    retired
}

/// Record which bundled Python files each migrating service `include`s owns.
/// Best effort for the same reason. Ownership only ever admits files for
/// cleanup, so a stale or missing inventory makes cleanup keep more, not less.
fn record_code_ownership(
    bundle_root: &Path,
    runtime_root: &Path,
    only_if_missing: bool,
    include: impl Fn(&str) -> bool,
) {
    for service in &manifest::bundled().services {
        let Some(target) = migration::Target::of(service) else { continue };
        if !include(&service.id) {
            continue;
        }
        if let Err(error) =
            migration_code::record_bundle(target, bundle_root, runtime_root, only_if_missing)
        {
            let message = format!("Cannot record {} Python code ownership: {error}", target.label());
            log::warn!("{message}");
            append_startup_diagnostic(&message);
        }
    }
}

/// Read the HF token from our stored file, falling back to system env.
fn read_hf_token() -> Option<String> {
    // Try the active runtime root first, then the legacy AppData root so
    // upgrades and storage moves do not strand an already-saved token.
    for path in [hf_token_path(), legacy_hf_token_path()] {
        if let Ok(token) = std::fs::read_to_string(&path) {
            let trimmed = token.trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    // Fall back to system environment variables
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|t| !t.is_empty())
        .or_else(|| {
            std::env::var("HUGGING_FACE_HUB_TOKEN")
                .ok()
                .filter(|t| !t.is_empty())
        })
}

fn read_app_settings() -> AppSettings {
    for path in [app_settings_path(), legacy_app_settings_path()] {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            let mut settings = serde_json::from_str::<AppSettings>(&raw).unwrap_or_default();
            settings.yuey_generation.migrate();
            return settings;
        }
    }

    AppSettings::default()
}

fn save_app_settings_file(settings: &AppSettings) -> Result<(), String> {
    let path = app_settings_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create config dir: {}", e))?;
    }

    let json = serde_json::to_string_pretty(settings)
        .map_err(|e| format!("Cannot serialize app settings: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save app settings: {}", e))?;
    Ok(())
}

fn clean_setting_value(value: String) -> String {
    value.trim().to_string()
}

// Values outside what the server accepts are not saved: an unknown method
// keeps the current one and the ceiling is held to its range. The panel checks
// both first and says so, so this only guards a hand-edited settings file.
fn merge_yuey_generation_settings(
    current: &mut YueyGenerationSettings,
    patch: YueyGenerationSettingsPatch,
) {
    if let Some(method) = patch.instrumental_method {
        let method = method.trim().to_ascii_lowercase();
        if method == "transfer" || method == "rest" {
            current.instrumental_method = method;
        }
    }
    if let Some(adapter) = patch.instrumental_adapter {
        current.instrumental_adapter = adapter;
    }
    if let Some(seconds) = patch.natural_max_seconds {
        current.natural_max_seconds =
            seconds.clamp(*YUEY_NATURAL_MAX_SECONDS.start(), *YUEY_NATURAL_MAX_SECONDS.end());
    }
    if let Some(name) = patch.semantic_tokenizer {
        if name == yuey_tokenizer::DEFAULT || name == yuey_tokenizer::WANNABE {
            current.semantic_tokenizer = name;
        }
    }
    if let Some(splice) = patch.splice_source {
        current.splice_source = splice;
    }
}

// The panel checks the range first and says so, so clamping only guards a
// hand-edited settings file.
fn merge_darius_generation_settings(
    current: &mut DariusGenerationSettings,
    patch: DariusGenerationSettingsPatch,
) {
    if let Some(seconds) = patch.max_seconds {
        current.max_seconds = seconds.clamp(*DARIUS_MAX_SECONDS.start(), *DARIUS_MAX_SECONDS.end());
    }
}

fn merge_sa3_loudness_settings(current: &mut Sa3LoudnessSettings, patch: Sa3LoudnessSettingsPatch) {
    if let Some(value) = patch.peak_normalize_db {
        current.peak_normalize_db = clean_setting_value(value);
    }
    if let Some(value) = patch.limiter_ceiling_db {
        current.limiter_ceiling_db = clean_setting_value(value);
    }
    if let Some(value) = patch.latent_rescale {
        current.latent_rescale = clean_setting_value(value);
    }
    if let Some(value) = patch.latent_shift {
        current.latent_shift = clean_setting_value(value);
    }
    if let Some(value) = patch.latent_target_std {
        current.latent_target_std = clean_setting_value(value);
    }
    if let Some(value) = patch.continuation_tail_pad {
        current.continuation_tail_pad = clean_setting_value(value);
    }
    if let Some(value) = patch.continuation_splice_source {
        current.continuation_splice_source = value;
    }
    if let Some(value) = patch.continuation_splice_xfade {
        current.continuation_splice_xfade = clean_setting_value(value);
    }
    if let Some(value) = patch.continuation_splice_gain_match {
        current.continuation_splice_gain_match = value;
    }
    if let Some(value) = patch.continuation_mask_overlap {
        current.continuation_mask_overlap = clean_setting_value(value);
    }
}

fn merge_app_settings(patch: AppSettingsPatch) -> AppSettings {
    let mut current = read_app_settings();

    if let Some(melodyflow_use_flash_attn) = patch.melodyflow_use_flash_attn {
        current.melodyflow_use_flash_attn = melodyflow_use_flash_attn;
    }

    if let Some(gary_use_fp16) = patch.gary_use_fp16 {
        current.gary_use_fp16 = gary_use_fp16;
    }

    if let Some(carey_use_xl_models) = patch.carey_use_xl_models {
        current.carey_use_xl_models = carey_use_xl_models;
    }

    if let Some(carey_use_scrag_vae) = patch.carey_use_scrag_vae {
        current.carey_use_scrag_vae = carey_use_scrag_vae;
    }

    if let Some(sa3_use_decoder_lora) = patch.sa3_use_decoder_lora {
        current.sa3_use_decoder_lora = sa3_use_decoder_lora;
    }

    if let Some(sa3_loudness) = patch.sa3_loudness {
        merge_sa3_loudness_settings(&mut current.sa3_loudness, sa3_loudness);
    }

    if let Some(native_backends) = patch.native_backends {
        for (service_id, backend) in native_backends {
            let key = native_backend_key(&service_id);
            let backend = backend.trim().to_ascii_lowercase();
            if backend.is_empty() || backend == "auto" {
                current.native_backends.remove(&key);
            } else {
                current.native_backends.insert(key, backend);
            }
        }
    }

    if let Some(yuey_encoding) = patch.yuey_encoding {
        current.yuey_encoding = yuey_encoding.trim().to_ascii_uppercase();
    }

    if let Some(yuey_generation) = patch.yuey_generation {
        merge_yuey_generation_settings(&mut current.yuey_generation, yuey_generation);
    }

    if let Some(darius_generation) = patch.darius_generation {
        merge_darius_generation_settings(&mut current.darius_generation, darius_generation);
    }
    if let Some(settings) = patch.acemusic_generation {
        current.acemusic_generation = AceMusicGenerationSettings::new(settings.natural_max_seconds);
    }

    if let Some(close_action_on_x) = patch.close_action_on_x {
        current.close_action_on_x = close_action_on_x;
    }

    if let Some(auto_check_updates) = patch.auto_check_updates {
        current.auto_check_updates = auto_check_updates;
    }

    if let Some(skipped_update_version) = patch.skipped_update_version {
        current.skipped_update_version = skipped_update_version
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
    }

    current
}

fn lora_name_availability<I>(raw: &str, occupied_names: I) -> Result<LoraNameAvailability, String>
where
    I: IntoIterator,
    I::Item: AsRef<str>,
{
    let normalized_name = sanitize_lora_name(raw)
        .ok_or_else(|| "LoRA name must use lowercase letters, numbers, '-' or '_'".to_string())?;
    let occupied = occupied_names
        .into_iter()
        .map(|name| name.as_ref().to_ascii_lowercase())
        .collect::<std::collections::HashSet<_>>();

    if !occupied.contains(&normalized_name) {
        return Ok(LoraNameAvailability {
            available_name: normalized_name.clone(),
            normalized_name,
            available: true,
        });
    }

    for suffix in 1_u32.. {
        let candidate = format!("{}-{}", normalized_name, suffix);
        if !occupied.contains(&candidate) {
            return Ok(LoraNameAvailability {
                normalized_name,
                available_name: candidate,
                available: false,
            });
        }
    }

    unreachable!("u32 suffix space exhausted")
}

fn require_available_lora_name(availability: &LoraNameAvailability) -> Result<(), String> {
    if availability.available {
        Ok(())
    } else {
        Err(format!(
            "LoRA name '{}' is already registered. Try '{}'.",
            availability.normalized_name, availability.available_name
        ))
    }
}

#[cfg(test)]
mod lora_name_availability_tests {
    use super::{lora_name_availability, require_available_lora_name};

    #[test]
    fn normalizes_an_available_name() {
        let result = lora_name_availability("  New-Style  ", ["existing"]).unwrap();
        assert!(result.available);
        assert_eq!(result.normalized_name, "new-style");
        assert_eq!(result.available_name, "new-style");
    }

    #[test]
    fn advances_past_existing_suffixes() {
        let result = lora_name_availability("test", ["test", "test-1", "test-2"]).unwrap();
        assert!(!result.available);
        assert_eq!(result.available_name, "test-3");
        assert_eq!(
            require_available_lora_name(&result).unwrap_err(),
            "LoRA name 'test' is already registered. Try 'test-3'."
        );
    }
}

fn sanitize_backend_list(values: Vec<String>) -> Vec<String> {
    let mut cleaned = Vec::new();
    for value in values {
        let text = value.trim().to_lowercase();
        if matches!(text.as_str(), "base" | "turbo") && !cleaned.contains(&text) {
            cleaned.push(text);
        }
    }
    if cleaned.is_empty() {
        default_lora_backends()
    } else {
        cleaned
    }
}

fn normalize_lora_model_family(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "xl" => "xl".to_string(),
        _ => "standard".to_string(),
    }
}

fn infer_lora_model_family_from_path(path: &Path) -> String {
    let text = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    if text.contains("xl") {
        "xl".to_string()
    } else {
        "standard".to_string()
    }
}

fn looks_like_lora_checkpoint_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join("adapter_config.json").exists()
        || dir.join("adapter_model.safetensors").exists()
        || dir.join("pytorch_lora_weights.safetensors").exists()
    {
        return true;
    }
    match std::fs::read_dir(dir) {
        Ok(entries) => entries.flatten().any(|entry| {
            entry
                .path()
                .extension()
                .map(|ext| ext.to_string_lossy().eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false)
        }),
        Err(_) => false,
    }
}

fn count_caption_sidecars(dir: &Path) -> usize {
    if !dir.is_dir() {
        return 0;
    }
    match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .flatten()
            .filter(|entry| entry.path().is_file())
            .filter(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                let is_txt = entry
                    .path()
                    .extension()
                    .map(|ext| ext.to_string_lossy().eq_ignore_ascii_case("txt"))
                    .unwrap_or(false);
                is_txt && !name.contains(".v4bak") && !name.ends_with(".v4bak")
            })
            .count(),
        Err(_) => 0,
    }
}

fn save_sa3_dataset_sidecar_updates(
    dataset_path: &str,
    sidecars: Vec<Sa3DatasetSidecarUpdate>,
) -> Result<Sa3DatasetSidecarSaveResult, String> {
    let root = canonical_sa3_dataset_root(dataset_path)?;
    let mut saved = 0;
    let mut removed = 0;

    for sidecar in sidecars {
        let requested_audio = PathBuf::from(sidecar.audio_path.trim());
        let audio_path =
            resolve_dataset_audio_entry(&root, &requested_audio, is_sa3_dataset_audio_file)?;
        let sidecar_path = audio_path.with_extension("txt");
        check_writable_sidecar(&sidecar_path)
            .map_err(|e| format!("Cannot update {}: {}", sidecar_path.display(), e))?;
        let content = sidecar.content.trim();
        if content.is_empty() {
            if sidecar_path.is_file() {
                std::fs::remove_file(&sidecar_path)
                    .map_err(|e| format!("Cannot remove {}: {}", sidecar_path.display(), e))?;
                removed += 1;
            }
            continue;
        }

        std::fs::write(&sidecar_path, format!("{}\n", content))
            .map_err(|e| format!("Cannot save {}: {}", sidecar_path.display(), e))?;
        saved += 1;
    }

    Ok(Sa3DatasetSidecarSaveResult {
        saved,
        removed,
        entries: read_sa3_dataset_sidecars(dataset_path)?,
    })
}

fn carey_ace_fields_are_empty(fields: &CareyAceSidecarFields) -> bool {
    fields.caption.trim().is_empty()
        && fields.genre.trim().is_empty()
        && fields.bpm.trim().is_empty()
        && fields.keyscale.trim().is_empty()
        && fields.timesignature.trim().is_empty()
        && fields.language.trim().is_empty()
        && fields.custom_tag.trim().is_empty()
        && fields.lyrics.trim().is_empty()
        && !fields.is_instrumental
}

fn save_carey_ace_dataset_sidecar_updates(
    dataset_path: &str,
    sidecars: Vec<CareyAceDatasetSidecarUpdate>,
) -> Result<CareyAceDatasetSidecarSaveResult, String> {
    let root = canonical_carey_ace_dataset_root(dataset_path)?;
    let mut saved = 0;
    let mut removed = 0;

    for sidecar in sidecars {
        let requested_audio = PathBuf::from(sidecar.audio_path.trim());
        let audio_path =
            resolve_dataset_audio_entry(&root, &requested_audio, is_carey_ace_dataset_audio_file)?;
        let sidecar_path = audio_path.with_extension("txt");
        check_writable_sidecar(&sidecar_path)
            .map_err(|e| format!("Cannot update {}: {}", sidecar_path.display(), e))?;
        if carey_ace_fields_are_empty(&sidecar.fields) {
            if sidecar_path.is_file() {
                std::fs::remove_file(&sidecar_path)
                    .map_err(|e| format!("Cannot remove {}: {}", sidecar_path.display(), e))?;
                removed += 1;
            }
            continue;
        }

        std::fs::write(&sidecar_path, render_carey_ace_sidecar(&sidecar.fields))
            .map_err(|e| format!("Cannot save {}: {}", sidecar_path.display(), e))?;
        saved += 1;
    }

    Ok(CareyAceDatasetSidecarSaveResult {
        saved,
        removed,
        entries: read_carey_ace_dataset_sidecars(dataset_path)?,
    })
}

fn carey_training_checkpoints_in(output_dir: &Path) -> Vec<CareyTrainingCheckpoint> {
    let mut epoch_checkpoints = Vec::new();
    let checkpoint_root = output_dir.join("checkpoints");
    if let Ok(paths) = std::fs::read_dir(&checkpoint_root) {
        for path in paths.flatten().map(|entry| entry.path()) {
            let Some(epoch) = path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("epoch_"))
                .and_then(|epoch| epoch.parse::<u32>().ok())
            else {
                continue;
            };
            if looks_like_lora_checkpoint_dir(&path) {
                epoch_checkpoints.push((epoch, path));
            }
        }
    }
    epoch_checkpoints.sort_by_key(|(epoch, _)| *epoch);

    let mut checkpoints = epoch_checkpoints
        .into_iter()
        .map(|(epoch, path)| CareyTrainingCheckpoint {
            id: format!("epoch-{}", epoch),
            label: format!("epoch {}", epoch),
            epoch: Some(epoch),
            path: path.to_string_lossy().to_string(),
        })
        .collect::<Vec<_>>();
    for (id, label) in [("best", "best moving average"), ("final", "final epoch")] {
        let path = output_dir.join(id);
        if looks_like_lora_checkpoint_dir(&path) {
            checkpoints.push(CareyTrainingCheckpoint {
                id: id.to_string(),
                label: label.to_string(),
                epoch: None,
                path: path.to_string_lossy().to_string(),
            });
        }
    }
    checkpoints
}

fn infer_carey_training_metadata(entry: &mut CareyLoraCatalogEntry, training_jobs_root: &Path) {
    if entry.training_job_id.is_some() || entry.path.is_empty() {
        return;
    }
    let Ok(jobs_root) = training_jobs_root.canonicalize() else {
        return;
    };
    let checkpoint_path = PathBuf::from(&entry.path);
    let Ok(checkpoint) = checkpoint_path.canonicalize() else {
        return;
    };
    let Ok(relative) = checkpoint.strip_prefix(&jobs_root) else {
        return;
    };
    let mut components = relative.components();
    let Some(job_id) = components.next().and_then(|part| part.as_os_str().to_str()) else {
        return;
    };
    if components.next().and_then(|part| part.as_os_str().to_str()) != Some("output") {
        return;
    }
    let output_dir = jobs_root.join(job_id).join("output");
    let checkpoints = carey_training_checkpoints_in(&output_dir);
    let selected = checkpoints.iter().find_map(|candidate| {
        PathBuf::from(&candidate.path)
            .canonicalize()
            .ok()
            .filter(|path| path == &checkpoint)
            .map(|_| candidate.id.clone())
    });
    if checkpoints.is_empty() || selected.is_none() {
        return;
    }

    entry.training_job_id = Some(job_id.to_string());
    entry.training_checkpoints = checkpoints;
    entry.selected_training_checkpoint = selected;
}

fn read_carey_lora_catalog_from(
    path: &Path,
) -> Result<BTreeMap<String, CareyLoraCatalogEntry>, String> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }

    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
    let mut parsed: BTreeMap<String, CareyLoraCatalogEntry> =
        serde_json::from_str(&raw).map_err(|e| format!("Invalid LoRA catalog JSON: {}", e))?;

    for entry in parsed.values_mut() {
        entry.path = entry.path.trim().to_string();
        entry.captions_path = entry
            .captions_path
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        entry.backends = sanitize_backend_list(std::mem::take(&mut entry.backends));
        entry.model_family = normalize_lora_model_family(&entry.model_family);
        entry.training_job_id = entry
            .training_job_id
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        entry.training_checkpoints.retain_mut(|checkpoint| {
            checkpoint.id = checkpoint.id.trim().to_string();
            checkpoint.label = checkpoint.label.trim().to_string();
            checkpoint.path = checkpoint.path.trim().to_string();
            !checkpoint.id.is_empty() && !checkpoint.path.is_empty()
        });
        entry.selected_training_checkpoint = entry
            .selected_training_checkpoint
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        if let Some(carey_root) = path.parent() {
            infer_carey_training_metadata(entry, &carey_root.join("training").join("jobs"));
        }
    }

    Ok(parsed)
}

fn read_carey_lora_catalog() -> Result<BTreeMap<String, CareyLoraCatalogEntry>, String> {
    read_carey_lora_catalog_from(&carey_lora_catalog_path())
}

fn save_carey_lora_catalog_to(
    path: &Path,
    catalog: &BTreeMap<String, CareyLoraCatalogEntry>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    gary4local_core::sa3_prompts::save_with_policy(path, catalog, true)
}

fn save_carey_lora_catalog(
    catalog: &BTreeMap<String, CareyLoraCatalogEntry>,
) -> Result<(), String> {
    save_carey_lora_catalog_to(&carey_lora_catalog_path(), catalog)
}

fn resolve_carey_captions_source(entry: &CareyLoraCatalogEntry) -> Option<PathBuf> {
    if let Some(captions_path) = entry
        .captions_path
        .as_ref()
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
    {
        return Some(captions_path);
    }

    let checkpoint_dir = PathBuf::from(&entry.path);
    if count_caption_sidecars(&checkpoint_dir) > 0 {
        return Some(checkpoint_dir);
    }

    None
}

fn load_carey_lora_metadata(
    checkpoint_dir: &Path,
    captions_dir: Option<&Path>,
    existing: Option<&CareyLoraCatalogEntry>,
) -> (f64, Vec<String>, String) {
    let mut candidates = vec![checkpoint_dir.join("metadata.json")];
    if let Some(captions_dir) = captions_dir {
        let candidate = captions_dir.join("metadata.json");
        if candidate != candidates[0] {
            candidates.push(candidate);
        }
    }

    for candidate in candidates {
        if !candidate.is_file() {
            continue;
        }

        let Ok(raw) = std::fs::read_to_string(&candidate) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };

        let scale = value
            .get("scale")
            .and_then(|value| value.as_f64())
            .unwrap_or_else(default_lora_scale);
        let backends = value
            .get("backends")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(|text| text.to_string()))
                    .collect::<Vec<_>>()
            })
            .map(sanitize_backend_list)
            .unwrap_or_else(default_lora_backends);
        // The adapter's own shapes win over a sidecar that disagrees with them.
        let model_family = gary4local_core::carey_adapter::detect_model_family(checkpoint_dir)
            .map(str::to_string)
            .or_else(|| {
                value
                    .get("model_family")
                    .or_else(|| value.get("family"))
                    .and_then(|value| value.as_str())
                    .map(normalize_lora_model_family)
            })
            .unwrap_or_else(|| infer_lora_model_family_from_path(checkpoint_dir));
        return (scale, backends, model_family);
    }

    if let Some(existing) = existing {
        return (
            existing.scale,
            sanitize_backend_list(existing.backends.clone()),
            normalize_lora_model_family(&existing.model_family),
        );
    }

    (
        default_lora_scale(),
        default_lora_backends(),
        infer_carey_lora_model_family(checkpoint_dir),
    )
}

/// The family an adapter folder was trained for: its shapes or a trainer's
/// sidecar, else a guess from the folder name.
fn infer_carey_lora_model_family(checkpoint_dir: &Path) -> String {
    gary4local_core::carey_adapter::detect_model_family(checkpoint_dir)
        .map(str::to_string)
        .unwrap_or_else(|| infer_lora_model_family_from_path(checkpoint_dir))
}

fn build_carey_lora_entries(
    catalog: &BTreeMap<String, CareyLoraCatalogEntry>,
) -> Vec<CareyLoraEntry> {
    catalog
        .iter()
        .map(|(name, entry)| {
            let checkpoint_path = PathBuf::from(&entry.path);
            let checkpoint_exists = looks_like_lora_checkpoint_dir(&checkpoint_path);
            let resolved_captions_path = resolve_carey_captions_source(entry);
            let caption_count = resolved_captions_path
                .as_ref()
                .map(|path| count_caption_sidecars(path))
                .unwrap_or(0);

            CareyLoraEntry {
                name: name.clone(),
                path: entry.path.clone(),
                captions_path: entry.captions_path.clone(),
                resolved_captions_path: resolved_captions_path
                    .as_ref()
                    .map(|path| path.to_string_lossy().to_string()),
                caption_count,
                scale: entry.scale,
                backends: sanitize_backend_list(entry.backends.clone()),
                model_family: normalize_lora_model_family(&entry.model_family),
                checkpoint_exists,
                registered: checkpoint_exists,
                training_job_id: entry.training_job_id.clone(),
                training_checkpoints: entry.training_checkpoints.clone(),
                selected_training_checkpoint: entry.selected_training_checkpoint.clone(),
            }
        })
        .collect()
}

fn write_carey_lora_registry(entries: &[CareyLoraEntry]) -> Result<(), String> {
    let path = carey_lora_registry_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut payload = BTreeMap::<String, serde_json::Value>::new();
    for entry in entries.iter().filter(|entry| entry.registered) {
        payload.insert(
            entry.name.clone(),
            serde_json::json!({
                "path": entry.path,
                "scale": entry.scale,
                "backends": entry.backends,
                "model_family": entry.model_family,
            }),
        );
    }

    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize LoRA registry: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))?;
    Ok(())
}

fn read_carey_caption_pools() -> HashMap<String, usize> {
    let path = carey_captions_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return HashMap::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return HashMap::new();
    };
    let Some(obj) = value.as_object() else {
        return HashMap::new();
    };

    let mut pools = HashMap::new();
    for (name, entries) in obj {
        let count = entries.as_array().map(|items| items.len()).unwrap_or(0);
        pools.insert(name.clone(), count);
    }
    pools
}

fn remove_carey_caption_pool(name: &str) -> Result<(), String> {
    let path = carey_captions_path();
    if !path.exists() {
        return Ok(());
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
    let mut payload: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("Invalid Carey captions JSON: {}", e))?;
    let Some(pools) = payload.as_object_mut() else {
        return Err("Invalid Carey captions JSON: expected an object".to_string());
    };
    if pools.remove(name).is_none() {
        return Ok(());
    }
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize Carey captions: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))
}

fn read_bundled_default_caption_pool(runtime_root: &Path) -> Vec<String> {
    let path = bundled_default_captions_path(runtime_root);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    value
        .get("default")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(|text| text.trim().to_string()))
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

fn ensure_default_carey_captions(runtime_root: &Path) -> Result<(), String> {
    let default_pool = read_bundled_default_caption_pool(runtime_root);
    if default_pool.is_empty() {
        return Ok(());
    }

    let path = carey_captions_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut payload = if path.exists() {
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
        serde_json::from_str::<serde_json::Value>(&raw).unwrap_or_else(|_| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };

    payload["default"] = serde_json::json!(default_pool);
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize default captions: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))?;

    Ok(())
}

fn merge_default_captions_into_file(runtime_root: &Path) -> Result<(), String> {
    ensure_default_carey_captions(runtime_root)
}

fn build_carey_lora_state(runtime_root: &Path) -> Result<CareyLoraState, String> {
    ensure_default_carey_captions(runtime_root)?;
    let catalog = read_carey_lora_catalog()?;
    let entries = build_carey_lora_entries(&catalog);
    write_carey_lora_registry(&entries)?;
    Ok(CareyLoraState {
        entries,
        pools: read_carey_caption_pools(),
        catalog_path: carey_lora_catalog_path().to_string_lossy().to_string(),
        registry_path: carey_lora_registry_path().to_string_lossy().to_string(),
        captions_path: carey_captions_path().to_string_lossy().to_string(),
    })
}

fn looks_like_sa3_lora_checkpoint(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .map(|ext| {
                let ext = ext.to_string_lossy().to_lowercase();
                ext == "ckpt" || ext == "safetensors"
            })
            .unwrap_or(false)
}

fn sa3_prompt_file_path(name: &str) -> PathBuf {
    sa3_prompts_dir().join(format!("{}.json", name))
}

fn read_sa3_lora_catalog_from(
    path: &Path,
) -> Result<BTreeMap<String, Sa3LoraCatalogEntry>, String> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }

    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
    let mut parsed: BTreeMap<String, Sa3LoraCatalogEntry> =
        serde_json::from_str(&raw).map_err(|e| format!("Invalid SA3 LoRA catalog JSON: {}", e))?;

    for entry in parsed.values_mut() {
        entry.path = entry.path.trim().to_string();
        entry.prompts_path = entry
            .prompts_path
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        if !entry.strength.is_finite() {
            entry.strength = default_lora_scale();
        }
        entry.training_job_id = entry
            .training_job_id
            .take()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        for checkpoint in &mut entry.training_checkpoints {
            checkpoint.path = checkpoint.path.trim().to_string();
        }
        entry
            .training_checkpoints
            .sort_by(|a, b| (a.step, a.epoch, &a.path).cmp(&(b.step, b.epoch, &b.path)));
        entry
            .training_checkpoints
            .dedup_by(|a, b| a.step == b.step && a.epoch == b.epoch && a.path == b.path);
    }

    Ok(parsed)
}

fn read_sa3_lora_catalog() -> Result<BTreeMap<String, Sa3LoraCatalogEntry>, String> {
    read_sa3_lora_catalog_from(&sa3_lora_catalog_path())
}

fn save_sa3_lora_catalog_to(
    path: &Path,
    catalog: &BTreeMap<String, Sa3LoraCatalogEntry>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    let json = serde_json::to_string_pretty(catalog)
        .map_err(|e| format!("Cannot serialize SA3 LoRA catalog: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))?;
    Ok(())
}

fn save_sa3_lora_catalog(catalog: &BTreeMap<String, Sa3LoraCatalogEntry>) -> Result<(), String> {
    save_sa3_lora_catalog_to(&sa3_lora_catalog_path(), catalog)
}

fn resolve_sa3_prompts_source(entry: &Sa3LoraCatalogEntry) -> Option<PathBuf> {
    if let Some(prompts_path) = entry
        .prompts_path
        .as_ref()
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
    {
        return Some(prompts_path);
    }

    let checkpoint_path = PathBuf::from(&entry.path);
    if let Some(parent) = checkpoint_path.parent() {
        if count_caption_sidecars(parent) > 0 {
            return Some(parent.to_path_buf());
        }
    }

    None
}

fn read_sa3_prompt_count(path: &Path) -> usize {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return 0;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return 0;
    };
    let Some(dice) = value.get("dice").and_then(|value| value.as_object()) else {
        return 0;
    };
    dice.values()
        .map(|value| value.as_array().map(|items| items.len()).unwrap_or(0))
        .sum()
}

fn read_sa3_prompt_pools() -> HashMap<String, usize> {
    let mut pools = HashMap::new();
    let dir = sa3_prompts_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return pools;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || !path
                .extension()
                .map(|ext| ext.to_string_lossy().eq_ignore_ascii_case("json"))
                .unwrap_or(false)
        {
            continue;
        }
        let stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        pools.insert(stem, read_sa3_prompt_count(&path));
    }
    pools
}

fn build_sa3_lora_entries(catalog: &BTreeMap<String, Sa3LoraCatalogEntry>) -> Vec<Sa3LoraEntry> {
    catalog
        .iter()
        .map(|(name, entry)| {
            let checkpoint_path = PathBuf::from(&entry.path);
            let checkpoint_exists = looks_like_sa3_lora_checkpoint(&checkpoint_path);
            let training_checkpoints = entry
                .training_checkpoints
                .iter()
                .filter(|checkpoint| {
                    looks_like_sa3_lora_checkpoint(&PathBuf::from(&checkpoint.path))
                })
                .cloned()
                .collect::<Vec<_>>();
            let selected_training_step = entry.selected_training_step.filter(|step| {
                training_checkpoints
                    .iter()
                    .any(|checkpoint| checkpoint.step == *step)
            });
            let resolved_prompts_path = resolve_sa3_prompts_source(entry);
            let caption_count = resolved_prompts_path
                .as_ref()
                .map(|path| count_caption_sidecars(path))
                .unwrap_or(0);
            let prompt_file = sa3_prompt_file_path(name);
            let prompt_file_exists = prompt_file.is_file();
            let prompt_count = read_sa3_prompt_count(&prompt_file);

            Sa3LoraEntry {
                name: name.clone(),
                path: entry.path.clone(),
                prompts_path: entry.prompts_path.clone(),
                resolved_prompts_path: resolved_prompts_path
                    .as_ref()
                    .map(|path| path.to_string_lossy().to_string()),
                prompt_file_path: prompt_file.to_string_lossy().to_string(),
                prompt_file_exists,
                prompt_count,
                caption_count,
                strength: entry.strength,
                checkpoint_exists,
                registered: checkpoint_exists,
                training_job_id: entry.training_job_id.clone(),
                training_checkpoints,
                selected_training_step,
            }
        })
        .collect()
}

fn write_sa3_lora_registry(entries: &[Sa3LoraEntry]) -> Result<(), String> {
    let path = sa3_lora_registry_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut payload = BTreeMap::<String, serde_json::Value>::new();
    for entry in entries.iter().filter(|entry| entry.registered) {
        payload.insert(
            entry.name.clone(),
            serde_json::json!({
                "path": entry.path,
                "strength": entry.strength,
            }),
        );
    }

    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize SA3 LoRA registry: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))?;
    Ok(())
}

fn ensure_default_sa3_prompts(runtime_root: &Path) -> Result<(), String> {
    let source = bundled_sa3_default_prompts_path(runtime_root);
    if !source.is_file() {
        return Ok(());
    }

    let dest = sa3_prompts_dir().join("defaults.json");
    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    std::fs::copy(&source, &dest).map_err(|e| {
        format!(
            "Cannot copy {} to {}: {}",
            source.display(),
            dest.display(),
            e
        )
    })?;
    Ok(())
}

/// Regenerate the on-disk LoRA registry from the catalog.
///
/// The trainer only writes the *catalog*; the registry is what gary4juce reads.
/// Until this was called on training completion, a freshly trained LoRA stayed
/// invisible to gary4juce until the user happened to open the "add LoRAs" modal
/// (which calls build_sa3_lora_state, and that is what actually rewrote the
/// registry). Deliberately lighter than build_sa3_lora_state: no runtime_root and
/// no prompt-defaults work, so it is safe to call from a background task.
fn refresh_sa3_lora_registry() -> Result<(), String> {
    let catalog = read_sa3_lora_catalog()?;
    let entries = build_sa3_lora_entries(&catalog);
    write_sa3_lora_registry(&entries)
}

fn build_sa3_lora_state(runtime_root: &Path) -> Result<Sa3LoraState, String> {
    ensure_default_sa3_prompts(runtime_root)?;
    let catalog = read_sa3_lora_catalog()?;
    let entries = build_sa3_lora_entries(&catalog);
    write_sa3_lora_registry(&entries)?;
    Ok(Sa3LoraState {
        entries,
        pools: read_sa3_prompt_pools(),
        catalog_path: sa3_lora_catalog_path().to_string_lossy().to_string(),
        registry_path: sa3_lora_registry_path().to_string_lossy().to_string(),
        prompts_dir: sa3_prompts_dir().to_string_lossy().to_string(),
    })
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().to_string()
}

fn default_hf_cache_root() -> PathBuf {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache").join("huggingface")
}

fn known_legacy_hf_repos() -> &'static [&'static str] {
    &[
        "thepatch/vanya_ai_dnb_0.1",
        "thepatch/gary_orchestra_2",
        "thepatch/keygen-gary-v2-small-8",
        "thepatch/keygen-gary-v2-small-12",
        "thepatch/bleeps-medium",
        "thepatch/keygen-gary-medium-12",
        "thepatch/hoenn_lofi",
        "thepatch/bleeps-large-6",
        "thepatch/bleeps-large-8",
        "thepatch/bleeps-large-10",
        "thepatch/bleeps-large-14",
        "thepatch/bleeps-large-20",
        "thepatch/keygen-gary-v2-large-12",
        "thepatch/keygen-gary-v2-large-16",
        model_manager::MELODYFLOW_MODEL_ID,
        model_manager::SA3_DECODER_LORA_MODEL_ID,
        "stabilityai/stable-audio-open-small",
        "stabilityai/stable-audio-3-medium",
        "stabilityai/stable-audio-3-medium-base",
    ]
}

fn legacy_hf_cache_folder(hf_root: &Path, repo: &str) -> PathBuf {
    hf_root
        .join("hub")
        .join(format!("models--{}", repo.replace('/', "--")))
}

fn path_size(path: &Path) -> u64 {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return 0;
    };

    if metadata.is_file() {
        return metadata.len();
    }
    if !metadata.is_dir() {
        return 0;
    }

    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| path_size(&entry.path()))
        .sum()
}

fn add_cleanup_item(
    items: &mut Vec<LegacyStorageCleanupItem>,
    active_root: &Path,
    id: String,
    label: String,
    path: PathBuf,
) {
    if !path.exists() {
        return;
    }
    if path_is_inside(&path, active_root) || path_is_inside(active_root, &path) {
        return;
    }

    items.push(LegacyStorageCleanupItem {
        id,
        label,
        bytes: path_size(&path),
        path: display_path(&path),
    });
}

fn build_legacy_cleanup_items(
    active_root: &Path,
    legacy_root: &Path,
    default_hf_root: &Path,
) -> Vec<LegacyStorageCleanupItem> {
    let mut items = Vec::new();
    if storage::paths_equivalent(active_root, legacy_root) {
        return items;
    }

    for service_id in [
        "gary",
        "melodyflow",
        "stable-audio",
        "sa3",
        "carey",
        "foundation",
    ] {
        let service_dir = legacy_root.join("services").join(service_id);
        add_cleanup_item(
            &mut items,
            active_root,
            format!("{service_id}-env"),
            format!("{service_id} Python environment"),
            service_dir.join("env"),
        );
        add_cleanup_item(
            &mut items,
            active_root,
            format!("{service_id}-venv"),
            format!("{service_id} virtual environment"),
            service_dir.join(".venv"),
        );
        add_cleanup_item(
            &mut items,
            active_root,
            format!("{service_id}-cache"),
            format!("{service_id} service cache"),
            service_dir.join(".cache"),
        );
    }

    add_cleanup_item(
        &mut items,
        active_root,
        "legacy-cache".to_string(),
        "legacy runtime cache".to_string(),
        legacy_root.join("cache"),
    );
    add_cleanup_item(
        &mut items,
        active_root,
        "legacy-python".to_string(),
        "legacy managed Python installs".to_string(),
        legacy_root.join("python"),
    );
    if !storage_transfer::contains_native_models(legacy_root) {
        add_cleanup_item(
            &mut items,
            active_root,
            "legacy-models".to_string(),
            "legacy runtime models".to_string(),
            legacy_root.join("models"),
        );
    }
    add_cleanup_item(
        &mut items,
        active_root,
        "carey-checkpoints".to_string(),
        "legacy Carey model checkpoints".to_string(),
        legacy_root
            .join("services")
            .join("carey")
            .join("checkpoints"),
    );

    for repo in known_legacy_hf_repos() {
        add_cleanup_item(
            &mut items,
            active_root,
            format!("hf-{}", repo.replace('/', "-").replace('.', "-")),
            format!("Hugging Face cache: {repo}"),
            legacy_hf_cache_folder(default_hf_root, repo),
        );
    }

    items
}

#[cfg(test)]
mod legacy_hf_storage_tests {
    use super::{build_legacy_cleanup_items, known_legacy_hf_repos, legacy_hf_cache_folder};
    use crate::model_manager::SA3_DECODER_LORA_MODEL_ID;
    use std::path::Path;

    #[test]
    fn decoder_lora_is_owned_by_legacy_hugging_face_cleanup() {
        assert!(known_legacy_hf_repos().contains(&SA3_DECODER_LORA_MODEL_ID));
        assert_eq!(
            legacy_hf_cache_folder(
                Path::new("C:\\Users\\gary\\.cache\\huggingface"),
                SA3_DECODER_LORA_MODEL_ID,
            ),
            Path::new("C:\\Users\\gary\\.cache\\huggingface")
                .join("hub")
                .join("models--thepatch--same-l-decoder-lora")
        );
    }

    #[test]
    fn moved_storage_inventory_finds_a_legacy_decoder_snapshot() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary4local-legacy-decoder-cleanup-{}-{unique}",
            std::process::id()
        ));
        let active_root = root.join("custom-runtime");
        let legacy_root = root.join("legacy-runtime");
        let hf_root = root.join("user-cache").join("huggingface");
        let checkpoint = legacy_hf_cache_folder(&hf_root, SA3_DECODER_LORA_MODEL_ID)
            .join("snapshots")
            .join("commit")
            .join("squeakfix_v3.safetensors");
        std::fs::create_dir_all(checkpoint.parent().unwrap()).unwrap();
        std::fs::write(&checkpoint, b"decoder").unwrap();

        let items = build_legacy_cleanup_items(&active_root, &legacy_root, &hf_root);
        let decoder = items
            .iter()
            .find(|item| item.label.contains(SA3_DECODER_LORA_MODEL_ID))
            .expect("decoder LoRA cache should be offered for legacy cleanup");
        assert!(decoder
            .path
            .ends_with("models--thepatch--same-l-decoder-lora"));
        assert_eq!(decoder.bytes, 7);

        std::fs::remove_dir_all(root).unwrap();
    }
}

fn path_prefix_key(path: &Path) -> String {
    let normalized = if cfg!(windows) {
        path.to_string_lossy()
            .replace('/', "\\")
            .to_ascii_lowercase()
    } else {
        path.to_string_lossy().replace('\\', "/")
    };
    normalized
        .trim_end_matches(|ch| ch == '\\' || ch == '/')
        .to_string()
}

fn path_is_inside(path: &Path, root: &Path) -> bool {
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let path_key = path_prefix_key(&path);
    let root_key = path_prefix_key(&root);
    let separator = if cfg!(windows) { "\\" } else { "/" };

    path_key == root_key || path_key.starts_with(&format!("{root_key}{separator}"))
}

fn safe_lora_storage_name(name: &str) -> String {
    if let Some(sanitized) = sanitize_lora_name(name) {
        return sanitized;
    }

    let mut cleaned = String::new();
    for ch in name.trim().to_lowercase().chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-' {
            cleaned.push(ch);
        } else if !cleaned.ends_with('-') {
            cleaned.push('-');
        }
    }

    let cleaned = cleaned.trim_matches('-').to_string();
    if cleaned.is_empty() {
        "lora".to_string()
    } else {
        cleaned
    }
}

fn unique_destination_path(path: &Path) -> PathBuf {
    if !path.exists() {
        return path.to_path_buf();
    }

    let parent = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let extension = path
        .extension()
        .map(|ext| ext.to_string_lossy().to_string())
        .filter(|ext| !ext.is_empty());

    for index in 2.. {
        let file_name = match &extension {
            Some(extension) => format!("{stem}-{index}.{extension}"),
            None => format!("{stem}-{index}"),
        };
        let candidate = parent.join(file_name);
        if !candidate.exists() {
            return candidate;
        }
    }

    path.to_path_buf()
}

fn copy_file_checked(source: &Path, target: &Path) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("{} has no parent folder", target.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;

    let source_len = std::fs::metadata(source)
        .map_err(|e| format!("Cannot inspect {}: {}", source.display(), e))?
        .len();
    let copied = std::fs::copy(source, target).map_err(|e| {
        format!(
            "Cannot copy {} to {}: {}",
            source.display(),
            target.display(),
            e
        )
    })?;
    if copied != source_len {
        let _ = std::fs::remove_file(target);
        return Err(format!(
            "Copy from {} to {} was incomplete: copied {copied} of {source_len} bytes",
            source.display(),
            target.display()
        ));
    }

    Ok(())
}

fn copy_legacy_file_if_missing(source: &Path, target: &Path) -> Result<(), String> {
    if !source.is_file() || target.exists() {
        return Ok(());
    }
    copy_file_checked(source, target)
}

fn migrate_optional_source_dir(
    raw_path: &Option<String>,
    legacy_root: &Path,
    target_base: &Path,
) -> Result<Option<String>, String> {
    let Some(raw_path) = raw_path else {
        return Ok(None);
    };

    let source = PathBuf::from(raw_path);
    if !source.is_dir() || !path_is_inside(&source, legacy_root) {
        return Ok(Some(raw_path.clone()));
    }

    let target = unique_destination_path(target_base);
    copy_dir_recursive(&source, &target)?;
    Ok(Some(display_path(&target)))
}

fn merge_json_object_file_preserve_target(source: &Path, target: &Path) -> Result<(), String> {
    if !source.is_file() {
        return Ok(());
    }
    if !target.is_file() {
        return copy_file_checked(source, target);
    }

    let source_raw = std::fs::read_to_string(source)
        .map_err(|e| format!("Cannot read {}: {}", source.display(), e))?;
    let target_raw = std::fs::read_to_string(target)
        .map_err(|e| format!("Cannot read {}: {}", target.display(), e))?;
    let source_json = serde_json::from_str::<serde_json::Value>(&source_raw)
        .map_err(|e| format!("Invalid JSON in {}: {}", source.display(), e))?;
    let mut target_json = serde_json::from_str::<serde_json::Value>(&target_raw)
        .map_err(|e| format!("Invalid JSON in {}: {}", target.display(), e))?;

    let (Some(source_object), Some(target_object)) =
        (source_json.as_object(), target_json.as_object_mut())
    else {
        return Ok(());
    };

    let mut changed = false;
    for (key, value) in source_object {
        if !target_object.contains_key(key) {
            target_object.insert(key.clone(), value.clone());
            changed = true;
        }
    }
    if !changed {
        return Ok(());
    }

    let json = serde_json::to_string_pretty(&target_json)
        .map_err(|e| format!("Cannot serialize {}: {}", target.display(), e))?;
    std::fs::write(target, json).map_err(|e| format!("Cannot save {}: {}", target.display(), e))
}

fn carey_lora_catalog_path_for(root: &Path) -> PathBuf {
    root.join("carey").join("lora_catalog.json")
}

fn sa3_lora_catalog_path_for(root: &Path) -> PathBuf {
    root.join("sa3").join("lora_catalog.json")
}

fn sa3_lora_target_for_root(target_root: &Path, name: &str, source: &Path) -> PathBuf {
    let safe_name = safe_lora_storage_name(name);
    let extension = source
        .extension()
        .map(|ext| ext.to_string_lossy().to_string())
        .filter(|ext| !ext.is_empty())
        .unwrap_or_else(|| "safetensors".to_string());
    unique_destination_path(
        &target_root
            .join("sa3")
            .join("loras")
            .join(format!("{safe_name}.{extension}")),
    )
}

fn carey_lora_target_for_root(target_root: &Path, name: &str) -> PathBuf {
    unique_destination_path(
        &target_root
            .join("carey")
            .join("loras")
            .join(safe_lora_storage_name(name)),
    )
}

fn active_sa3_catalog_entry_is_valid(entry: &Sa3LoraCatalogEntry) -> bool {
    looks_like_sa3_lora_checkpoint(&PathBuf::from(&entry.path))
}

fn active_carey_catalog_entry_is_valid(entry: &CareyLoraCatalogEntry) -> bool {
    looks_like_lora_checkpoint_dir(&PathBuf::from(&entry.path))
}

fn write_sa3_lora_registry_for_root(
    root: &Path,
    catalog: &BTreeMap<String, Sa3LoraCatalogEntry>,
) -> Result<(), String> {
    let path = root.join("sa3").join("lora_registry.json");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut payload = BTreeMap::<String, serde_json::Value>::new();
    for (name, entry) in catalog {
        if looks_like_sa3_lora_checkpoint(&PathBuf::from(&entry.path)) {
            payload.insert(
                name.clone(),
                serde_json::json!({
                    "path": entry.path,
                    "strength": entry.strength,
                }),
            );
        }
    }

    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize SA3 LoRA registry: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))
}

fn write_carey_lora_registry_for_root(
    root: &Path,
    catalog: &BTreeMap<String, CareyLoraCatalogEntry>,
) -> Result<(), String> {
    let path = root.join("carey").join("lora_registry.json");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut payload = BTreeMap::<String, serde_json::Value>::new();
    for (name, entry) in catalog {
        if looks_like_lora_checkpoint_dir(&PathBuf::from(&entry.path)) {
            payload.insert(
                name.clone(),
                serde_json::json!({
                    "path": entry.path,
                    "scale": entry.scale,
                    "backends": sanitize_backend_list(entry.backends.clone()),
                    "model_family": normalize_lora_model_family(&entry.model_family),
                }),
            );
        }
    }

    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize LoRA registry: {}", e))?;
    std::fs::write(&path, json).map_err(|e| format!("Cannot save {}: {}", path.display(), e))
}

fn collect_lora_migration_candidates(
    source_root: &Path,
    target_root: &Path,
) -> Result<Vec<LegacyLoraMigrationCandidate>, String> {
    let mut candidates = Vec::new();
    if storage::paths_equivalent(source_root, target_root) {
        return Ok(candidates);
    }

    let target_sa3 = read_sa3_lora_catalog_from(&sa3_lora_catalog_path_for(target_root))?;
    let source_sa3 = read_sa3_lora_catalog_from(&sa3_lora_catalog_path_for(source_root))?;
    for (name, entry) in source_sa3 {
        if target_sa3
            .get(&name)
            .map(active_sa3_catalog_entry_is_valid)
            .unwrap_or(false)
        {
            continue;
        }
        let source = PathBuf::from(&entry.path);
        if !path_is_inside(&source, source_root) || !looks_like_sa3_lora_checkpoint(&source) {
            continue;
        }
        let target = sa3_lora_target_for_root(target_root, &name, &source);
        candidates.push(LegacyLoraMigrationCandidate {
            service: "sa3".to_string(),
            name,
            source_path: display_path(&source),
            target_path: display_path(&target),
            bytes: path_size(&source),
        });
    }

    let target_carey = read_carey_lora_catalog_from(&carey_lora_catalog_path_for(target_root))?;
    let source_carey = read_carey_lora_catalog_from(&carey_lora_catalog_path_for(source_root))?;
    for (name, entry) in source_carey {
        if target_carey
            .get(&name)
            .map(active_carey_catalog_entry_is_valid)
            .unwrap_or(false)
        {
            continue;
        }
        let source = PathBuf::from(&entry.path);
        if !path_is_inside(&source, source_root) || !looks_like_lora_checkpoint_dir(&source) {
            continue;
        }
        let target = carey_lora_target_for_root(target_root, &name);
        candidates.push(LegacyLoraMigrationCandidate {
            service: "carey".to_string(),
            name,
            source_path: display_path(&source),
            target_path: display_path(&target),
            bytes: path_size(&source),
        });
    }

    Ok(candidates)
}

fn build_legacy_storage_maintenance_info(
    active_root: &Path,
) -> Result<LegacyStorageMaintenanceInfo, String> {
    let legacy_root = storage::legacy_runtime_root();
    let pending_root = storage::resolve_startup_runtime_root();
    let default_hf_root = default_hf_cache_root();
    let cleanup_items = build_legacy_cleanup_items(active_root, &legacy_root, &default_hf_root);
    let lora_candidates = collect_lora_migration_candidates(&legacy_root, active_root)?;
    let storage_move_lora_candidates = if storage::paths_equivalent(active_root, &pending_root) {
        Vec::new()
    } else {
        collect_lora_migration_candidates(active_root, &pending_root)?
    };
    let total_cleanup_bytes = cleanup_items.iter().map(|item| item.bytes).sum();
    let total_lora_bytes = lora_candidates.iter().map(|item| item.bytes).sum();
    let total_storage_move_lora_bytes = storage_move_lora_candidates
        .iter()
        .map(|item| item.bytes)
        .sum();
    let legacy_is_active = storage::paths_equivalent(active_root, &legacy_root);
    let pending_is_active = storage::paths_equivalent(active_root, &pending_root);
    let pending_is_legacy = storage::paths_equivalent(&pending_root, &legacy_root);

    Ok(LegacyStorageMaintenanceInfo {
        active_root: display_path(active_root),
        pending_root: display_path(&pending_root),
        legacy_root: display_path(&legacy_root),
        default_hf_cache_root: display_path(&default_hf_root),
        can_cleanup: !legacy_is_active && !pending_is_legacy && !cleanup_items.is_empty(),
        can_migrate_loras: pending_is_active && !legacy_is_active && !lora_candidates.is_empty(),
        can_migrate_storage_loras: !pending_is_active && !storage_move_lora_candidates.is_empty(),
        cleanup_items,
        lora_candidates,
        storage_move_lora_candidates,
        total_cleanup_bytes,
        total_lora_bytes,
        total_storage_move_lora_bytes,
    })
}

fn migrate_sa3_catalog_entry(
    name: &str,
    entry: &Sa3LoraCatalogEntry,
    target_root: &Path,
    source_root: &Path,
) -> Result<Sa3LoraCatalogEntry, String> {
    let source = PathBuf::from(&entry.path);
    if !path_is_inside(&source, source_root) || !looks_like_sa3_lora_checkpoint(&source) {
        return Err(format!(
            "{} is not a managed SA3 LoRA file in the source storage",
            source.display()
        ));
    }

    let target = sa3_lora_target_for_root(target_root, name, &source);
    copy_file_checked(&source, &target)?;

    let safe_name = safe_lora_storage_name(name);
    let mut migrated = entry.clone();
    migrated.path = display_path(&target);
    migrated.prompts_path = migrate_optional_source_dir(
        &entry.prompts_path,
        source_root,
        &target_root
            .join("sa3")
            .join("lora-sources")
            .join(&safe_name)
            .join("prompts"),
    )?;

    let mut migrated_checkpoints = Vec::new();
    for checkpoint in &entry.training_checkpoints {
        let source = PathBuf::from(&checkpoint.path);
        if source.is_file() && path_is_inside(&source, source_root) {
            let file_name = source
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            let target = unique_destination_path(
                &target_root
                    .join("sa3")
                    .join("training")
                    .join("migrated")
                    .join(&safe_name)
                    .join(file_name),
            );
            copy_file_checked(&source, &target)?;
            let mut migrated_checkpoint = checkpoint.clone();
            migrated_checkpoint.path = display_path(&target);
            migrated_checkpoints.push(migrated_checkpoint);
        } else if !path_is_inside(&source, source_root) {
            migrated_checkpoints.push(checkpoint.clone());
        }
    }
    migrated.training_checkpoints = migrated_checkpoints;
    if let Some(step) = migrated.selected_training_step {
        if !migrated
            .training_checkpoints
            .iter()
            .any(|checkpoint| checkpoint.step == step)
        {
            migrated.selected_training_step = None;
        }
    }

    copy_legacy_file_if_missing(
        &source_root
            .join("sa3")
            .join("prompts")
            .join(format!("{name}.json")),
        &target_root
            .join("sa3")
            .join("prompts")
            .join(format!("{name}.json")),
    )?;

    Ok(migrated)
}

fn migrate_carey_catalog_entry(
    name: &str,
    entry: &CareyLoraCatalogEntry,
    target_root: &Path,
    source_root: &Path,
) -> Result<CareyLoraCatalogEntry, String> {
    let source = PathBuf::from(&entry.path);
    if !path_is_inside(&source, source_root) || !looks_like_lora_checkpoint_dir(&source) {
        return Err(format!(
            "{} is not a managed Carey LoRA folder in the source storage",
            source.display()
        ));
    }

    let safe_name = safe_lora_storage_name(name);
    let target = carey_lora_target_for_root(target_root, name);
    copy_dir_recursive(&source, &target)?;

    let mut migrated = entry.clone();
    migrated.path = display_path(&target);
    migrated.captions_path = migrate_optional_source_dir(
        &entry.captions_path,
        source_root,
        &target_root
            .join("carey")
            .join("lora-sources")
            .join(&safe_name)
            .join("captions"),
    )?;

    let mut migrated_checkpoints = Vec::new();
    for checkpoint in &entry.training_checkpoints {
        let source = PathBuf::from(&checkpoint.path);
        if source.is_dir() && path_is_inside(&source, source_root) {
            let target = target_root
                .join("carey")
                .join("training")
                .join("migrated")
                .join(&safe_name)
                .join(safe_lora_storage_name(&checkpoint.id));
            copy_dir_recursive(&source, &target)?;
            let mut migrated_checkpoint = checkpoint.clone();
            migrated_checkpoint.path = display_path(&target);
            migrated_checkpoints.push(migrated_checkpoint);
        }
    }
    migrated.training_checkpoints = migrated_checkpoints;
    if migrated
        .selected_training_checkpoint
        .as_ref()
        .is_some_and(|selected| {
            !migrated
                .training_checkpoints
                .iter()
                .any(|checkpoint| &checkpoint.id == selected)
        })
    {
        migrated.selected_training_checkpoint = None;
    }

    Ok(migrated)
}

fn migrate_sa3_loras_between_roots(
    source_root: &Path,
    target_root: &Path,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> usize {
    let _library = match gary4local_core::lora_library::lease(target_root, gary4local_core::service::Service::Sa3) {
        Ok(lease) => lease,
        Err(error) => { errors.push(error); return 0; }
    };

    let source_catalog = match read_sa3_lora_catalog_from(&sa3_lora_catalog_path_for(source_root)) {
        Ok(catalog) => catalog,
        Err(error) => {
            errors.push(error);
            return 0;
        }
    };
    let mut target_catalog =
        match read_sa3_lora_catalog_from(&sa3_lora_catalog_path_for(target_root)) {
            Ok(catalog) => catalog,
            Err(error) => {
                errors.push(error);
                return 0;
            }
        };

    let mut prepared = 0;
    for (name, entry) in source_catalog {
        if target_catalog
            .get(&name)
            .map(active_sa3_catalog_entry_is_valid)
            .unwrap_or(false)
        {
            continue;
        }
        let source = PathBuf::from(&entry.path);
        if !path_is_inside(&source, source_root) {
            warnings.push(format!(
                "SA3 LoRA '{}' is a manual/external LoRA, so Gary cannot copy it automatically. Add it again from Jerry > sa3 > add LoRAs if you still want it in this storage profile.",
                name
            ));
            continue;
        }
        match migrate_sa3_catalog_entry(&name, &entry, target_root, source_root) {
            Ok(migrated) => {
                target_catalog.insert(name, migrated);
                prepared += 1;
            }
            Err(error) => errors.push(format!("SA3 LoRA '{}': {}", name, error)),
        }
    }

    if prepared == 0 {
        return 0;
    }

    if let Err(error) =
        save_sa3_lora_catalog_to(&sa3_lora_catalog_path_for(target_root), &target_catalog)
    {
        errors.push(error);
        return 0;
    }
    if let Err(error) = write_sa3_lora_registry_for_root(target_root, &target_catalog) {
        errors.push(error);
    }

    prepared
}

fn migrate_carey_loras_between_roots(
    source_root: &Path,
    target_root: &Path,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> usize {
    let _library = match gary4local_core::lora_library::lease(target_root, gary4local_core::service::Service::Carey) {
        Ok(lease) => lease,
        Err(error) => { errors.push(error); return 0; }
    };

    let legacy_catalog =
        match read_carey_lora_catalog_from(&carey_lora_catalog_path_for(source_root)) {
            Ok(catalog) => catalog,
            Err(error) => {
                errors.push(error);
                return 0;
            }
        };
    let mut active_catalog =
        match read_carey_lora_catalog_from(&carey_lora_catalog_path_for(target_root)) {
            Ok(catalog) => catalog,
            Err(error) => {
                errors.push(error);
                return 0;
            }
        };

    let mut prepared = 0;
    for (name, entry) in legacy_catalog {
        if active_catalog
            .get(&name)
            .map(active_carey_catalog_entry_is_valid)
            .unwrap_or(false)
        {
            continue;
        }
        let source = PathBuf::from(&entry.path);
        if !path_is_inside(&source, source_root) {
            warnings.push(format!(
                "Carey LoRA '{}' is a manual/external LoRA, so Gary cannot copy it automatically. Add it again from Carey > add LoRAs if you still want it in this storage profile.",
                name
            ));
            continue;
        }
        match migrate_carey_catalog_entry(&name, &entry, target_root, source_root) {
            Ok(migrated) => {
                active_catalog.insert(name, migrated);
                prepared += 1;
            }
            Err(error) => errors.push(format!("Carey LoRA '{}': {}", name, error)),
        }
    }

    if prepared == 0 {
        return 0;
    }

    if let Err(error) = merge_json_object_file_preserve_target(
        &source_root.join("carey").join("captions.json"),
        &target_root.join("carey").join("captions.json"),
    ) {
        errors.push(error);
    }
    if let Err(error) =
        save_carey_lora_catalog_to(&carey_lora_catalog_path_for(target_root), &active_catalog)
    {
        errors.push(error);
        return 0;
    }
    if let Err(error) = write_carey_lora_registry_for_root(target_root, &active_catalog) {
        errors.push(error);
    }

    prepared
}

fn migrate_legacy_loras_impl(active_root: &Path) -> LegacyStorageMaintenanceResult {
    let legacy_root = storage::legacy_runtime_root();
    let pending_root = storage::resolve_startup_runtime_root();
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut migrated_loras = 0;

    if storage::paths_equivalent(active_root, &legacy_root) {
        errors.push("Active storage is still the legacy AppData folder.".to_string());
    } else if !storage::paths_equivalent(active_root, &pending_root) {
        errors.push(
            "Restart the app before copying legacy LoRAs; storage is currently changing."
                .to_string(),
        );
    } else {
        migrated_loras +=
            migrate_sa3_loras_between_roots(&legacy_root, active_root, &mut errors, &mut warnings);
        migrated_loras += migrate_carey_loras_between_roots(
            &legacy_root,
            active_root,
            &mut errors,
            &mut warnings,
        );
    }

    let info = build_legacy_storage_maintenance_info(active_root).unwrap_or_else(|error| {
        errors.push(error);
        LegacyStorageMaintenanceInfo {
            active_root: display_path(active_root),
            pending_root: display_path(&pending_root),
            legacy_root: display_path(&legacy_root),
            default_hf_cache_root: display_path(&default_hf_cache_root()),
            cleanup_items: Vec::new(),
            lora_candidates: Vec::new(),
            storage_move_lora_candidates: Vec::new(),
            total_cleanup_bytes: 0,
            total_lora_bytes: 0,
            total_storage_move_lora_bytes: 0,
            can_cleanup: false,
            can_migrate_loras: false,
            can_migrate_storage_loras: false,
        }
    });

    LegacyStorageMaintenanceResult {
        info,
        migrated_loras,
        cleaned_items: 0,
        warnings,
        errors,
    }
}

fn migrate_storage_loras_to_pending_root_impl(
    active_root: &Path,
) -> LegacyStorageMaintenanceResult {
    let pending_root = storage::resolve_startup_runtime_root();
    let legacy_root = storage::legacy_runtime_root();
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut migrated_loras = 0;

    if storage::paths_equivalent(active_root, &pending_root) {
        warnings.push("Active storage and next restart storage are already the same.".to_string());
    } else {
        migrated_loras +=
            migrate_sa3_loras_between_roots(active_root, &pending_root, &mut errors, &mut warnings);
        migrated_loras += migrate_carey_loras_between_roots(
            active_root,
            &pending_root,
            &mut errors,
            &mut warnings,
        );
    }

    let info = build_legacy_storage_maintenance_info(active_root).unwrap_or_else(|error| {
        errors.push(error);
        LegacyStorageMaintenanceInfo {
            active_root: display_path(active_root),
            pending_root: display_path(&pending_root),
            legacy_root: display_path(&legacy_root),
            default_hf_cache_root: display_path(&default_hf_cache_root()),
            cleanup_items: Vec::new(),
            lora_candidates: Vec::new(),
            storage_move_lora_candidates: Vec::new(),
            total_cleanup_bytes: 0,
            total_lora_bytes: 0,
            total_storage_move_lora_bytes: 0,
            can_cleanup: false,
            can_migrate_loras: false,
            can_migrate_storage_loras: false,
        }
    });

    LegacyStorageMaintenanceResult {
        info,
        migrated_loras,
        cleaned_items: 0,
        warnings,
        errors,
    }
}

fn cleanup_legacy_storage_impl(active_root: &Path) -> LegacyStorageMaintenanceResult {
    let legacy_root = storage::legacy_runtime_root();
    let pending_root = storage::resolve_startup_runtime_root();
    let mut errors = Vec::new();
    let mut cleaned_items = 0;

    let before = match build_legacy_storage_maintenance_info(active_root) {
        Ok(info) => info,
        Err(error) => {
            errors.push(error);
            LegacyStorageMaintenanceInfo {
                active_root: display_path(active_root),
                pending_root: display_path(&pending_root),
                legacy_root: display_path(&legacy_root),
                default_hf_cache_root: display_path(&default_hf_cache_root()),
                cleanup_items: Vec::new(),
                lora_candidates: Vec::new(),
                storage_move_lora_candidates: Vec::new(),
                total_cleanup_bytes: 0,
                total_lora_bytes: 0,
                total_storage_move_lora_bytes: 0,
                can_cleanup: false,
                can_migrate_loras: false,
                can_migrate_storage_loras: false,
            }
        }
    };

    if storage::paths_equivalent(active_root, &legacy_root) {
        errors.push("Active storage is still the legacy AppData folder.".to_string());
    } else if storage::paths_equivalent(&pending_root, &legacy_root) {
        errors.push(
            "Next restart storage is the legacy AppData folder. Choose a non-legacy storage folder and restart before cleaning old envs, models, and caches."
                .to_string(),
        );
    } else {
        for item in before.cleanup_items {
            let path = PathBuf::from(&item.path);
            if path.exists() {
                match remove_path(&path) {
                    Ok(()) => cleaned_items += 1,
                    Err(error) => errors.push(error),
                }
            }
        }
    }

    let info = build_legacy_storage_maintenance_info(active_root).unwrap_or_else(|error| {
        errors.push(error);
        LegacyStorageMaintenanceInfo {
            active_root: display_path(active_root),
            pending_root: display_path(&pending_root),
            legacy_root: display_path(&legacy_root),
            default_hf_cache_root: display_path(&default_hf_cache_root()),
            cleanup_items: Vec::new(),
            lora_candidates: Vec::new(),
            storage_move_lora_candidates: Vec::new(),
            total_cleanup_bytes: 0,
            total_lora_bytes: 0,
            total_storage_move_lora_bytes: 0,
            can_cleanup: false,
            can_migrate_loras: false,
            can_migrate_storage_loras: false,
        }
    });

    LegacyStorageMaintenanceResult {
        info,
        migrated_loras: 0,
        cleaned_items,
        warnings: Vec::new(),
        errors,
    }
}

fn read_text_tail(path: &Path, max_bytes: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let Ok(length) = file.metadata().map(|metadata| metadata.len()) else {
        return String::new();
    };
    if file.seek(SeekFrom::Start(length.saturating_sub(max_bytes as u64))).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    if file.take(max_bytes as u64).read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn parse_carey_epoch_progress(log_tail: &str) -> Option<(u32, Option<u32>)> {
    for line in log_tail.lines().rev() {
        let Some((_, raw_progress)) = line.rsplit_once("Epoch ") else {
            continue;
        };
        let progress = raw_progress.trim_start();
        let current_len = progress
            .bytes()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if current_len == 0 {
            continue;
        }
        let current = progress[..current_len].parse::<u32>().ok()?;
        let remainder = progress[current_len..].trim_start();
        let maximum = remainder.strip_prefix('/').and_then(|value| {
            let value = value.trim_start();
            let max_len = value
                .bytes()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            (max_len > 0)
                .then(|| value[..max_len].parse::<u32>().ok())
                .flatten()
        });
        return Some((current, maximum));
    }
    None
}

fn now_epoch_seconds() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn sa3_current_training_status_path() -> Option<PathBuf> {
    std::fs::read_to_string(sa3_training_current_job_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("statusPath")
                .and_then(|value| value.as_str())
                .map(PathBuf::from)
        })
}

fn read_sa3_training_status_file(path: &Path) -> Sa3LoraTrainingState {
    let mut state = std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Sa3LoraTrainingState>(&raw).ok())
        .unwrap_or_else(|| Sa3LoraTrainingState {
            runtime: None,
            resume_checkpoint_path: None,
            job_id: None,
            name: None,
            status: "idle".to_string(),
            phase: "idle".to_string(),
            message: "No SA3 LoRA training job has been started.".to_string(),
            error: None,
            pid: None,
            owner_pid: None,
            launcher_pid: None,
            child_pid: None,
            run_dir: None,
            log_path: None,
            cancel_path: None,
            final_checkpoint_path: None,
            current_step: None,
            max_steps: None,
            log_tail: String::new(),
        });

    if let Some(log_path) = state.log_path.as_ref().map(PathBuf::from) {
        state.log_tail = read_text_tail(&log_path, 16 * 1024);
    }
    if let Some(run_dir) = state.run_dir.as_ref().map(PathBuf::from) {
        if let Some(step) = read_sa3_training_step(&run_dir) {
            state.current_step = Some(step);
        }
    }
    state
}

fn read_sa3_training_step(run_dir: &Path) -> Option<u32> {
    let path = run_dir.join("demos").join("loss_by_timestep.bin");
    let length = std::fs::metadata(path).ok()?.len();
    const RECORD_BYTES: u64 = 12;
    if length < RECORD_BYTES {
        return None;
    }
    Some((length / RECORD_BYTES).min(u32::MAX as u64) as u32)
}

fn read_sa3_lora_training_state() -> Sa3LoraTrainingState {
    match sa3_current_training_status_path() {
        Some(path) => {
            reconcile_sa3_lora_training_parent_exit(&path, carey_ace_training_parent_is_running)
                .unwrap_or_else(|error| {
                    log::warn!("Could not reconcile SA3 training status: {error}");
                });
            read_sa3_training_status_file(&path)
        }
        None => read_sa3_training_status_file(Path::new("")),
    }
}

fn carey_ace_current_training_status_path() -> Option<PathBuf> {
    std::fs::read_to_string(carey_training_current_job_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("statusPath")
                .and_then(|value| value.as_str())
                .map(PathBuf::from)
        })
}

fn default_carey_ace_training_state() -> CareyAceTrainingState {
    CareyAceTrainingState {
        job_id: None,
        name: None,
        status: "idle".to_string(),
        phase: "idle".to_string(),
        message: "No ACE-Step LoRA training job has been started.".to_string(),
        error: None,
        pid: None,
        owner_pid: None,
        launcher_pid: None,
        child_pid: None,
        run_dir: None,
        log_path: None,
        cancel_path: None,
        final_checkpoint_path: None,
        current_step: None,
        max_steps: None,
        current_file: None,
        total_files: None,
        sample_count: None,
        captioned_count: None,
        caption_lm_model: None,
        model_family: None,
        adapter_type: None,
        captions_path: None,
        dataset_json_path: None,
        training_plan_path: None,
        result_path: None,
        registered_lora_name: None,
        runtime: None,
        current_track: None,
        log_tail: String::new(),
    }
}

fn read_carey_ace_training_status_file(path: &Path) -> CareyAceTrainingState {
    let mut state = std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<CareyAceTrainingState>(&raw).ok())
        .unwrap_or_else(default_carey_ace_training_state);

    if let Some(log_path) = state.log_path.as_ref().map(PathBuf::from) {
        state.log_tail = read_text_tail(&log_path, 16 * 1024);
        if state.runtime.is_some() {
            return state;
        }
        if let Some((epoch, maximum)) = parse_carey_epoch_progress(&state.log_tail) {
            state.current_step = Some(state.current_step.unwrap_or(0).max(epoch));
            if let Some(maximum) = maximum {
                state.max_steps = Some(maximum);
            }
        }
    }
    state
}

#[cfg(test)]
mod carey_epoch_progress_tests {
    use super::parse_carey_epoch_progress;

    #[test]
    fn parses_training_update_progress() {
        let log = "Epoch 136/150, Step 1360, Loss: 0.42\n[OK] Epoch 137/150 in 16.8s";

        assert_eq!(parse_carey_epoch_progress(log), Some((137, Some(150))));
    }

    #[test]
    fn parses_prompt_mix_epoch_using_status_maximum() {
        let log = "2026-06-18 | INFO | [Gary] Epoch 137 prompt mix: 2/10 tracks use genre";

        assert_eq!(parse_carey_epoch_progress(log), Some((137, None)));
    }

    #[test]
    fn ignores_unrelated_step_and_epoch_path_text() {
        let log =
            "Training checkpoint saved to output/checkpoints/epoch_150 (epoch 150, step 1500)";

        assert_eq!(parse_carey_epoch_progress(log), None);
    }
}

fn read_carey_ace_lora_training_state() -> CareyAceTrainingState {
    match carey_ace_current_training_status_path() {
        Some(path) => {
            reconcile_carey_ace_training_parent_exit(&path, carey_ace_training_parent_is_running)
                .unwrap_or_else(|error| {
                    log::warn!("Could not reconcile ACE-Step training status: {error}");
                });
            read_carey_ace_training_status_file(&path)
        }
        None => read_carey_ace_training_status_file(Path::new("")),
    }
}

fn write_carey_ace_training_launch_state(
    status_path: &Path,
    job_id: &str,
    name: &str,
    run_dir: &Path,
    log_path: &Path,
    cancel_path: &Path,
    max_steps: u32,
    message: &str,
) -> Result<(), String> {
    if let Some(parent) = status_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let payload = serde_json::json!({
        "jobId": job_id,
        "name": name,
        "status": "starting",
        "phase": "starting",
        "message": message,
        "runDir": user_facing_windows_path(run_dir),
        "logPath": user_facing_windows_path(log_path),
        "cancelPath": user_facing_windows_path(cancel_path),
        "currentStep": 0,
        "maxSteps": max_steps,
        "ownerPid": std::process::id(),
        "updatedAt": now_epoch_seconds(),
    });
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize ACE training state: {}", e))?;
    std::fs::write(status_path, json)
        .map_err(|e| format!("Cannot save {}: {}", status_path.display(), e))?;

    let current_payload = serde_json::json!({
        "jobId": job_id,
        "statusPath": status_path.to_string_lossy(),
    });
    let current_json = serde_json::to_string_pretty(&current_payload)
        .map_err(|e| format!("Cannot serialize ACE current job: {}", e))?;
    let current_path = carey_training_current_job_path();
    if let Some(parent) = current_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    std::fs::write(&current_path, current_json)
        .map_err(|e| format!("Cannot save {}: {}", current_path.display(), e))?;
    Ok(())
}

fn patch_carey_ace_training_status(
    status_path: &Path,
    updates: &[(&str, serde_json::Value)],
) -> Result<(), String> {
    let mut payload = std::fs::read_to_string(status_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    for (key, value) in updates {
        payload.insert((*key).to_string(), value.clone());
    }
    payload.insert(
        "updatedAt".to_string(),
        serde_json::json!(now_epoch_seconds()),
    );
    let json = serde_json::to_string_pretty(&serde_json::Value::Object(payload))
        .map_err(|e| format!("Cannot serialize ACE training state: {}", e))?;
    std::fs::write(status_path, json)
        .map_err(|e| format!("Cannot save {}: {}", status_path.display(), e))
}

fn write_carey_ace_training_process_id(status_path: &Path, pid: u32) -> Result<(), String> {
    patch_carey_ace_training_status(
        status_path,
        &[
            ("pid", serde_json::json!(pid)),
            ("launcherPid", serde_json::json!(pid)),
        ],
    )
}

fn mark_carey_ace_training_failed(
    status_path: &Path,
    message: &str,
    expected_pid: Option<u32>,
) -> Result<(), String> {
    let state = read_carey_ace_training_status_file(status_path);
    if let Some(expected_pid) = expected_pid {
        let matches_launcher = state.launcher_pid == Some(expected_pid);
        let matches_legacy_pid = state.launcher_pid.is_none() && state.pid == Some(expected_pid);
        if !matches_launcher && !matches_legacy_pid {
            return Ok(());
        }
    }
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(());
    }
    patch_carey_ace_training_status(
        status_path,
        &[
            ("status", serde_json::json!("failed")),
            ("phase", serde_json::json!("failed")),
            ("message", serde_json::json!(message)),
            ("error", serde_json::json!(message)),
            ("pid", serde_json::Value::Null),
            ("ownerPid", serde_json::Value::Null),
            ("launcherPid", serde_json::Value::Null),
            ("childPid", serde_json::Value::Null),
        ],
    )
}

fn reconcile_carey_ace_training_parent_exit<F>(
    status_path: &Path,
    is_process_running: F,
) -> Result<(), String>
where
    F: Fn(u32) -> Option<bool>,
{
    let state = read_carey_ace_training_status_file(status_path);
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(());
    }
    let mut monitored_pids = Vec::new();
    if let Some(pid) = state.owner_pid {
        monitored_pids.push(pid);
    }
    if let Some(pid) = state.launcher_pid {
        if !monitored_pids.contains(&pid) {
            monitored_pids.push(pid);
        }
    }
    if let Some(pid) = state.pid {
        if !monitored_pids.contains(&pid) {
            monitored_pids.push(pid);
        }
    }
    let Some(missing_pid) = monitored_pids
        .into_iter()
        .find(|pid| is_process_running(*pid) == Some(false))
    else {
        return Ok(());
    };

    let warnings = terminate_discovered_carey_ace_training_processes(&state);
    let cleanup_suffix = if warnings.is_empty() {
        String::new()
    } else {
        format!(" Process cleanup warning: {}", warnings.join("; "))
    };
    mark_carey_ace_training_failed(
        status_path,
        &format!(
            "ACE-Step training process {missing_pid} is no longer running. The job may have been stopped outside the app; check the training log for details.{cleanup_suffix}"
        ),
        state.launcher_pid.or(state.pid),
    )
}

#[cfg(target_os = "windows")]
fn carey_ace_training_parent_is_running(pid: u32) -> Option<bool> {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
    // A zero-time process-handle query avoids launching PowerShell for every
    // status poll. Access-denied/unknown stays conservative during recovery.
    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return (GetLastError() == ERROR_INVALID_PARAMETER).then_some(false);
        }
        let state = WaitForSingleObject(handle, 0);
        CloseHandle(handle);
        match state {
            WAIT_TIMEOUT => Some(true),
            WAIT_OBJECT_0 => Some(false),
            _ => None,
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn carey_ace_training_parent_is_running(_pid: u32) -> Option<bool> {
    None
}

#[cfg(all(test, target_os = "windows"))]
mod training_process_status_tests {
    #[test]
    fn detects_live_and_exited_processes_without_a_shell_probe() {
        assert_eq!(super::carey_ace_training_parent_is_running(std::process::id()), Some(true));
        let mut command = std::process::Command::new("cmd.exe");
        command.args(["/c", "exit", "259"]);
        super::hide_std_console_window(&mut command);
        let mut child = command.spawn().unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(259));
        // Exit code 259 is also STILL_ACTIVE; the process handle is authoritative.
        assert_eq!(super::carey_ace_training_parent_is_running(child.id()), Some(false));
        assert_eq!(super::carey_ace_training_parent_is_running(u32::MAX), Some(false));
    }
}

#[cfg(test)]
mod training_log_tail_tests {
    #[test]
    fn reads_only_the_requested_tail_and_handles_a_missing_log() {
        let path = std::env::temp_dir().join(format!("gary-tail-{}-{}.log", std::process::id(), super::now_epoch_seconds()));
        let content = format!("{}\nlatest training update\n", "x".repeat(1024 * 1024));
        std::fs::write(&path, content).unwrap();
        assert_eq!(super::read_text_tail(&path, 23), "latest training update\n");
        assert!(super::read_text_tail(&path, 0).is_empty());
        std::fs::remove_file(&path).unwrap();
        assert!(super::read_text_tail(&path, 16 * 1024).is_empty());
    }
}

fn reconcile_owned_workload_status<F>(
    status_path: &Path,
    label: &str,
    is_process_running: F,
) -> Result<(), String>
where
    F: Fn(u32) -> Option<bool>,
{
    let mut payload = match std::fs::read_to_string(status_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| value.as_object().cloned())
    {
        Some(payload) => payload,
        None => return Ok(()),
    };
    let active = payload
        .get("status")
        .and_then(|value| value.as_str())
        .map(|status| matches!(status, "starting" | "running"))
        .unwrap_or(false);
    if !active {
        return Ok(());
    }
    let Some(owner_pid) = payload
        .get("ownerPid")
        .and_then(|value| value.as_u64())
        .and_then(|pid| u32::try_from(pid).ok())
    else {
        return Ok(());
    };
    if is_process_running(owner_pid) != Some(false) {
        return Ok(());
    }

    let message = format!(
        "{label} was interrupted because its gary4local owner process {owner_pid} exited unexpectedly."
    );
    payload.insert("status".to_string(), serde_json::json!("failed"));
    payload.insert("phase".to_string(), serde_json::json!("failed"));
    payload.insert("message".to_string(), serde_json::json!(&message));
    payload.insert("error".to_string(), serde_json::json!(&message));
    payload.insert("pid".to_string(), serde_json::Value::Null);
    payload.insert("ownerPid".to_string(), serde_json::Value::Null);
    payload.insert("launcherPid".to_string(), serde_json::Value::Null);
    payload.insert("childPid".to_string(), serde_json::Value::Null);
    payload.insert(
        "updatedAt".to_string(),
        serde_json::json!(now_epoch_seconds()),
    );
    let json = serde_json::to_string_pretty(&serde_json::Value::Object(payload))
        .map_err(|error| format!("Cannot serialize recovered workload state: {error}"))?;
    std::fs::write(status_path, json)
        .map_err(|error| format!("Cannot save {}: {error}", status_path.display()))
}

fn carey_training_required_checkpoint_files(
    checkpoint_dir: &Path,
    model_folder: &str,
    caption_lm_model: Option<&str>,
) -> Result<Vec<PathBuf>, String> {
    let components = [
        Some(model_folder),
        Some("vae"),
        Some("Qwen3-Embedding-0.6B"),
        caption_lm_model,
    ];
    let mut required = Vec::new();
    for component in components.into_iter().flatten() {
        required.extend(
            carey_component_required_files(component)?
                .iter()
                .map(|relative| checkpoint_dir.join(relative)),
        );
    }
    Ok(required)
}

fn resolve_carey_training_model(model: &str) -> Result<&'static str, String> {
    match model.trim() {
        "base" | "acestep-v15-base" => Ok("acestep-v15-base"),
        "xl-base" | "acestep-v15-xl-base" => Ok("acestep-v15-xl-base"),
        other => Err(format!("Unknown ACE-Step model: {other}")),
    }
}

#[cfg(test)]
mod carey_training_checkpoint_tests {
    use super::{
        carey_training_required_checkpoint_files, mark_carey_ace_training_failed,
        mark_sa3_lora_training_failed, reconcile_carey_ace_training_parent_exit,
        reconcile_owned_workload_status, reconcile_sa3_lora_training_parent_exit,
        resolve_carey_training_model, write_carey_ace_training_cancelled_state,
    };
    use std::path::Path;

    #[test]
    fn selected_training_models_resolve_to_exact_checkpoint_folders() {
        assert_eq!(
            resolve_carey_training_model("acestep-v15-xl-base").unwrap(),
            "acestep-v15-xl-base"
        );
        assert_eq!(
            resolve_carey_training_model("xl-base").unwrap(),
            "acestep-v15-xl-base"
        );
        assert_eq!(
            resolve_carey_training_model("acestep-v15-base").unwrap(),
            "acestep-v15-base"
        );
    }

    #[test]
    fn complete_preflight_covers_shared_models_and_sharded_captioner() {
        let root = Path::new("checkpoints");
        let required = carey_training_required_checkpoint_files(
            root,
            "acestep-v15-xl-base",
            Some("acestep-5Hz-lm-4B"),
        )
        .unwrap();

        let model_dir = root.join("acestep-v15-xl-base");
        assert!(required.contains(&model_dir.join("model.safetensors.index.json")));
        for shard in 1..=4 {
            assert!(required
                .contains(&model_dir.join(format!("model-{shard:05}-of-00004.safetensors"))));
        }
        assert!(!required.contains(&model_dir.join("model.safetensors")));
        assert!(!required
            .iter()
            .any(|path| path.starts_with(root.join("acestep-v15-base"))));
        assert!(required.contains(&model_dir.join("silence_latent.pt")));
        assert!(required.contains(&root.join("vae").join("diffusion_pytorch_model.safetensors")));
        assert!(required.contains(&root.join("Qwen3-Embedding-0.6B").join("model.safetensors")));
        assert!(required.contains(
            &root
                .join("acestep-5Hz-lm-4B")
                .join("model.safetensors.index.json")
        ));
        assert!(required.contains(
            &root
                .join("acestep-5Hz-lm-4B")
                .join("model-00002-of-00002.safetensors")
        ));
    }

    #[test]
    fn process_watcher_only_fails_the_matching_active_job() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-watcher-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"training","pid":42}"#,
        )
        .expect("write active status");

        mark_carey_ace_training_failed(&status_path, "wrong process", Some(41))
            .expect("ignore stale watcher");
        let unchanged = std::fs::read_to_string(&status_path).expect("read unchanged status");
        assert!(unchanged.contains(r#""status":"running""#));

        mark_carey_ace_training_failed(&status_path, "trainer exited", Some(42))
            .expect("fail matching process");
        let failed = std::fs::read_to_string(&status_path).expect("read failed status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("trainer exited"));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn process_watcher_keeps_the_launcher_identity_after_python_reexec() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-launcher-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"preprocessing","pid":43,"launcherPid":42,"childPid":44}"#,
        )
        .expect("write active status");

        mark_carey_ace_training_failed(&status_path, "launcher exited", Some(42))
            .expect("fail matching launcher");
        let failed = std::fs::read_to_string(&status_path).expect("read failed status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains(r#""launcherPid": null"#));
        assert!(failed.contains(r#""pid": null"#));
        assert!(failed.contains(r#""childPid": null"#));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn cancellation_clears_both_trainer_process_ids() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-cancel-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        let cancel_path = status_path.with_extension("cancel");
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"training","pid":42,"childPid":43}"#,
        )
        .expect("write active status");

        write_carey_ace_training_cancelled_state(
            &status_path,
            Some(&cancel_path),
            "Training cancelled.",
        )
        .expect("record cancellation");
        let cancelled = std::fs::read_to_string(&status_path).expect("read cancelled status");
        assert!(cancelled.contains(r#""status": "cancelled""#));
        assert!(cancelled.contains(r#""pid": null"#));
        assert!(cancelled.contains(r#""launcherPid": null"#));
        assert!(cancelled.contains(r#""childPid": null"#));
        assert!(cancelled.contains("cancelPath"));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn missing_active_parent_is_recovered_as_a_failed_job() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-recovery-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"training","pid":42,"childPid":43}"#,
        )
        .expect("write active status");

        reconcile_carey_ace_training_parent_exit(&status_path, |_| Some(false))
            .expect("recover stopped parent");
        let failed = std::fs::read_to_string(&status_path).expect("read recovered status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("no longer running"));
        assert!(failed.contains(r#""pid": null"#));
        assert!(failed.contains(r#""childPid": null"#));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn missing_reexecuted_parent_is_recovered_even_when_launcher_remains() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-reexec-recovery-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"preprocessing","launcherPid":42,"pid":43,"childPid":44}"#,
        )
        .expect("write active status");

        reconcile_carey_ace_training_parent_exit(&status_path, |pid| Some(pid != 43))
            .expect("recover stopped re-executed parent");
        let failed = std::fs::read_to_string(&status_path).expect("read recovered status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("43 is no longer running"));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn missing_app_owner_recovers_an_orphaned_training_job() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-carey-owner-recovery-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"preprocessing","ownerPid":41,"launcherPid":42,"pid":43,"childPid":44}"#,
        )
        .expect("write active status");

        reconcile_carey_ace_training_parent_exit(&status_path, |pid| Some(pid != 41))
            .expect("recover orphaned job");
        let failed = std::fs::read_to_string(&status_path).expect("read recovered status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("41 is no longer running"));
        assert!(failed.contains(r#""ownerPid": null"#));
        assert!(failed.contains(r#""launcherPid": null"#));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn shared_recovery_marks_an_orphaned_workload_failed() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-shared-owner-recovery-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"preprocessing","ownerPid":41,"pid":42,"childPid":43}"#,
        )
        .expect("write active status");

        reconcile_owned_workload_status(&status_path, "Test workload", |pid| Some(pid != 41))
            .expect("recover orphaned workload");
        let failed = std::fs::read_to_string(&status_path).expect("read recovered status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("Test workload was interrupted"));
        assert!(failed.contains(r#""ownerPid": null"#));
        assert!(failed.contains(r#""pid": null"#));
        assert!(failed.contains(r#""childPid": null"#));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn sa3_watcher_matches_the_launcher_after_python_reexec() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-sa3-launcher-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"pre-encoding","pid":43,"launcherPid":42,"childPid":44}"#,
        )
        .expect("write active status");

        mark_sa3_lora_training_failed(&status_path, "launcher exited", Some(42))
            .expect("fail matching launcher");
        let failed = std::fs::read_to_string(&status_path).expect("read failed status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains(r#""launcherPid": null"#));
        assert!(failed.contains(r#""pid": null"#));
        assert!(failed.contains(r#""childPid": null"#));
        let _ = std::fs::remove_file(status_path);
    }

    #[test]
    fn sa3_recovery_detects_a_missing_reexecuted_parent() {
        let status_path = std::env::temp_dir().join(format!(
            "gary-sa3-reexec-recovery-{}-{}.json",
            std::process::id(),
            super::now_epoch_seconds()
        ));
        std::fs::write(
            &status_path,
            r#"{"status":"running","phase":"pre-encoding","launcherPid":42,"pid":43,"childPid":44}"#,
        )
        .expect("write active status");

        reconcile_sa3_lora_training_parent_exit(&status_path, |pid| Some(pid != 43))
            .expect("recover stopped re-executed parent");
        let failed = std::fs::read_to_string(&status_path).expect("read recovered status");
        assert!(failed.contains(r#""status": "failed""#));
        assert!(failed.contains("43 is no longer running"));
        let _ = std::fs::remove_file(status_path);
    }
}

fn write_carey_ace_training_cancelled_state(
    status_path: &Path,
    cancel_path: Option<&Path>,
    message: &str,
) -> Result<(), String> {
    let mut updates = vec![
        ("status", serde_json::json!("cancelled")),
        ("phase", serde_json::json!("cancelled")),
        ("message", serde_json::json!(message)),
        ("error", serde_json::Value::Null),
        ("pid", serde_json::Value::Null),
        ("ownerPid", serde_json::Value::Null),
        ("launcherPid", serde_json::Value::Null),
        ("childPid", serde_json::Value::Null),
    ];
    if let Some(cancel_path) = cancel_path {
        updates.push((
            "cancelPath",
            serde_json::json!(cancel_path.to_string_lossy()),
        ));
    }
    patch_carey_ace_training_status(status_path, &updates)
}

fn write_sa3_training_launch_state(
    status_path: &Path,
    job_id: &str,
    name: &str,
    run_dir: &Path,
    log_path: &Path,
    cancel_path: &Path,
    max_steps: u32,
) -> Result<(), String> {
    if let Some(parent) = status_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let payload = serde_json::json!({
        "jobId": job_id,
        "name": name,
        "status": "starting",
        "phase": "starting",
        "message": "Launching SA3 LoRA training.",
        "runDir": user_facing_windows_path(run_dir),
        "logPath": user_facing_windows_path(log_path),
        "cancelPath": user_facing_windows_path(cancel_path),
        "currentStep": 0,
        "maxSteps": max_steps,
        "ownerPid": std::process::id(),
        "updatedAt": now_epoch_seconds(),
    });
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Cannot serialize SA3 training state: {}", e))?;
    std::fs::write(status_path, json)
        .map_err(|e| format!("Cannot save {}: {}", status_path.display(), e))?;

    let current_payload = serde_json::json!({
        "jobId": job_id,
        "statusPath": status_path.to_string_lossy(),
    });
    let current_json = serde_json::to_string_pretty(&current_payload)
        .map_err(|e| format!("Cannot serialize SA3 current job: {}", e))?;
    let current_path = sa3_training_current_job_path();
    if let Some(parent) = current_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    std::fs::write(&current_path, current_json)
        .map_err(|e| format!("Cannot save {}: {}", current_path.display(), e))?;
    Ok(())
}

fn patch_sa3_training_status(
    status_path: &Path,
    updates: &[(&str, serde_json::Value)],
) -> Result<(), String> {
    let mut payload = std::fs::read_to_string(status_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    for (key, value) in updates {
        payload.insert((*key).to_string(), value.clone());
    }
    payload.insert(
        "updatedAt".to_string(),
        serde_json::json!(now_epoch_seconds()),
    );
    let json = serde_json::to_string_pretty(&serde_json::Value::Object(payload))
        .map_err(|e| format!("Cannot serialize SA3 training state: {}", e))?;
    std::fs::write(status_path, json)
        .map_err(|e| format!("Cannot save {}: {}", status_path.display(), e))
}

fn write_sa3_training_process_id(status_path: &Path, pid: u32) -> Result<(), String> {
    patch_sa3_training_status(
        status_path,
        &[
            ("pid", serde_json::json!(pid)),
            ("launcherPid", serde_json::json!(pid)),
        ],
    )
}

fn mark_sa3_lora_training_failed(
    status_path: &Path,
    message: &str,
    expected_pid: Option<u32>,
) -> Result<(), String> {
    let state = read_sa3_training_status_file(status_path);
    if let Some(expected_pid) = expected_pid {
        let matches_launcher = state.launcher_pid == Some(expected_pid);
        let matches_legacy_pid = state.launcher_pid.is_none() && state.pid == Some(expected_pid);
        if !matches_launcher && !matches_legacy_pid {
            return Ok(());
        }
    }
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(());
    }
    patch_sa3_training_status(
        status_path,
        &[
            ("status", serde_json::json!("failed")),
            ("phase", serde_json::json!("failed")),
            ("message", serde_json::json!(message)),
            ("error", serde_json::json!(message)),
            ("pid", serde_json::Value::Null),
            ("ownerPid", serde_json::Value::Null),
            ("launcherPid", serde_json::Value::Null),
            ("childPid", serde_json::Value::Null),
        ],
    )
}

fn reconcile_sa3_lora_training_parent_exit<F>(
    status_path: &Path,
    is_process_running: F,
) -> Result<(), String>
where
    F: Fn(u32) -> Option<bool>,
{
    let state = read_sa3_training_status_file(status_path);
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(());
    }
    if state.runtime.as_deref() == Some("sa3.cpp") {
        // The app's native monitor owns process exit and adapter registration.
        // Recovery after an app exit must not invoke Python child discovery or
        // advertise a CLI result as registered when publication was interrupted.
        if state.owner_pid.is_some_and(|pid| is_process_running(pid) == Some(false)) {
            return mark_sa3_lora_training_failed(status_path,
                "The app that owned native training exited. Saved checkpoint pairs remain available for resume.", state.launcher_pid);
        }
        return Ok(());
    }
    let mut monitored_pids = Vec::new();
    for pid in [state.owner_pid, state.launcher_pid, state.pid]
        .into_iter()
        .flatten()
    {
        if !monitored_pids.contains(&pid) {
            monitored_pids.push(pid);
        }
    }
    let Some(missing_pid) = monitored_pids
        .into_iter()
        .find(|pid| is_process_running(*pid) == Some(false))
    else {
        return Ok(());
    };

    let warnings = terminate_discovered_sa3_training_processes(&state);
    let cleanup_suffix = if warnings.is_empty() {
        String::new()
    } else {
        format!(" Process cleanup warning: {}", warnings.join("; "))
    };
    mark_sa3_lora_training_failed(
        status_path,
        &format!(
            "SA3 LoRA training process {missing_pid} is no longer running. The job may have been stopped outside the app; check the training log for details.{cleanup_suffix}"
        ),
        state.launcher_pid.or(state.pid),
    )
}

fn write_sa3_training_cancelled_state(
    status_path: &Path,
    cancel_path: Option<&Path>,
    message: &str,
) -> Result<(), String> {
    let mut updates = vec![
        ("status", serde_json::json!("cancelled")),
        ("phase", serde_json::json!("cancelled")),
        ("message", serde_json::json!(message)),
        ("error", serde_json::Value::Null),
        ("pid", serde_json::Value::Null),
        ("ownerPid", serde_json::Value::Null),
        ("launcherPid", serde_json::Value::Null),
        ("childPid", serde_json::Value::Null),
    ];
    if let Some(cancel_path) = cancel_path {
        updates.push((
            "cancelPath",
            serde_json::json!(cancel_path.to_string_lossy()),
        ));
    }
    patch_sa3_training_status(status_path, &updates)
}

fn write_cancel_marker(cancel_path: &Path) -> Result<(), String> {
    if let Some(parent) = cancel_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    std::fs::write(cancel_path, "cancelled\n")
        .map_err(|e| format!("Cannot write {}: {}", cancel_path.display(), e))
}

fn terminate_process_tree(pid: u32) -> Result<(), String> {
    if pid == 0 {
        return Ok(());
    }

    #[cfg(target_os = "windows")]
    {
        let mut command = std::process::Command::new("taskkill");
        command.args(["/PID", &pid.to_string(), "/T", "/F"]);
        hide_std_console_window(&mut command);
        let output = command
            .output()
            .map_err(|e| format!("Failed to run taskkill for {}: {}", pid, e))?;
        if output.status.success() {
            return Ok(());
        }
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let normalized = text.to_lowercase();
        if normalized.contains("not found")
            || normalized.contains("not running")
            || normalized.contains("no running instance")
        {
            return Ok(());
        }
        Err(format!("taskkill {} failed: {}", pid, text.trim()))
    }

    #[cfg(not(target_os = "windows"))]
    {
        let output = std::process::Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .output()
            .map_err(|e| format!("Failed to run kill for {}: {}", pid, e))?;
        if output.status.success() {
            Ok(())
        } else {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            Err(format!("kill {} failed: {}", pid, text.trim()))
        }
    }
}

#[cfg(target_os = "windows")]
fn discover_sa3_training_pids(state: &Sa3LoraTrainingState) -> Vec<u32> {
    let mut command = std::process::Command::new("powershell");
    command.args([
        "-NoProfile",
        "-Command",
        "$ErrorActionPreference='SilentlyContinue'; Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -match 'train_lora_job\\.py' -or $_.CommandLine -match 'pre_encode\\.py' -or $_.CommandLine -match 'lora_train\\.py' -or $_.CommandLine -match 'lora_train_lightning\\.py') } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress",
    ]);
    hide_std_console_window(&mut command);
    let output = command.output();

    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let raw = String::from_utf8_lossy(&output.stdout);
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw.trim()) else {
        return Vec::new();
    };

    let mut needles = Vec::new();
    if let Some(job_id) = state.job_id.as_deref().filter(|value| !value.is_empty()) {
        needles.push(job_id.to_lowercase());
    }
    if let Some(run_dir) = state.run_dir.as_deref().filter(|value| !value.is_empty()) {
        needles.push(run_dir.to_lowercase());
    }
    if needles.is_empty() {
        return Vec::new();
    }

    let rows: Vec<serde_json::Value> = match value {
        serde_json::Value::Array(rows) => rows,
        serde_json::Value::Object(_) => vec![value],
        _ => Vec::new(),
    };

    rows.into_iter()
        .filter_map(|row| {
            let command_line = row.get("CommandLine")?.as_str()?.to_lowercase();
            if !needles.iter().any(|needle| command_line.contains(needle)) {
                return None;
            }
            row.get("ProcessId")
                .and_then(|pid| pid.as_u64())
                .and_then(|pid| u32::try_from(pid).ok())
        })
        .collect()
}

fn terminate_discovered_sa3_training_processes(state: &Sa3LoraTrainingState) -> Vec<String> {
    discover_sa3_training_pids(state)
        .into_iter()
        .filter_map(|pid| terminate_process_tree(pid).err())
        .collect()
}

#[cfg(not(target_os = "windows"))]
fn discover_sa3_training_pids(_state: &Sa3LoraTrainingState) -> Vec<u32> {
    Vec::new()
}

#[cfg(target_os = "windows")]
fn discover_carey_ace_training_pids(state: &CareyAceTrainingState) -> Vec<u32> {
    let mut command = std::process::Command::new("powershell");
    command.args([
        "-NoProfile",
        "-Command",
        "$ErrorActionPreference='SilentlyContinue'; Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -match 'train_lora_job\\.py' -or $_.CommandLine -match 'lora_train_lightning\\.py' -or $_.CommandLine -match 'train\\.py') } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress",
    ]);
    hide_std_console_window(&mut command);
    let output = command.output();

    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let raw = String::from_utf8_lossy(&output.stdout);
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw.trim()) else {
        return Vec::new();
    };

    let mut needles = Vec::new();
    if let Some(job_id) = state.job_id.as_deref().filter(|value| !value.is_empty()) {
        needles.push(job_id.to_lowercase());
    }
    if let Some(run_dir) = state.run_dir.as_deref().filter(|value| !value.is_empty()) {
        needles.push(run_dir.to_lowercase());
    }
    if needles.is_empty() {
        return Vec::new();
    }

    let rows: Vec<serde_json::Value> = match value {
        serde_json::Value::Array(rows) => rows,
        serde_json::Value::Object(_) => vec![value],
        _ => Vec::new(),
    };

    rows.into_iter()
        .filter_map(|row| {
            let command_line = row.get("CommandLine")?.as_str()?.to_lowercase();
            if !needles.iter().any(|needle| command_line.contains(needle)) {
                return None;
            }
            row.get("ProcessId")
                .and_then(|pid| pid.as_u64())
                .and_then(|pid| u32::try_from(pid).ok())
        })
        .collect()
}

fn terminate_discovered_carey_ace_training_processes(state: &CareyAceTrainingState) -> Vec<String> {
    discover_carey_ace_training_pids(state)
        .into_iter()
        .filter_map(|pid| terminate_process_tree(pid).err())
        .collect()
}

#[cfg(not(target_os = "windows"))]
fn discover_carey_ace_training_pids(_state: &CareyAceTrainingState) -> Vec<u32> {
    Vec::new()
}

/// Make Carey see its LoRA catalog. The Python wrapper reloads it on request.
/// The C++ server reads its adapters folder once, at startup, so a running one
/// restarts; publishing the catalog's LoRAs is part of every start.
async fn refresh_carey_loras(root: &Path, manager: &ManagerState) {
    let (native, running) = {
        let services = manager.lock().await;
        (services.is_native("carey"), services.is_running("carey"))
    };
    if !native {
        let _ = try_reload_carey_admin().await;
        return;
    }
    if !running {
        if let Err(error) = carey_training::publish_catalog_adapters(root)
            .and_then(|_| carey_training::write_adapter_info(root))
        {
            eprintln!("[carey] could not publish LoRAs: {error}");
        }
        return;
    }
    let _ = manager.lock().await.stop("carey");
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    if let Err(error) = manager.lock().await.start("carey") {
        eprintln!("[carey] could not restart after a LoRA change: {error}");
    }
}

async fn try_reload_carey_admin() -> bool {
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .build()
    {
        Ok(client) => client,
        Err(_) => return false,
    };

    match client
        .post("http://localhost:8003/admin/reload")
        .send()
        .await
    {
        Ok(response) => response.status().is_success(),
        Err(_) => false,
    }
}

/// Ask a running SA3 service to re-apply its LoRA adapters.
///
/// SA3 bakes adapters into the pipeline at load time (api.py `load_pipeline` ->
/// `loaded.load_lora(paths)`), so rewriting the catalog/registry on disk does not
/// affect a service that is already running — switching a checkpoint would
/// silently keep serving the previously loaded adapter until a manual restart.
/// `/reload` does `load_pipeline(force=True)`, so this is a full model reload and
/// takes a while; it returns 409 when a generation is in flight. A false return
/// just means "not reloaded" (service down, busy, or timed out) and is not fatal.
async fn try_reload_sa3_admin() -> bool {
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(180))
        .build()
    {
        Ok(client) => client,
        Err(_) => return false,
    };

    match client.post("http://localhost:8006/reload").send().await {
        Ok(response) => {
            let status = response.status();
            if status.as_u16() == 409 {
                log::warn!(
                    "SA3 service was busy generating; LoRA adapters were not reloaded. \
                     Restart the SA3 service to apply the change."
                );
            }
            status.is_success()
        }
        Err(_) => false,
    }
}

async fn stop_application_workloads(manager: &ManagerState) {
    if let Err(error) = cancel_carey_ace_lora_training() {
        log::warn!("Could not cancel ACE-Step training during app quit: {error}");
    }
    if let Err(error) = cancel_sa3_lora_training_impl() {
        log::warn!("Could not cancel SA3 LoRA training during app quit: {error}");
    }
    if let Err(error) = cancel_sa3_autolabel() {
        log::warn!("Could not cancel SA3 auto-label during app quit: {error}");
    }
    manager.lock().await.stop_all();
}

/// The default height shows the whole service list. On a screen too short for
/// it, shrink the window to the monitor's work area and center it, so its
/// bottom edge never opens under the taskbar.
fn fit_window_to_work_area(window: &tauri::WebviewWindow) {
    let (Ok(Some(monitor)), Ok(outer), Ok(inner)) =
        (window.current_monitor(), window.outer_size(), window.inner_size())
    else {
        return;
    };
    let available = monitor.work_area().size.height;
    if outer.height <= available {
        return;
    }
    let frame = outer.height.saturating_sub(inner.height);
    let height = available.saturating_sub(frame);
    if let Err(error) = window.set_size(tauri::PhysicalSize::new(inner.width, height)) {
        log::warn!("Could not fit the window to the screen: {error}");
        return;
    }
    let _ = window.center();
}

async fn quit_application(handle: &tauri::AppHandle, manager: &ManagerState) {
    stop_application_workloads(manager).await;
    handle.exit(0);
}

pub(crate) fn melodyflow_use_flash_attn_enabled() -> bool {
    if option_env!("VITE_ENABLE_MELODYFLOW_FA2_TOGGLE").unwrap_or("1") == "0" {
        return false;
    }
    read_app_settings().melodyflow_use_flash_attn
}

pub(crate) fn gary_use_fp16_enabled() -> bool {
    read_app_settings().gary_use_fp16
}

pub(crate) fn carey_use_xl_models_enabled() -> bool {
    read_app_settings().carey_use_xl_models
}

pub(crate) fn carey_use_scrag_vae_enabled() -> bool {
    read_app_settings().carey_use_scrag_vae
}

pub(crate) fn sa3_use_decoder_lora_enabled() -> bool {
    read_app_settings().sa3_use_decoder_lora
}

/// Where a service's backend choice is kept: services that share a runtime
/// bundle share one choice, under the bundle's name, because the runtime they
/// all launch is installed for exactly one backend.
pub(crate) fn native_backend_key(service_id: &str) -> String {
    manifest::bundled()
        .services
        .iter()
        .find(|service| service.id == service_id)
        .and_then(|service| service.native.as_ref()?.bundle.clone())
        .unwrap_or_else(|| service_id.to_string())
}

/// "auto" unless the user picked a backend for this native service's runtime.
pub(crate) fn native_backend_preference(service_id: &str) -> String {
    read_app_settings()
        .native_backends
        .get(&native_backend_key(service_id))
        .cloned()
        .unwrap_or_else(|| "auto".to_string())
}

/// The yuey tier to launch with. yue2-server on its own prefers precision,
/// which on an 8 GB card with BF16 downloaded means running out of memory, so
/// gary4local always names one: the chosen tier if it is downloaded, else the
/// runtime check's recommendation, else the smallest tier that is present.
pub(crate) fn yuey_launch_encoding(models_dir: &Path, native_dir: &Path) -> Option<String> {
    let installed =
        model_manager::yuey_installed_tiers(&model_manager::yuey_models_dir_in(models_dir));
    choose_yuey_encoding(
        &installed,
        &read_app_settings().yuey_encoding,
        native_runtime::recommended_encoding(native_dir).as_deref(),
    )
}

/// Why yuey cannot start yet, if it cannot: a server without its models
/// answers every request with "no GGUF", which reads as a broken install.
pub(crate) fn yuey_missing_models(models_dir: &Path) -> Option<String> {
    let dir = model_manager::yuey_models_dir_in(models_dir);
    let shared_ready = model_manager::yuey_files(model_manager::YUEY_SHARED_MODEL_ID)
        .unwrap_or_default()
        .iter()
        .all(|file| dir.join(file).is_file());
    let tier_ready = !model_manager::yuey_installed_tiers(&dir).is_empty();
    match (shared_ready, tier_ready) {
        (true, true) => None,
        (false, false) if acemusic_audio::yuey_files_present(&dir) => Some(
            "only the tools ACE Music borrows are installed. download yuey's own models to use it".to_string(),
        ),
        (false, false) => Some("needs its models: the shared components and a tier".to_string()),
        (false, true) => Some("needs its shared components".to_string()),
        (true, false) => Some("needs a generation tier".to_string()),
    }
}

/// The published tier to fetch for a recommendation. yue2-server can
/// recommend Q5_K_M, which is not published yet; the next smaller tier that
/// is published is the safe substitute.
fn yuey_default_tier(recommended: Option<&str>) -> &'static str {
    recommended
        .and_then(gary4local_core::model_catalog::recommended_yuey_tier)
        .unwrap_or("Q4_K_M")
}

/// Fetch whatever yuey still needs to generate: the shared components, and
/// the recommended tier unless some tier is already downloaded. Runs only
/// when requested from the yuey panel. Returns the entries it queued.
async fn queue_yuey_default_models(handle: &tauri::AppHandle) -> Result<Vec<String>, String> {
    let manager = handle.state::<ManagerState>().inner().clone();
    let model_mgr = handle.state::<ModelState>().inner().clone();
    let native_dir = {
        let mgr = manager.lock().await;
        let (def, native_dir) = mgr
            .native_service("yuey")
            .ok_or_else(|| "yuey is not in this build's manifest".to_string())?;
        native_runtime::installed("yuey", &native_dir, &def.executable)
            .map(|install| install.dir)
            .unwrap_or(native_dir)
    };

    let mut queued = Vec::new();
    let dest_dir = {
        let mut mgr = model_mgr.lock().await;
        let models = mgr.get_yuey_models();
        let downloaded = |id: &str| {
            models.iter().any(|model| {
                model.id == id
                    && matches!(
                        model.status,
                        model_manager::ModelStatus::Downloaded
                            | model_manager::ModelStatus::Downloading
                    )
            })
        };
        let any_tier = models.iter().any(|model| {
            model.size_category.as_deref() == Some("tier")
                && matches!(
                    model.status,
                    model_manager::ModelStatus::Downloaded
                        | model_manager::ModelStatus::Downloading
                )
        });
        if !downloaded(model_manager::YUEY_SHARED_MODEL_ID) {
            queued.push(model_manager::YUEY_SHARED_MODEL_ID.to_string());
        }
        if !any_tier {
            let recommended = native_runtime::recommended_encoding(&native_dir);
            queued.push(format!(
                "yuey::{}",
                yuey_default_tier(recommended.as_deref())
            ));
        }
        for id in &queued {
            mgr.set_download_started(id);
        }
        mgr.yuey_models_dir()
    };
    if queued.is_empty() {
        return Ok(queued);
    }
    model_manager::emit_model_status(&model_mgr, handle).await;

    // One after the other, so the first finishes rather than both crawling.
    let ids = queued.clone();
    let handle = handle.clone();
    tauri::async_runtime::spawn(async move {
        for id in ids {
            let Some(files) = model_manager::yuey_files(&id) else {
                continue;
            };
            let _ = native_models::download_hf_files(
                id,
                model_manager::YUEY_REPO.to_string(),
                files,
                dest_dir.clone(),
                model_mgr.clone(),
                handle.clone(),
            )
            .await;
        }
    });
    Ok(queued)
}

#[tauri::command]
async fn download_yuey_default_models(app_handle: tauri::AppHandle) -> Result<Vec<String>, String> {
    queue_yuey_default_models(&app_handle).await
}

fn choose_yuey_encoding(
    installed: &[&str],
    chosen: &str,
    recommended: Option<&str>,
) -> Option<String> {
    if !chosen.is_empty() && installed.contains(&chosen) {
        return Some(chosen.to_string());
    }
    if let Some(recommended) = recommended.filter(|tier| installed.contains(tier)) {
        return Some(recommended.to_string());
    }
    // Tiers are listed smallest first.
    installed.first().map(|tier| tier.to_string())
}

#[cfg(test)]
mod yuey_encoding_tests {
    use super::choose_yuey_encoding;

    #[test]
    fn a_downloaded_choice_wins() {
        assert_eq!(
            choose_yuey_encoding(&["Q4_K_M", "BF16"], "BF16", Some("Q4_K_M")).as_deref(),
            Some("BF16")
        );
    }

    #[test]
    fn a_choice_that_is_not_downloaded_falls_to_the_recommendation() {
        assert_eq!(
            choose_yuey_encoding(&["Q4_K_M", "Q8_0"], "BF16", Some("Q8_0")).as_deref(),
            Some("Q8_0")
        );
    }

    #[test]
    fn the_default_tier_is_the_recommendation_when_it_is_published() {
        assert_eq!(super::yuey_default_tier(Some("Q8_0")), "Q8_0");
        assert_eq!(super::yuey_default_tier(Some("BF16")), "BF16");
        assert_eq!(super::yuey_default_tier(Some("Q4_K_M")), "Q4_K_M");
    }

    #[test]
    fn an_unpublished_recommendation_falls_to_the_next_smaller_tier() {
        // yue2-server recommends Q5_K_M for 10-12 GB cards; it is not published yet.
        assert_eq!(super::yuey_default_tier(Some("Q5_K_M")), "Q4_K_M");
        assert_eq!(super::yuey_default_tier(None), "Q4_K_M");
        assert_eq!(super::yuey_default_tier(Some("F32")), "Q4_K_M");
    }

    #[test]
    fn with_no_usable_hint_the_smallest_downloaded_tier_is_safest() {
        assert_eq!(
            choose_yuey_encoding(&["Q4_K_M", "BF16"], "", Some("Q8_0")).as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(choose_yuey_encoding(&[], "", None), None);
    }
}

pub(crate) fn yuey_generation_env(yuey_models: &Path) -> Vec<(&'static str, String)> {
    yuey_generation_env_for(&read_app_settings().yuey_generation, yuey_models)
}

fn yuey_generation_env_for(settings: &YueyGenerationSettings, yuey_models: &Path) -> Vec<(&'static str, String)> {
    vec![
        ("YUE2_INSTRUMENTAL_METHOD", settings.instrumental_method.clone()),
        (
            "YUE2_USE_INSTRUMENTAL_ADAPTER",
            if settings.instrumental_adapter { "1" } else { "0" }.to_string(),
        ),
        ("YUE2_NATURAL_MAX_SECONDS", settings.natural_max_seconds.to_string()),
        (
            "YUE2_SEMANTIC_TOKENIZER",
            yuey_tokenizer::launch_name(&settings.semantic_tokenizer, yuey_models).to_string(),
        ),
        ("YUE2_SPLICE_SOURCE", if settings.splice_source { "1" } else { "0" }.to_string()),
    ]
}

pub(crate) fn darius_generation_env() -> Vec<(&'static str, String)> {
    darius_generation_env_for(&read_app_settings().darius_generation)
}

fn darius_generation_env_for(settings: &DariusGenerationSettings) -> Vec<(&'static str, String)> {
    vec![("MRT_MAX_SECONDS", settings.max_seconds.to_string())]
}

fn acemusic_natural_max_seconds() -> String {
    AceMusicGenerationSettings::new(read_app_settings().acemusic_generation.natural_max_seconds)
        .natural_max_seconds.to_string()
}

#[cfg(test)]
#[test]
fn acemusic_natural_length_defaults_and_saved_overrides() {
    let settings: AppSettings = serde_json::from_str("{}").unwrap();
    assert_eq!(settings.acemusic_generation.natural_max_seconds, 120);
    let settings: AppSettings = serde_json::from_value(serde_json::json!({
        "acemusicGeneration": { "naturalMaxSeconds": 180 },
    })).unwrap();
    assert_eq!(settings.acemusic_generation.natural_max_seconds, 180);
    assert_eq!(AceMusicGenerationSettings::new(90).natural_max_seconds, 120);
    assert_eq!(AceMusicGenerationSettings::new(900).natural_max_seconds, 600);
}

#[cfg(test)]
mod darius_generation_tests {
    use super::*;

    #[test]
    fn the_default_is_the_servers_own_ceiling() {
        assert_eq!(
            darius_generation_env_for(&DariusGenerationSettings::default()),
            vec![("MRT_MAX_SECONDS", "600".to_string())]
        );
        let settings: AppSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(settings.darius_generation, DariusGenerationSettings::default());
    }

    #[test]
    fn a_saved_limit_is_held_to_what_the_server_accepts() {
        let save = |seconds| {
            let mut settings = DariusGenerationSettings::default();
            merge_darius_generation_settings(
                &mut settings,
                DariusGenerationSettingsPatch { max_seconds: Some(seconds) },
            );
            settings.max_seconds
        };
        assert_eq!(save(120), 120);
        assert_eq!(save(0), 10);
        assert_eq!(save(5000), 600);
    }
}

#[cfg(test)]
mod yuey_generation_tests {
    use super::*;

    #[test]
    fn defaults_match_the_remote_backend() {
        let env = yuey_generation_env_for(&YueyGenerationSettings::default(), Path::new("no-models"));
        assert_eq!(
            env,
            vec![
                ("YUE2_INSTRUMENTAL_METHOD", "transfer".to_string()),
                ("YUE2_USE_INSTRUMENTAL_ADAPTER", "1".to_string()),
                ("YUE2_NATURAL_MAX_SECONDS", "96".to_string()),
                ("YUE2_SEMANTIC_TOKENIZER", "mothersuperior-v9".to_string()),
                ("YUE2_SPLICE_SOURCE", "0".to_string()),
            ]
        );
    }

    #[test]
    fn a_settings_file_without_the_group_reads_as_defaults() {
        let settings: AppSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(settings.yuey_generation, YueyGenerationSettings::default());
    }

    fn migrated(json: &str) -> YueyGenerationSettings {
        let mut settings: YueyGenerationSettings = serde_json::from_str(json).unwrap();
        settings.migrate();
        settings
    }

    #[test]
    fn the_old_default_saved_by_a_pre_release_moves_to_the_new_one() {
        let settings = migrated(r#"{"naturalMaxSeconds":180}"#);
        assert_eq!(settings.natural_max_seconds, 96);
        assert_eq!(settings.natural_default_revision, YUEY_NATURAL_DEFAULT_REVISION);
    }

    #[test]
    fn a_ceiling_someone_chose_survives_the_migration() {
        assert_eq!(migrated(r#"{"naturalMaxSeconds":240}"#).natural_max_seconds, 240);
        // 180 chosen after the default changed is a choice, not the old default.
        assert_eq!(
            migrated(r#"{"naturalMaxSeconds":180,"naturalDefaultRevision":1}"#)
                .natural_max_seconds,
            180
        );
    }

    #[test]
    fn merge_keeps_values_the_server_accepts() {
        let mut settings = YueyGenerationSettings::default();
        merge_yuey_generation_settings(
            &mut settings,
            YueyGenerationSettingsPatch {
                instrumental_method: Some(" Rest ".to_string()),
                instrumental_adapter: Some(false),
                natural_max_seconds: Some(96),
                semantic_tokenizer: Some("wannabe-v3".to_string()),
                splice_source: Some(true),
            },
        );
        assert_eq!(settings.semantic_tokenizer, "wannabe-v3");
        assert!(yuey_generation_env_for(&settings, Path::new("no-models"))
            .contains(&("YUE2_SPLICE_SOURCE", "1".to_string())));
        assert_eq!(settings.instrumental_method, "rest");
        assert!(!settings.instrumental_adapter);
        assert_eq!(settings.natural_max_seconds, 96);

        merge_yuey_generation_settings(
            &mut settings,
            YueyGenerationSettingsPatch {
                instrumental_method: Some("hum".to_string()),
                instrumental_adapter: None,
                natural_max_seconds: Some(5000),
                semantic_tokenizer: Some("wannabe-v4".to_string()),
                splice_source: None,
            },
        );
        assert_eq!(settings.semantic_tokenizer, "wannabe-v3");
        assert_eq!(settings.instrumental_method, "rest");
        assert!(!settings.instrumental_adapter);
        assert_eq!(settings.natural_max_seconds, 600);
        assert!(settings.splice_source, "a save that leaves it out keeps it");

        merge_yuey_generation_settings(
            &mut settings,
            YueyGenerationSettingsPatch { natural_max_seconds: Some(0), ..Default::default() },
        );
        assert_eq!(settings.natural_max_seconds, 30);
    }
}

pub(crate) fn sa3_loudness_env() -> Vec<(&'static str, String)> {
    let settings = read_app_settings().sa3_loudness;
    let tail_pad = settings.continuation_tail_pad;
    vec![
        ("SA3_PEAK_NORMALIZE_DB", settings.peak_normalize_db),
        ("SA3_LIMITER_CEILING_DB", settings.limiter_ceiling_db),
        ("SA3_LATENT_RESCALE", settings.latent_rescale),
        ("SA3_LATENT_SHIFT", settings.latent_shift),
        ("SA3_LATENT_TARGET_STD", settings.latent_target_std),
        ("SA3_TAIL_PAD_SECONDS", tail_pad.clone()),
        ("SA3_CONTINUE_TAIL_PAD", tail_pad),
        (
            "SA3_CONTINUE_SPLICE_SOURCE",
            if settings.continuation_splice_source {
                "1".to_string()
            } else {
                "0".to_string()
            },
        ),
        (
            "SA3_CONTINUE_SPLICE_XFADE",
            settings.continuation_splice_xfade,
        ),
        (
            "SA3_CONTINUE_SPLICE_GAIN_MATCH",
            if settings.continuation_splice_gain_match {
                "1".to_string()
            } else {
                "0".to_string()
            },
        ),
        (
            "SA3_CONTINUE_MASK_OVERLAP",
            settings.continuation_mask_overlap,
        ),
    ]
}

/// Generate a small colored circle image (16x16 RGBA) for tray menu icons.
fn make_dot_icon(r: u8, g: u8, b: u8) -> Image<'static> {
    const SIZE: u32 = 16;
    const CENTER: f32 = 7.5;
    const RADIUS: f32 = 6.0;
    let mut rgba = vec![0u8; (SIZE * SIZE * 4) as usize];

    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = x as f32 - CENTER;
            let dy = y as f32 - CENTER;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = ((y * SIZE + x) * 4) as usize;
            if dist <= RADIUS {
                // Smooth edge with 1px anti-aliasing
                let alpha = if dist > RADIUS - 1.0 {
                    ((RADIUS - dist) * 255.0) as u8
                } else {
                    255
                };
                rgba[idx] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = alpha;
            }
        }
    }

    Image::new_owned(rgba, SIZE, SIZE)
}

/// Get the dot icon for a service status.
fn status_dot_icon(status: &str) -> Image<'static> {
    match status {
        "running" => make_dot_icon(0x4C, 0xAF, 0x50),  // green
        "starting" => make_dot_icon(0xFF, 0xC1, 0x07), // amber/yellow
        "failed" => make_dot_icon(0xF4, 0x43, 0x36),   // red
        _ => make_dot_icon(0x9E, 0x9E, 0x9E),          // grey
    }
}

fn tray_menu_signature(services: &[service_manager::ServiceInfo]) -> String {
    services
        .iter()
        .map(|svc| format!("{}:{}:{}", svc.id, svc.status, svc.display_name))
        .collect::<Vec<_>>()
        .join("|")
}

/// Rebuild the system tray menu to reflect current service statuses.
/// Call this after acquiring service info (avoids locking the mutex here).
async fn rebuild_tray_menu(app_handle: &tauri::AppHandle, manager: &ManagerState) {
    let services = {
        let mgr = manager.lock().await;
        mgr.get_service_info()
    };
    if let Err(error) = rebuild_tray_menu_with_info(app_handle, &services) {
        log::error!("Failed to rebuild tray menu: {}", error);
        append_startup_diagnostic(&format!("Failed to rebuild tray menu: {}", error));
    }
}

/// Inner sync function that builds the tray menu from pre-fetched service info.
fn rebuild_tray_menu_with_info(
    app_handle: &tauri::AppHandle,
    services: &[service_manager::ServiceInfo],
) -> Result<(), String> {
    let show_item = MenuItemBuilder::with_id("show", "show control center")
        .build(app_handle)
        .map_err(|error| format!("Cannot build tray show item: {}", error))?;
    let quit_item = MenuItemBuilder::with_id("quit", "quit (stop all services)")
        .build(app_handle)
        .map_err(|error| format!("Cannot build tray quit item: {}", error))?;
    let sep1 = PredefinedMenuItem::separator(app_handle)
        .map_err(|error| format!("Cannot build tray separator: {}", error))?;
    let sep2 = PredefinedMenuItem::separator(app_handle)
        .map_err(|error| format!("Cannot build tray separator: {}", error))?;

    let mut menu_builder = MenuBuilder::new(app_handle).item(&show_item).item(&sep1);

    for svc in services {
        let is_running = svc.status == "running" || svc.status == "starting";
        let action = if is_running { "stop" } else { "start" };
        let label = format!("{} - {}", svc.display_name, action);
        let item_id = format!("svc_{}", svc.id);
        let icon = status_dot_icon(&svc.status);
        let item = IconMenuItemBuilder::with_id(item_id, label)
            .icon(icon)
            .build(app_handle)
            .map_err(|error| format!("Cannot build tray service item for {}: {}", svc.id, error))?;
        menu_builder = menu_builder.item(&item);
    }

    let menu = menu_builder
        .item(&sep2)
        .item(&quit_item)
        .build()
        .map_err(|error| format!("Cannot build tray menu: {}", error))?;

    if let Some(tray) = app_handle.tray_by_id(&TrayIconId::new("main-tray")) {
        tray.set_menu(Some(menu))
            .map_err(|error| format!("Cannot set tray menu: {}", error))?;
    }

    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(target_os = "linux")]
    linux_desktop::configure_renderer();

    install_panic_diagnostics();

    let webview2_user_data_folder = configure_webview2_user_data_folder();

    let builder = tauri::Builder::default()
        .plugin(
            tauri_plugin_log::Builder::default()
                .level(log::LevelFilter::Info)
                .build(),
        )
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_dialog::init());
    let builder = if update::app_updater_enabled() {
        builder.plugin(tauri_plugin_updater::Builder::new().build())
    } else {
        builder
    };

    let app = builder
        .setup(move |app| {
            if let Some(folder) = webview2_user_data_folder.as_ref() {
                log::info!("Using WebView2 user data folder: {}", folder.display());
            }

            app.manage(update::PendingNativeUpdate::default());

            // --- Resolve runtime root ---
            // In dev, run directly from the repo.
            // In production, sync bundled services into the selected runtime
            // storage root and run from there so logs/envs/source live in a
            // writable location that can be moved off the system drive.
            let bundle_root = if cfg!(debug_assertions) {
                let exe_dir = std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|p| p.to_path_buf()));
                exe_dir
                    .as_ref()
                    .and_then(|d| d.ancestors().find(|a| a.join("services").is_dir()))
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::env::current_dir().unwrap())
            } else {
                let resource_dir = app.path().resource_dir().map_err(std::io::Error::other)?;
                resolve_bundle_root_from_resource_dir(&resource_dir)
                    .map_err(std::io::Error::other)?
            };

            let runtime_root = if cfg!(debug_assertions) {
                bundle_root.clone()
            } else {
                let runtime_root = storage::resolve_startup_runtime_root();
                if let Err(error) = sync_bundled_services_to_runtime(&bundle_root, &runtime_root) {
                    let message = format!("Runtime service sync failed: {}", error);
                    log::error!("{}", message);
                    append_startup_diagnostic(&message);

                    let manifest_path = runtime_root
                        .join("services")
                        .join("manifests")
                        .join("services.json");
                    if !manifest_path.exists() {
                        return Err(std::io::Error::other(message).into());
                    }
                }
                runtime_root
            };
            storage::set_active_runtime_root(&runtime_root);

            let manifest_path = runtime_root
                .join("services")
                .join("manifests")
                .join("services.json");
            log::info!("Loading manifest from: {}", manifest_path.display());

            let (mut services, native_runtimes) = match manifest::load_manifest(&manifest_path) {
                Ok(manifest) => (manifest.services, manifest.native_runtimes),
                Err(e) => {
                    log::error!("Failed to load manifest: {}", e);
                    (Vec::new(), HashMap::new())
                }
            };
            if !services.iter().any(|service| service.id == "darius") {
                if let Some(preview) = std::env::var_os("GARY4LOCAL_NATIVE_PACKAGE_DIR")
                    .and_then(|dir| native_runtime::local_darius_preview(
                        std::path::Path::new(&dir), native_runtime::current_platform()))
                {
                    services.push(preview);
                }
            }

            let mut models = ModelManager::new(runtime_root.clone());
            if services.iter().any(|service| service.id == "darius") {
                models.enable_darius_catalog();
            }
            let mut service_manager = ServiceManager::new(services, runtime_root.clone());
            service_manager.set_native_runtimes(native_runtimes);
            let manager = Arc::new(Mutex::new(service_manager));
            app.manage(manager.clone());

            let model_mgr = Arc::new(Mutex::new(models));
            app.manage(model_mgr.clone());

            // Store runtime_root for model downloads
            app.manage(runtime_root.clone());

            // --- System tray with Gary icon + per-service controls ---
            let handle = app.handle().clone();
            let tray_manager = manager.clone();

            // Reuse Tauri's compile-time validated icon. Decoding a mutable
            // runtime PNG here previously made Windows tray startup fragile.
            let tray_icon = app.default_window_icon().cloned();

            // Build tray menu with per-service items
            let show_item = MenuItemBuilder::with_id("show", "show control center").build(app)?;
            let quit_item =
                MenuItemBuilder::with_id("quit", "quit (stop all services)").build(app)?;

            let mut menu_builder = MenuBuilder::new(app)
                .item(&show_item)
                .item(&PredefinedMenuItem::separator(app)?);

            // Add a menu item for each service
            {
                let mgr = manager.blocking_lock();
                let services = mgr.get_service_info();
                for svc in &services {
                    let is_running = svc.status == "running" || svc.status == "starting";
                    let action = if is_running { "stop" } else { "start" };
                    let label = format!("{} - {}", svc.display_name, action);
                    let item_id = format!("svc_{}", svc.id);
                    let icon = status_dot_icon(&svc.status);
                    let item = IconMenuItemBuilder::with_id(item_id, label)
                        .icon(icon)
                        .build(app)?;
                    menu_builder = menu_builder.item(&item);
                }
            }

            let tray_menu = menu_builder
                .item(&PredefinedMenuItem::separator(app)?)
                .item(&quit_item)
                .build()?;

            let mut tray_builder = TrayIconBuilder::with_id("main-tray")
                .tooltip("gary4local")
                .menu(&tray_menu)
                .on_menu_event(
                    move |app_handle: &tauri::AppHandle, event: tauri::menu::MenuEvent| {
                        let event_id = event.id().as_ref().to_string();
                        match event_id.as_str() {
                            "show" => {
                                if let Some(window) = app_handle.get_webview_window("main") {
                                    let _ = window.show();
                                    let _ = window.set_focus();
                                }
                            }
                            "quit" => {
                                let mgr = tray_manager.clone();
                                let handle = app_handle.clone();
                                tauri::async_runtime::spawn(async move {
                                    quit_application(&handle, &mgr).await;
                                });
                            }
                            id if id.starts_with("svc_") => {
                                let service_id = id.strip_prefix("svc_").unwrap().to_string();
                                let mgr = tray_manager.clone();
                                let handle = app_handle.clone();
                                tauri::async_runtime::spawn(async move {
                                    let mut m = mgr.lock().await;
                                    let is_running = m.is_running(&service_id);
                                    if is_running {
                                        let _ = m.stop(&service_id);
                                        drop(m);
                                    } else {
                                        drop(m);
                                        if let Err(error) = start_service_ready(service_id.clone(), handle.clone()).await {
                                            log::error!("Cannot start {service_id}: {error}");
                                        }
                                    }
                                    // Emit updated status
                                    let info = mgr.lock().await.get_service_info();
                                    let _ = handle.emit("services-updated", &info);
                                    // Rebuild tray menu to reflect new state
                                    rebuild_tray_menu(&handle, &mgr).await;
                                });
                            }
                            _ => {}
                        }
                    },
                );

            if let Some(icon) = tray_icon {
                tray_builder = tray_builder.icon(icon);
            }

            tray_builder.build(app)?;

            if let Some(window) = app.get_webview_window("main") {
                fit_window_to_work_area(&window);
            }

            // --- Window close: ask whether to quit or minimize to tray ---
            let close_handle = handle.clone();
            let close_manager = manager.clone();
            if let Some(window) = app.get_webview_window("main") {
                window.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();

                        match read_app_settings().close_action_on_x {
                            CloseActionOnX::Tray => {
                                if let Some(w) = close_handle.get_webview_window("main") {
                                    let _ = w.hide();
                                }
                            }
                            CloseActionOnX::Quit => {
                                let handle = close_handle.clone();
                                let manager = close_manager.clone();
                                tauri::async_runtime::spawn(async move {
                                    quit_application(&handle, &manager).await;
                                });
                            }
                            CloseActionOnX::Ask => {
                                let _ = close_handle.emit("app-close-requested", ());
                            }
                        }
                    }
                });
            } else {
                let message = "Main webview window was not available during setup";
                log::error!("{}", message);
                append_startup_diagnostic(message);
            }

            // --- Background: health check + crash detection polling ---
            let poll_manager = manager.clone();
            let poll_handle = handle.clone();
            tauri::async_runtime::spawn(async move {
                let client = match reqwest::Client::builder().build() {
                    Ok(client) => client,
                    Err(error) => {
                        log::error!("Failed to build health check client: {}", error);
                        return;
                    }
                };
                let initial_info = {
                    let mgr = poll_manager.lock().await;
                    mgr.get_service_info()
                };
                let mut last_tray_signature = tray_menu_signature(&initial_info);

                loop {
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

                    let mut mgr = poll_manager.lock().await;
                    mgr.check_processes();
                    let targets = mgr.take_due_health_targets(std::time::Instant::now());
                    drop(mgr);

                    for target in &targets {
                        let url = format!("http://localhost:{}{}", target.port, target.endpoint);
                        let healthy = match client
                            .get(&url)
                            .timeout(std::time::Duration::from_secs(target.timeout_seconds))
                            .send()
                            .await
                        {
                            Ok(resp) => resp.status().is_success(),
                            Err(_) => false,
                        };

                        let mut mgr = poll_manager.lock().await;
                        mgr.set_health(&target.id, healthy);
                    }

                    let mgr = poll_manager.lock().await;
                    let info = mgr.get_service_info();
                    drop(mgr);
                    let _ = poll_handle.emit("services-updated", &info);

                    // Only rebuild the tray menu when the visible tray state changes.
                    // Replacing the menu every poll tick makes the popup close before
                    // the user can click a service action.
                    let current_tray_signature = tray_menu_signature(&info);
                    if current_tray_signature != last_tray_signature {
                        if let Err(error) = rebuild_tray_menu_with_info(&poll_handle, &info) {
                            log::error!("Failed to rebuild tray menu: {}", error);
                            append_startup_diagnostic(&format!(
                                "Failed to rebuild tray menu: {}",
                                error
                            ));
                        }
                        last_tray_signature = current_tray_signature;
                    }
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_services,
            start_service,
            stop_service,
            restart_service,
            rebuild_env,
            update_native_runtimes,
            get_native_setup_gpus,
            get_service_log,
            get_native_runtime_info,
            get_yuey_tiers,
            download_yuey_default_models,
            acemusic_audio::get_acemusic_audio_status,
            acemusic_audio::install_acemusic_audio_tools,
            darius_audio::get_darius_audio_status,
            darius_audio::install_darius_audio_tools,
            yuey_training::yuey_training_status,
            yuey_training::yuey_training_log,
            yuey_training::yuey_training_delete_run,
            yuey_training::yuey_training_capabilities,
            yuey_training::yuey_training_action,
            yuey_training::yuey_dataset_tracks,
            yuey_loras::yuey_lora_state,
            yuey_loras::yuey_import_lora,
            yuey_loras::yuey_install_gguf,
            yuey_loras::yuey_update_lora,
            yuey_loras::yuey_prepare_loras,
            yuey_training::yuey_dataset_sidecars,
            yuey_training::yuey_save_dataset_sidecars,
            yuey_training::yuey_autolabel_availability,
            yuey_training::yuey_autolabel_state,
            yuey_training::yuey_start_autolabel,
            yuey_training::yuey_cancel_autolabel,
            get_models,
            download_model,
            remove_model,
            get_download_progress,
            fetch_jerry_checkpoints,
            get_carey_lora_state,
            detect_carey_lora_model_family,
            upsert_carey_lora,
            activate_carey_lora_checkpoint,
            remove_carey_lora,
            delete_carey_trained_lora,
            delete_carey_training_checkpoint,
            build_carey_lora_captions,
            get_carey_ace_dataset_sidecars,
            save_carey_ace_dataset_sidecars,
            get_carey_ace_lora_training_state,
            get_carey_ace_lora_name_availability,
            start_carey_ace_lora_training,
            get_carey_training_recommendations,
            cancel_carey_ace_lora_training,
            get_sa3_lora_state,
            upsert_sa3_lora,
            activate_sa3_lora_checkpoint,
            remove_sa3_lora,
            delete_sa3_trained_lora,
            build_sa3_lora_prompts,
            get_sa3_dataset_sidecars,
            save_sa3_dataset_sidecars,
            suggest_sa3_track_metadata,
            get_sa3_autolabel_availability,
            get_sa3_autolabel_state,
            start_sa3_autolabel,
            cancel_sa3_autolabel,
            open_sa3_training_reference,
            get_sa3_lora_training_state,
            get_sa3_lora_name_availability,
            start_sa3_lora_training,
            cancel_sa3_lora_training,
            get_hf_token,
            save_hf_token,
            delete_hf_token,
            get_runtime_storage_info,
            get_migration_profile,
            get_native_model_recommendations,
            get_migration_preview,
            get_native_runtime_selection,
            select_native_model,
            activate_native_runtime,
            cleanup_legacy_installation,
            prepare_native_runtime,
            install_shared_runtime,
            get_runtime_activity,
            get_native_model_catalog,
            prepare_native_models,
            get_sa3_native_lora_state,
            import_sa3_native_lora,
            get_sa3_registry_installed,
            browse_sa3_lora_registry,
            install_sa3_registry_lora,
            open_registry_link,
            get_sa3_share_dice,
            share_sa3_lora,
            get_sa3_shared_loras,
            refresh_sa3_shared_loras,
            withdraw_sa3_shared_lora,
            dismiss_sa3_shared_lora,
            update_sa3_native_lora,
            get_sa3_native_decoder_state,
            prepare_sa3_native_decoder,
            prepare_sa3_native_loras,
            select_sa3_native_checkpoint,
            get_sa3_native_resume_options,
            get_carey_native_resume_points,
            get_carey_native_resume_options,
            get_runtime_cache_info,
            clear_uv_cache,
            get_service_envs,
            reclaim_duplicate_blobs,
            remove_service_env,
            save_runtime_storage_root,
            reset_runtime_storage_root,
            get_legacy_storage_maintenance_info,
            migrate_legacy_loras,
            migrate_storage_loras_to_pending_root,
            cleanup_legacy_storage,
            restart_application,
            get_app_settings,
            save_app_settings,
            check_for_app_update,
            install_app_update,
            resolve_close_request,
            open_url,
            reveal_path,
        ])
        .build(tauri::generate_context!())
        .unwrap_or_else(|error| {
            let message = format!("error while running tauri application: {}", error);
            log::error!("{}", message);
            append_startup_diagnostic(&message);
            eprintln!("{}", message);
            std::process::exit(1);
        });

    app.run(|handle, event| {
        // AppKit's Command-Q and native Quit menu go straight to Tauri's Exit event.
        // Wait for cleanup here because the process exits when this handler returns.
        if cfg!(target_os = "macos") && matches!(event, tauri::RunEvent::Exit) {
            let manager = handle.state::<ManagerState>().inner().clone();
            tauri::async_runtime::block_on(stop_application_workloads(&manager));
        }
    });
}

#[tauri::command]
async fn get_services(
    manager: tauri::State<'_, ManagerState>,
) -> Result<Vec<service_manager::ServiceInfo>, String> {
    let mut mgr = manager.lock().await;
    mgr.check_processes();
    Ok(mgr.get_service_info())
}

#[tauri::command]
async fn start_service(
    service_id: String,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    start_service_ready(service_id, app_handle).await
}

/// A fresh native install with one complete model choice needs no separate
/// Use click. Reuse the explicit activation's workload guards, and its proof
/// when there is Python to migrate from; failure returns before a public
/// service is launched. Never remove user data.
async fn start_service_ready(service_id: String, app_handle: tauri::AppHandle) -> Result<(), String> {
    let manager = app_handle.state::<ManagerState>();
    let (encoding, native) = {
        let services = manager.lock().await;
        (services.start_activation(&service_id)?, services.is_native(&service_id))
    };
    let handle = &app_handle;
    let id = &service_id;
    native_start::complete(encoding, move |encoding| async move {
        if native {
            select_native_model(id.clone(), encoding, handle.state(), handle.state(), handle.clone()).await?;
        } else {
            activate_native_runtime(id.clone(), encoding, handle.state(), handle.state(), handle.clone()).await?;
            // Match Models' existing fresh-install Use behavior. Only unchanged
            // bundled source (or an empty cleanup) can finish automatically;
            // environments, weights, warnings and Python-only features require
            // the existing explicit review. The token is rechecked by cleanup.
            let preview = get_migration_preview(id.clone(), handle.state(), handle.state()).await?;
            if preview.only_bundled_code() {
                let cleanup = cleanup_legacy_installation(id.clone(), preview.cleanup_token,
                    handle.state(), handle.state(), handle.state(), handle.clone()).await?;
                if !cleanup.errors.is_empty() { return Err(cleanup.errors.join("\n")); }
            }
        }
        Ok(())
    }, || async {
        let result = manager.lock().await.start(&service_id).map_err(|error| error.to_string());
        emit_status(manager.inner(), &app_handle).await;
        result
    }).await
}

#[tauri::command]
async fn stop_service(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
) -> Result<(), String> {
    let mut mgr = manager.lock().await;
    mgr.stop(&service_id).map_err(|e| e.to_string())
}

#[tauri::command]
async fn restart_service(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    let mut mgr = manager.lock().await;
    mgr.stop(&service_id).ok();
    drop(mgr);
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    start_service_ready(service_id, app_handle).await
}

#[tauri::command]
async fn rebuild_env(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    let build_info = {
        let mut mgr = manager.lock().await;
        let info = mgr.get_build_info(&service_id)?;
        mgr.set_build_started(&service_id, info.total_steps());
        info
    };

    let sid = service_id.clone();
    let mgr_clone = manager.inner().clone();
    let handle = app_handle.clone();

    tauri::async_runtime::spawn(async move {
        let result = run_build(build_info, mgr_clone.clone(), handle.clone()).await;

        let mut mgr = mgr_clone.lock().await;
        match result {
            Ok(()) => mgr.set_build_done(&sid, None),
            Err(e) => mgr.set_build_done(&sid, Some(e)),
        }

        let info = mgr.get_service_info();
        let _ = handle.emit("services-updated", &info);
    });

    Ok(())
}

#[tauri::command]
async fn get_native_setup_gpus() -> Result<Vec<native_runtime::GpuAdapter>, String> {
    native_runtime::detect_gpus().await
}

/// Install every C++ runtime that is missing or behind the manifest, once per
/// shared runtime, stopping the services on it first. Returns when all are
/// done, with whatever failed.
#[tauri::command]
async fn update_native_runtimes(
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart to use your chosen storage before updating runtimes.".into());
    }
    let outdated = manager.lock().await.outdated_native_runtimes();
    let mut errors = Vec::new();
    for service_id in outdated {
        let info = {
            let mut mgr = manager.lock().await;
            for member in mgr.runtime_members(&service_id) {
                mgr.stop_if_native(&member);
            }
            match mgr.get_native_build_info(&service_id) {
                Ok(info) => {
                    mgr.set_build_started(&service_id, info.total_steps());
                    info
                }
                Err(error) => {
                    errors.push(error);
                    continue;
                }
            }
        };
        let _ = app_handle.emit("select-service", &service_id);
        let result = run_build(info, manager.inner().clone(), app_handle.clone()).await;
        let mut mgr = manager.lock().await;
        mgr.set_build_done(&service_id, result.as_ref().err().cloned());
        let _ = app_handle.emit("services-updated", mgr.get_service_info());
        if let Err(error) = result {
            errors.push(format!("{service_id}: {error}"));
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join("\n")) }
}

// ---------------------------------------------------------------------------
// Build pipeline: uv bootstrap -> Python 3.11 -> venv -> install steps
// ---------------------------------------------------------------------------

const WINDOWS_APPLICATION_CONTROL_HELP: &str = "Windows got a little overprotective and blocked this environment's Python from starting.\n\nOpen Windows Security -> App & browser control -> Smart App Control settings, temporarily turn Smart App Control off, then rebuild the environment. You can turn it back on afterward.";

fn is_windows_application_control_block(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    message.contains("an application control policy has blocked this file")
        || message.contains("os error 4551")
}

#[cfg(test)]
mod windows_application_control_tests {
    use super::is_windows_application_control_block;

    #[test]
    fn recognizes_application_control_policy_message() {
        assert!(is_windows_application_control_block(
            "An Application Control policy has blocked this file."
        ));
    }

    #[test]
    fn recognizes_windows_error_code() {
        assert!(is_windows_application_control_block(
            "Failed to query Python interpreter (os error 4551)"
        ));
    }

    #[test]
    fn ignores_unrelated_build_errors() {
        assert!(!is_windows_application_control_block(
            "Failed to resolve package dependencies (exit code 1)"
        ));
    }
}

/// Ensure uv is installed. Returns the path to the uv executable.
async fn ensure_uv(
    service_id: &str,
    manager: &Arc<Mutex<ServiceManager>>,
    handle: &tauri::AppHandle,
    runtime_root: &Path,
) -> Result<String, String> {
    {
        let mut mgr = manager.lock().await;
        mgr.set_build_step(service_id, 0, "Checking for uv package manager...");
        mgr.append_build_log(service_id, "$ uv --version");
    }
    emit_status(manager, handle).await;

    // Check if uv is already on PATH
    let mut check_cmd = tokio::process::Command::new("uv");
    check_cmd.arg("--version");
    apply_runtime_env(&mut check_cmd, runtime_root);
    hide_console_window(&mut check_cmd);
    let check = check_cmd.output().await;

    if let Ok(output) = &check {
        if output.status.success() {
            let version = String::from_utf8_lossy(&output.stdout);
            {
                let mut mgr = manager.lock().await;
                mgr.append_build_log(service_id, &format!("uv found: {}", version.trim()));
            }
            return Ok("uv".to_string());
        }
    }

    // Check common install locations on Windows
    let home = std::env::var("USERPROFILE").unwrap_or_default();
    let cargo_uv = format!("{}\\.cargo\\bin\\uv.exe", home);
    let local_uv = format!("{}\\.local\\bin\\uv.exe", home);

    for path in &[&cargo_uv, &local_uv] {
        if std::path::Path::new(path).exists() {
            let mut check_cmd = tokio::process::Command::new(path);
            check_cmd.arg("--version");
            apply_runtime_env(&mut check_cmd, runtime_root);
            hide_console_window(&mut check_cmd);
            let check = check_cmd.output().await;
            if let Ok(output) = check {
                if output.status.success() {
                    let version = String::from_utf8_lossy(&output.stdout);
                    {
                        let mut mgr = manager.lock().await;
                        mgr.append_build_log(
                            service_id,
                            &format!("uv found at {}: {}", path, version.trim()),
                        );
                    }
                    return Ok(path.to_string());
                }
            }
        }
    }

    // Install uv via PowerShell
    {
        let mut mgr = manager.lock().await;
        mgr.append_build_log(service_id, "uv not found. Installing via PowerShell...");
        mgr.append_build_log(
            service_id,
            "$ powershell -c \"irm https://astral.sh/uv/install.ps1 | iex\"",
        );
    }
    emit_status(manager, handle).await;

    let mut install_cmd = tokio::process::Command::new("powershell");
    install_cmd.args([
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        "irm https://astral.sh/uv/install.ps1 | iex",
    ]);
    apply_runtime_env(&mut install_cmd, runtime_root);
    hide_console_window(&mut install_cmd);
    let install = install_cmd
        .output()
        .await
        .map_err(|e| format!("Failed to run PowerShell uv installer: {}", e))?;

    {
        let mut mgr = manager.lock().await;
        let stdout = String::from_utf8_lossy(&install.stdout);
        let stderr = String::from_utf8_lossy(&install.stderr);
        if !stdout.is_empty() {
            mgr.append_build_log(service_id, &stdout);
        }
        if !stderr.is_empty() {
            mgr.append_build_log(service_id, &stderr);
        }
    }

    if !install.status.success() {
        return Err(
            "Failed to install uv. Please install manually: https://docs.astral.sh/uv/".to_string(),
        );
    }

    // After install, uv should be at ~/.local/bin/uv.exe or ~/.cargo/bin/uv.exe
    for path in &[&local_uv, &cargo_uv] {
        if std::path::Path::new(path).exists() {
            {
                let mut mgr = manager.lock().await;
                mgr.append_build_log(service_id, &format!("uv installed at {}", path));
            }
            return Ok(path.to_string());
        }
    }

    // Try PATH again (installer may have updated it)
    let mut recheck_cmd = tokio::process::Command::new("uv");
    recheck_cmd.arg("--version");
    apply_runtime_env(&mut recheck_cmd, runtime_root);
    hide_console_window(&mut recheck_cmd);
    let recheck = recheck_cmd.output().await;
    if let Ok(output) = recheck {
        if output.status.success() {
            return Ok("uv".to_string());
        }
    }

    Err("uv was installed but cannot be found. Restart the application and try again.".to_string())
}

/// Run the full build pipeline for a service
async fn run_build(
    build_info: service_manager::BuildInfo,
    manager: Arc<Mutex<ServiceManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    // A queued rebuild-all plan may predate SA3 migration. Never let that
    // stale Python plan recreate an environment after native activation.
    manager.lock().await.validate_build_runtime(&build_info)?;
    if build_info.runtime == manifest::ServiceRuntime::Native {
        install_native_runtime(build_info, manager.clone(), handle.clone()).await?;
        // Models are an explicit choice in the service models panel.
        return Ok(());
    }

    let service_id = build_info.service_id.clone();
    let work_dir = &build_info.work_dir;
    let env_dir = &build_info.env_dir;

    // Step 0: Ensure uv is available
    let runtime_root = &build_info.runtime_root;
    let uv = ensure_uv(&service_id, &manager, &handle, runtime_root).await?;

    // Step 1: Create venv with uv (using Python 3.11)
    if !env_dir.exists() {
        {
            let mut mgr = manager.lock().await;
            mgr.set_build_step(
                &service_id,
                1,
                "Installing Python 3.11 and creating venv...",
            );
            mgr.append_build_log(&service_id, &format!("\n$ {} python install 3.11", uv));
        }
        emit_status(&manager, &handle).await;

        // First ensure Python 3.11 is available via uv
        let py_install = run_command_streamed(
            &uv,
            &["python", "install", "3.11"],
            work_dir,
            &service_id,
            &manager,
            runtime_root,
        )
        .await;

        if let Err(e) = py_install {
            let mut mgr = manager.lock().await;
            mgr.append_build_log(&service_id, &format!("Warning: uv python install: {}", e));
            // Non-fatal — Python 3.11 might already be on PATH
        }

        // Create the venv
        {
            let mut mgr = manager.lock().await;
            mgr.append_build_log(
                &service_id,
                &format!("\n$ {} venv --python 3.11 --seed env", uv),
            );
        }
        emit_status(&manager, &handle).await;

        let mut venv_cmd = tokio::process::Command::new(&uv);
        venv_cmd
            .args(["venv", "--python", "3.11", "--seed", "env"])
            .current_dir(work_dir);
        apply_runtime_env(&mut venv_cmd, runtime_root);
        hide_console_window(&mut venv_cmd);
        let venv_output = venv_cmd
            .output()
            .await
            .map_err(|e| format!("Failed to create venv: {}", e))?;

        {
            let mut mgr = manager.lock().await;
            let stdout = String::from_utf8_lossy(&venv_output.stdout);
            let stderr = String::from_utf8_lossy(&venv_output.stderr);
            if !stdout.is_empty() {
                mgr.append_build_log(&service_id, &stdout);
            }
            if !stderr.is_empty() {
                mgr.append_build_log(&service_id, &stderr);
            }
        }

        if !venv_output.status.success() {
            return Err("Failed to create virtual environment with uv".to_string());
        }
    } else {
        let mut mgr = manager.lock().await;
        mgr.set_build_step(&service_id, 1, "Virtual environment already exists");
        mgr.append_build_log(&service_id, "Venv already exists, skipping creation");
    }
    emit_status(&manager, &handle).await;

    let python_exe = env_dir.join("Scripts").join("python.exe");

    // Execute build steps — translate "pip install ..." to "uv pip install ... --python ..."
    for (i, step) in build_info.build_steps.iter().enumerate() {
        let step_num = i + 2; // offset by 2 (uv bootstrap + venv creation)

        // Handle xformers shim specially
        if step == "install_xformers_shim" {
            {
                let mut mgr = manager.lock().await;
                mgr.set_build_step(&service_id, step_num, "Installing xformers SDPA shim...");
                mgr.append_build_log(
                    &service_id,
                    &format!(
                        "\n--- Step {}/{}: install_xformers_shim ---",
                        i + 1,
                        build_info.build_steps.len()
                    ),
                );
            }
            emit_status(&manager, &handle).await;

            service_manager::install_xformers_shim(env_dir)?;

            {
                let mut mgr = manager.lock().await;
                mgr.append_build_log(&service_id, "xformers SDPA shim installed successfully");
            }
            continue;
        }

        // Translate pip commands to uv pip commands
        let (program, args) = if step.starts_with("pip ") {
            // "pip install ..." -> uv pip install ... --python env/Scripts/python.exe
            let pip_args = &step[4..]; // everything after "pip "
            let mut arg_vec: Vec<String> = vec!["pip".to_string()];
            arg_vec.extend(pip_args.split_whitespace().map(|s| s.to_string()));
            arg_vec.push("--python".to_string());
            arg_vec.push(python_exe.to_str().unwrap().to_string());
            (uv.clone(), arg_vec)
        } else {
            let parts: Vec<&str> = step.splitn(2, ' ').collect();
            let args = parts
                .get(1)
                .unwrap_or(&"")
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            (parts[0].to_string(), args)
        };

        let uv_command_str = format!("{} {}", program, args.join(" "));

        // Truncate step label for UI display
        let short_label = if uv_command_str.len() > 70 {
            format!("{}...", &uv_command_str[..67])
        } else {
            uv_command_str.clone()
        };

        {
            let mut mgr = manager.lock().await;
            mgr.set_build_step(
                &service_id,
                step_num,
                &format!(
                    "Step {}/{}: {}",
                    i + 1,
                    build_info.build_steps.len(),
                    short_label
                ),
            );
            mgr.append_build_log(
                &service_id,
                &format!(
                    "\n--- Step {}/{} ---\n$ {}",
                    i + 1,
                    build_info.build_steps.len(),
                    uv_command_str
                ),
            );
        }
        emit_status(&manager, &handle).await;

        // Run the command with streamed output
        let mut child_cmd = tokio::process::Command::new(&program);
        child_cmd
            .args(&args)
            .current_dir(work_dir)
            .env("PYTHONIOENCODING", "utf-8")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        apply_runtime_env(&mut child_cmd, runtime_root);
        hide_console_window(&mut child_cmd);
        let mut child = child_cmd
            .spawn()
            .map_err(|e| format!("Build step failed '{}': {}", uv_command_str, e))?;

        // Stream stdout and stderr, remembering whether Windows Application
        // Control blocked the environment's Python interpreter.
        let application_control_blocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let mgr_stdout = manager.clone();
        let sid_stdout = service_id.clone();
        let stdout_application_control_blocked = application_control_blocked.clone();

        let stdout_task = tauri::async_runtime::spawn(async move {
            if let Some(stdout) = stdout {
                use tokio::io::{AsyncBufReadExt, BufReader};
                let mut reader = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if is_windows_application_control_block(&line) {
                        stdout_application_control_blocked
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    let mut mgr = mgr_stdout.lock().await;
                    mgr.append_build_log(&sid_stdout, &line);
                }
            }
        });

        let mgr_stderr = manager.clone();
        let sid_stderr = service_id.clone();
        let stderr_application_control_blocked = application_control_blocked.clone();

        let stderr_task = tauri::async_runtime::spawn(async move {
            if let Some(stderr) = stderr {
                use tokio::io::{AsyncBufReadExt, BufReader};
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if is_windows_application_control_block(&line) {
                        stderr_application_control_blocked
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    let mut mgr = mgr_stderr.lock().await;
                    mgr.append_build_log(&sid_stderr, &line);
                }
            }
        });

        let _ = stdout_task.await;
        let _ = stderr_task.await;

        let exit_status = child
            .wait()
            .await
            .map_err(|e| format!("Failed to wait for process: {}", e))?;

        if !exit_status.success() {
            let msg = format!(
                "Build step failed (exit code {}): {}",
                exit_status.code().unwrap_or(-1),
                uv_command_str
            );
            let was_application_control_blocked =
                application_control_blocked.load(std::sync::atomic::Ordering::Relaxed);
            {
                let mut mgr = manager.lock().await;
                mgr.append_build_log(&service_id, &format!("\nERROR: {}", msg));
                if was_application_control_blocked {
                    mgr.append_build_log(
                        &service_id,
                        &format!("\n{}", WINDOWS_APPLICATION_CONTROL_HELP),
                    );
                }
            }
            emit_status(&manager, &handle).await;
            if was_application_control_blocked {
                return Err(WINDOWS_APPLICATION_CONTROL_HELP.to_string());
            }
            return Err(msg);
        }

        {
            let mut mgr = manager.lock().await;
            mgr.append_build_log(&service_id, "OK");
        }
        emit_status(&manager, &handle).await;
    }

    {
        let mut mgr = manager.lock().await;
        mgr.append_build_log(
            &service_id,
            &format!("\n=== Build complete for {} ===", service_id),
        );
    }

    Ok(())
}

/// Run a command and stream its output to the build log (non-fatal helper)
async fn run_command_streamed(
    program: &str,
    args: &[&str],
    work_dir: &std::path::Path,
    service_id: &str,
    manager: &Arc<Mutex<ServiceManager>>,
    runtime_root: &Path,
) -> Result<(), String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).current_dir(work_dir);
    apply_runtime_env(&mut cmd, runtime_root);
    hide_console_window(&mut cmd);
    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Failed to run {} {:?}: {}", program, args, e))?;

    {
        let mut mgr = manager.lock().await;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stdout.is_empty() {
            mgr.append_build_log(service_id, &stdout);
        }
        if !stderr.is_empty() {
            mgr.append_build_log(service_id, &stderr);
        }
    }

    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "Command failed with exit code {}",
            output.status.code().unwrap_or(-1)
        ))
    }
}

/// Emit current service status to frontend
async fn emit_status(manager: &Arc<Mutex<ServiceManager>>, handle: &tauri::AppHandle) {
    let mgr = manager.lock().await;
    let info = mgr.get_service_info();
    drop(mgr);
    let _ = handle.emit("services-updated", &info);
}

#[tauri::command]
async fn get_service_log(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
) -> Result<String, String> {
    let mgr = manager.lock().await;
    mgr.get_log(&service_id).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Model management commands
// ---------------------------------------------------------------------------

/// What a native service's runtime is running on, what the install check saw,
/// and which backends this build could switch it to.
#[tauri::command]
async fn get_native_runtime_info(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
) -> Result<native_runtime::NativeRuntimeInfo, String> {
    let (def, native_dir) = {
        let mgr = manager.lock().await;
        mgr.native_service(&service_id)
            .ok_or_else(|| format!("{service_id} is not a native service"))?
    };
    let preference = native_backend_preference(&service_id);
    Ok(native_runtime::runtime_info(
        &service_id,
        &native_dir,
        &def,
        preference,
    ))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct YueyTiers {
    /// Downloaded tiers, smallest first.
    installed: Vec<String>,
    /// The tier picked in settings, or "" for automatic.
    chosen: String,
    /// The tier yuey launches with right now, by the same rule `start` uses.
    active: Option<String>,
}

#[tauri::command]
async fn get_yuey_tiers(
    manager: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<YueyTiers, String> {
    let (def, native_dir) = {
        let mgr = manager.lock().await;
        mgr.native_service("yuey")
            .ok_or_else(|| "yuey is not in this build's manifest".to_string())?
    };
    let install_dir = native_runtime::installed("yuey", &native_dir, &def.executable)
        .map(|install| install.dir)
        .unwrap_or(native_dir);
    let models_dir = storage::models_dir(&repo_root);
    Ok(YueyTiers {
        installed: model_manager::yuey_installed_tiers(&model_manager::yuey_models_dir_in(
            &models_dir,
        ))
        .into_iter()
        .map(str::to_string)
        .collect(),
        chosen: read_app_settings().yuey_encoding,
        active: yuey_launch_encoding(&models_dir, &install_dir),
    })
}

#[tauri::command]
async fn get_models(
    model_mgr: tauri::State<'_, ModelState>,
) -> Result<Vec<model_manager::ModelEntry>, String> {
    Ok(model_mgr.lock().await.all_models())
}

/// The native catalog and service responsible for a model component.
fn native_component(
    model_id: &str,
) -> Option<(String, &'static str, &'static native_models::Catalog, &'static native_models::CatalogComponent)> {
    if let Some(component) = native_models::darius_catalog().component(model_id) {
        return Some(("darius".into(), "darius", native_models::darius_catalog(), component));
    }
    manifest::bundled().services.iter().find_map(|service| {
        let (label, catalog) = native_models::service_catalog(&service.id)?;
        Some((service.id.clone(), label, catalog, catalog.component(model_id)?))
    })
}

#[tauri::command]
async fn download_model(
    model_id: String,
    service_id: Option<String>,
    model_mgr: tauri::State<'_, ModelState>,
    _svc_mgr: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    // Native services download GGUFs directly; there is no Python env to borrow.
    storage::ensure_mutations_allowed(repo_root.inner())?;
    if model_id == acemusic_audio::COMPONENT {
        return acemusic_audio::install(app_handle).await;
    }
    if model_id == darius_audio::COMPONENT {
        return darius_audio::install(app_handle).await;
    }
    if let Some((owner, label, catalog, component)) = native_component(&model_id) {
        if storage::storage_info(repo_root.inner()).pending_restart {
            return Err(format!("Restart to use your chosen storage before preparing {label} models."));
        }
        let mut svc_mgr = _svc_mgr.lock().await;
        if svc_mgr.is_native(&owner) {
            // Its model folder is about to change: stop it rather than refuse.
            if svc_mgr.stop_if_native(&owner) {
                let _ = app_handle.emit("services-updated", svc_mgr.get_service_info());
            }
            if let Some(blocker) = svc_mgr.native_model_blocker(&owner) {
                return Err(format!("Cannot prepare {label} models: {blocker}."));
            }
        }
        let dest_dir = {
            let mut mgr = model_mgr.lock().await;
            if mgr.is_downloading(&model_id) {
                return Err("This model is already downloading.".into());
            }
            let dir = catalog.checked_models_dir(&mgr.runtime_root())?;
            svc_mgr.begin_native_model_mutation(&owner, &format!("{label} model preparation"))?;
            mgr.set_download_started(&model_id);
            dir
        };
        drop(svc_mgr);
        model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
        let files = component.files.clone();
        let manager = model_mgr.inner().clone();
        let services = _svc_mgr.inner().clone();
        tauri::async_runtime::spawn(async move {
            let _ = native_models::download_pinned_hf_files(
                model_id, files, dest_dir, manager, app_handle,
            )
            .await;
            services.lock().await.end_native_model_mutation(&owner);
        });
        return Ok(());
    }
    if model_id == yuey_tokenizer::MODEL_ID {
        return yuey_tokenizer::download(_svc_mgr.inner(), model_mgr.inner(), app_handle).await;
    }
    if let Some(files) = model_manager::yuey_files(&model_id) {
        let dest_dir = {
            let mut mgr = model_mgr.lock().await;
            storage::ensure_mutations_allowed(repo_root.inner())?;
            if mgr.is_downloading(&model_id) {
                return Err("This model is already downloading.".to_string());
            }
            mgr.set_download_started(&model_id);
            mgr.yuey_models_dir()
        };
        model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
        let mgr_clone = model_mgr.inner().clone();
        let handle = app_handle.clone();
        tauri::async_runtime::spawn(async move {
            let _ = native_models::download_hf_files(
                model_id,
                model_manager::YUEY_REPO.to_string(),
                files,
                dest_dir,
                mgr_clone,
                handle,
            )
            .await;
        });
        return Ok(());
    }

    // Pick the Python env based on which service the model belongs to.
    let svc = service_id.as_deref().unwrap_or("gary");
    let env_dir = match svc {
        "melodyflow" => "melodyflow",
        "stable-audio" => "stable-audio",
        "sa3" => "sa3",
        "carey" => "carey",
        "foundation" => "foundation",
        _ => "gary",
    };
    let python_exe = repo_root
        .join("services")
        .join(env_dir)
        .join("env")
        .join("Scripts")
        .join("python.exe");

    if !python_exe.exists() {
        let label = match env_dir {
            "melodyflow" => "Terry (MelodyFlow)",
            "stable-audio" => "Jerry (Stable Audio)",
            "sa3" => "SA3 (Stable Audio 3)",
            "carey" => "Carey (ACE-Step)",
            "foundation" => "Foundation-1",
            _ => "Gary",
        };
        return Err(format!(
            "{}'s Python environment is not built yet. Build it first.",
            label
        ));
    }

    let sa3_legacy_download = sa3_migration::legacy_repos(None).contains(&model_id.as_str())
        || model_id == model_manager::SA3_DECODER_LORA_MODEL_ID;
    {
        let mut services = _svc_mgr.lock().await;
        let mut mgr = model_mgr.lock().await;
        storage::ensure_mutations_allowed(repo_root.inner())?;
        if mgr.is_downloading(&model_id) {
            return Err("This model is already downloading.".into());
        }
        if sa3_legacy_download {
            services.begin_native_model_mutation("sa3", "SA3 legacy model download")?;
        }
        mgr.set_download_started(&model_id);
    }
    let download_services = _svc_mgr.inner().clone();
    let mgr_clone = model_mgr.inner().clone();
    let handle = app_handle.clone();
    let root: std::path::PathBuf = repo_root.to_path_buf();

    // Carey models download to checkpoints/ dir, not HF cache
    if model_id.starts_with("carey::") {
        let checkpoint_dir = root.join("services").join("carey").join("checkpoints");
        let runtime_root = root.clone();
        tauri::async_runtime::spawn(async move {
            let _ = model_manager::download_carey_model(
                model_id,
                python_exe,
                runtime_root,
                checkpoint_dir,
                mgr_clone,
                handle,
            )
            .await;
        });
    } else if model_id.starts_with("foundation::") {
        let runtime_root = root.clone();
        let model_dir = storage::models_dir(&root).join("foundation-1");
        tauri::async_runtime::spawn(async move {
            let _ = model_manager::download_foundation_model(
                model_id,
                python_exe,
                runtime_root,
                model_dir,
                mgr_clone,
                handle,
            )
            .await;
        });
    } else {
        tauri::async_runtime::spawn(async move {
            let _ = model_manager::download_model(model_id, python_exe, mgr_clone, handle).await;
            if sa3_legacy_download { download_services.lock().await.end_native_model_mutation("sa3"); }
        });
    }

    Ok(())
}

#[tauri::command]
async fn remove_model(
    model_id: String,
    service_id: String,
    model_mgr: tauri::State<'_, ModelState>,
    svc_mgr: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    app_handle: tauri::AppHandle,
) -> Result<ModelRemovalResult, String> {
    storage::ensure_mutations_allowed(repo_root.inner())?;
    if model_id == darius_audio::COMPONENT {
        let removed_bytes = darius_audio::remove(model_mgr.inner(), &app_handle).await?;
        return Ok(ModelRemovalResult { model_id, removed_bytes });
    }
    if let Some((owner, label, catalog, component)) =
        native_component(&model_id).filter(|(owner, _, _, _)| *owner == service_id)
    {
        {
            if storage::storage_info(repo_root.inner()).pending_restart {
                return Err(format!(
                    "Restart to use your chosen storage before removing {label} models."
                ));
            }
            // Keep both reservations until the files are removed: a new native
            // launch, trainer, component download or preparation cannot race us.
            let mut services = svc_mgr.lock().await;
            // A running native server may hold the file open: stop it rather
            // than refuse. A running Python service never loads these files.
            if services.stop_if_native(&owner) {
                let _ = app_handle.emit("services-updated", services.get_service_info());
            }
            if let Some(blocker) = services.native_model_blocker(&owner) {
                return Err(format!("Cannot remove {label} models: {blocker}."));
            }
            let mut models = model_mgr.lock().await;
            if models.is_downloading(&model_id) {
                return Err("Wait for this model download to finish first.".into());
            }
            let root = catalog.checked_models_dir(&models.runtime_root())?;
            let files = catalog.removable_files(&component.id, &root);
            // yuey's half of the audio tools goes too, unless yuey uses it.
            let yuey_dir = models.yuey_models_dir();
            let borrowed = if model_id == acemusic_audio::COMPONENT && !models.is_downloading(model_manager::YUEY_SHARED_MODEL_ID) {
                acemusic_audio::removable_yuey_files(&yuey_dir)
            } else {
                Vec::new()
            };
            let removed_bytes = tauri::async_runtime::spawn_blocking(move || {
                let mut removed_bytes = 0;
                for file in files {
                    let dest = root.join(file.filename);
                    for path in [&dest, &native_runtime::partial_path(&dest)] {
                        let bytes = path_size(path);
                        if remove_managed_path(path, &root)? {
                            removed_bytes += bytes;
                        }
                    }
                }
                for file in borrowed {
                    let path = yuey_dir.join(file);
                    let bytes = path_size(&path);
                    if remove_managed_path(&path, &yuey_dir)? {
                        removed_bytes += bytes;
                    }
                }
                Ok::<_, String>(removed_bytes)
            })
            .await
            .map_err(|error| format!("{label} model removal failed: {error}"))??;
            models.forget_model_status(&model_id);
            drop(models);
            drop(services);
            model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
            return Ok(ModelRemovalResult {
                model_id,
                removed_bytes,
            });
        }
    }
    let is_carey_model = service_id == "carey" && model_id.starts_with("carey::");
    let is_foundation_model =
        service_id == "foundation" && model_id == model_manager::FOUNDATION_MODEL_ID;
    // Everything else we manage is a whole Hugging Face repo in the shared hub
    // cache, so one path handles Terry, Gary, Jerry, and SA3 alike.
    let is_hf_cache_model = matches!(
        service_id.as_str(),
        "melodyflow" | "gary" | "stable-audio" | "sa3"
    ) && !model_id.contains("::");
    // Jerry's finetunes are "repo::filename" -- one checkpoint inside a repo
    // whose other files we must keep, so they need file-level removal.
    let finetune = (service_id == "stable-audio")
        .then(|| model_id.split_once("::"))
        .flatten()
        .map(|(repo, filename)| (repo.to_string(), filename.to_string()));
    // A yuey entry is a set of files in one shared folder: a tier is one GGUF,
    // the shared entry is everything every tier needs.
    let yuey_files = (service_id == "yuey")
        .then(|| model_manager::yuey_files(&model_id))
        .flatten();
    if !is_carey_model
        && !is_foundation_model
        && !is_hf_cache_model
        && finetune.is_none()
        && yuey_files.is_none()
    {
        return Err("This model is not available for managed removal.".to_string());
    }

    let service_label = match service_id.as_str() {
        "carey" => "Carey",
        "melodyflow" => "Terry",
        "gary" => "Gary",
        "stable-audio" => "Jerry",
        "sa3" => "SA3",
        "foundation" => "Foundation-1",
        "yuey" => "yuey",
        other => other,
    };

    {
        let mgr = svc_mgr.lock().await;
        if mgr.is_running(&service_id) {
            return Err(format!("Stop {service_label} before removing its model."));
        }
        if mgr.is_building(&service_id) {
            return Err(format!(
                "Wait for the {service_label} environment build to finish first."
            ));
        }
    }

    if is_carey_model {
        let training = read_carey_ace_lora_training_state();
        if matches!(training.status.as_str(), "starting" | "running") {
            return Err("Wait for Carey LoRA training to finish or cancel it first.".to_string());
        }
        let autolabel = read_sa3_autolabel_state();
        if matches!(autolabel.status.as_str(), "starting" | "running") {
            return Err("Wait for SA3 auto-labelling to finish or cancel it first.".to_string());
        }
    }

    {
        let mgr = model_mgr.lock().await;
        if mgr.is_downloading(&model_id) {
            return Err("Wait for this model download to finish first.".to_string());
        }
    }

    if let Some(files) = yuey_files {
        let mut mgr = model_mgr.lock().await;
        storage::ensure_mutations_allowed(repo_root.inner())?;
        let root = mgr.yuey_models_dir();
        let mut removed_bytes = 0;
        for file in files {
            let path = root.join(&file);
            let bytes = path_size(&path);
            if remove_managed_path(&path, &root)? {
                removed_bytes += bytes;
            }
        }
        if model_id == yuey_tokenizer::MODEL_ID {
            removed_bytes += yuey_tokenizer::remove_source(&root)?;
        }
        mgr.forget_model_status(&model_id);
        drop(mgr);
        model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
        return Ok(ModelRemovalResult {
            model_id,
            removed_bytes,
        });
    }

    let (managed_root, model_path) = if is_carey_model {
        let root = repo_root.join("services").join("carey").join("checkpoints");
        let path = model_manager::carey_component_path(&root, &model_id)?;
        (root, path)
    } else if is_foundation_model {
        // Foundation-1 is a plain directory of weights under the runtime models
        // dir rather than a Hugging Face repo, so it needs its own root.
        let root = {
            let mgr = model_mgr.lock().await;
            mgr.foundation_models_dir()
        };
        let path = root.join("foundation-1");
        (root, path)
    } else {
        let root = {
            let mgr = model_mgr.lock().await;
            mgr.hf_hub_cache_dir()
        };
        let path = root.join(format!("models--{}", model_id.replace('/', "--")));
        (root, path)
    };
    let removed_bytes = if let Some((repo, filename)) = &finetune {
        // Keep the rest of the repo; drop just this checkpoint.
        let repo_dir = managed_root.join(format!("models--{}", repo.replace('/', "--")));
        remove_hf_cached_file(&repo_dir, filename, &managed_root)?
    } else {
        let removed = path_size(&model_path);
        remove_managed_path(&model_path, &managed_root)?;
        removed
    };

    {
        let mut mgr = model_mgr.lock().await;
        mgr.forget_model_status(&model_id);
    }
    model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;

    Ok(ModelRemovalResult {
        model_id,
        removed_bytes,
    })
}

#[tauri::command]
async fn fetch_jerry_checkpoints(
    repo: String,
    model_mgr: tauri::State<'_, ModelState>,
    app_handle: tauri::AppHandle,
) -> Result<Vec<String>, String> {
    // Jerry runs on port 8005
    let checkpoints = model_manager::fetch_checkpoints(repo.clone(), 8005).await?;

    // Store in model manager so they appear in the model list
    {
        let mut mgr = model_mgr.lock().await;
        mgr.set_finetune_checkpoints(&repo, checkpoints.clone());
    }

    // Emit updated model list
    let mgr_arc = model_mgr.inner().clone();
    model_manager::emit_model_status(&mgr_arc, &app_handle).await;

    Ok(checkpoints)
}

#[tauri::command]
async fn get_download_progress(
    model_mgr: tauri::State<'_, ModelState>,
) -> Result<Vec<model_manager::DownloadProgress>, String> {
    let mgr = model_mgr.lock().await;
    Ok(mgr.get_download_progress())
}

#[tauri::command]
fn get_carey_lora_state(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<CareyLoraState, String> {
    build_carey_lora_state(repo_root.inner())
}

/// Preset the add-LoRA form's model family from the folder the user picked.
#[tauri::command]
fn detect_carey_lora_model_family(checkpoint_path: String) -> Option<String> {
    gary4local_core::carey_adapter::detect_model_family(Path::new(checkpoint_path.trim())).map(str::to_string)
}

#[tauri::command]
async fn upsert_carey_lora(
    name: String,
    checkpoint_path: String,
    captions_path: Option<String>,
    model_family: Option<String>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<CareyLoraState, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let normalized_name = sanitize_lora_name(&name)
        .ok_or_else(|| "LoRA name must use lowercase letters, numbers, '-' or '_'".to_string())?;
    let checkpoint_dir = PathBuf::from(checkpoint_path.trim());
    if !looks_like_lora_checkpoint_dir(&checkpoint_dir) {
        return Err(format!(
            "{} does not look like a LoRA checkpoint folder",
            checkpoint_dir.display()
        ));
    }
    if manager.lock().await.uses_native_tools("carey") && !carey_training::is_peft_adapter_dir(&checkpoint_dir) {
        return Err(format!(
            "Carey's C++ runtime loads PEFT LoRA folders: {} needs adapter_model.safetensors and adapter_config.json.",
            checkpoint_dir.display()
        ));
    }

    let normalized_captions_path = captions_path
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let captions_dir = normalized_captions_path.as_ref().map(PathBuf::from);
    if let Some(captions_dir) = captions_dir.as_ref() {
        if !captions_dir.is_dir() {
            return Err(format!(
                "{} is not a valid captions/source folder",
                captions_dir.display()
            ));
        }
    }

    let mut catalog = read_carey_lora_catalog()?;
    let existing = catalog.get(&normalized_name);
    let (scale, backends, inferred_model_family) =
        load_carey_lora_metadata(&checkpoint_dir, captions_dir.as_deref(), existing);
    let resolved_model_family = model_family
        .as_deref()
        .map(normalize_lora_model_family)
        .unwrap_or(inferred_model_family);

    catalog.insert(
        normalized_name,
        CareyLoraCatalogEntry {
            path: checkpoint_dir.to_string_lossy().to_string(),
            captions_path: normalized_captions_path,
            scale,
            backends,
            model_family: resolved_model_family,
            training_job_id: None,
            training_checkpoints: Vec::new(),
            selected_training_checkpoint: None,
        },
    );
    save_carey_lora_catalog(&catalog)?;

    let state = build_carey_lora_state(repo_root.inner())?;
    refresh_carey_loras(repo_root.inner(), manager.inner()).await;
    Ok(state)
}

#[tauri::command]
async fn activate_carey_lora_checkpoint(
    name: String,
    checkpoint_id: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<CareyLoraState, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let normalized_name =
        sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
    let requested_id = checkpoint_id.trim();
    let mut catalog = read_carey_lora_catalog()?;
    let checkpoint = {
        let entry = catalog
            .get(&normalized_name)
            .ok_or_else(|| format!("LoRA '{}' is not registered", normalized_name))?;
        if entry.training_job_id.is_none() || entry.training_checkpoints.is_empty() {
            return Err(format!(
                "LoRA '{}' was not registered by Gary's Carey trainer",
                normalized_name
            ));
        }
        entry
            .training_checkpoints
            .iter()
            .find(|checkpoint| checkpoint.id == requested_id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "Training checkpoint '{}' is not registered for '{}'",
                    requested_id, normalized_name
                )
            })?
    };

    let source = PathBuf::from(&checkpoint.path);
    resolve_managed_path(&source, &carey_runtime_dir())?;
    if !looks_like_lora_checkpoint_dir(&source) {
        return Err(format!(
            "Training checkpoint {} is missing or invalid",
            source.display()
        ));
    }

    let native = catalog
        .get(&normalized_name)
        .is_some_and(|entry| carey_training::is_native_job(entry.training_job_id.as_deref()));
    if native {
        // ace-server loads the adapter from its own folder, not the catalog path.
        carey_training::publish_adapter(repo_root.inner(), &normalized_name, &source)?;
    }
    if let Some(entry) = catalog.get_mut(&normalized_name) {
        entry.path = source.to_string_lossy().to_string();
        entry.selected_training_checkpoint = Some(checkpoint.id);
    }
    save_carey_lora_catalog(&catalog)?;
    if native {
        carey_training::write_adapter_info(repo_root.inner())?;
    }
    let state = build_carey_lora_state(repo_root.inner())?;
    refresh_carey_loras(repo_root.inner(), manager.inner()).await;
    Ok(state)
}

#[tauri::command]
async fn remove_carey_lora(
    name: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<CareyLoraState, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let normalized_name =
        sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
    let mut catalog = read_carey_lora_catalog()?;
    carey_training::unpublish_adapter(repo_root.inner(), &normalized_name)?;
    catalog.remove(&normalized_name);
    save_carey_lora_catalog(&catalog)?;

    let state = build_carey_lora_state(repo_root.inner())?;
    refresh_carey_loras(repo_root.inner(), manager.inner()).await;
    Ok(state)
}

fn carey_current_job_matches(job_id: &str) -> bool {
    std::fs::read_to_string(carey_training_current_job_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("jobId")
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|current_job_id| current_job_id == job_id)
}

#[tauri::command]
async fn delete_carey_trained_lora(
    name: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<CareyLoraState, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let normalized_name =
        sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
    let mut catalog = read_carey_lora_catalog()?;
    let entry = catalog
        .get(&normalized_name)
        .cloned()
        .ok_or_else(|| format!("LoRA '{}' is not registered", normalized_name))?;
    let job_id = entry.training_job_id.as_deref().ok_or_else(|| {
        format!(
            "LoRA '{}' was not created by Gary's Carey trainer; only its registration can be removed",
            normalized_name
        )
    })?;

    let current_state = read_carey_ace_lora_training_state();
    if current_state.job_id.as_deref() == Some(job_id)
        && matches!(current_state.status.as_str(), "starting" | "running")
    {
        return Err(format!(
            "Cannot delete '{}' while its training job is running",
            normalized_name
        ));
    }

    let managed_root = carey_runtime_dir();
    if !managed_root.exists() {
        return Err(format!(
            "Gary's Carey runtime storage is missing at {}",
            managed_root.display()
        ));
    }

    let mut artifact_paths = std::collections::BTreeSet::new();
    artifact_paths.insert(PathBuf::from(&entry.path));
    artifact_paths.extend(
        entry
            .training_checkpoints
            .iter()
            .map(|checkpoint| PathBuf::from(&checkpoint.path)),
    );
    artifact_paths.insert(carey_training_logs_dir().join(format!("{}.log", job_id)));
    artifact_paths.insert(carey_training_jobs_dir().join(job_id));
    if carey_current_job_matches(job_id) {
        artifact_paths.insert(carey_training_current_job_path());
    }

    for path in &artifact_paths {
        resolve_managed_path(path, &managed_root)?;
    }
    carey_training::unpublish_adapter(repo_root.inner(), &normalized_name)?;
    for path in artifact_paths {
        remove_managed_path(&path, &managed_root)?;
    }

    remove_carey_caption_pool(&normalized_name)?;
    catalog.remove(&normalized_name);
    save_carey_lora_catalog(&catalog)?;
    let state = build_carey_lora_state(repo_root.inner())?;
    refresh_carey_loras(repo_root.inner(), manager.inner()).await;
    Ok(state)
}

fn delete_carey_training_checkpoint_from_catalog(
    catalog: &mut BTreeMap<String, CareyLoraCatalogEntry>,
    name: &str,
    checkpoint_id: &str,
    managed_root: &Path,
) -> Result<String, String> {
    let entry = catalog
        .get_mut(name)
        .ok_or_else(|| format!("LoRA '{}' is not registered", name))?;
    if entry.training_job_id.is_none() {
        return Err(format!(
            "LoRA '{}' was not created by Gary's Carey trainer",
            name
        ));
    }

    let checkpoint = entry
        .training_checkpoints
        .iter()
        .find(|checkpoint| checkpoint.id == checkpoint_id)
        .cloned()
        .ok_or_else(|| {
            format!(
                "Training checkpoint '{}' is not registered for LoRA '{}'",
                checkpoint_id, name
            )
        })?;
    let checkpoint_path = PathBuf::from(&checkpoint.path);
    let active_path = PathBuf::from(&entry.path);
    let points_to_active_adapter = entry.selected_training_checkpoint.as_deref()
        == Some(checkpoint_id)
        || match (checkpoint_path.canonicalize(), active_path.canonicalize()) {
            (Ok(checkpoint), Ok(active)) => checkpoint == active,
            _ => checkpoint_path == active_path,
        };
    if points_to_active_adapter {
        return Err(format!(
            "'{}' is the active checkpoint for '{}'. Switch to another checkpoint before deleting it.",
            checkpoint.label, name
        ));
    }

    resolve_managed_path(&checkpoint_path, managed_root)?;
    remove_managed_path(&checkpoint_path, managed_root)?;
    entry
        .training_checkpoints
        .retain(|candidate| candidate.id != checkpoint_id);
    Ok(checkpoint.label)
}

#[tauri::command]
async fn delete_carey_training_checkpoint(
    name: String,
    checkpoint_id: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<CareyLoraState, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let normalized_name =
        sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
    let checkpoint_id = checkpoint_id.trim();
    if checkpoint_id.is_empty() {
        return Err("Choose a training checkpoint to delete".to_string());
    }

    let mut catalog = read_carey_lora_catalog()?;
    let job_id = catalog
        .get(&normalized_name)
        .and_then(|entry| entry.training_job_id.clone())
        .ok_or_else(|| {
            format!(
                "LoRA '{}' was not created by Gary's Carey trainer",
                normalized_name
            )
        })?;
    let current_state = read_carey_ace_lora_training_state();
    if current_state.job_id.as_deref() == Some(&job_id)
        && matches!(current_state.status.as_str(), "starting" | "running")
    {
        return Err(format!(
            "Cannot delete checkpoints while '{}' is training",
            normalized_name
        ));
    }

    let managed_root = carey_runtime_dir();
    if !managed_root.exists() {
        return Err(format!(
            "Gary's Carey runtime storage is missing at {}",
            managed_root.display()
        ));
    }
    delete_carey_training_checkpoint_from_catalog(
        &mut catalog,
        &normalized_name,
        checkpoint_id,
        &managed_root,
    )?;
    save_carey_lora_catalog(&catalog)?;
    build_carey_lora_state(repo_root.inner())
}

#[tauri::command]
async fn build_carey_lora_captions(
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<CareyCaptionsBuildResult, String> {
    let _library = gary4local_core::lora_library::lease(repo_root.inner(), gary4local_core::service::Service::Carey)?;
    let initial_state = build_carey_lora_state(repo_root.inner())?;
    // captions.json is Python Carey's /captions pool. The C++ server's clients
    // read each LoRA's captions from its adapter_info.json, written at launch.
    if manager.lock().await.uses_native_tools("carey") {
        return Ok(CareyCaptionsBuildResult {
            state: initial_state,
            output: "Carey's C++ server needs no captions.json: each LoRA's captions are published with it when Carey starts.".into(),
        });
    }
    let python_exe = repo_root
        .join("services")
        .join("carey")
        .join("env")
        .join("Scripts")
        .join("python.exe");
    if !python_exe.exists() {
        return Err("Carey must be built before captions can be generated.".to_string());
    }

    let script_path = repo_root
        .join("services")
        .join("carey")
        .join("build_captions.py");
    if !script_path.exists() {
        return Err(format!("Missing {}", script_path.display()));
    }

    if let Some(parent) = carey_captions_path().parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let mut cmd = tokio::process::Command::new(&python_exe);
    hide_console_window(&mut cmd);
    cmd.arg(&script_path)
        .current_dir(repo_root.join("services").join("carey"));

    for entry in &initial_state.entries {
        if !entry.registered || entry.caption_count == 0 {
            continue;
        }
        if let Some(resolved_captions_path) = entry.resolved_captions_path.as_ref() {
            cmd.arg("--lora")
                .arg(format!("{}:{}", entry.name, resolved_captions_path));
        }
    }

    cmd.arg("-o").arg(carey_captions_path());

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("Failed to run build_captions.py: {}", e))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let combined_output = match (stdout.is_empty(), stderr.is_empty()) {
        (false, false) => format!("{}\n{}", stdout, stderr),
        (false, true) => stdout,
        (true, false) => stderr,
        (true, true) => "No output".to_string(),
    };

    if !output.status.success() {
        return Err(combined_output);
    }

    merge_default_captions_into_file(repo_root.inner())?;
    let _ = try_reload_carey_admin().await;
    let state = build_carey_lora_state(repo_root.inner())?;
    Ok(CareyCaptionsBuildResult {
        state,
        output: combined_output,
    })
}

#[tauri::command]
fn get_carey_ace_dataset_sidecars(
    dataset_path: String,
) -> Result<Vec<CareyAceDatasetSidecarEntry>, String> {
    read_carey_ace_dataset_sidecars(&dataset_path)
}

#[tauri::command]
fn save_carey_ace_dataset_sidecars(
    dataset_path: String,
    sidecars: Vec<CareyAceDatasetSidecarUpdate>,
) -> Result<CareyAceDatasetSidecarSaveResult, String> {
    save_carey_ace_dataset_sidecar_updates(&dataset_path, sidecars)
}

#[tauri::command]
fn get_carey_ace_lora_training_state() -> Result<CareyAceTrainingState, String> {
    Ok(read_carey_ace_lora_training_state())
}

fn carey_lora_name_availability(name: &str) -> Result<LoraNameAvailability, String> {
    let catalog = read_carey_lora_catalog()?;
    lora_name_availability(name, catalog.keys())
}

#[tauri::command]
fn get_carey_ace_lora_name_availability(name: String) -> Result<LoraNameAvailability, String> {
    carey_lora_name_availability(&name)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn start_carey_ace_lora_training(
    name: String,
    dataset_path: String,
    model: String,
    adapter_type: String,
    module_profile: String,
    trigger: String,
    timestep_mu: f64,
    auto_caption: bool,
    caption_lm_model: String,
    overwrite_captions: bool,
    genre_ratio: u32,
    prepare_only: bool,
    include_auto_timesignature: bool,
    bpm_analysis: bool,
    key_analysis: bool,
    analysis_duration: f64,
    rank: u32,
    epochs: u32,
    save_every: u32,
    batch_size: u32,
    gradient_accumulation: u32,
    learning_rate: f64,
    cfg_ratio: f64,
    loss_weighting: String,
    snr_gamma: f64,
    max_duration: f64,
    native_dit: Option<String>,
    window_min_seconds: Option<f64>,
    window_max_seconds: Option<f64>,
    resume_checkpoint: Option<String>,
    resume_mode: Option<String>,
    manager: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    app_handle: tauri::AppHandle,
) -> Result<CareyAceTrainingState, String> {
    let native = manager.lock().await.uses_native_tools("carey");
    // Captioning writes sidecars, not a LoRA: its name only labels the job.
    let normalized_name = match sanitize_lora_name(&name) {
        Some(name) => name,
        None if native && (auto_caption || prepare_only) => "dataset".to_string(),
        None => return Err("LoRA name must use lowercase letters, numbers, '-' or '_'".to_string()),
    };
    // A resumed run keeps its LoRA's name, which the run registered.
    if !(native && (auto_caption || prepare_only || resume_checkpoint.is_some())) {
        require_available_lora_name(&carey_lora_name_availability(&normalized_name)?)?;
    }
    if native {
        if auto_caption || prepare_only {
            let dit = native_dit.ok_or("Choose the base model whose tokenizer captions the dataset.")?;
            let dit = carey_models::models()
                .component(&dit)
                .ok_or("Unknown base model")?
                .files[0]
                .filename
                .clone();
            let options = carey_caption::Options {
                dataset: PathBuf::from(dataset_path.trim()),
                lm: carey_caption::lm_file(repo_root.inner(), carey_caption_lm_size(&caption_lm_model))?,
                dit,
                vae: carey_caption::vae_file()?,
                overwrite: overwrite_captions,
                bpm_analysis,
                key_analysis,
                trigger: trigger.trim().to_string(),
            };
            return start_native_carey_captioning(options, normalized_name, repo_root.inner(), manager.inner(), app_handle).await;
        }
        let options = carey_training::Options {
            name: normalized_name,
            dataset: PathBuf::from(dataset_path.trim()),
            dit: native_dit.ok_or("Choose the C++ model to train on.")?,
            adapter_type: adapter_type.trim().to_string(),
            profile: module_profile.trim().to_string(),
            rank,
            epochs,
            checkpoint_every: save_every,
            batch_size,
            accumulation: gradient_accumulation,
            learning_rate,
            cfg_dropout: cfg_ratio,
            timestep_mu,
            min_snr: (loss_weighting.trim() == "min_snr").then_some(snr_gamma),
            genre_ratio,
            trigger: trigger.trim().to_string(),
            window_min_seconds: window_min_seconds.unwrap_or(45.0),
            window_max_seconds: window_max_seconds.unwrap_or(60.0),
            resume: resume_checkpoint
                .map(|checkpoint| {
                    let mode = match resume_mode.as_deref() {
                        None | Some("exact") => carey_training::ResumeMode::Exact,
                        Some("weights") => carey_training::ResumeMode::Weights,
                        Some(other) => return Err(format!("Unknown resume mode: {other}")),
                    };
                    Ok(carey_training::Resume { checkpoint: PathBuf::from(checkpoint), mode })
                })
                .transpose()?,
        };
        return start_native_carey_training(options, repo_root.inner(), manager.inner(), app_handle).await;
    }
    let model = resolve_carey_training_model(&model)?;
    let adapter_type = match adapter_type.trim() {
        "lora" => "lora",
        "dora" => "dora",
        other => return Err(format!("Unknown adapter type: {}", other)),
    };
    let module_profile = match module_profile.trim() {
        "attention" => "attention",
        "balanced" => "balanced",
        other => return Err(format!("Unknown adapter module profile: {}", other)),
    };
    let loss_weighting = match loss_weighting.trim() {
        "none" => "none",
        "min_snr" => "min_snr",
        other => return Err(format!("Unknown loss weighting: {}", other)),
    };
    validate_carey_caption_lm_model(&caption_lm_model)?;
    if rank == 0 {
        return Err("LoRA rank must be greater than 0".to_string());
    }
    if epochs == 0 {
        return Err("epochs must be greater than 0".to_string());
    }
    if save_every == 0 {
        return Err("save interval must be greater than 0".to_string());
    }
    if batch_size == 0 || gradient_accumulation == 0 {
        return Err("batch size and gradient accumulation must be greater than 0".to_string());
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("learning rate must be greater than 0".to_string());
    }
    if !timestep_mu.is_finite() {
        return Err("timestep mu must be finite".to_string());
    }
    if !cfg_ratio.is_finite() || !(0.0..1.0).contains(&cfg_ratio) {
        return Err("CFG ratio must be in [0, 1).".to_string());
    }
    if !snr_gamma.is_finite() || snr_gamma <= 0.0 {
        return Err("SNR gamma must be greater than 0".to_string());
    }
    if !max_duration.is_finite() || max_duration <= 0.0 {
        return Err("max duration must be greater than 0".to_string());
    }
    if !analysis_duration.is_finite() || analysis_duration < 0.0 {
        return Err("analysis duration must be 0 or greater".to_string());
    }
    if genre_ratio > 100 {
        return Err("genre ratio must be between 0 and 100".to_string());
    }

    let current_state = read_carey_ace_lora_training_state();
    if matches!(current_state.status.as_str(), "starting" | "running") {
        return Err(format!(
            "ACE-Step LoRA training job '{}' is already {}.",
            current_state
                .name
                .as_deref()
                .unwrap_or(current_state.job_id.as_deref().unwrap_or("current")),
            current_state.phase
        ));
    }

    let dataset_dir = PathBuf::from(dataset_path.trim());
    if !dataset_dir.is_dir() {
        return Err(format!(
            "{} is not a valid dataset folder",
            dataset_dir.display()
        ));
    }

    let python_exe = repo_root
        .join("services")
        .join("carey")
        .join("env")
        .join("Scripts")
        .join("python.exe");
    if !python_exe.exists() {
        return Err("Carey must be built before ACE-Step LoRA training can start.".to_string());
    }

    let script_path = repo_root
        .join("services")
        .join("carey")
        .join("train_lora_job.py");
    if !script_path.exists() {
        return Err(format!("Missing {}", script_path.display()));
    }

    let checkpoint_dir = carey_checkpoint_dir(repo_root.inner());
    if !prepare_only || auto_caption {
        let missing = carey_training_required_checkpoint_files(
            &checkpoint_dir,
            model,
            auto_caption.then_some(caption_lm_model.trim()),
        )?
        .into_iter()
        .filter(|path| !path.is_file())
        .map(|path| {
            path.strip_prefix(&checkpoint_dir)
                .unwrap_or(&path)
                .display()
                .to_string()
        })
        .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Err(format!(
                "Download or repair the selected ACE-Step models from Carey's Models panel before continuing. Missing: {}",
                missing.join(", ")
            ));
        }
    }

    let epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let job_id = format!("{}-{}", normalized_name, epoch);
    let run_dir = carey_training_jobs_dir().join(&job_id);
    let log_path = carey_training_logs_dir().join(format!("{}.log", job_id));
    let status_path = run_dir.join("status.json");
    let cancel_path = run_dir.join("cancel.requested");

    std::fs::create_dir_all(&run_dir)
        .map_err(|e| format!("Cannot create {}: {}", run_dir.display(), e))?;
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    if let Some(parent) = carey_lora_catalog_path().parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }

    let log_file = std::fs::File::create(&log_path)
        .map_err(|e| format!("Cannot create {}: {}", log_path.display(), e))?;
    let log_file_err = log_file
        .try_clone()
        .map_err(|e| format!("Cannot clone log handle: {}", e))?;

    // All non-mutating validation and local file preparation must succeed
    // before stopping the managed inference service.
    {
        let mut mgr = manager.lock().await;
        if mgr.is_running("carey") {
            mgr.stop("carey").map_err(|e| {
                format!(
                    "Could not stop Carey inference before ACE-Step training: {}",
                    e
                )
            })?;
        }
    }

    write_carey_ace_training_launch_state(
        &status_path,
        &job_id,
        &normalized_name,
        &run_dir,
        &log_path,
        &cancel_path,
        epochs,
        if prepare_only {
            "Launching ACE-Step dataset preparation."
        } else {
            "Launching ACE-Step LoRA training."
        },
    )?;

    let mut cmd = tokio::process::Command::new(&python_exe);
    hide_console_window(&mut cmd);
    cmd.arg("-u")
        .arg(&script_path)
        .arg("--job-id")
        .arg(&job_id)
        .arg("--name")
        .arg(&normalized_name)
        .arg("--dataset-dir")
        .arg(&dataset_dir)
        .arg("--checkpoint-dir")
        .arg(&checkpoint_dir)
        .arg("--run-dir")
        .arg(&run_dir)
        .arg("--status-path")
        .arg(&status_path)
        .arg("--current-job-path")
        .arg(carey_training_current_job_path())
        .arg("--cancel-path")
        .arg(&cancel_path)
        .arg("--log-path")
        .arg(&log_path)
        .arg("--model")
        .arg(model)
        .arg("--trigger")
        .arg(trigger.trim())
        .arg("--tag-position")
        .arg("prepend")
        .arg("--genre-ratio")
        .arg(genre_ratio.to_string())
        .arg("--caption")
        .arg(if auto_caption {
            "understand_music"
        } else {
            "skip"
        })
        .arg("--carey-url")
        .arg("http://127.0.0.1:8013")
        .arg("--inference-carey-url")
        .arg("http://127.0.0.1:8003")
        .arg("--caption-lm-model")
        .arg(caption_lm_model.trim())
        .arg("--analysis-duration")
        .arg(analysis_duration.to_string())
        .arg("--rank")
        .arg(rank.to_string())
        .arg("--alpha")
        .arg((rank.saturating_mul(2)).to_string())
        .arg("--learning-rate")
        .arg(learning_rate.to_string())
        .arg("--timestep-mu")
        .arg(timestep_mu.to_string())
        .arg("--cfg-ratio")
        .arg(cfg_ratio.to_string())
        .arg("--loss-weighting")
        .arg(loss_weighting)
        .arg("--snr-gamma")
        .arg(snr_gamma.to_string())
        .arg("--epochs")
        .arg(epochs.to_string())
        .arg("--save-every")
        .arg(save_every.to_string())
        .arg("--batch-size")
        .arg(batch_size.to_string())
        .arg("--gradient-accumulation")
        .arg(gradient_accumulation.to_string())
        .arg("--max-duration")
        .arg(max_duration.to_string())
        .arg("--adapter-type")
        .arg(adapter_type)
        .arg("--module-profile")
        .arg(module_profile)
        .arg("--lora-catalog-path")
        .arg(carey_lora_catalog_path())
        .arg("--lora-registry-path")
        .arg(carey_lora_registry_path())
        .arg("--captions-json-path")
        .arg(carey_captions_path());
    if overwrite_captions {
        cmd.arg("--overwrite-captions");
    }
    if prepare_only {
        cmd.arg("--prepare-only");
    }
    if include_auto_timesignature {
        cmd.arg("--include-auto-timesignature");
    }
    if !bpm_analysis {
        cmd.arg("--no-bpm-analysis");
    }
    if !key_analysis {
        cmd.arg("--no-key-analysis");
    }

    cmd.current_dir(repo_root.join("services").join("carey"))
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_file_err))
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    workload_job::configure_tokio_command(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            let message = format!("Failed to launch ACE-Step LoRA training: {}", error);
            let _ = mark_carey_ace_training_failed(&status_path, &message, None);
            return Err(message);
        }
    };
    if let Err(error) = workload_job::enroll_tokio_child(&child) {
        let _ = child.kill().await;
        let message = format!(
            "Failed to enroll ACE-Step training in the managed workload group: {}",
            error
        );
        let _ = mark_carey_ace_training_failed(&status_path, &message, None);
        return Err(message);
    }
    let Some(pid) = child.id() else {
        let _ = child.kill().await;
        let message = "ACE-Step LoRA training launched without a process ID.".to_string();
        let _ = mark_carey_ace_training_failed(&status_path, &message, None);
        return Err(message);
    };
    if let Err(error) = write_carey_ace_training_process_id(&status_path, pid) {
        let _ = child.kill().await;
        let message = format!(
            "Failed to record ACE-Step training process {}: {}",
            pid, error
        );
        let _ = mark_carey_ace_training_failed(&status_path, &message, None);
        return Err(message);
    }

    let watched_status_path = status_path.clone();
    tauri::async_runtime::spawn(async move {
        let exit_result = child.wait().await;
        let state = read_carey_ace_training_status_file(&watched_status_path);
        let warnings = if state.launcher_pid == Some(pid)
            || (state.launcher_pid.is_none() && state.pid == Some(pid))
        {
            terminate_discovered_carey_ace_training_processes(&state)
        } else {
            Vec::new()
        };
        let cleanup_suffix = if warnings.is_empty() {
            String::new()
        } else {
            format!(" Process cleanup warning: {}", warnings.join("; "))
        };
        let message = match exit_result {
            Ok(status) => format!(
                "ACE-Step training launcher {} exited without recording a terminal state ({}). Check the training log for details.{}",
                pid, status, cleanup_suffix
            ),
            Err(error) => format!(
                "Could not monitor ACE-Step training launcher {}: {}. Check the training log for details.{}",
                pid, error, cleanup_suffix
            ),
        };
        let _ = mark_carey_ace_training_failed(&watched_status_path, &message, Some(pid));
    });

    Ok(read_carey_ace_lora_training_state())
}

/// Start ace-train for Carey: a native workload, so Carey stays stopped and
/// its runtime and models are left alone until the job is done.
async fn start_native_carey_training(
    options: carey_training::Options,
    root: &Path,
    manager: &ManagerState,
    app_handle: tauri::AppHandle,
) -> Result<CareyAceTrainingState, String> {
    let _launch = carey_training::LAUNCH
        .try_lock()
        .map_err(|_| "A Carey training launch is already in progress")?;
    if storage::storage_info(root).pending_restart {
        return Err("Restart before training in your chosen storage folder.".into());
    }
    let current = read_carey_ace_lora_training_state();
    if matches!(current.status.as_str(), "starting" | "running") {
        return Err("Carey training is already active.".into());
    }
    let (exe, backend, path) = {
        let mut services = manager.lock().await;
        // Training needs the GPU Carey's server would hold.
        services.stop_if_native("carey");
        if let Some(blocker) = services.native_mutation_blocker("carey") {
            return Err(format!("Cannot start C++ training: {blocker}."));
        }
        let (def, dir) = services.native_service("carey").ok_or("Carey has no C++ runtime")?;
        let installed = native_runtime::installed("carey", &dir, &def.executable)
            .ok_or("Prepare Carey's C++ runtime first.")?;
        let exe = installed.executable("ace-train.exe");
        let path = native_runtime::path_with_runtimes(root, &installed.runtimes);
        services.begin_native_workload("carey", "native-training", "Carey C++ training")?;
        let _ = app_handle.emit("services-updated", services.get_service_info());
        (exe, installed.backend, path)
    };
    let job = match carey_training::start(root, &exe, &backend, path.as_deref(), options).await {
        Ok(job) => job,
        Err(error) => {
            let mut services = manager.lock().await;
            services.end_native_workload("carey", "native-training");
            let _ = app_handle.emit("services-updated", services.get_service_info());
            return Err(error);
        }
    };
    let status_path = job.status_path().to_path_buf();
    let manager = manager.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(error) = job.monitor().await {
            let _ = mark_carey_ace_training_failed(&status_path, &error, None);
        }
        let mut services = manager.lock().await;
        services.end_native_workload("carey", "native-training");
        let _ = app_handle.emit("services-updated", services.get_service_info());
    });
    Ok(read_carey_ace_lora_training_state())
}

/// Caption a dataset with ace-server's /caption on a private port: a native
/// workload, so Carey stays stopped while the captioner holds the GPU.
async fn start_native_carey_captioning(
    options: carey_caption::Options,
    name: String,
    root: &Path,
    manager: &ManagerState,
    app_handle: tauri::AppHandle,
) -> Result<CareyAceTrainingState, String> {
    let _launch = carey_training::LAUNCH
        .try_lock()
        .map_err(|_| "A Carey training launch is already in progress")?;
    if !options.dataset.is_dir() {
        return Err(format!("{} is not a valid dataset folder", options.dataset.display()));
    }
    let current = read_carey_ace_lora_training_state();
    if matches!(current.status.as_str(), "starting" | "running") {
        return Err("Carey training is already active.".into());
    }
    let launch = {
        let mut services = manager.lock().await;
        services.stop_if_native("carey");
        if let Some(blocker) = services.native_mutation_blocker("carey") {
            return Err(format!("Cannot caption: {blocker}."));
        }
        let (_, _, launch) = services.migration_launch("carey", carey_models::TIERS[0])?;
        services.begin_native_workload("carey", "native-training", "Carey captioning")?;
        let _ = app_handle.emit("services-updated", services.get_service_info());
        launch
    };
    let started = (|| {
        let jobs = sa3_training::checked_folder(root, &["carey", "training", "jobs"])?;
        let id = format!("caption-{}-{}", name, now_epoch_seconds() as u64);
        let job = jobs.join(&id);
        std::fs::create_dir_all(&job).map_err(|error| error.to_string())?;
        let status_path = job.join("status.json");
        let log_path = job.join("captioning.log");
        let cancel_path = job.join("cancel.requested");
        write_carey_ace_training_launch_state(&status_path, &id, &name, &job, &log_path, &cancel_path, 0, "Starting the captioner.")?;
        patch_carey_ace_training_status(
            &status_path,
            &[
                ("runtime", serde_json::json!("acestep.cpp")),
                ("phase", serde_json::json!("loading-caption-model")),
                ("captionLmModel", serde_json::json!(options.lm)),
            ],
        )?;
        std::fs::write(&log_path, format!("Captioning {} with {}\n", options.dataset.display(), options.lm))
            .map_err(|error| error.to_string())?;
        Ok::<_, String>((job, status_path, log_path, cancel_path))
    })();
    let (job, status_path, log_path, cancel_path) = match started {
        Ok(paths) => paths,
        Err(error) => {
            let mut services = manager.lock().await;
            services.end_native_workload("carey", "native-training");
            let _ = app_handle.emit("services-updated", services.get_service_info());
            return Err(error);
        }
    };
    let manager = manager.clone();
    tauri::async_runtime::spawn(async move {
        let log = |line: String| {
            use std::io::Write;
            if let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(&log_path) {
                let _ = writeln!(file, "{line}");
            }
        };
        let outcome = async {
            let server = migration_verify::PrivateServer::start(&launch, &job, "Carey captioner", &[]).await?;
            let result = carey_caption::caption_dataset(
                &server,
                &options,
                &job,
                |progress| {
                    log(format!("[{}/{}] {}", progress.index, progress.total, progress.name));
                    let _ = patch_carey_ace_training_status(
                        &status_path,
                        &[
                            ("status", serde_json::json!("running")),
                            ("phase", serde_json::json!("captioning")),
                            ("message", serde_json::json!(format!("Captioning {}", progress.name))),
                            ("currentFile", serde_json::json!(progress.index)),
                            ("currentTrack", serde_json::json!(progress.name)),
                            ("totalFiles", serde_json::json!(progress.total)),
                            ("captionedCount", serde_json::json!(progress.index - 1)),
                        ],
                    );
                },
                || cancel_path.exists(),
            )
            .await;
            let _ = server.stop().await;
            result
        }
        .await;
        let updates = match outcome {
            Ok((captioned, total)) => {
                let message = if captioned == 0 {
                    format!("All {total} songs already have sidecars. Turn on overwrite to recaption them.")
                } else {
                    format!("Captioned {captioned} of {total} songs. Review them in the dataset editor (vocal songs need their lyrics), then train.")
                };
                log(message.clone());
                vec![
                    ("status", serde_json::json!("completed")),
                    ("phase", serde_json::json!("captioned")),
                    ("currentTrack", serde_json::Value::Null),
                    ("message", serde_json::json!(message)),
                    ("captionedCount", serde_json::json!(captioned)),
                ]
            }
            Err(error) => {
                log(error.clone());
                let cancelled = cancel_path.exists();
                vec![
                    ("status", serde_json::json!(if cancelled { "cancelled" } else { "failed" })),
                    ("currentTrack", serde_json::Value::Null),
                    ("phase", serde_json::json!(if cancelled { "cancelled" } else { "failed" })),
                    ("message", serde_json::json!(error)),
                    ("error", if cancelled { serde_json::Value::Null } else { serde_json::json!(error) }),
                ]
            }
        };
        let mut updates = updates;
        updates.extend([
            ("pid", serde_json::Value::Null),
            ("ownerPid", serde_json::Value::Null),
            ("launcherPid", serde_json::Value::Null),
        ]);
        let _ = patch_carey_ace_training_status(&status_path, &updates);
        let mut services = manager.lock().await;
        services.end_native_workload("carey", "native-training");
        let _ = app_handle.emit("services-updated", services.get_service_info());
    });
    Ok(read_carey_ace_lora_training_state())
}

/// The best precision to train each base model at on this GPU, once the
/// runtime's install probe has measured it.
#[tauri::command]
async fn get_carey_training_recommendations(
    manager: tauri::State<'_, ManagerState>,
) -> Result<BTreeMap<String, String>, String> {
    let (def, native_dir) = {
        let services = manager.lock().await;
        services.native_service("carey").ok_or("Carey has no C++ runtime")?
    };
    let info = native_runtime::runtime_info("carey", &native_dir, &def, native_backend_preference("carey"));
    Ok(native_runtime::accelerator_memory(&info)
        .map(|memory| {
            carey_training::TRAINABLE_DITS
                .iter()
                .map(|variant| {
                    (variant.to_string(), carey_training::recommended_training_tier(variant, memory).to_string())
                })
                .collect()
        })
        .unwrap_or_default())
}

#[tauri::command]
fn cancel_carey_ace_lora_training() -> Result<CareyAceTrainingState, String> {
    let state = read_carey_ace_lora_training_state();
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(state);
    }
    // ace-train saves its adapter at the next optimizer update once asked;
    // killing it would lose that save.
    if state.runtime.as_deref() == Some("acestep.cpp") {
        let path = state.cancel_path.as_deref().map(PathBuf::from).ok_or("The training job has no cancel file")?;
        write_cancel_marker(&path)?;
        if let Some(status_path) = carey_ace_current_training_status_path() {
            patch_carey_ace_training_status(
                &status_path,
                &[("message", serde_json::json!("Cancellation requested: finishing the current update and saving the adapter."))],
            )?;
        }
        return Ok(read_carey_ace_lora_training_state());
    }

    let cancel_path = state.cancel_path.as_deref().map(PathBuf::from).or_else(|| {
        state
            .run_dir
            .as_deref()
            .map(|run_dir| PathBuf::from(run_dir).join("cancel.requested"))
    });
    if let Some(path) = cancel_path.as_ref() {
        write_cancel_marker(path)?;
    }

    let mut pids = Vec::new();
    if let Some(pid) = state.child_pid {
        pids.push(pid);
    }
    if let Some(pid) = state.pid {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }
    if let Some(pid) = state.launcher_pid {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }
    for pid in discover_carey_ace_training_pids(&state) {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }

    let mut warnings = Vec::new();
    for pid in pids {
        if let Err(error) = terminate_process_tree(pid) {
            warnings.push(error);
        }
    }

    let message = if warnings.is_empty() {
        "Training cancelled.".to_string()
    } else {
        format!(
            "Training cancelled. Process cleanup warning: {}",
            warnings.join("; ")
        )
    };
    if let Some(status_path) = carey_ace_current_training_status_path() {
        write_carey_ace_training_cancelled_state(&status_path, cancel_path.as_deref(), &message)?;
    }

    Ok(read_carey_ace_lora_training_state())
}

#[tauri::command]
fn get_sa3_lora_state(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<Sa3LoraState, String> {
    build_sa3_lora_state(repo_root.inner())
}

fn install_managed_sa3_checkpoint(source: &Path, destination: &Path) -> Result<(), String> {
    let parent = destination
        .parent()
        .ok_or_else(|| format!("{} has no parent folder", destination.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;

    let file_name = destination
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let suffix = format!("{}-{nonce}", std::process::id());
    let staged = parent.join(format!(".{file_name}.{suffix}.tmp"));
    let backup = parent.join(format!(".{file_name}.{suffix}.bak"));

    let source_len = std::fs::metadata(source)
        .map_err(|e| format!("Cannot inspect {}: {}", source.display(), e))?
        .len();
    let copied = std::fs::copy(source, &staged).map_err(|e| {
        format!(
            "Cannot stage checkpoint {} at {}: {}",
            source.display(),
            staged.display(),
            e
        )
    })?;
    if copied != source_len {
        let _ = std::fs::remove_file(&staged);
        return Err(format!(
            "Checkpoint copy was incomplete: copied {copied} of {source_len} bytes"
        ));
    }

    let had_destination = destination.is_file();
    if had_destination {
        if let Err(error) = std::fs::rename(destination, &backup) {
            let _ = std::fs::remove_file(&staged);
            return Err(format!(
                "Cannot prepare {} for replacement: {}",
                destination.display(),
                error
            ));
        }
    }

    if let Err(error) = std::fs::rename(&staged, destination) {
        if had_destination {
            let _ = std::fs::rename(&backup, destination);
        }
        let _ = std::fs::remove_file(&staged);
        return Err(format!(
            "Cannot activate checkpoint at {}: {}",
            destination.display(),
            error
        ));
    }

    if had_destination {
        let _ = std::fs::remove_file(&backup);
    }
    Ok(())
}

#[cfg(test)]
mod sa3_lora_checkpoint_tests {
    use super::{install_managed_sa3_checkpoint, Sa3LoraCatalogEntry};

    fn temp_test_dir() -> std::path::PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "gary4local-sa3-checkpoint-test-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn manual_catalog_entries_have_no_training_checkpoint_history() {
        let entry: Sa3LoraCatalogEntry = serde_json::from_value(serde_json::json!({
            "path": "C:\\loras\\manual.safetensors",
            "strength": 1.0
        }))
        .expect("manual catalog entry should deserialize");

        assert!(entry.training_job_id.is_none());
        assert!(entry.training_checkpoints.is_empty());
        assert!(entry.selected_training_step.is_none());
    }

    #[test]
    fn managed_checkpoint_install_replaces_the_active_file() {
        let root = temp_test_dir();
        std::fs::create_dir_all(&root).expect("create test folder");
        let source = root.join("step-500.safetensors");
        let destination = root.join("active.safetensors");
        std::fs::write(&source, b"checkpoint-500").expect("write source checkpoint");
        std::fs::write(&destination, b"checkpoint-1000").expect("write active checkpoint");

        install_managed_sa3_checkpoint(&source, &destination)
            .expect("checkpoint activation should succeed");

        assert_eq!(
            std::fs::read(&destination).expect("read active checkpoint"),
            b"checkpoint-500"
        );
        let leftovers = std::fs::read_dir(&root)
            .expect("read test folder")
            .flatten()
            .filter(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                name.ends_with(".tmp") || name.ends_with(".bak")
            })
            .count();
        assert_eq!(leftovers, 0);

        std::fs::remove_dir_all(root).expect("remove test folder");
    }
}

/// Existing Python catalog controls also affect native conversion and cleanup
/// protections. Serialize both sets of controls and retain their workload lease
/// until all file writes complete, including errors from prompt generation.
async fn edit_sa3_lora_registry<T>(
    root: &Path,
    manager: &ManagerState,
    operation: impl std::future::Future<Output = Result<T, String>>,
) -> Result<T, String> {
    let _library = gary4local_core::lora_library::lease(root, gary4local_core::service::Service::Sa3)?;
    if storage::storage_info(root).pending_restart {
        return Err("Restart before editing adapters in your selected storage.".into());
    }
    let _launch = sa3_training::LAUNCH
        .try_lock()
        .map_err(|_| "SA3 training or migration is already starting")?;
    if matches!(
        read_sa3_lora_training_state().status.as_str(),
        "starting" | "running"
    ) || matches!(
        read_sa3_autolabel_state().status.as_str(),
        "starting" | "running"
    ) {
        return Err("Wait for SA3 training and dataset jobs before editing adapters.".into());
    }
    let _mutation = native_runtime::mutation_guard().await;
    let _registry = sa3_loras::registry_edit_guard()?;
    {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot edit SA3 adapters: {blocker}"));
        }
        services.begin_native_workload("sa3", "legacy-lora-edit", "SA3 adapter registry update")?;
    }
    let result = operation.await;
    manager
        .lock()
        .await
        .end_native_workload("sa3", "legacy-lora-edit");
    result
}

#[tauri::command]
async fn upsert_sa3_lora(
    name: String,
    checkpoint_path: String,
    prompts_path: Option<String>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3LoraState, String> {
    let state = edit_sa3_lora_registry(repo_root.inner(), manager.inner(), async {
        let normalized_name = sanitize_lora_name(&name).ok_or_else(|| {
            "LoRA name must use lowercase letters, numbers, '-' or '_'".to_string()
        })?;
        if sa3_loras::read_catalog(repo_root.inner())?
            .get(&normalized_name)
            .is_some_and(|entry| entry.native_only)
        {
            return Err("This name belongs to a native LoRA; choose a different name.".into());
        }
        let checkpoint_file = PathBuf::from(checkpoint_path.trim());
        if !looks_like_sa3_lora_checkpoint(&checkpoint_file) {
            return Err(format!(
                "{} does not look like an SA3 LoRA checkpoint file",
                checkpoint_file.display()
            ));
        }

        let normalized_prompts_path = prompts_path
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        let prompts_dir = normalized_prompts_path.as_ref().map(PathBuf::from);
        if let Some(prompts_dir) = prompts_dir.as_ref() {
            if !prompts_dir.is_dir() {
                return Err(format!(
                    "{} is not a valid prompts/source folder",
                    prompts_dir.display()
                ));
            }
        }

        let mut catalog = read_sa3_lora_catalog()?;
        let strength = catalog
            .get(&normalized_name)
            .map(|entry| entry.strength)
            .unwrap_or_else(default_lora_scale);
        catalog.insert(
            normalized_name,
            Sa3LoraCatalogEntry {
                path: checkpoint_file.to_string_lossy().to_string(),
                prompts_path: normalized_prompts_path,
                strength,
                training_job_id: None,
                training_checkpoints: Vec::new(),
                selected_training_step: None,
            },
        );
        save_sa3_lora_catalog(&catalog)?;
        let state = build_sa3_lora_state(repo_root.inner())?;
        Ok(state)
    })
    .await?;
    let _ = try_reload_sa3_admin().await;
    Ok(state)
}

#[tauri::command]
async fn activate_sa3_lora_checkpoint(
    name: String,
    step: u32,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3LoraState, String> {
    let state = edit_sa3_lora_registry(repo_root.inner(), manager.inner(), async {
        let normalized_name =
            sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
        let mut catalog = read_sa3_lora_catalog()?;
        let checkpoint = {
            let entry = catalog
                .get(&normalized_name)
                .ok_or_else(|| format!("LoRA '{}' is not registered", normalized_name))?;
            if entry.training_job_id.is_none() || entry.training_checkpoints.is_empty() {
                return Err(format!(
                    "LoRA '{}' was not registered by Gary's SA3 trainer",
                    normalized_name
                ));
            }
            entry
                .training_checkpoints
                .iter()
                .find(|checkpoint| checkpoint.step == step)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "Training checkpoint step {} is not registered for '{}'",
                        step, normalized_name
                    )
                })?
        };

        let source = PathBuf::from(&checkpoint.path);
        if !looks_like_sa3_lora_checkpoint(&source) {
            return Err(format!(
                "Training checkpoint {} is missing or invalid",
                source.display()
            ));
        }

        let managed_path = sa3_lora_dir().join(format!("{}.safetensors", normalized_name));
        install_managed_sa3_checkpoint(&source, &managed_path)?;

        if let Some(entry) = catalog.get_mut(&normalized_name) {
            entry.path = managed_path.to_string_lossy().to_string();
            entry.selected_training_step = Some(checkpoint.step);
        }
        save_sa3_lora_catalog(&catalog)?;
        let state = build_sa3_lora_state(repo_root.inner())?;
        Ok(state)
    })
    .await?;
    let _ = try_reload_sa3_admin().await;
    Ok(state)
}

#[tauri::command]
async fn remove_sa3_lora(
    name: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3LoraState, String> {
    let state = edit_sa3_lora_registry(repo_root.inner(), manager.inner(), async {
        let normalized_name =
            sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
        let mut catalog = read_sa3_lora_catalog()?;
        catalog.remove(&normalized_name);
        save_sa3_lora_catalog(&catalog)?;
        let state = build_sa3_lora_state(repo_root.inner())?;
        Ok(state)
    })
    .await?;
    let _ = try_reload_sa3_admin().await;
    Ok(state)
}

fn resolve_managed_path(path: &Path, managed_root: &Path) -> Result<Option<PathBuf>, String> {
    if !path.exists() {
        return Ok(None);
    }

    let canonical_root = managed_root
        .canonicalize()
        .map_err(|e| format!("Cannot resolve {}: {}", managed_root.display(), e))?;
    let canonical_path = path
        .canonicalize()
        .map_err(|e| format!("Cannot resolve {}: {}", path.display(), e))?;
    if !canonical_path.starts_with(&canonical_root) || canonical_path == canonical_root {
        return Err(format!(
            "Refusing to delete {} because it is outside Gary's runtime storage",
            path.display()
        ));
    }

    Ok(Some(canonical_path))
}

/// Collect every regular file under `dir`, skipping symlinks, as (size, path).
fn collect_files_skipping_links(dir: &Path, out: &mut Vec<(u64, std::path::PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_skipping_links(&path, out);
        } else if meta.is_file() {
            out.push((meta.len(), path));
        }
    }
}

/// Drop blob copies that Windows duplicated during download.
///
/// Without developer mode the hub cannot create symlinks, so it writes every
/// file twice: once as blobs/{etag} and again as snapshots/{rev}/{name}. The
/// snapshot copy is the one that gets used -- file_download checks the pointer
/// path before it looks for a blob -- so the blob is dead weight costing as
/// much as the model itself.
///
/// A symlinked snapshot is the opposite case: there the blob IS the file and
/// the snapshot merely points at it. Deleting it would leave a broken link,
/// which os.path.exists reports as missing and the hub answers by downloading
/// again. Symlinks are skipped entirely, so this is a no-op once a user turns
/// developer mode on.
///
/// Blobs are named by content hash, so a blob is matched to its snapshot twin
/// by size. A size is only reclaimed when the snapshots hold at least as many
/// real files of that size as there are blobs, which means every blob being
/// dropped is accounted for by a copy that survives.
fn reclaim_duplicate_hf_blobs(repo_dir: &Path) -> u64 {
    let mut snapshot_files = Vec::new();
    collect_files_skipping_links(&repo_dir.join("snapshots"), &mut snapshot_files);
    if snapshot_files.is_empty() {
        return 0;
    }

    let mut snapshot_counts: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::new();
    for (size, _) in &snapshot_files {
        *snapshot_counts.entry(*size).or_default() += 1;
    }

    let mut blobs_by_size: std::collections::HashMap<u64, Vec<std::path::PathBuf>> =
        std::collections::HashMap::new();
    let blobs_dir = repo_dir.join("blobs");
    if let Ok(entries) = std::fs::read_dir(&blobs_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            // A partial download is still in flight; leave it alone.
            if path.extension().is_some_and(|ext| ext == "incomplete") {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            blobs_by_size.entry(meta.len()).or_default().push(path);
        }
    }

    let mut reclaimed = 0;
    for (size, blobs) in blobs_by_size {
        if snapshot_counts.get(&size).copied().unwrap_or(0) < blobs.len() {
            continue;
        }
        for blob in blobs {
            if remove_managed_path(&blob, &blobs_dir).unwrap_or(false) {
                reclaimed += size;
            }
        }
    }
    reclaimed
}

/// Remove one file from a Hugging Face repo cache, blob copy included.
///
/// Windows cannot symlink without developer mode, so the hub stores each file
/// twice: once under blobs/ and again under snapshots/. Deleting the snapshot
/// entry alone leaves the larger half behind, and the blob is named by content
/// hash so it cannot be found by name. Blobs are matched by size instead, and
/// only dropped when no remaining snapshot entry wants a file that size.
fn remove_hf_cached_file(
    repo_dir: &Path,
    filename: &str,
    managed_root: &Path,
) -> Result<u64, String> {
    let size_before = path_size(repo_dir);
    let snapshots_dir = repo_dir.join("snapshots");

    let mut removed_sizes: Vec<u64> = Vec::new();
    if let Ok(revisions) = std::fs::read_dir(&snapshots_dir) {
        for revision in revisions.flatten() {
            let candidate = revision.path().join(filename);
            if candidate.is_file() {
                removed_sizes.push(std::fs::metadata(&candidate).map(|m| m.len()).unwrap_or(0));
                remove_managed_path(&candidate, managed_root)?;
            }
        }
    }

    if removed_sizes.is_empty() {
        return Ok(0);
    }

    // What the snapshots still reference, so a shared blob is never dropped.
    let mut surviving_sizes: Vec<u64> = Vec::new();
    if let Ok(revisions) = std::fs::read_dir(&snapshots_dir) {
        for revision in revisions.flatten() {
            if let Ok(files) = std::fs::read_dir(revision.path()) {
                for file in files.flatten() {
                    if let Ok(meta) = file.metadata() {
                        if meta.is_file() {
                            surviving_sizes.push(meta.len());
                        }
                    }
                }
            }
        }
    }

    let blobs_dir = repo_dir.join("blobs");
    if let Ok(blobs) = std::fs::read_dir(&blobs_dir) {
        for blob in blobs.flatten() {
            let Ok(meta) = blob.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            let size = meta.len();
            if removed_sizes.contains(&size) && !surviving_sizes.contains(&size) {
                remove_managed_path(&blob.path(), managed_root)?;
            }
        }
    }

    Ok(size_before.saturating_sub(path_size(repo_dir)))
}

fn remove_managed_path(path: &Path, managed_root: &Path) -> Result<bool, String> {
    let Some(canonical_path) = resolve_managed_path(path, managed_root)? else {
        return Ok(false);
    };

    if canonical_path.is_dir() {
        std::fs::remove_dir_all(&canonical_path)
            .map_err(|e| format!("Cannot delete {}: {}", path.display(), e))?;
    } else {
        std::fs::remove_file(&canonical_path)
            .map_err(|e| format!("Cannot delete {}: {}", path.display(), e))?;
    }
    Ok(true)
}

#[cfg(test)]
mod carey_lora_catalog_tests {
    use super::{
        delete_carey_training_checkpoint_from_catalog, infer_carey_training_metadata,
        CareyLoraCatalogEntry, CareyTrainingCheckpoint,
    };
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    fn write_adapter(path: &Path) {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(path.join("adapter_model.safetensors"), b"adapter").unwrap();
        std::fs::write(path.join("adapter_config.json"), b"{}").unwrap();
    }

    fn test_root() -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gary4local-carey-catalog-{}-{unique}",
            std::process::id()
        ))
    }

    #[test]
    fn recognizes_legacy_gary_training_output_without_claiming_external_adapters() {
        let root = test_root();
        let jobs_root = root.join("jobs");
        let output = jobs_root.join("my-job").join("output");
        write_adapter(&output.join("checkpoints").join("epoch_25"));
        write_adapter(&output.join("best"));
        write_adapter(&output.join("final"));
        let external = root.join("external");
        write_adapter(&external);

        let make_entry = |path: &Path| CareyLoraCatalogEntry {
            path: path.to_string_lossy().to_string(),
            captions_path: None,
            scale: 1.0,
            backends: vec!["base".to_string(), "turbo".to_string()],
            model_family: "standard".to_string(),
            training_job_id: None,
            training_checkpoints: Vec::new(),
            selected_training_checkpoint: None,
        };
        let mut trained = make_entry(&output.join("best"));
        let mut manual = make_entry(&external);

        infer_carey_training_metadata(&mut trained, &jobs_root);
        infer_carey_training_metadata(&mut manual, &jobs_root);

        assert_eq!(trained.training_job_id.as_deref(), Some("my-job"));
        assert_eq!(
            trained.selected_training_checkpoint.as_deref(),
            Some("best")
        );
        assert_eq!(trained.training_checkpoints.len(), 3);
        assert!(manual.training_job_id.is_none());
        assert!(manual.training_checkpoints.is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn deletes_only_inactive_registered_training_checkpoints() {
        let root = test_root();
        let output = root
            .join("training")
            .join("jobs")
            .join("my-job")
            .join("output");
        let epoch = output.join("checkpoints").join("epoch_2");
        let final_checkpoint = output.join("final");
        write_adapter(&epoch);
        write_adapter(&final_checkpoint);

        let mut catalog = BTreeMap::from([(
            "test".to_string(),
            CareyLoraCatalogEntry {
                path: final_checkpoint.to_string_lossy().to_string(),
                captions_path: None,
                scale: 1.0,
                backends: vec!["base".to_string(), "turbo".to_string()],
                model_family: "standard".to_string(),
                training_job_id: Some("my-job".to_string()),
                training_checkpoints: vec![
                    CareyTrainingCheckpoint {
                        id: "epoch-2".to_string(),
                        label: "epoch 2".to_string(),
                        epoch: Some(2),
                        path: epoch.to_string_lossy().to_string(),
                    },
                    CareyTrainingCheckpoint {
                        id: "final".to_string(),
                        label: "final epoch".to_string(),
                        epoch: None,
                        path: final_checkpoint.to_string_lossy().to_string(),
                    },
                ],
                selected_training_checkpoint: Some("final".to_string()),
            },
        )]);

        let deleted =
            delete_carey_training_checkpoint_from_catalog(&mut catalog, "test", "epoch-2", &root)
                .unwrap();
        assert_eq!(deleted, "epoch 2");
        assert!(!epoch.exists());
        assert!(final_checkpoint.exists());
        assert_eq!(catalog["test"].training_checkpoints.len(), 1);

        let error =
            delete_carey_training_checkpoint_from_catalog(&mut catalog, "test", "final", &root)
                .unwrap_err();
        assert!(error.contains("active checkpoint"));
        assert!(final_checkpoint.exists());

        std::fs::remove_dir_all(&root).unwrap();
    }
}

#[cfg(test)]
mod managed_lora_deletion_tests {
    use super::remove_managed_path;
    use std::path::PathBuf;

    fn test_root(label: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gary4local-{label}-{}-{unique}",
            std::process::id()
        ))
    }

    #[test]
    fn removes_files_and_directories_inside_runtime_storage() {
        let root = test_root("managed-delete");
        let run_dir = root.join("training").join("jobs").join("test-1");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(run_dir.join("checkpoint.safetensors"), b"test").unwrap();

        assert!(remove_managed_path(&run_dir, &root).unwrap());
        assert!(!run_dir.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn refuses_to_remove_paths_outside_runtime_storage() {
        let root = test_root("managed-root");
        let outside = test_root("outside-file");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&outside, b"keep").unwrap();

        let error = remove_managed_path(&outside, &root).unwrap_err();
        assert!(error.contains("outside Gary's runtime storage"));
        assert!(outside.exists());

        std::fs::remove_dir_all(&root).unwrap();
        std::fs::remove_file(&outside).unwrap();
    }
}

fn sa3_current_job_matches(job_id: &str) -> bool {
    let current_path = sa3_training_current_job_path();
    std::fs::read_to_string(&current_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("jobId")
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|current_job_id| current_job_id == job_id)
}

#[tauri::command]
async fn delete_sa3_trained_lora(
    name: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3LoraState, String> {
    let state = edit_sa3_lora_registry(repo_root.inner(), manager.inner(), async {
        let normalized_name =
            sanitize_lora_name(&name).ok_or_else(|| "Invalid LoRA name".to_string())?;
        let mut catalog = read_sa3_lora_catalog()?;
        let entry = catalog
            .get(&normalized_name)
            .cloned()
            .ok_or_else(|| format!("LoRA '{}' is not registered", normalized_name))?;
        let job_id = entry.training_job_id.as_deref().ok_or_else(|| {
            format!(
            "LoRA '{}' was not created by Gary's SA3 trainer; only its registration can be removed",
            normalized_name
        )
        })?;

        let current_state = read_sa3_lora_training_state();
        if current_state.job_id.as_deref() == Some(job_id)
            && matches!(current_state.status.as_str(), "starting" | "running")
        {
            return Err(format!(
                "Cannot delete '{}' while its training job is running",
                normalized_name
            ));
        }

        let managed_root = sa3_runtime_dir();
        if !managed_root.exists() {
            return Err(format!(
                "Gary's SA3 runtime storage is missing at {}",
                managed_root.display()
            ));
        }

        let mut artifact_paths = std::collections::BTreeSet::new();
        artifact_paths.insert(PathBuf::from(&entry.path));
        artifact_paths.extend(
            entry
                .training_checkpoints
                .iter()
                .map(|checkpoint| PathBuf::from(&checkpoint.path)),
        );
        artifact_paths.insert(sa3_prompt_file_path(&normalized_name));
        artifact_paths.insert(sa3_training_logs_dir().join(format!("{}.log", job_id)));
        artifact_paths.insert(sa3_training_jobs_dir().join(job_id));
        if sa3_current_job_matches(job_id) {
            artifact_paths.insert(sa3_training_current_job_path());
        }

        // Validate every existing artifact before deleting the first one. This keeps
        // a malformed catalog from causing a partial cleanup before safety refuses it.
        for path in &artifact_paths {
            resolve_managed_path(path, &managed_root)?;
        }
        for path in artifact_paths {
            remove_managed_path(&path, &managed_root)?;
        }

        catalog.remove(&normalized_name);
        save_sa3_lora_catalog(&catalog)?;
        let state = build_sa3_lora_state(repo_root.inner())?;
        Ok(state)
    })
    .await?;
    let _ = try_reload_sa3_admin().await;
    Ok(state)
}

#[tauri::command]
async fn build_sa3_lora_prompts(
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3PromptsBuildResult, String> {
    edit_sa3_lora_registry(repo_root.inner(), manager.inner(), async {
        let initial_state = build_sa3_lora_state(repo_root.inner())?;
        let mut sources = BTreeMap::new();
        for entry in &initial_state.entries {
            if entry.registered && entry.caption_count > 0 {
                if let Some(path) = &entry.resolved_prompts_path {
                    sources.insert(entry.name.clone(), PathBuf::from(path));
                }
            }
        }
        for entry in sa3_loras::state(repo_root.inner())?.entries {
            if let Some(path) = entry.prompts_path {
                sources.insert(entry.name, PathBuf::from(path));
            }
        }
        let root = repo_root.inner().clone();
        let outputs = tauri::async_runtime::spawn_blocking(move || {
            sources
                .into_iter()
                .map(|(name, dataset)| sa3_prompts::build(&root, &name, &dataset, true))
                .collect::<Result<Vec<_>, String>>()
        })
        .await
        .map_err(|error| error.to_string())??;
        let outputs = if outputs.is_empty() {
            vec!["No registered SA3 LoRAs with txt sidecars were found.".into()]
        } else {
            outputs
        };

        ensure_default_sa3_prompts(repo_root.inner())?;
        let state = build_sa3_lora_state(repo_root.inner())?;
        Ok(Sa3PromptsBuildResult {
            state,
            output: outputs.join("\n"),
        })
    })
    .await
}

#[tauri::command]
fn get_sa3_dataset_sidecars(dataset_path: String) -> Result<Vec<Sa3DatasetSidecarEntry>, String> {
    read_sa3_dataset_sidecars(&dataset_path)
}

#[tauri::command]
fn save_sa3_dataset_sidecars(
    dataset_path: String,
    sidecars: Vec<Sa3DatasetSidecarUpdate>,
) -> Result<Sa3DatasetSidecarSaveResult, String> {
    save_sa3_dataset_sidecar_updates(&dataset_path, sidecars)
}

#[tauri::command]
async fn suggest_sa3_track_metadata(
    dataset_path: String,
    audio_path: String,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<Sa3TrackMetadataSuggestion, String> {
    let root = canonical_sa3_dataset_root(&dataset_path)?;
    let requested = PathBuf::from(audio_path.trim());
    let resolved = resolve_dataset_audio_entry(&root, &requested, is_sa3_dataset_audio_file)?;

    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart to use your selected storage before audio analysis.".into());
    }
    let workload = sa3_analysis::workload_id();
    let tool = {
        let mut services = manager.lock().await;
        let native_selected = services.uses_native_tools("sa3");
        let tool = services
            .native_service("sa3")
            .and_then(|(def, dir)| native_runtime::installed("sa3", &dir, &def.executable))
            .map(|install| install.executable("sa3-audio-analyze.exe"))
            .filter(|path| path.is_file());
        if tool.is_none() && native_selected {
            return Err("Prepare a compatible SA3 C++ runtime with native audio analysis before using BPM/key suggestions.".into());
        }
        if tool.is_some() {
            services.begin_native_workload("sa3", &workload, "SA3 audio metadata analysis")?;
        }
        tool
    };
    if let Some(tool) = tool {
        let result = sa3_analysis::analyze(repo_root.inner(), &tool, &resolved).await;
        manager.lock().await.end_native_workload("sa3", &workload);
        result
    } else {
        sa3_analysis::analyze_legacy(repo_root.inner(), &resolved).await
    }
}

fn read_sa3_autolabel_state() -> Sa3AutolabelState {
    match std::fs::read_to_string(sa3_autolabel_status_path()) {
        Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
        Err(_) => Sa3AutolabelState::default(),
    }
}

fn read_reconciled_sa3_autolabel_state() -> Sa3AutolabelState {
    let status_path = sa3_autolabel_status_path();
    reconcile_owned_workload_status(
        &status_path,
        "SA3 auto-label",
        carey_ace_training_parent_is_running,
    )
    .unwrap_or_else(|error| {
        log::warn!("Could not reconcile SA3 auto-label status: {error}");
    });
    read_sa3_autolabel_state()
}

fn write_sa3_autolabel_state(status_path: &Path, state: &Sa3AutolabelState) -> Result<(), String> {
    if let Some(parent) = status_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    let raw = serde_json::to_string_pretty(state)
        .map_err(|e| format!("Cannot serialize auto-label state: {}", e))?;
    std::fs::write(status_path, raw)
        .map_err(|e| format!("Cannot write {}: {}", status_path.display(), e))
}

fn write_sa3_autolabel_launch_state(status_path: &Path, style: &str) -> Result<(), String> {
    let state = Sa3AutolabelState {
        status: "starting".to_string(),
        phase: "starting".to_string(),
        message: "Launching auto-label".to_string(),
        style: style.to_string(),
        owner_pid: Some(std::process::id()),
        ..Default::default()
    };
    write_sa3_autolabel_state(status_path, &state)
}

fn write_sa3_autolabel_process_id(status_path: &Path, pid: u32) -> Result<(), String> {
    let mut state = read_sa3_autolabel_state();
    state.pid = Some(pid);
    write_sa3_autolabel_state(status_path, &state)
}

fn mark_sa3_autolabel_failed(message: &str, expected_pid: Option<u32>) -> Result<(), String> {
    let mut state = read_sa3_autolabel_state();
    if let Some(expected_pid) = expected_pid {
        if state.pid != Some(expected_pid) {
            return Ok(());
        }
    }
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(());
    }
    state.status = "failed".to_string();
    state.phase = "error".to_string();
    state.message = message.to_string();
    state.error = Some(message.to_string());
    state.current_path = String::new();
    state.pid = None;
    state.owner_pid = None;
    write_sa3_autolabel_state(&sa3_autolabel_status_path(), &state)
}

fn mark_sa3_autolabel_cancelled() {
    // The python process may be killed before it can record the terminal state.
    let mut state = read_sa3_autolabel_state();
    state.status = "cancelled".to_string();
    state.phase = "cancelled".to_string();
    state.message = "Auto-label cancelled".to_string();
    state.current_path = String::new();
    state.error = None;
    state.pid = None;
    state.owner_pid = None;
    let _ = write_sa3_autolabel_state(&sa3_autolabel_status_path(), &state);
}

fn carey_autolabel_python(repo_root: &Path) -> PathBuf {
    repo_root
        .join("services")
        .join("carey")
        .join("env")
        .join("Scripts")
        .join("python.exe")
}

fn carey_autolabel_script(repo_root: &Path) -> PathBuf {
    repo_root
        .join("services")
        .join("carey")
        .join("sa3_autolabel.py")
}

const CAREY_CAPTION_LM_MODELS: [&str; 3] = [
    "acestep-5Hz-lm-0.6B",
    "acestep-5Hz-lm-1.7B",
    "acestep-5Hz-lm-4B",
];

fn validate_carey_caption_lm_model(model: &str) -> Result<&str, String> {
    let model = model.trim();
    if CAREY_CAPTION_LM_MODELS.contains(&model) {
        Ok(model)
    } else {
        Err(format!("Unknown ACE-Step LM model: {model}"))
    }
}

fn carey_sa3_captioner_required_files(repo_root: &Path, model: &str) -> Vec<PathBuf> {
    let model_dir = repo_root
        .join("services")
        .join("carey")
        .join("checkpoints")
        .join(model);
    let mut required = vec![
        model_dir.join("config.json"),
        model_dir.join("tokenizer.json"),
        model_dir.join("tokenizer_config.json"),
    ];
    if model == "acestep-5Hz-lm-4B" {
        required.extend([
            model_dir.join("model.safetensors.index.json"),
            model_dir.join("model-00001-of-00002.safetensors"),
            model_dir.join("model-00002-of-00002.safetensors"),
        ]);
    } else {
        required.push(model_dir.join("model.safetensors"));
    }
    required
}

fn carey_sa3_captioner_downloaded(repo_root: &Path, model: &str) -> bool {
    carey_sa3_captioner_required_files(repo_root, model)
        .into_iter()
        .all(|path| path.is_file())
}

fn build_sa3_autolabel_availability(
    repo_root: &Path,
    caption_lm_model: &str,
) -> Sa3AutolabelAvailability {
    let carey_built =
        carey_autolabel_python(repo_root).is_file() && carey_autolabel_script(repo_root).is_file();
    let captioner_downloaded = carey_sa3_captioner_downloaded(repo_root, caption_lm_model);
    Sa3AutolabelAvailability {
        available: carey_built && captioner_downloaded,
        carey_built,
        captioner_downloaded,
        blocker: if !carey_built { Some("Build Carey before auto-labeling.".into()) }
            else if !captioner_downloaded { Some(format!("Download the ACE-Step {} captioner from Carey → Models before auto-labeling.", carey_caption_lm_size(caption_lm_model))) }
            else { None },
    }
}

/// On C++ Carey the captioner is the LM GGUF of that size, beside the DiT and
/// VAE every Carey tier downloads.
fn native_sa3_autolabel_availability(repo_root: &Path, caption_lm_model: &str) -> Sa3AutolabelAvailability {
    let captioner_downloaded = carey_caption::lm_file(repo_root, carey_caption_lm_size(caption_lm_model)).is_ok();
    let mut missing = Vec::new();
    if !captioner_downloaded { missing.push(format!("the {} captioner", carey_caption_lm_size(caption_lm_model))); }
    if carey_caption::caption_dit(repo_root).is_err() { missing.push("a Carey audio model (DiT)".into()); }
    if carey_caption::caption_vae(repo_root).is_err() { missing.push("Carey's shared VAE".into()); }
    let blocker = (!missing.is_empty()).then(|| format!(
        "Auto-labeling needs {}. Download the missing models from Carey → Models. The audio model and VAE turn audio into codes for the captioner.", missing.join(" and ")));
    Sa3AutolabelAvailability {
        available: blocker.is_none(),
        carey_built: true,
        captioner_downloaded,
        blocker,
    }
}

/// "1.7B" from "acestep-5Hz-lm-1.7B".
fn carey_caption_lm_size(caption_lm_model: &str) -> &str {
    caption_lm_model.trim().trim_start_matches("acestep-5Hz-lm-")
}

#[tauri::command]
async fn get_sa3_autolabel_availability(
    caption_lm_model: String,
    manager: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<Sa3AutolabelAvailability, String> {
    let caption_lm_model = validate_carey_caption_lm_model(&caption_lm_model)?;
    let services = manager.lock().await;
    if services.uses_native_tools("carey") {
        let mut availability = native_sa3_autolabel_availability(repo_root.inner(), caption_lm_model);
        if services.migration_launch("carey", carey_models::TIERS[0]).is_err() {
            availability.carey_built = false;
            availability.available = false;
            availability.blocker = Some("Install Carey's C++ runtime from Carey before auto-labeling.".into());
        }
        return Ok(availability);
    }
    Ok(build_sa3_autolabel_availability(
        repo_root.inner(),
        caption_lm_model,
    ))
}

#[tauri::command]
fn get_sa3_autolabel_state() -> Sa3AutolabelState {
    read_reconciled_sa3_autolabel_state()
}

#[tauri::command]
async fn start_sa3_autolabel(
    dataset_path: String,
    style: String,
    caption_lm_model: String,
    manager: tauri::State<'_, ManagerState>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    app_handle: tauri::AppHandle,
) -> Result<Sa3AutolabelState, String> {
    let style = match style.trim() {
        "bare" => "bare",
        "labeled" => "labeled",
        _ => return Err("style must be 'bare' or 'labeled'".to_string()),
    };
    let caption_lm_model = validate_carey_caption_lm_model(&caption_lm_model)?;
    let root = canonical_sa3_dataset_root(&dataset_path)?;

    let current = read_reconciled_sa3_autolabel_state();
    if matches!(current.status.as_str(), "starting" | "running") {
        return Err("An auto-label job is already running.".to_string());
    }
    if manager.lock().await.uses_native_tools("carey") {
        return start_native_sa3_autolabel(root, style, caption_lm_model, repo_root.inner(), manager.inner(), app_handle).await;
    }

    let availability = build_sa3_autolabel_availability(repo_root.inner(), caption_lm_model);
    let python_exe = carey_autolabel_python(repo_root.inner());
    if !availability.carey_built {
        return Err("Carey must be built to auto-label — it runs the caption model.".to_string());
    }
    if !availability.captioner_downloaded {
        return Err(format!(
            "Download the selected ACE-Step captioner ({caption_lm_model}) from Carey → Models before auto-labeling."
        ));
    }
    let script_path = carey_autolabel_script(repo_root.inner());
    if !script_path.exists() {
        return Err(format!("Missing {}", script_path.display()));
    }

    let dir = sa3_autolabel_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create {}: {}", dir.display(), e))?;
    let status_path = sa3_autolabel_status_path();
    let cancel_path = sa3_autolabel_cancel_path();
    let log_path = sa3_autolabel_log_path();
    let _ = std::fs::remove_file(&cancel_path);

    write_sa3_autolabel_launch_state(&status_path, style)?;

    // Auto-stop the managed Carey inference service so it releases CUDA; the job's own
    // ensure_carey_stopped waits for it to go down before starting the temp LM server.
    {
        let mut mgr = manager.lock().await;
        mgr.stop("carey").ok();
    }

    let log_file = std::fs::File::create(&log_path)
        .map_err(|e| format!("Cannot create {}: {}", log_path.display(), e))?;
    let log_file_err = log_file
        .try_clone()
        .map_err(|e| format!("Cannot clone log handle: {}", e))?;

    let mut cmd = tokio::process::Command::new(&python_exe);
    hide_console_window(&mut cmd);
    cmd.arg("-u")
        .arg(&script_path)
        .arg("--dataset-dir")
        .arg(&root)
        .arg("--style")
        .arg(style)
        .arg("--caption-lm-model")
        .arg(caption_lm_model)
        .arg("--run-dir")
        .arg(&dir)
        .arg("--log-path")
        .arg(&log_path)
        .arg("--status-path")
        .arg(&status_path)
        .arg("--cancel-path")
        .arg(&cancel_path)
        .arg("--current-job-path")
        .arg(sa3_autolabel_current_job_path())
        .current_dir(repo_root.join("services").join("carey"))
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_file_err))
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    if let Some(token) = read_hf_token() {
        cmd.env("HF_TOKEN", token);
    }
    workload_job::configure_tokio_command(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            let message = format!("Failed to launch auto-label: {}", error);
            let _ = mark_sa3_autolabel_failed(&message, None);
            return Err(message);
        }
    };
    if let Err(error) = workload_job::enroll_tokio_child(&child) {
        let _ = child.kill().await;
        let message = format!(
            "Failed to enroll auto-label in the managed workload group: {}",
            error
        );
        let _ = mark_sa3_autolabel_failed(&message, None);
        return Err(message);
    }

    if let Some(pid) = child.id() {
        if let Err(error) = write_sa3_autolabel_process_id(&status_path, pid) {
            let _ = child.kill().await;
            let message = format!("Failed to record auto-label process {}: {}", pid, error);
            let _ = mark_sa3_autolabel_failed(&message, None);
            return Err(message);
        }

        tauri::async_runtime::spawn(async move {
            let exit_result = child.wait().await;
            let message = match exit_result {
                Ok(status) => format!(
                    "Auto-label process {} exited without recording a terminal state ({}). Check the auto-label log for details.",
                    pid, status
                ),
                Err(error) => format!(
                    "Could not monitor auto-label process {}: {}. Check the auto-label log for details.",
                    pid, error
                ),
            };
            let _ = mark_sa3_autolabel_failed(&message, Some(pid));
        });
    }

    Ok(read_sa3_autolabel_state())
}

fn update_sa3_autolabel_state(update: impl FnOnce(&mut Sa3AutolabelState)) {
    let mut state = read_sa3_autolabel_state();
    update(&mut state);
    let _ = write_sa3_autolabel_state(&sa3_autolabel_status_path(), &state);
}

/// SA3 auto-label on C++ Carey: a private ace-server captions each song as
/// Carey's own dataset captioning does. It reports through the status file
/// the Python helper wrote, so the SA3 modal polls and cancels it the same way.
async fn start_native_sa3_autolabel(
    dataset: PathBuf,
    style: &str,
    caption_lm_model: &str,
    repo_root: &Path,
    manager: &ManagerState,
    app_handle: tauri::AppHandle,
) -> Result<Sa3AutolabelState, String> {
    if matches!(read_carey_ace_lora_training_state().status.as_str(), "starting" | "running") {
        return Err("Wait for Carey's training to finish: auto-label runs on the same GPU.".into());
    }
    let options = carey_caption::Options {
        dataset: dataset.clone(),
        lm: carey_caption::lm_file(repo_root, carey_caption_lm_size(caption_lm_model))?,
        dit: carey_caption::caption_dit(repo_root)?,
        vae: carey_caption::caption_vae(repo_root)?,
        overwrite: true,
        bpm_analysis: true,
        key_analysis: true,
        trigger: String::new(),
    };
    let mut files = Vec::new();
    collect_sa3_dataset_audio_files(&dataset, &dataset, &mut std::collections::HashSet::new(), &mut files)?;

    let dir = sa3_autolabel_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create {}: {}", dir.display(), e))?;
    let status_path = sa3_autolabel_status_path();
    let cancel_path = sa3_autolabel_cancel_path();
    let log_path = sa3_autolabel_log_path();
    let _ = std::fs::remove_file(&cancel_path);
    // Each run's private server logs beside the status; keep only this run's.
    for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("server-") && name.ends_with(".log") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    if files.is_empty() {
        let state = Sa3AutolabelState {
            status: "completed".into(),
            phase: "done".into(),
            message: "No audio files found".into(),
            style: style.into(),
            ..Default::default()
        };
        write_sa3_autolabel_state(&status_path, &state)?;
        return Ok(state);
    }
    write_sa3_autolabel_launch_state(&status_path, style)?;

    let reserved = {
        let mut services = manager.lock().await;
        services.stop_if_native("carey");
        let reserved = services
            .native_mutation_blocker("carey")
            .map_or(Ok(()), |blocker| Err(format!("Cannot auto-label: {blocker}.")))
            .and_then(|_| services.migration_launch("carey", carey_models::TIERS[0]))
            .and_then(|(_, _, launch)| {
                services.begin_native_workload("carey", "native-autolabel", "SA3 auto-label")?;
                Ok(launch)
            });
        let _ = app_handle.emit("services-updated", services.get_service_info());
        reserved
    };
    let launch = match reserved {
        Ok(launch) => launch,
        Err(error) => {
            let _ = mark_sa3_autolabel_failed(&error, None);
            return Err(error);
        }
    };
    let total = files.len() as u32;
    let _ = std::fs::write(
        &log_path,
        format!("Auto-labeling {} tracks in {} with {}\n", total, user_facing_windows_path(&dataset), options.lm),
    );
    update_sa3_autolabel_state(|state| {
        state.status = "running".into();
        state.phase = "loading-model".into();
        state.message = "Loading caption models".into();
        state.total = total;
    });

    let labeled = style == "labeled";
    let manager = manager.clone();
    tauri::async_runtime::spawn(async move {
        let log = |line: &str| {
            use std::io::Write;
            if let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(&log_path) {
                let _ = writeln!(file, "{line}");
            }
        };
        let outcome = async {
            let server = migration_verify::PrivateServer::start(&launch, &dir, "SA3 auto-label captioner", &[]).await?;
            let result = carey_caption::label_sa3_dataset(
                &server,
                &options,
                &files,
                labeled,
                &dir,
                |progress| {
                    log(&format!("[{}/{}] {}", progress.index, progress.total, progress.name));
                    // A cancelled job's state is already terminal.
                    if cancel_path.exists() {
                        return;
                    }
                    let current = user_facing_windows_path(&files[progress.index - 1]);
                    update_sa3_autolabel_state(|state| {
                        state.status = "running".into();
                        state.phase = "analyzing".into();
                        state.message = format!("Analyzing {}", progress.name);
                        state.current_path = current;
                        state.done = (progress.index - 1) as u32;
                    });
                },
                || cancel_path.exists(),
            )
            .await;
            let _ = server.stop().await;
            result
        }
        .await;
        let cancelled = cancel_path.exists();
        log(match &outcome {
            _ if cancelled => "Auto-label cancelled",
            Ok(()) => "Done",
            Err(error) => error,
        });
        update_sa3_autolabel_state(|state| {
            state.current_path.clear();
            state.pid = None;
            state.owner_pid = None;
            if cancelled {
                state.status = "cancelled".into();
                state.phase = "cancelled".into();
                state.message = "Auto-label cancelled".into();
                state.error = None;
                return;
            }
            match outcome {
                Ok(()) => {
                    state.status = "completed".into();
                    state.phase = "done".into();
                    state.message = format!("Auto-labeled {total} track{}", if total == 1 { "" } else { "s" });
                    state.done = total;
                    state.error = None;
                }
                Err(error) => {
                    state.status = "failed".into();
                    state.phase = "error".into();
                    state.message = error.clone();
                    state.error = Some(error);
                }
            }
        });
        let mut services = manager.lock().await;
        services.end_native_workload("carey", "native-autolabel");
        let _ = app_handle.emit("services-updated", services.get_service_info());
    });
    Ok(read_sa3_autolabel_state())
}

#[tauri::command]
fn cancel_sa3_autolabel() -> Result<Sa3AutolabelState, String> {
    let state = read_reconciled_sa3_autolabel_state();
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(state);
    }
    write_cancel_marker(&sa3_autolabel_cancel_path())?;
    if let Some(pid) = state.pid {
        let _ = terminate_process_tree(pid);
    }
    mark_sa3_autolabel_cancelled();
    Ok(read_sa3_autolabel_state())
}

#[cfg(test)]
mod sa3_autolabel_availability_tests {
    use super::{build_sa3_autolabel_availability, validate_carey_caption_lm_model};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn checks_the_selected_captioner_files() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock should be after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary-sa3-autolabel-availability-{}-{}",
            std::process::id(),
            stamp
        ));
        let carey = root.join("services").join("carey");
        let python = carey.join("env").join("Scripts").join("python.exe");
        let script = carey.join("sa3_autolabel.py");
        std::fs::create_dir_all(python.parent().expect("python should have a parent"))
            .expect("create Carey env path");
        std::fs::write(&python, []).expect("create fake Python");
        std::fs::write(&script, []).expect("create fake helper");

        let missing = build_sa3_autolabel_availability(&root, "acestep-5Hz-lm-1.7B");
        assert!(missing.carey_built);
        assert!(!missing.captioner_downloaded);
        assert!(!missing.available);

        let captioner = carey.join("checkpoints").join("acestep-5Hz-lm-1.7B");
        std::fs::create_dir_all(&captioner).expect("create captioner path");
        std::fs::write(captioner.join("config.json"), []).expect("create config");
        assert!(!build_sa3_autolabel_availability(&root, "acestep-5Hz-lm-1.7B").available);

        std::fs::write(captioner.join("model.safetensors"), []).expect("create weights");
        std::fs::write(captioner.join("tokenizer.json"), []).expect("create tokenizer");
        std::fs::write(captioner.join("tokenizer_config.json"), [])
            .expect("create tokenizer config");
        let ready = build_sa3_autolabel_availability(&root, "acestep-5Hz-lm-1.7B");
        assert!(ready.carey_built);
        assert!(ready.captioner_downloaded);
        assert!(ready.available);

        let four_b = carey.join("checkpoints").join("acestep-5Hz-lm-4B");
        std::fs::create_dir_all(&four_b).expect("create 4B captioner path");
        for file in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ] {
            std::fs::write(four_b.join(file), []).expect("create 4B captioner file");
        }
        assert!(build_sa3_autolabel_availability(&root, "acestep-5Hz-lm-4B").available);
        assert!(!build_sa3_autolabel_availability(&root, "acestep-5Hz-lm-0.6B").available);

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_unknown_captioner_models() {
        assert!(validate_carey_caption_lm_model("anything-else").is_err());
    }
}

#[tauri::command]
async fn open_sa3_training_reference(reference: String) -> Result<(), String> {
    let url = match reference.as_str() {
        "underfit" => "https://github.com/dada-bots/underfit#2-optional-add-metadata-for-prompts",
        "prompting" => {
            "https://github.com/Stability-AI/stable-audio-3/blob/main/docs/guides/prompting.md"
        }
        _ => return Err("Unknown SA3 training reference".to_string()),
    };

    let mut command = tokio::process::Command::new("cmd");
    command.args(["/C", "start", "", url]);
    hide_console_window(&mut command);
    let status = command
        .status()
        .await
        .map_err(|e| format!("Failed to open training reference: {}", e))?;
    if !status.success() {
        return Err(format!(
            "Windows could not open the training reference (exit code {:?})",
            status.code()
        ));
    }
    Ok(())
}

#[tauri::command]
async fn get_sa3_lora_training_state() -> Result<Sa3LoraTrainingState, String> {
    tauri::async_runtime::spawn_blocking(read_sa3_lora_training_state)
        .await
        .map_err(|error| format!("Cannot read SA3 training status: {error}"))
}

fn sa3_lora_name_availability(name: &str) -> Result<LoraNameAvailability, String> {
    let catalog = read_sa3_lora_catalog()?;
    let native = sa3_loras::state(&gary4juce_runtime_root())?;
    let names: Vec<_> = ["none", "default", "defaults"].into_iter().map(str::to_string).chain(catalog.keys().cloned()).chain(native.entries.into_iter().map(|entry| entry.name)).collect();
    lora_name_availability(name, names.iter())
}

#[tauri::command]
fn get_sa3_lora_name_availability(name: String) -> Result<LoraNameAvailability, String> {
    sa3_lora_name_availability(&name)
}

fn resolve_sa3_training_runtime(native_selected: bool, requested: Option<&str>) -> Result<bool, String> {
    match requested {
        None => Ok(native_selected),
        Some("native") if native_selected => Ok(true),
        Some("python") if !native_selected => Ok(false),
        Some("python") => Err("SA3 has migrated to C++. Python training is no longer available in this storage profile.".into()),
        Some("native") => Err("Migrate SA3 to C++ before starting native training.".into()),
        _ => Err("Unknown SA3 training runtime.".into()),
    }
}

#[cfg(test)]
mod sa3_lora_layer_scope_tests {
    use super::resolve_sa3_lora_layer_scope;

    #[test]
    fn efficient_scope_selects_the_168_layer_filter_pair() {
        assert_eq!(
            resolve_sa3_lora_layer_scope("transformer-core").unwrap(),
            (Some("transformer.layers"), Some("to_local_embed"))
        );
    }

    #[test]
    fn reference_scopes_resolve_without_ambiguity() {
        assert_eq!(resolve_sa3_lora_layer_scope("full").unwrap(), (None, None));
        assert_eq!(
            resolve_sa3_lora_layer_scope("full-no-seconds").unwrap(),
            (None, Some("seconds_total"))
        );
        assert!(resolve_sa3_lora_layer_scope("mystery").is_err());
    }
}

#[cfg(test)]
mod sa3_training_runtime_tests {
    use super::resolve_sa3_training_runtime;

    #[test]
    fn training_follows_the_profile_and_rejects_runtime_overrides() {
        assert!(!resolve_sa3_training_runtime(false, None).unwrap());
        assert!(!resolve_sa3_training_runtime(false, Some("python")).unwrap());
        assert!(resolve_sa3_training_runtime(true, None).unwrap());
        assert!(resolve_sa3_training_runtime(true, Some("native")).unwrap());
        assert!(resolve_sa3_training_runtime(true, Some("python")).unwrap_err().contains("migrated"));
        assert!(resolve_sa3_training_runtime(false, Some("native")).unwrap_err().contains("Migrate"));
        assert!(resolve_sa3_training_runtime(true, Some("other")).is_err());
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn start_sa3_lora_training(
    name: String,
    dataset_path: String,
    fixed_prompt: String,
    max_steps: u32,
    rank: u32,
    batch_size: u32,
    checkpoint_every: u32,
    latent_crop_seconds: f64,
    learning_rate: f64,
    loudness_fix_enabled: bool,
    target_latent_rms: f64,
    layer_scope: String,
    runtime: Option<String>,
    native_encoding: Option<String>,
    resume_checkpoint: Option<String>,
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<Sa3LoraTrainingState, String> {
    let _launch = sa3_training::LAUNCH
        .try_lock()
        .map_err(|_| "A SA3 training launch is already in progress")?;
    let native = resolve_sa3_training_runtime(manager.lock().await.uses_native_tools("sa3"), runtime.as_deref())?;
    if native {
        if storage::storage_info(repo_root.inner()).pending_restart {
            return Err("Restart before training in your chosen storage folder.".into());
        }
        let current = read_sa3_lora_training_state();
        if matches!(current.status.as_str(), "starting" | "running") {
            return Err("SA3 training is already active".into());
        }
        let name = sanitize_lora_name(&name).ok_or("Invalid LoRA name")?;
        if resume_checkpoint.is_none() {
            require_available_lora_name(&sa3_lora_name_availability(&name)?)?;
        }
        let (exe, backend, path) = {
            let mut services = manager.lock().await;
            if services.is_running("sa3") {
                return Err("Stop SA3 before native training.".into());
            }
            if let Some(blocker) = services.native_mutation_blocker("sa3") {
                return Err(format!("Cannot start native training: {blocker}."));
            }
            let (def, dir) = services
                .native_service("sa3")
                .ok_or("SA3 has no native runtime")?;
            let installed = native_runtime::installed("sa3", &dir, &def.executable)
                .ok_or("Prepare SA3's C++ runtime first.")?;
            let exe = installed.executable("sa3-train.exe");
            let path = native_runtime::path_with_runtimes(repo_root.inner(), &installed.runtimes);
            services.begin_native_workload("sa3", "native-training", "SA3 native training")?;
            let _ = app_handle.emit("services-updated",services.get_service_info());
            (exe, installed.backend, path)
        };
        let options = sa3_training::Options {
            name,
            dataset: PathBuf::from(dataset_path.trim()),
            fixed_prompt,
            steps: max_steps,
            rank,
            batch_size,
            checkpoint_every,
            duration: latent_crop_seconds,
            learning_rate,
            target_latent_rms: if loudness_fix_enabled {
                target_latent_rms
            } else {
                0.0
            },
            layer_scope,
            encoding: native_encoding.unwrap_or_else(|| "F16".into()),
            resume: resume_checkpoint.map(PathBuf::from),
            prompt_config: None,
        };
        let job =
            match sa3_training::start(repo_root.inner(), &exe, &backend, path.as_deref(), options)
                .await
            {
                Ok(job) => job,
            Err(error) => {
                let mut services=manager.lock().await;
                services.end_native_workload("sa3", "native-training");
                let _ = app_handle.emit("services-updated",services.get_service_info());
                return Err(error);
                }
            };
        let initial = job.state();
        let status_path = job.status_path().to_path_buf();
        let manager = manager.inner().clone();
        let root = repo_root.inner().clone();
        tauri::async_runtime::spawn(async move {
            if let Err(error) = job.monitor().await {
                let _ = mark_sa3_lora_training_failed(&status_path, &error, None);
            }
            {
                let mut services=manager.lock().await;
                services.end_native_workload("sa3", "native-training");
                let _ = app_handle.emit("services-updated",services.get_service_info());
            }
            if let Ok(state) = sa3_loras::state(&root) {
                let _ = app_handle.emit("sa3-native-loras-updated", state);
            }
        });
        return Ok(initial);
    }
    if resume_checkpoint.is_some() {
        return Err("Checkpoint resume is currently available for the native trainer.".into());
    }
    let normalized_name = sanitize_lora_name(&name)
        .ok_or_else(|| "LoRA name must use lowercase letters, numbers, '-' or '_'".to_string())?;
    require_available_lora_name(&sa3_lora_name_availability(&normalized_name)?)?;
    if max_steps == 0 {
        return Err("training steps must be greater than 0".to_string());
    }
    if rank == 0 {
        return Err("LoRA rank must be greater than 0".to_string());
    }
    if batch_size == 0 {
        return Err("batch size must be greater than 0".to_string());
    }
    if checkpoint_every == 0 {
        return Err("checkpoint interval must be greater than 0".to_string());
    }
    if !latent_crop_seconds.is_finite() || latent_crop_seconds <= 0.0 {
        return Err("latent crop seconds must be greater than 0".to_string());
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("learning rate must be greater than 0".to_string());
    }
    if loudness_fix_enabled
        && (!target_latent_rms.is_finite() || !(0.5..=1.3).contains(&target_latent_rms))
    {
        return Err("target latent RMS must be between 0.5 and 1.3".to_string());
    }
    let (lora_include, lora_exclude) = resolve_sa3_lora_layer_scope(&layer_scope)?;
    if read_hf_token().is_none() {
        return Err("Save a Hugging Face token before training SA3 LoRAs.".to_string());
    }

    let current_state = read_sa3_lora_training_state();
    if matches!(current_state.status.as_str(), "starting" | "running") {
        return Err(format!(
            "SA3 LoRA training job '{}' is already {}.",
            current_state
                .name
                .as_deref()
                .unwrap_or(current_state.job_id.as_deref().unwrap_or("current")),
            current_state.phase
        ));
    }

    let dataset_dir = PathBuf::from(dataset_path.trim());
    if !dataset_dir.is_dir() {
        return Err(format!(
            "{} is not a valid dataset folder",
            dataset_dir.display()
        ));
    }

    let python_exe = repo_root
        .join("services")
        .join("sa3")
        .join("env")
        .join("Scripts")
        .join("python.exe");
    if !python_exe.exists() {
        return Err("SA3 must be built before LoRA training can start.".to_string());
    }

    let script_path = repo_root
        .join("services")
        .join("sa3")
        .join("train_lora_job.py");
    if !script_path.exists() {
        return Err(format!("Missing {}", script_path.display()));
    }

    let epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let job_id = format!("{}-{}", normalized_name, epoch);
    let training_root = sa3_training_dir();
    let run_dir = sa3_training_jobs_dir().join(&job_id);
    let log_path = sa3_training_logs_dir().join(format!("{}.log", job_id));
    let status_path = run_dir.join("status.json");
    let cancel_path = run_dir.join("cancel.requested");

    std::fs::create_dir_all(&run_dir)
        .map_err(|e| format!("Cannot create {}: {}", run_dir.display(), e))?;
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {}", parent.display(), e))?;
    }
    std::fs::create_dir_all(sa3_lora_dir())
        .map_err(|e| format!("Cannot create {}: {}", sa3_lora_dir().display(), e))?;
    std::fs::create_dir_all(sa3_prompts_dir())
        .map_err(|e| format!("Cannot create {}: {}", sa3_prompts_dir().display(), e))?;

    write_sa3_training_launch_state(
        &status_path,
        &job_id,
        &normalized_name,
        &run_dir,
        &log_path,
        &cancel_path,
        max_steps,
    )?;

    let log_file = std::fs::File::create(&log_path)
        .map_err(|e| format!("Cannot create {}: {}", log_path.display(), e))?;
    let log_file_err = log_file
        .try_clone()
        .map_err(|e| format!("Cannot clone log handle: {}", e))?;

    let mut cmd = tokio::process::Command::new(&python_exe);
    hide_console_window(&mut cmd);
    cmd.arg("-u")
        .arg(&script_path)
        .arg("--job-id")
        .arg(&job_id)
        .arg("--name")
        .arg(&normalized_name)
        .arg("--dataset-dir")
        .arg(&dataset_dir)
        .arg("--fixed-prompt")
        .arg(fixed_prompt.trim())
        .arg("--training-root")
        .arg(&training_root)
        .arg("--models-dir")
        .arg(sa3_training_models_dir())
        .arg("--run-dir")
        .arg(&run_dir)
        .arg("--lora-dir")
        .arg(sa3_lora_dir())
        .arg("--catalog-path")
        .arg(sa3_lora_catalog_path())
        .arg("--prompts-dir")
        .arg(sa3_prompts_dir())
        .arg("--status-path")
        .arg(&status_path)
        .arg("--current-job-path")
        .arg(sa3_training_current_job_path())
        .arg("--cancel-path")
        .arg(&cancel_path)
        .arg("--log-path")
        .arg(&log_path)
        .arg("--max-steps")
        .arg(max_steps.to_string())
        .arg("--rank")
        .arg(rank.to_string())
        .arg("--alpha")
        .arg("0")
        .arg("--adapter-type")
        .arg("dora")
        .arg("--batch-size")
        .arg(batch_size.to_string())
        .arg("--checkpoint-every")
        .arg(checkpoint_every.to_string())
        .arg("--latent-crop-seconds")
        .arg(latent_crop_seconds.to_string())
        .arg("--learning-rate")
        .arg(learning_rate.to_string());
    if loudness_fix_enabled {
        cmd.arg("--per-track-target-latent-rms")
            .arg(target_latent_rms.to_string());
    }
    if let Some(include) = lora_include {
        cmd.arg("--lora-include").arg(include);
    }
    if let Some(exclude) = lora_exclude {
        cmd.arg("--lora-exclude").arg(exclude);
    }
    cmd.current_dir(repo_root.join("services").join("sa3"))
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_file_err))
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    if let Some(token) = read_hf_token() {
        cmd.env("HF_TOKEN", token);
    }
    workload_job::configure_tokio_command(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch SA3 LoRA training: {}", e))?;
    if let Err(error) = workload_job::enroll_tokio_child(&child) {
        let _ = child.kill().await;
        let message = format!(
            "Failed to enroll SA3 LoRA training in the managed workload group: {}",
            error
        );
        let _ = mark_sa3_lora_training_failed(&status_path, &message, None);
        return Err(message);
    }
    let Some(pid) = child.id() else {
        let _ = child.kill().await;
        let message = "SA3 LoRA training launched without a process ID.".to_string();
        let _ = mark_sa3_lora_training_failed(&status_path, &message, None);
        return Err(message);
    };
    if let Err(error) = write_sa3_training_process_id(&status_path, pid) {
        let _ = child.kill().await;
        let message = format!(
            "Failed to record SA3 LoRA training process {}: {}",
            pid, error
        );
        let _ = mark_sa3_lora_training_failed(&status_path, &message, None);
        return Err(message);
    }

    let watched_status_path = status_path.clone();
    tauri::async_runtime::spawn(async move {
        let exit_result = child.wait().await;
        let state = read_sa3_training_status_file(&watched_status_path);
        // The trainer registered the finished LoRA in the catalog; rebuild the
        // registry now so gary4juce picks it up immediately instead of only after
        // someone opens the "add LoRAs" modal.
        if state.status == "completed" {
            if let Err(error) = refresh_sa3_lora_registry() {
                log::warn!("Could not refresh the SA3 LoRA registry after training: {error}");
            }
        }
        let warnings = if state.launcher_pid == Some(pid)
            || (state.launcher_pid.is_none() && state.pid == Some(pid))
        {
            terminate_discovered_sa3_training_processes(&state)
        } else {
            Vec::new()
        };
        let cleanup_suffix = if warnings.is_empty() {
            String::new()
        } else {
            format!(" Process cleanup warning: {}", warnings.join("; "))
        };
        let message = match exit_result {
            Ok(status) => format!(
                "SA3 LoRA training launcher {} exited without recording a terminal state ({}). Check the training log for details.{}",
                pid, status, cleanup_suffix
            ),
            Err(error) => format!(
                "Could not monitor SA3 LoRA training launcher {}: {}. Check the training log for details.{}",
                pid, error, cleanup_suffix
            ),
        };
        let _ = mark_sa3_lora_training_failed(&watched_status_path, &message, Some(pid));
    });

    Ok(read_sa3_lora_training_state())
}

#[tauri::command]
async fn cancel_sa3_lora_training() -> Result<Sa3LoraTrainingState, String> {
    tauri::async_runtime::spawn_blocking(cancel_sa3_lora_training_impl)
        .await
        .map_err(|error| format!("Cannot request SA3 cancellation: {error}"))?
}

fn cancel_sa3_lora_training_impl() -> Result<Sa3LoraTrainingState, String> {
    let state = read_sa3_lora_training_state();
    if !matches!(state.status.as_str(), "starting" | "running") {
        return Ok(state);
    }

    let cancel_path = state.cancel_path.as_deref().map(PathBuf::from).or_else(|| {
        state
            .run_dir
            .as_deref()
            .map(|run_dir| PathBuf::from(run_dir).join("cancel.requested"))
    });
    if let Some(path) = cancel_path.as_ref() {
        write_cancel_marker(path)?;
    }
    if state.runtime.as_deref() == Some("sa3.cpp") {
        return Ok(Sa3LoraTrainingState {message:"Cancellation requested; waiting for a sample boundary and checkpoint save.".into(),..state});
    }

    let mut pids = Vec::new();
    if let Some(pid) = state.child_pid {
        pids.push(pid);
    }
    if let Some(pid) = state.pid {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }
    if let Some(pid) = state.launcher_pid {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }
    for pid in discover_sa3_training_pids(&state) {
        if !pids.contains(&pid) {
            pids.push(pid);
        }
    }

    let mut warnings = Vec::new();
    for pid in pids {
        if let Err(error) = terminate_process_tree(pid) {
            warnings.push(error);
        }
    }

    let message = if warnings.is_empty() {
        "Training cancelled.".to_string()
    } else {
        format!(
            "Training cancelled. Process cleanup warning: {}",
            warnings.join("; ")
        )
    };
    if let Some(status_path) = sa3_current_training_status_path() {
        write_sa3_training_cancelled_state(&status_path, cancel_path.as_deref(), &message)?;
    }

    Ok(read_sa3_lora_training_state())
}

// ---------------------------------------------------------------------------
// HuggingFace token management
// ---------------------------------------------------------------------------

#[tauri::command]
fn get_hf_token() -> Result<Option<String>, String> {
    Ok(read_hf_token())
}

#[tauri::command]
fn save_hf_token(token: String) -> Result<(), String> {
    storage::ensure_mutations_allowed(&gary4juce_runtime_root())?;
    let path = hf_token_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create config dir: {}", e))?;
    }
    std::fs::write(&path, token.trim()).map_err(|e| format!("Cannot save token: {}", e))?;
    Ok(())
}

#[tauri::command]
fn delete_hf_token() -> Result<(), String> {
    let path = hf_token_path();
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| format!("Cannot delete token: {}", e))?;
    }
    Ok(())
}

#[tauri::command]
fn get_app_settings() -> Result<AppSettings, String> {
    Ok(read_app_settings())
}

#[tauri::command]
fn save_app_settings(settings: AppSettingsPatch) -> Result<AppSettings, String> {
    storage::ensure_mutations_allowed(&gary4juce_runtime_root())?;
    let merged = merge_app_settings(settings);
    save_app_settings_file(&merged)?;
    Ok(merged)
}

#[tauri::command]
fn get_runtime_storage_info(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<storage::RuntimeStorageInfo, String> {
    Ok(storage::storage_info(repo_root.inner()))
}

/// A service's migration, or why it has none.
fn migrating(service_id: &str) -> Result<&'static dyn migration::Service, String> {
    migration::service(service_id).ok_or_else(|| format!("{service_id} has no native migration"))
}

/// A step of a service's migration, for its panel.
fn migration_progress(app_handle: &tauri::AppHandle, service_id: &str, message: &str) {
    // Native verification is also started from Models, without the migration
    // modal. Keep the row and runtime activity panel on the actual check.
    if let Ok(mut services) = app_handle.state::<ManagerState>().try_lock() {
        services.set_build_step(service_id, 0, message);
        services.append_build_log(service_id, message);
        let _ = app_handle.emit("services-updated", services.get_service_info());
    }
    let _ = app_handle.emit(
        "native-migration-progress",
        serde_json::json!({"serviceId": service_id, "message": message}),
    );
}

#[tauri::command]
fn get_migration_profile(service_id: String) -> Result<migration::Profile, String> {
    Ok(migrating(&service_id)?.profile())
}

/// What the service recommends for this machine's GPU, measured by its
/// runtime's install probe; nothing until a runtime is installed.
#[tauri::command]
async fn get_native_model_recommendations(
    service_id: String,
    manager: tauri::State<'_, ManagerState>,
) -> Result<migration::Recommendations, String> {
    let service = migrating(&service_id)?;
    let (def, native_dir) = {
        let mgr = manager.lock().await;
        mgr.native_service(&service_id)
            .ok_or_else(|| format!("{service_id} is not a native service"))?
    };
    let info = native_runtime::runtime_info(
        &service_id,
        &native_dir,
        &def,
        native_backend_preference(&service_id),
    );
    Ok(native_runtime::accelerator_memory(&info)
        .map(|memory| service.recommendations(memory))
        .unwrap_or_default())
}

#[tauri::command]
async fn get_migration_preview(
    service_id: String,
    repo_root: tauri::State<'_, PathBuf>,
    model_mgr: tauri::State<'_, ModelState>,
) -> Result<migration_inventory::Preview, String> {
    let service = migrating(&service_id)?;
    let root = repo_root.inner().clone();
    // Use the model manager's effective cache, including legacy HF overrides.
    let (hub, training_downloaded) = {
        let models = model_mgr.lock().await;
        let training: Vec<String> = service
            .target()
            .def
            .legacy
            .hf_repos
            .iter()
            .filter(|repo| repo.role.as_deref() == Some("training-base"))
            .map(|repo| repo.repo.clone())
            .collect();
        (models.hf_hub_cache_dir(), !models.downloaded(&training).is_empty())
    };
    let label = service.target().label();
    tauri::async_runtime::spawn_blocking(move || {
        let mut preview = migration_cleanup::preview(service, &root, &hub);
        preview.training_base_present |= training_downloaded;
        preview
    })
    .await
    .map_err(|error| format!("{label} migration scan failed: {error}"))
}

#[tauri::command]
fn get_native_runtime_selection(
    service_id: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<Option<migration::Selection>, String> {
    let service = migrating(&service_id)?;
    migration::read(repo_root.inner(), service.target().def, |selection| {
        service.check_selection(selection)
    })
}

#[tauri::command]
async fn select_native_model(
    service_id: String,
    encoding: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<migration::Selection, String> {
    let service = migrating(&service_id)?;
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(format!(
            "Restart to use your selected storage before changing the {} model.",
            service.target().label()
        ));
    }
    let _exclusive = service.exclusive(false)?;
    let selection = manager.lock().await.select_native_model(&service_id, &encoding)?;
    emit_status(manager.inner(), &app_handle).await;
    let _ = app_handle.emit(
        "native-model-selected",
        serde_json::json!({"serviceId": service_id, "encoding": selection.encoding}),
    );
    Ok(selection)
}

/// Switch the service to its native runtime, proving the runtime privately
/// first when a Python installation is there to migrate from. No Python
/// environment, original model or user file changes here.
#[tauri::command]
async fn activate_native_runtime(
    service_id: String,
    encoding: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<migration::Selection, String> {
    let service = migrating(&service_id)?;
    let label = service.target().label();
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(format!("Restart to use your chosen storage before switching {label}"));
    }
    let _exclusive = service.exclusive(false)?;
    let _mutation = native_runtime::mutation_guard().await;
    let (native, installed, launch) = {
        let mut services = manager.lock().await;
        if services.is_running(&service_id) {
            return Err(format!("Stop {label} before switching to C++"));
        }
        if let Some(blocker) = services.native_mutation_blocker(&service_id) {
            return Err(format!("Cannot switch {label}: {blocker}"));
        }
        let plan = services.migration_launch(&service_id, &encoding)?;
        services.begin_native_workload(
            &service_id,
            "native-migration",
            &format!("{label} model and runtime checks"),
        )?;
        services.set_build_started(&service_id, 1);
        services.set_build_step(&service_id, 0, "Checking the native runtime and model files...");
        plan
    };
    let _ = app_handle.emit("services-updated", manager.lock().await.get_service_info());
    let progress = |message: &str| migration_progress(&app_handle, &service_id, message);
    let hub = storage::effective_hf_hub_cache_dir(repo_root.inner());
    let proved = migration::proof_needed(service.target(), repo_root.inner(), &hub);
    let checked = if proved {
        service
            .verify(migration::Run {
                root: repo_root.inner(),
                native: &native,
                installed: &installed,
                launch: &launch,
                encoding: &encoding,
                progress: &progress,
            })
            .await
    } else {
        // Nothing to migrate from: only confirm the tier's models are on disk.
        match service.native_start_blocker_for_encoding(repo_root.inner(), Some(&encoding)) {
            Some(blocker) => Err(format!("{label} {blocker}")),
            None => Ok(migration::Selection::unproved(&installed, &encoding)),
        }
    };
    let result = {
        let mut services = manager.lock().await;
        let result = checked.and_then(|selection| services.activate_native(&service_id, selection));
        services.end_native_workload(&service_id, "native-migration");
        services.set_build_done(&service_id, result.as_ref().err().cloned());
        result
    };
    runtime_activity::record(
        repo_root.inner(),
        &native_backend_key(&service_id),
        &match &result {
            Ok(selection) if proved => format!(
                "{label} switched to C++: {} on {}, checked with {}",
                selection.encoding, selection.backend, selection.verified_release
            ),
            Ok(selection) => format!(
                "{label} set up on C++: {} on {} with {}",
                selection.encoding, selection.backend, selection.verified_release
            ),
            Err(error) => format!("{label}'s switch to C++ failed: {error}"),
        },
        result.is_err(),
    );
    let _ = app_handle.emit("services-updated", manager.lock().await.get_service_info());
    result
}

/// Remove the reviewed Python installation, after proving again what removing
/// it depends on.
#[tauri::command]
async fn cleanup_legacy_installation(
    service_id: String,
    review_token: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    model_mgr: tauri::State<'_, ModelState>,
    app_handle: tauri::AppHandle,
) -> Result<migration_cleanup::ResultInfo, String> {
    let service = migrating(&service_id)?;
    let label = service.target().label();
    let def = service.target().def;
    let check = |selection: &migration::Selection| service.check_selection(selection);
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(format!("Restart to use your chosen storage before cleaning up {label}."));
    }
    let _exclusive = service.exclusive(true)?;
    let _mutation = native_runtime::mutation_guard().await;
    let selection = migration::read(repo_root.inner(), def, check)?
        .ok_or("Verify and select C++ before cleanup")?;
    let legacy_models = service.legacy_model_ids();
    let (native, installed, launch, hub) = {
        let mut services = manager.lock().await;
        if !services.is_native(&service_id) || services.is_running(&service_id) {
            return Err(format!("Select C++ and stop {label} before cleanup."));
        }
        if let Some(blocker) = services.native_mutation_blocker(&service_id) {
            return Err(format!("Cannot clean up {label}: {blocker}"));
        }
        let models = model_mgr.lock().await;
        if legacy_models.iter().any(|id| models.is_downloading(id)) {
            return Err(format!("Wait for {label} model downloads to finish before cleanup."));
        }
        let hub = models.hf_hub_cache_dir();
        let downloaded = models.downloaded(&legacy_models);
        if let Some(blocker) = service.retirement_blocker(repo_root.inner(), &hub, &downloaded) {
            return Err(blocker);
        }
        migration_cleanup::validate_review(service, repo_root.inner(), &hub, &review_token)?;
        let (native, installed, launch) = services.migration_launch(&service_id, &selection.encoding)?;
        services.begin_native_workload(&service_id, "legacy-cleanup", &format!("{label} legacy cleanup"))?;
        services.set_build_started(&service_id, 1);
        services.set_build_step(&service_id, 0, "Checking and cleaning unused Python files...");
        (native, installed, launch, hub)
    };
    let _ = app_handle.emit("services-updated", manager.lock().await.get_service_info());
    let progress = |message: &str| migration_progress(&app_handle, &service_id, message);
    // With no Python environment or legacy weights, cleanup removes only bundled
    // source, which is no way back to Python, so there is nothing to prove first.
    let verified = if !migration::proof_needed(service.target(), repo_root.inner(), &hub) {
        Ok(())
    } else {
        service
            .reverify(
                migration::Run {
                    root: repo_root.inner(),
                    native: &native,
                    installed: &installed,
                    launch: &launch,
                    encoding: &selection.encoding,
                    progress: &progress,
                },
                &selection,
            )
            .await
            .and_then(|fingerprint| match fingerprint {
                // Record what was proved, so a retry after a locked file skips it.
                Some(fingerprint) => {
                    let mut current = migration::read(repo_root.inner(), def, check)?
                        .ok_or_else(|| format!("Native {label} selection is missing"))?;
                    current.runtime_fingerprint = Some(fingerprint);
                    migration::save(repo_root.inner(), def, &current, check)
                }
                None => Ok(()),
            })
    };
    let result = match verified {
        Err(error) => Err(error),
        Ok(()) => {
            let root = repo_root.inner().clone();
            let cleanup_handle = app_handle.clone();
            let cleanup_id = service_id.clone();
            tauri::async_runtime::spawn_blocking(move || {
                migration_cleanup::run(service, &root, &hub, &review_token, |message| {
                    migration_progress(&cleanup_handle, &cleanup_id, message);
                })
            })
            .await
            .map_err(|error| format!("{label} cleanup transaction failed: {error}"))
            .and_then(|result| result)
        }
    };
    {
        let mut services = manager.lock().await;
        let _ = services.refresh_migration(&service_id);
        services.end_native_workload(&service_id, "legacy-cleanup");
        services.set_build_done(&service_id, result.as_ref().err().cloned());
    }
    runtime_activity::record(
        repo_root.inner(),
        &native_backend_key(&service_id),
        &match &result {
            Ok(_) => format!("{label}'s Python installation was removed"),
            Err(error) => format!("{label}'s Python cleanup failed: {error}"),
        },
        result.is_err(),
    );
    {
        let mut models = model_mgr.lock().await;
        for id in &legacy_models {
            models.forget_model_status(id);
        }
    }
    let _ = app_handle.emit("services-updated", manager.lock().await.get_service_info());
    model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
    result
}

/// Install a native runtime and journal the outcome for the services that
/// share it.
async fn install_native_runtime(
    info: service_manager::BuildInfo,
    manager: Arc<Mutex<ServiceManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    let service_id = info.service_id.clone();
    let root = info.runtime_root.clone();
    let result = native_runtime::install(info, manager.clone(), handle.clone()).await;
    if result.is_ok() {
        // SA3's runtime is shared, so its update can arrive under another
        // service's id (stable-audio, foundation).
        let members = manager.lock().await.runtime_members(&service_id);
        if members.iter().any(|member| member == "sa3") {
            refresh_sa3_adapters(&root, &manager, &handle).await;
        }
        if members.iter().any(|member| member == "yuey") {
            match yuey_loras::refresh_outdated(&manager, &root, &handle).await {
                Ok(0) => {}
                Ok(count) => log::info!("Converted {count} Yuey LoRAs again with the new runtime's converter"),
                Err(error) => log::warn!("Cannot refresh Yuey LoRAs for the new runtime: {error}"),
            }
        }
    }
    let text = match &result {
        Ok(()) => match manager.lock().await.native_service(&service_id) {
            Some((def, dir)) => describe_runtime(&native_runtime::runtime_info(
                &service_id,
                &dir,
                &def,
                native_backend_preference(&service_id),
            )),
            None => "installed the runtime".to_string(),
        },
        Err(error) => format!("runtime install failed: {error}"),
    };
    runtime_activity::record(&root, &native_backend_key(&service_id), &text, result.is_err());
    result
}

/// A new SA3 runtime brings a new LoRA converter. Re-convert what the old one
/// prepared now, while the install still holds SA3 stopped, so the LoRA list
/// never has to ask. A LoRA the new converter can't handle keeps working on
/// its current copy, and the install itself never fails over this.
async fn refresh_sa3_adapters(
    root: &Path,
    manager: &Arc<Mutex<ServiceManager>>,
    handle: &tauri::AppHandle,
) {
    let tools = {
        let services = manager.lock().await;
        services
            .native_service("sa3")
            .and_then(|(def, dir)| native_runtime::installed("sa3", &dir, &def.executable))
            .map(|installed| {
                (
                    installed.executable("sa3-lora-convert.exe"),
                    native_runtime::path_with_runtimes(root, &installed.runtimes),
                )
            })
    };
    let Some((converter, runtime_path)) = tools.filter(|(converter, _)| converter.is_file()) else {
        return;
    };
    let result = sa3_loras::refresh_outdated(root, &converter, runtime_path.as_deref(), |state| {
        let _ = handle.emit("sa3-native-loras-updated", state);
    })
    .await;
    match result {
        Ok(0) => {}
        Ok(count) => {
            log::info!("Prepared {count} SA3 LoRAs with the new runtime's converter");
            prune_sa3_adapter_revisions(root);
        }
        Err(error) => log::warn!("Cannot refresh SA3 LoRAs for the new runtime: {error}"),
    }
}

/// "installed v0.1.7 on cuda, NVIDIA GeForce RTX 5070 Laptop GPU (8.0 GB)".
fn describe_runtime(info: &native_runtime::NativeRuntimeInfo) -> String {
    let backend = info.backend.as_deref().unwrap_or("an unknown backend");
    let mut text = format!(
        "installed {} on {backend}",
        info.version.as_deref().unwrap_or("a development build")
    );
    if let Some(device) = info.devices.iter().find(|device| {
        device.device_type != "cpu" && gary4local_core::runtime::backend_matches(&device.backend, backend)
    }) {
        text += &format!(
            ", {} ({:.1} GB)",
            device.name,
            device.memory_total_bytes as f64 / 1024f64.powi(3)
        );
    }
    if let Some(reason) = &info.fallback_reason {
        text += &format!("; fell back because {reason}");
    }
    text
}

/// The recent activity of the runtime `service_id` launches, oldest first.
#[tauri::command]
fn get_runtime_activity(
    service_id: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Vec<runtime_activity::Event> {
    runtime_activity::recent(repo_root.inner(), &native_backend_key(&service_id), 50)
}

/// Install, update or reinstall the runtime `service_id` shares with other
/// services, stopping those that run on it first. The install is reported
/// under a member already on the runtime, so its row shows the progress.
#[tauri::command]
async fn install_shared_runtime(
    service_id: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart to use your chosen storage before installing the runtime.".into());
    }
    let (owner, info) = {
        let mut mgr = manager.lock().await;
        let members = mgr.runtime_members(&service_id);
        for member in &members {
            mgr.stop_if_native(member);
        }
        let owner = members
            .iter()
            .find(|member| mgr.is_native(member))
            .cloned()
            .unwrap_or_else(|| service_id.clone());
        let info = mgr.get_native_build_info(&owner)?;
        mgr.set_build_started(&owner, info.total_steps());
        let _ = app_handle.emit("services-updated", mgr.get_service_info());
        (owner, info)
    };
    let mgr_clone = manager.inner().clone();
    tauri::async_runtime::spawn(async move {
        let result = install_native_runtime(info, mgr_clone.clone(), app_handle.clone()).await;
        let mut mgr = mgr_clone.lock().await;
        mgr.set_build_done(&owner, result.err());
        let _ = app_handle.emit("services-updated", mgr.get_service_info());
    });
    Ok(())
}

/// Install the service's native runtime while its Python service stays selected.
#[tauri::command]
async fn prepare_native_runtime(
    service_id: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<native_runtime::NativeRuntimeInfo, String> {
    let service = migrating(&service_id)?;
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(format!(
            "Restart to use your chosen storage before installing {}'s runtime.",
            service.target().label()
        ));
    }
    let info = {
        let mut mgr = manager.lock().await;
        // Installed and current, possibly by another service sharing its bundle:
        // reinstalling would replace that service's runtime too, and could
        // change its backend.
        if mgr.native_runtime_current(&service_id) {
            None
        } else {
            let info = mgr.get_native_build_info(&service_id)?;
            mgr.set_build_started(&service_id, info.total_steps());
            Some(info)
        }
    };
    if let Some(info) = info {
        let result = install_native_runtime(info, manager.inner().clone(), app_handle.clone()).await;
        {
            let mut mgr = manager.lock().await;
            mgr.set_build_done(&service_id, result.as_ref().err().cloned());
            let _ = app_handle.emit("services-updated", mgr.get_service_info());
        }
        result?;
    }
    get_native_runtime_info(service_id, manager).await
}

#[tauri::command]
fn get_native_model_catalog(service_id: String) -> Result<Vec<native_models::CatalogComponent>, String> {
    Ok(migrating(&service_id)?.models().components().to_vec())
}

/// Claim the entire model plan before spawning downloads so repeated clicks,
/// individual component downloads and managed removal see the same
/// reservation. `component_ids` is what the panel chose; components the
/// service currently needs are added.
#[tauri::command]
async fn prepare_native_models(
    service_id: String,
    component_ids: Vec<String>,
    wait_for_completion: Option<bool>,
    repo_root: tauri::State<'_, PathBuf>,
    model_mgr: tauri::State<'_, ModelState>,
    svc_mgr: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<Vec<String>, String> {
    let (label, catalog) = native_models::service_catalog(&service_id)
        .ok_or_else(|| format!("No native model catalog for {service_id}"))?;
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(format!("Restart to use your chosen storage before preparing {label} models."));
    }
    let mut ids: Vec<String> = Vec::new();
    let implied = migration::service(&service_id).map(|service| service.implied_components()).unwrap_or_default();
    for id in component_ids.into_iter().chain(implied) {
        if catalog.component(&id).is_none() {
            return Err(format!("Unknown {label} model component: {id}"));
        }
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        return Err(format!("Choose the {label} models to prepare."));
    }
    let mut services = svc_mgr.lock().await;
    if services.is_native(&service_id) {
        if services.stop_if_native(&service_id) {
            let _ = app_handle.emit("services-updated", services.get_service_info());
        }
        if let Some(blocker) = services.native_model_blocker(&service_id) {
            return Err(format!("Cannot prepare {label} models: {blocker}."));
        }
    }
    let dest_dir = {
        let mut mgr = model_mgr.lock().await;
        if ids.iter().any(|id| mgr.is_downloading(id)) {
            return Err(format!(
                "{label} model preparation is already in progress. Wait for it to finish."
            ));
        }
        let dir = catalog.checked_models_dir(&mgr.runtime_root())?;
        services.begin_native_model_mutation(&service_id, &format!("{label} model preparation"))?;
        for id in &ids {
            mgr.set_download_started(id);
        }
        dir
    };
    drop(services);
    model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
    let manager = model_mgr.inner().clone();
    let services = svc_mgr.inner().clone();
    let queued = ids.clone();
    let reserved = service_id.clone();
    let preparation = async move {
        let mut errors = Vec::new();
        for id in queued {
            let files = catalog.component(&id).expect("validated model plan").files.clone();
            if let Err(error) = native_models::download_pinned_hf_files(
                id,
                files,
                dest_dir.clone(),
                manager.clone(),
                app_handle.clone(),
            )
            .await
            {
                errors.push(error);
            }
        }
        services.lock().await.end_native_model_mutation(&reserved);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("\n"))
        }
    };
    if wait_for_completion.unwrap_or(false) {
        // A guided migration waits for both downloads and their mutation
        // reservation to finish before converting adapters or validating.
        preparation.await?;
    } else {
        tauri::async_runtime::spawn(preparation);
    }
    Ok(ids)
}

#[tauri::command]
async fn get_sa3_native_lora_state(
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<sa3_loras::NativeLoraState, String> {
    let converter = {
        let services = manager.lock().await;
        services
            .native_service("sa3")
            .and_then(|(def, dir)| native_runtime::installed("sa3", &dir, &def.executable))
            .map(|installed| installed.executable("sa3-lora-convert.exe"))
            .filter(|path| path.is_file())
    };
    let root = repo_root.inner().clone();
    let mut state = tauri::async_runtime::spawn_blocking(move || sa3_loras::state(&root))
        .await
        .map_err(|error| format!("Cannot read native SA3 adapters: {error}"))??;
    if let Some(converter) = converter {
        state.converter_sha256 = native_runtime::sha256_file(&converter).await.ok();
    }
    Ok(state)
}

#[tauri::command]
async fn import_sa3_native_lora(
    name: String,
    checkpoint_path: String,
    config_path: Option<String>,
    prompts_path: Option<String>,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_loras::NativeLoraState, String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart before importing adapters into your selected storage.".into());
    }
    let name = sanitize_lora_name(&name).ok_or("Invalid native adapter name")?;
    let source = PathBuf::from(checkpoint_path.trim());
    let config = config_path
        .map(|path| path.trim().to_string())
        .filter(|path| !path.is_empty())
        .map(PathBuf::from);
    let dataset = prompts_path
        .map(|path| path.trim().to_string())
        .filter(|path| !path.is_empty())
        .map(PathBuf::from);
    let (converter, runtime_path) = {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot import SA3 adapter: {blocker}"));
        }
        let tools = if source
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            (None, None)
        } else {
            let (def, dir) = services
                .native_service("sa3")
                .ok_or("SA3 has no native runtime")?;
            let installed = native_runtime::installed("sa3", &dir, &def.executable)
                .ok_or("Prepare the native runtime before converting this adapter")?;
            (
                Some(installed.executable("sa3-lora-convert.exe")),
                native_runtime::path_with_runtimes(repo_root.inner(), &installed.runtimes),
            )
        };
        services.begin_native_workload("sa3", "lora-import", "SA3 adapter import")?;
        tools
    };
    let result = sa3_loras::import_adapter(
        repo_root.inner(),
        &name,
        &source,
        config.as_deref(),
        dataset.as_deref(),
        converter.as_deref(),
        runtime_path.as_deref(),
    )
    .await;
    manager
        .lock()
        .await
        .end_native_workload("sa3", "lora-import");
    if let Ok(state) = &result {
        let _ = app_handle.emit("sa3-native-loras-updated", state);
    }
    result
}

#[tauri::command]
async fn update_sa3_native_lora(
    name: String,
    change: sa3_loras::Change,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_loras::NativeLoraState, String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart before editing adapters in your selected storage.".into());
    }
    {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot edit SA3 adapter: {blocker}"));
        }
        services.begin_native_workload("sa3", "lora-edit", "SA3 adapter registry update")?;
    }
    let result = sa3_loras::apply_change(repo_root.inner(), &name, change).await;
    manager.lock().await.end_native_workload("sa3", "lora-edit");
    if let Ok(state) = &result {
        let _ = app_handle.emit("sa3-native-loras-updated", state);
    }
    result
}
/// Registry LoRAs in the user's list. Local only, so the list can mark them
/// without going online.
#[tauri::command]
async fn get_sa3_registry_installed(
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<Vec<sa3_registry::Installed>, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || sa3_registry::installed(&root))
        .await
        .map_err(|error| error.to_string())?
}

/// The registry's verified index, for the Browse tab.
#[tauri::command]
async fn browse_sa3_lora_registry(
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<sa3_registry::Catalog, String> {
    sa3_registry::fetch(repo_root.inner()).await
}

/// Open a credit link or the takedown contact from the registry.
#[tauri::command]
fn open_registry_link(url: String) -> Result<(), String> {
    sa3_registry::open_link(&url)
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3RegistryProgress {
    id: String,
    phase: &'static str,
    received: u64,
    total: u64,
}

/// Download a registry LoRA, check it against the signed index, and import it
/// as `name`. With `update`, it replaces the older version installed as
/// `name`, keeping that LoRA's strength.
#[tauri::command]
async fn install_sa3_registry_lora(
    id: String,
    name: String,
    update: bool,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_loras::NativeLoraState, String> {
    let root = repo_root.inner().clone();
    if storage::storage_info(&root).pending_restart {
        return Err("Restart before installing adapters into your selected storage.".into());
    }
    let name = sanitize_lora_name(&name)
        .filter(|name| name.len() <= 64)
        .ok_or("Use lowercase letters, numbers, - and _ for the name.")?;
    if let Some(blocker) = manager.lock().await.native_mutation_blocker("sa3") {
        return Err(format!("Cannot install a LoRA: {blocker}"));
    }
    if update {
        let installed = sa3_registry::installed(&root)?;
        if !installed.iter().any(|item| item.name == name && item.provenance.id == id) {
            return Err(format!("'{name}' wasn't installed from the registry, so it can't be updated."));
        }
    }
    let entry = sa3_registry::fetch(&root)
        .await?
        .entries
        .into_iter()
        .find(|entry| entry.id == id)
        .ok_or("This LoRA is no longer in the registry.")?;

    let report = |phase: &'static str, received: u64, total: u64| {
        let _ = app_handle.emit(
            "sa3-registry-progress",
            Sa3RegistryProgress { id: id.clone(), phase, received, total },
        );
    };
    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let adapter = sa3_registry::download(&root, &entry, &mut |received, total| {
        if received == total || last.elapsed() >= std::time::Duration::from_millis(100) {
            last = std::time::Instant::now();
            report("downloading", received, total);
        }
    })
    .await?;
    report("installing", entry.file.size, entry.file.size);

    let (converter, runtime_path) = {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot install a LoRA: {blocker}"));
        }
        let (def, dir) = services
            .native_service("sa3")
            .ok_or("Registry LoRAs need SA3's C++ runtime.")?;
        let installed = native_runtime::installed("sa3", &dir, &def.executable)
            .ok_or("Prepare the native runtime before installing LoRAs")?;
        let tools = (
            installed.executable("sa3-lora-convert.exe"),
            native_runtime::path_with_runtimes(&root, &installed.runtimes),
        );
        services.begin_native_workload("sa3", "lora-import", "SA3 registry install")?;
        tools
    };
    let result = async {
        sa3_loras::import_adapter_with(
            &root,
            &name,
            &adapter,
            None,
            None,
            Some(&converter),
            runtime_path.as_deref(),
            Some(sa3_loras::RegistryImport {
                replace: update,
                strength: entry.recommended_strength,
            }),
        )
        .await?;
        sa3_registry::finish_install(&root, &name, &entry, &adapter)?;
        if let Err(error) = sa3_registry::prune(&root) {
            log::warn!("Keeping old registry downloads: {error}");
        }
        sa3_loras::state(&root)
    }
    .await;
    manager.lock().await.end_native_workload("sa3", "lora-import");
    if let Ok(state) = &result {
        let _ = app_handle.emit("sa3-native-loras-updated", state);
    }
    result
}

/// The dice prompts a share would send, already cut to the registry's limits.
#[tauri::command]
async fn get_sa3_share_dice(
    name: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<std::collections::BTreeMap<String, Vec<String>>, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || sa3_share::share_dice(&root, &name))
        .await
        .map_err(|error| error.to_string())?
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Sa3ShareProgress {
    name: String,
    sent: u64,
    total: u64,
}

/// Upload one of the user's LoRAs to the registry's review queue.
#[tauri::command]
async fn share_sa3_lora(
    name: String,
    form: sa3_share::ShareForm,
    repo_root: tauri::State<'_, PathBuf>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_share::Shared, String> {
    let root = repo_root.inner().clone();
    if storage::storage_info(&root).pending_restart {
        return Err("Restart to use your chosen storage before sharing a LoRA.".into());
    }
    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let progress_name = name.clone();
    sa3_share::share(&root, &name, form, &mut |sent, total| {
        if sent == total || last.elapsed() >= std::time::Duration::from_millis(100) {
            last = std::time::Instant::now();
            let _ = app_handle.emit(
                "sa3-share-progress",
                Sa3ShareProgress { name: progress_name.clone(), sent, total },
            );
        }
    })
    .await
}

/// The LoRAs this app shared, as last heard. Local only.
#[tauri::command]
async fn get_sa3_shared_loras(repo_root: tauri::State<'_, PathBuf>) -> Result<Vec<sa3_share::Shared>, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || sa3_share::list(&root))
        .await
        .map_err(|error| error.to_string())?
}

/// Ask the registry about every shared LoRA still waiting for review.
#[tauri::command]
async fn refresh_sa3_shared_loras(repo_root: tauri::State<'_, PathBuf>) -> Result<Vec<sa3_share::Shared>, String> {
    sa3_share::refresh(repo_root.inner()).await
}

#[tauri::command]
async fn withdraw_sa3_shared_lora(
    submission: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<Vec<sa3_share::Shared>, String> {
    sa3_share::withdraw(repo_root.inner(), &submission).await
}

#[tauri::command]
async fn dismiss_sa3_shared_lora(
    submission: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<Vec<sa3_share::Shared>, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || sa3_share::dismiss(&root, &submission))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn select_sa3_native_checkpoint(
    name: String,
    checkpoint: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_loras::NativeLoraState, String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(
            "Restart to use your chosen storage before selecting a native checkpoint.".into(),
        );
    }
    {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot select a native checkpoint: {blocker}."));
        }
        services.begin_native_workload(
            "sa3",
            "checkpoint-selection",
            "SA3 checkpoint selection",
        )?;
    }
    let result =
        sa3_training::select_checkpoint(repo_root.inner(), &name, Path::new(&checkpoint)).await;
    manager
        .lock()
        .await
        .end_native_workload("sa3", "checkpoint-selection");
    let state = sa3_loras::state(repo_root.inner())?;
    let _ = app_handle.emit("sa3-native-loras-updated", &state);
    result?;
    Ok(state)
}

/// Every C++ Carey checkpoint a new run can continue from.
#[tauri::command]
async fn get_carey_native_resume_points(
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<Vec<carey_training::ResumePoint>, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || carey_training::resume_points(&root))
        .await
        .map_err(|error| error.to_string())
}

/// The settings the run that saved `checkpoint` trained with.
#[tauri::command]
async fn get_carey_native_resume_options(
    checkpoint: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<carey_training::Options, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || carey_training::resume_options(&root, Path::new(&checkpoint)))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn get_sa3_native_resume_options(
    name: String,
    checkpoint: String,
    repo_root: tauri::State<'_, PathBuf>,
) -> Result<sa3_training::Options, String> {
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        sa3_training::resume_options(&root, &name, Path::new(&checkpoint))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
fn get_sa3_native_decoder_state(repo_root: tauri::State<'_, PathBuf>) -> sa3_decoder::State {
    sa3_decoder::state(repo_root.inner())
}

/// Called while a preparation still holds its workload, which kept SA3 and
/// every other native SA3 job stopped, so no process has an old revision open.
fn prune_sa3_adapter_revisions(root: &Path) {
    match sa3_loras::prune_unreferenced_revisions(root) {
        Ok(removed) => {
            for path in removed {
                log::info!("Removed superseded SA3 adapter revision {}", path.display());
            }
        }
        Err(error) => log::warn!("Cannot prune superseded SA3 adapter revisions: {error}"),
    }
}

#[tauri::command]
async fn prepare_sa3_native_decoder(
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_decoder::State, String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err(
            "Restart to use your selected storage before preparing decoder correction.".into(),
        );
    }
    let (converter, runtime_path) = {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot prepare decoder correction: {blocker}."));
        }
        let (def, dir) = services
            .native_service("sa3")
            .ok_or("SA3 has no native runtime")?;
        let installed = native_runtime::installed("sa3", &dir, &def.executable)
            .ok_or("Prepare SA3's native runtime first")?;
        services.begin_native_workload(
            "sa3",
            "decoder-preparation",
            "SA3 decoder correction preparation",
        )?;
        (
            installed.executable("sa3-lora-convert.exe"),
            native_runtime::path_with_runtimes(repo_root.inner(), &installed.runtimes),
        )
    };
    let result = sa3_decoder::prepare(repo_root.inner(), &converter, runtime_path.as_deref()).await;
    if result.is_ok() {
        prune_sa3_adapter_revisions(repo_root.inner());
    }
    manager
        .lock()
        .await
        .end_native_workload("sa3", "decoder-preparation");
    let _ = app_handle.emit(
        "sa3-native-decoder-updated",
        sa3_decoder::state(repo_root.inner()),
    );
    let _ = app_handle.emit("services-updated", manager.lock().await.get_service_info());
    result
}
#[tauri::command]
async fn prepare_sa3_native_loras(
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<sa3_loras::NativeLoraState, String> {
    if storage::storage_info(repo_root.inner()).pending_restart {
        return Err("Restart to use your chosen storage before preparing SA3 adapters.".into());
    }
    let (converter, runtime_path) = {
        let mut services = manager.lock().await;
        if let Some(blocker) = services.native_mutation_blocker("sa3") {
            return Err(format!("Cannot prepare SA3 adapters: {blocker}."));
        }
        let (def, dir) = services
            .native_service("sa3")
            .ok_or("SA3 has no native runtime")?;
        let installed = native_runtime::installed("sa3", &dir, &def.executable)
            .ok_or("Prepare SA3's C++ runtime before converting its adapters.")?;
        let converter = installed.executable("sa3-lora-convert.exe");
        if !converter.is_file() {
            return Err("Installed SA3 runtime has no LoRA converter; reinstall it.".into());
        }
        let runtime_path =
            native_runtime::path_with_runtimes(repo_root.inner(), &installed.runtimes);
        services.begin_native_workload("sa3", "lora-preparation", "SA3 adapter preparation")?;
        (converter, runtime_path)
    };
    let result = sa3_loras::prepare(
        repo_root.inner(),
        &converter,
        runtime_path.as_deref(),
        |state| {
            let _ = app_handle.emit("sa3-native-loras-updated", state);
        },
    )
    .await;
    if result.is_ok() {
        prune_sa3_adapter_revisions(repo_root.inner());
    }
    manager
        .lock()
        .await
        .end_native_workload("sa3", "lora-preparation");
    if let Ok(state) = sa3_loras::state(repo_root.inner()) {
        let _ = app_handle.emit("sa3-native-loras-updated", state);
    }
    result
}

fn build_runtime_cache_info(active_root: &Path) -> RuntimeCacheInfo {
    let uv_cache_path = storage::uv_cache_dir(active_root);
    RuntimeCacheInfo {
        uv_cache_path: uv_cache_path.to_string_lossy().to_string(),
        uv_cache_bytes: path_size(&uv_cache_path),
    }
}

fn clear_runtime_uv_cache_at(active_root: &Path) -> Result<u64, String> {
    let cache_root = storage::cache_dir(active_root);
    let uv_cache_path = storage::uv_cache_dir(active_root);
    let cleared_bytes = path_size(&uv_cache_path);
    if uv_cache_path.exists() {
        if !cache_root.exists() {
            return Err(format!(
                "Runtime cache root is missing at {}",
                cache_root.display()
            ));
        }
        remove_managed_path(&uv_cache_path, &cache_root)?;
    }
    std::fs::create_dir_all(&uv_cache_path)
        .map_err(|e| format!("Cannot recreate {}: {}", uv_cache_path.display(), e))?;
    Ok(cleared_bytes)
}

#[tauri::command]
async fn get_runtime_cache_info(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<RuntimeCacheInfo, String> {
    // The UV cache reaches tens of thousands of files. A sync command would
    // size it on the main thread, which freezes the window itself -- the
    // scrollbar stops moving -- rather than merely delaying the number.
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || build_runtime_cache_info(&root))
        .await
        .map_err(|e| format!("Cache scan failed: {e}"))
}

/// Describe every service environment so the storage UI can show what each one
/// costs and whether it is safe to remove right now.
async fn collect_service_envs(svc_mgr: &ManagerState) -> Vec<ServiceEnvInfo> {
    // Take what the manager knows and let the lock go before measuring. Sizing
    // six environments walks tens of GB, and every other command -- including
    // the status poll that keeps the UI alive -- waits on this same mutex.
    let (pending, runtimes_root, native_building): (
        Vec<(
            String,
            String,
            bool,
            Option<std::path::PathBuf>,
            Option<String>,
        )>,
        std::path::PathBuf,
        bool,
    ) = {
        let mgr = svc_mgr.lock().await;
        let mut pending = Vec::new();
        for info in mgr.get_service_info() {
            let env_path = mgr.env_dir_for(&info.id);
            let native = mgr.is_native(&info.id);
            let blocked = if native {
                mgr.native_mutation_blocker(&info.id)
            } else if mgr.is_running(&info.id) {
                Some(format!("stop {} first", info.display_name))
            } else if mgr.is_building(&info.id) {
                Some(format!(
                    "{} is installing its {}",
                    info.display_name,
                    if native { "runtime" } else { "environment" }
                ))
            } else {
                None
            };
            pending.push((
                info.id.clone(),
                info.display_name.clone(),
                native,
                env_path,
                blocked,
            ));
            if !native {
                if let Some(dir) = mgr.native_dir_for(&info.id) {
                    pending.push((
                        format!("native:{}", info.id),
                        format!("{} C++ runtime (prepared)", info.display_name),
                        true,
                        Some(dir),
                        mgr.native_mutation_blocker(&info.id),
                    ));
                }
            }
        }
        let native_building = pending.iter().any(|(id, _, native, _, _)| {
            *native && mgr.is_building(id.strip_prefix("native:").unwrap_or(id))
        });
        (pending, mgr.native_runtimes_root(), native_building)
    };

    // And keep the walk off the async runtime, which is single threaded here.
    tauri::async_runtime::spawn_blocking(move || {
        let mut envs: Vec<ServiceEnvInfo> = pending
            .iter()
            .map(|(service_id, display_name, native, env_path, blocked)| {
                let env_bytes = env_path.as_deref().map(path_size).unwrap_or(0);
                let present = env_path.as_deref().map(Path::exists).unwrap_or(false);
                let missing = if *native {
                    "no runtime installed"
                } else {
                    "no environment installed"
                };
                let blocked_reason = blocked
                    .clone()
                    .or_else(|| (!present).then(|| missing.to_string()));
                ServiceEnvInfo {
                    service_id: service_id.clone(),
                    display_name: display_name.clone(),
                    kind: if *native { "native" } else { "python" }.to_string(),
                    env_path: env_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().to_string())
                        .unwrap_or_default(),
                    env_bytes,
                    present,
                    blocked_reason,
                }
            })
            .collect();

        envs = merge_native_environment_rows(envs);
        // Shared runtimes, one row each. One can go once no installed native
        // service uses it, e.g. the CUDA pack after the last CUDA runtime is
        // removed, or after a switch to Vulkan.
        let mut shared: Vec<String> = std::fs::read_dir(&runtimes_root)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .filter(|entry| entry.path().is_dir())
                    .filter_map(|entry| entry.file_name().to_str().map(str::to_string))
                    .filter(|name| !name.ends_with(".staging"))
                    .collect()
            })
            .unwrap_or_default();
        shared.sort();
        for name in shared {
            let used_by: Vec<&str> = envs
                .iter()
                .filter(|env| {
                    env.kind == "native"
                        && native_runtime::installed_runtimes(Path::new(&env.env_path))
                            .contains(&name)
                })
                .map(|env| env.display_name.as_str())
                .collect();
            let blocked_reason = if !used_by.is_empty() {
                Some(format!(
                    "used by {}: reinstall them on another backend to free it",
                    used_by.join(", ")
                ))
            } else if native_building {
                Some("wait for the runtime install to finish".to_string())
            } else {
                None
            };
            let path = runtimes_root.join(&name);
            envs.push(ServiceEnvInfo {
                service_id: format!("runtime:{name}"),
                display_name: shared_runtime_label(&name),
                kind: "shared".to_string(),
                env_bytes: path_size(&path),
                env_path: path.to_string_lossy().to_string(),
                present: true,
                blocked_reason,
            });
        }
        envs
    })
    .await
    .unwrap_or_default()
}

fn merge_native_environment_rows(rows: Vec<ServiceEnvInfo>) -> Vec<ServiceEnvInfo> {
    let mut merged: Vec<ServiceEnvInfo> = Vec::new();
    for mut row in rows {
        if row.kind == "native" {
            let service_id = row
                .service_id
                .strip_prefix("native:")
                .unwrap_or(&row.service_id);
            let bundle = crate::manifest::bundled()
                .services
                .iter()
                .find(|service| service.id == service_id)
                .and_then(|service| service.native.as_ref())
                .and_then(|native| native.bundle.as_deref());
            row.display_name = match bundle {
                Some("audiocraft") => "audiocraft shared runtime".to_string(),
                Some("sa3") => "stable audio shared runtime".to_string(),
                _ => row.display_name,
            };
            if let Some(existing) = merged
                .iter_mut()
                .find(|existing| existing.kind == "native" && existing.env_path == row.env_path)
            {
                if existing.display_name != row.display_name {
                    existing.display_name = format!("{} / {}", existing.display_name, row.display_name);
                }
                existing.blocked_reason = existing.blocked_reason.take().or(row.blocked_reason);
                continue;
            }
        }
        merged.push(row);
    }
    merged
}

/// A shared runtime's name as the storage list shows it.
fn shared_runtime_label(name: &str) -> String {
    match name.strip_prefix("cudart-") {
        Some(version) => format!("CUDA {version} runtime (shared)"),
        None => format!("{name} (shared)"),
    }
}

#[cfg(test)]
mod shared_runtime_tests {
    use super::{merge_native_environment_rows, shared_runtime_label, ServiceEnvInfo};

    #[test]
    fn shared_bundle_rows_count_once_and_keep_any_consumer_blocker() {
        let row = ServiceEnvInfo {
            service_id: "sa3".to_string(),
            display_name: "SA3".to_string(),
            kind: "native".to_string(),
            env_path: "services/sa3/native".to_string(),
            env_bytes: 1024,
            present: true,
            blocked_reason: None,
        };
        let mut other = row.clone();
        other.service_id = "stable-audio".to_string();
        other.display_name = "Jerry".to_string();
        other.blocked_reason = Some("Jerry is running".to_string());
        let mut python = row.clone();
        python.kind = "python".to_string();
        python.env_path = "services/sa3/env".to_string();
        let rows = merge_native_environment_rows(vec![row, other, python]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].env_bytes, 1024);
        assert_eq!(rows[0].display_name, "stable audio shared runtime");
        assert_eq!(rows[0].blocked_reason.as_deref(), Some("Jerry is running"));
        assert_eq!(rows[1].kind, "python");
        assert_eq!(rows[1].display_name, "SA3");
    }

    #[test]
    fn native_bundle_labels_cover_prepared_and_active_consumers() {
        for (ids, expected) in [
            (["native:gary", "melodyflow"], "audiocraft shared runtime"),
            (
                ["native:foundation", "stable-audio"],
                "stable audio shared runtime",
            ),
        ] {
            let rows = ids
                .into_iter()
                .map(|id| ServiceEnvInfo {
                    service_id: id.to_string(),
                    display_name: format!("{id} C++ runtime (prepared)"),
                    kind: "native".to_string(),
                    env_path: "services/shared/native".to_string(),
                    env_bytes: 1024,
                    present: true,
                    blocked_reason: None,
                })
                .collect();
            let merged = merge_native_environment_rows(rows);
            assert_eq!(merged.len(), 1);
            assert_eq!(merged[0].service_id, ids[0]);
            assert_eq!(merged[0].display_name, expected);
            assert_eq!(merged[0].env_bytes, 1024);
        }
    }

    #[test]
    fn a_shared_runtime_reads_as_what_it_is() {
        assert_eq!(
            shared_runtime_label("cudart-12.8"),
            "CUDA 12.8 runtime (shared)"
        );
        assert_eq!(
            shared_runtime_label("something-else"),
            "something-else (shared)"
        );
    }
}

/// Delete a shared runtime nothing installed uses any more. The storage list
/// only offers that, but it is checked again here against the same rows.
async fn remove_shared_runtime(
    service_id: &str,
    name: &str,
    svc_mgr: tauri::State<'_, ManagerState>,
) -> Result<ServiceEnvRemovalResult, String> {
    let _mutation_guard = native_runtime::mutation_guard().await;
    if name.is_empty() || name.contains(['/', '\\']) || name.contains("..") {
        return Err(format!("{name} is not a runtime name"));
    }
    let current = collect_service_envs(svc_mgr.inner()).await;
    let row = current
        .iter()
        .find(|env| env.service_id == service_id)
        .ok_or_else(|| format!("{name} is not installed"))?;
    if let Some(reason) = &row.blocked_reason {
        return Err(format!("{} can't be removed: {reason}.", row.display_name));
    }
    let runtimes_root = svc_mgr.lock().await.native_runtimes_root();
    let path = runtimes_root.join(name);
    let removed_bytes = path_size(&path);
    remove_managed_path(&path, &runtimes_root)?;
    Ok(ServiceEnvRemovalResult {
        service_id: service_id.to_string(),
        removed_bytes,
        environments: collect_service_envs(svc_mgr.inner()).await,
    })
}

/// Sweep every cached repo for blob copies Windows duplicated. Downloads do
/// this for themselves now, so this is for models already on disk.
#[tauri::command]
async fn reclaim_duplicate_blobs(
    model_mgr: tauri::State<'_, ModelState>,
    svc_mgr: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<u64, String> {
    {
        let mgr = model_mgr.lock().await;
        if mgr.any_downloading() {
            return Err("Wait for downloads to finish before reclaiming space.".to_string());
        }
    }
    {
        let mgr = svc_mgr.lock().await;
        if mgr.any_building() {
            return Err("Wait for environment builds to finish first.".to_string());
        }
    }

    let hub_dir = {
        let mgr = model_mgr.lock().await;
        mgr.hf_hub_cache_dir()
    };

    // Sweeping the cache is all filesystem work, so keep it off the runtime.
    let reclaimed = tauri::async_runtime::spawn_blocking(move || {
        let mut reclaimed = 0;
        if let Ok(entries) = std::fs::read_dir(&hub_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("models--"))
                {
                    reclaimed += reclaim_duplicate_hf_blobs(&path);
                }
            }
        }
        reclaimed
    })
    .await
    .map_err(|e| format!("Reclaim task failed: {e}"))?;

    model_manager::emit_model_status(model_mgr.inner(), &app_handle).await;
    Ok(reclaimed)
}

#[tauri::command]
async fn get_service_envs(
    svc_mgr: tauri::State<'_, ManagerState>,
) -> Result<Vec<ServiceEnvInfo>, String> {
    Ok(collect_service_envs(svc_mgr.inner()).await)
}

/// Delete one service's Python environment. It can be rebuilt from the service
/// manifest, so this is recoverable, but it is several GB either way.
#[tauri::command]
async fn remove_service_env(
    service_id: String,
    svc_mgr: tauri::State<'_, ManagerState>,
) -> Result<ServiceEnvRemovalResult, String> {
    if let Some(name) = service_id.strip_prefix("runtime:") {
        return remove_shared_runtime(&service_id, name, svc_mgr).await;
    }
    let native_id = service_id
        .strip_prefix("native:")
        .unwrap_or(&service_id)
        .to_string();
    let native = service_id.starts_with("native:") || svc_mgr.lock().await.is_native(&native_id);
    if native {
        let _mutation_guard = native_runtime::mutation_guard().await;
        let (path, root) = {
            let mut mgr = svc_mgr.lock().await;
            let path = mgr
                .native_dir_for(&native_id)
                .ok_or_else(|| format!("Unknown native service: {native_id}"))?;
            if let Some(reason) = mgr.native_mutation_blocker(&native_id) {
                return Err(format!("Cannot remove this shared runtime: {reason}."));
            }
            mgr.set_build_started(&native_id, 1);
            (path, mgr.managed_services_root())
        };
        let result = tauri::async_runtime::spawn_blocking(move || {
            let bytes = path_size(&path);
            remove_managed_path(&path, &root).map(|_| bytes)
        })
        .await
        .map_err(|error| format!("Runtime removal failed: {error}"))
        .and_then(|result| result);
        svc_mgr
            .lock()
            .await
            .set_build_done(&native_id, result.as_ref().err().cloned());
        return Ok(ServiceEnvRemovalResult {
            service_id,
            removed_bytes: result?,
            environments: collect_service_envs(svc_mgr.inner()).await,
        });
    }
    let (env_path, managed_root) = {
        let mgr = svc_mgr.lock().await;
        let Some(env_path) = mgr.env_dir_for(&service_id) else {
            return Err(format!("Unknown service: {service_id}"));
        };
        if mgr.is_running(&service_id) {
            return Err("Stop this service before removing its environment.".to_string());
        }
        if mgr.is_building(&service_id) {
            return Err("Wait for this environment build to finish first.".to_string());
        }
        (env_path, mgr.managed_services_root())
    };

    let removed_bytes = path_size(&env_path);
    remove_managed_path(&env_path, &managed_root)?;

    Ok(ServiceEnvRemovalResult {
        service_id,
        removed_bytes,
        environments: collect_service_envs(svc_mgr.inner()).await,
    })
}

#[tauri::command]
async fn clear_uv_cache(
    repo_root: tauri::State<'_, std::path::PathBuf>,
    manager: tauri::State<'_, ManagerState>,
) -> Result<RuntimeCacheClearResult, String> {
    {
        let mgr = manager.lock().await;
        if mgr.any_building() {
            return Err(
                "Wait for all environment builds to finish before clearing the UV cache."
                    .to_string(),
            );
        }
    }

    let active_root = repo_root.inner();
    let cleared_bytes = clear_runtime_uv_cache_at(active_root)?;

    Ok(RuntimeCacheClearResult {
        info: build_runtime_cache_info(active_root),
        cleared_bytes,
    })
}

#[cfg(test)]
mod runtime_cache_tests {
    use super::clear_runtime_uv_cache_at;

    #[test]
    fn clearing_uv_cache_preserves_neighboring_runtime_data() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary4local-runtime-cache-{}-{unique}",
            std::process::id()
        ));
        let uv_file = root.join("cache").join("uv").join("archive.whl");
        let sibling_file = root.join("cache").join("pip").join("keep.txt");
        let model_file = root.join("models").join("keep.bin");
        std::fs::create_dir_all(uv_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(sibling_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(model_file.parent().unwrap()).unwrap();
        std::fs::write(&uv_file, b"uv-cache").unwrap();
        std::fs::write(&sibling_file, b"pip-cache").unwrap();
        std::fs::write(&model_file, b"model").unwrap();

        let cleared_bytes = clear_runtime_uv_cache_at(&root).unwrap();

        assert_eq!(cleared_bytes, 8);
        assert!(root.join("cache").join("uv").is_dir());
        assert!(!uv_file.exists());
        assert!(sibling_file.exists());
        assert!(model_file.exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod service_env_removal_tests {
    use super::remove_managed_path;

    fn temp_root(label: &str) -> std::path::PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gary4local-{label}-{}-{unique}",
            std::process::id()
        ))
    }

    #[test]
    fn removing_an_env_leaves_the_rest_of_the_service_alone() {
        let root = temp_root("service-env");
        let services = root.join("services");
        let env_file = services.join("melodyflow").join("env").join("python.exe");
        // Things a storage-conscious user would be upset to lose along with a
        // rebuildable environment.
        let checkpoint = services.join("carey").join("checkpoints").join("keep.bin");
        let sibling_env = services.join("sa3").join("env").join("python.exe");
        let service_source = services.join("melodyflow").join("localhost_melodyflow.py");
        for path in [&env_file, &checkpoint, &sibling_env, &service_source] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"data").unwrap();
        }

        let removed = remove_managed_path(env_file.parent().unwrap(), &services).unwrap();

        assert!(removed);
        assert!(!env_file.exists());
        assert!(checkpoint.exists());
        assert!(sibling_env.exists());
        assert!(service_source.exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn removing_a_finetune_drops_its_blob_copy_too() {
        use super::remove_hf_cached_file;
        let root = temp_root("hf-finetune");
        let repo = root.join("models--thepatch--jerry_grunge");
        let snapshot = repo.join("snapshots").join("rev1");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();

        // Windows keeps two full copies of each file, so removing only the
        // snapshot entry would leave the bigger half on disk.
        std::fs::write(snapshot.join("wanted.ckpt"), vec![1u8; 40]).unwrap();
        std::fs::write(blobs.join("hash-for-wanted"), vec![1u8; 40]).unwrap();
        std::fs::write(snapshot.join("keep.ckpt"), vec![2u8; 25]).unwrap();
        std::fs::write(blobs.join("hash-for-keep"), vec![2u8; 25]).unwrap();

        let freed = remove_hf_cached_file(&repo, "wanted.ckpt", &root).unwrap();

        assert_eq!(freed, 80, "both copies of the 40 byte checkpoint should go");
        assert!(!snapshot.join("wanted.ckpt").exists());
        assert!(!blobs.join("hash-for-wanted").exists());
        assert!(snapshot.join("keep.ckpt").exists());
        assert!(blobs.join("hash-for-keep").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reclaiming_drops_the_duplicate_blob_and_keeps_the_snapshot() {
        use super::reclaim_duplicate_hf_blobs;
        let root = temp_root("hf-reclaim");
        let repo = root.join("models--stabilityai--stable-audio-open-small");
        let snapshot = repo.join("snapshots").join("rev1");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(snapshot.join("model.safetensors"), vec![7u8; 64]).unwrap();
        std::fs::write(blobs.join("etag-hash"), vec![7u8; 64]).unwrap();
        // Mid-download files must survive.
        std::fs::write(blobs.join("etag-two.incomplete"), vec![9u8; 64]).unwrap();

        let reclaimed = reclaim_duplicate_hf_blobs(&repo);

        assert_eq!(reclaimed, 64);
        assert!(!blobs.join("etag-hash").exists());
        assert!(snapshot.join("model.safetensors").exists());
        assert!(blobs.join("etag-two.incomplete").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reclaiming_keeps_a_blob_with_no_snapshot_copy() {
        use super::reclaim_duplicate_hf_blobs;
        let root = temp_root("hf-reclaim-orphan");
        let repo = root.join("models--org--repo");
        let snapshot = repo.join("snapshots").join("rev1");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(snapshot.join("small.json"), vec![1u8; 10]).unwrap();
        std::fs::write(blobs.join("etag-small"), vec![1u8; 10]).unwrap();
        // Two blobs of one size but only one snapshot copy: dropping both would
        // lose a file that nothing else holds.
        std::fs::write(blobs.join("etag-orphan"), vec![2u8; 10]).unwrap();

        reclaim_duplicate_hf_blobs(&repo);

        assert!(blobs.join("etag-small").exists());
        assert!(blobs.join("etag-orphan").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_blob_shared_with_another_snapshot_survives() {
        use super::remove_hf_cached_file;
        let root = temp_root("hf-shared-blob");
        let repo = root.join("models--thepatch--jerry_grunge");
        let rev1 = repo.join("snapshots").join("rev1");
        let rev2 = repo.join("snapshots").join("rev2");
        let blobs = repo.join("blobs");
        for dir in [&rev1, &rev2, &blobs] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(rev1.join("shared.ckpt"), vec![3u8; 30]).unwrap();
        std::fs::write(rev2.join("other.ckpt"), vec![3u8; 30]).unwrap();
        std::fs::write(blobs.join("hash-shared"), vec![3u8; 30]).unwrap();

        remove_hf_cached_file(&repo, "shared.ckpt", &root).unwrap();

        assert!(!rev1.join("shared.ckpt").exists());
        assert!(
            blobs.join("hash-shared").exists(),
            "another snapshot still wants a file this size"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn refuses_to_delete_outside_the_services_root() {
        let root = temp_root("service-env-escape");
        let services = root.join("services");
        let outsider = root.join("models").join("foundation-1").join("weights.bin");
        std::fs::create_dir_all(services.join("melodyflow")).unwrap();
        std::fs::create_dir_all(outsider.parent().unwrap()).unwrap();
        std::fs::write(&outsider, b"weights").unwrap();

        let result = remove_managed_path(outsider.parent().unwrap(), &services);

        assert!(
            !matches!(result, Ok(true)),
            "a path outside the services root must not be deleted"
        );
        assert!(outsider.exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}

async fn change_runtime_storage(
    path: Option<String>,
    root: PathBuf,
    manager: &ManagerState,
    models: &ModelState,
    handle: &tauri::AppHandle,
) -> Result<storage::RuntimeStorageInfo, String> {
    let _transfer = storage_transfer::Guard::acquire()?;
    let _launch = sa3_training::LAUNCH.try_lock()
        .map_err(|_| "Wait for SA3 training or migration before changing storage.")?;
    if [
        read_sa3_lora_training_state().status,
        read_sa3_autolabel_state().status,
        read_carey_ace_lora_training_state().status,
    ].iter().any(|s| matches!(s.as_str(), "starting" | "running")) {
        return Err("Wait for training and dataset jobs to finish before changing storage.".into());
    }
    let _mutation = native_runtime::mutation_guard().await;
    let _registry = sa3_loras::registry_edit_guard()?;
    // Retain the model lock through commit so queued model mutations cannot
    // change a weight between its copy and the final source inventory check.
    let mut services = manager.lock().await;
    if let Some(reason) = services.storage_transfer_blocker() {
        return Err(reason);
    }
    let models = models.clone().lock_owned().await;
    if models.any_downloading() {
        return Err("Wait for model downloads to finish before changing storage.".into());
    }
    services.stop_all();
    drop(services);
    let copy_handle = handle.clone();
    let copy_manager = manager.clone();
    tauri::async_runtime::spawn_blocking(move || {
        // The worker owns these guards even if the caller closes its window.
        let transfer_guard = _transfer;
        let progress = |progress| {
            let _ = copy_handle.emit("runtime-storage-transfer-progress", progress);
        };
        let result = if let Some(path) = path {
            storage::save_runtime_root_config(&path, &root, progress)
        } else {
            storage::reset_runtime_root_config(&root, progress)
        };
        drop(models);
        let mut services = copy_manager.blocking_lock();
        if let Ok(info) = &result {
            services.set_storage_change_pending(info.pending_restart);
        }
        drop(transfer_guard);
        let _ = copy_handle.emit("services-updated", services.get_service_info());
        result
    }).await.map_err(|e| format!("Storage transfer failed: {e}"))?
}

#[tauri::command]
async fn save_runtime_storage_root(
    path: String,
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    model_mgr: tauri::State<'_, ModelState>,
    app_handle: tauri::AppHandle,
) -> Result<storage::RuntimeStorageInfo, String> {
    change_runtime_storage(Some(path), repo_root.inner().clone(), manager.inner(), model_mgr.inner(), &app_handle).await
}

#[tauri::command]
async fn reset_runtime_storage_root(
    repo_root: tauri::State<'_, PathBuf>,
    manager: tauri::State<'_, ManagerState>,
    model_mgr: tauri::State<'_, ModelState>,
    app_handle: tauri::AppHandle,
) -> Result<storage::RuntimeStorageInfo, String> {
    change_runtime_storage(None, repo_root.inner().clone(), manager.inner(), model_mgr.inner(), &app_handle).await
}

#[tauri::command]
async fn get_legacy_storage_maintenance_info(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<LegacyStorageMaintenanceInfo, String> {
    // Sizes legacy roots and LoRA candidates, so it is off the main thread for
    // the same reason as the cache scan above.
    let root = repo_root.inner().clone();
    tauri::async_runtime::spawn_blocking(move || build_legacy_storage_maintenance_info(&root))
        .await
        .map_err(|e| format!("Storage maintenance scan failed: {e}"))?
}

#[tauri::command]
fn migrate_legacy_loras(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<LegacyStorageMaintenanceResult, String> {
    storage::ensure_mutations_allowed(repo_root.inner())?;
    Ok(migrate_legacy_loras_impl(repo_root.inner()))
}

#[tauri::command]
fn migrate_storage_loras_to_pending_root(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<LegacyStorageMaintenanceResult, String> {
    if storage_transfer::in_progress() { return Err("Wait for the storage transfer to finish.".into()); }
    Ok(migrate_storage_loras_to_pending_root_impl(
        repo_root.inner(),
    ))
}

#[tauri::command]
fn cleanup_legacy_storage(
    repo_root: tauri::State<'_, std::path::PathBuf>,
) -> Result<LegacyStorageMaintenanceResult, String> {
    storage::ensure_mutations_allowed(repo_root.inner())?;
    let legacy = storage::legacy_runtime_root();
    let mut libraries = Vec::new();
    for service in [gary4local_core::service::Service::Sa3, gary4local_core::service::Service::Carey] {
        if legacy.join(service.id()).exists() {
            libraries.push(gary4local_core::lora_library::lease(&legacy, service)?);
        }
    }
    Ok(cleanup_legacy_storage_impl(repo_root.inner()))
}

#[tauri::command]
async fn restart_application(
    app_handle: tauri::AppHandle,
    manager: tauri::State<'_, ManagerState>,
) -> Result<(), String> {
    if let Err(error) = cancel_carey_ace_lora_training() {
        log::warn!("Could not cancel ACE-Step training during app restart: {error}");
    }
    if let Err(error) = cancel_sa3_lora_training_impl() {
        log::warn!("Could not cancel SA3 LoRA training during app restart: {error}");
    }
    if let Err(error) = cancel_sa3_autolabel() {
        log::warn!("Could not cancel SA3 auto-label during app restart: {error}");
    }

    let mut mgr = manager.lock().await;
    mgr.stop_all();
    drop(mgr);

    app_handle.request_restart();
    Ok(())
}

#[tauri::command]
async fn check_for_app_update(
    include_skipped: bool,
    app_handle: tauri::AppHandle,
    pending_update: tauri::State<'_, update::PendingNativeUpdate>,
) -> Result<update::AppUpdateCheck, String> {
    if !update::app_updater_enabled() {
        return Err("App updater is disabled in this build".to_string());
    }

    let current_settings = read_app_settings();
    let mut result = update::check_for_update(
        env!("CARGO_PKG_VERSION"),
        current_settings.skipped_update_version.as_deref(),
        include_skipped,
    )
    .await?;

    if result.update_available {
        match update::check_native_update(
            &app_handle,
            pending_update.inner(),
            &result.latest_version,
        )
        .await
        {
            Ok(available) => {
                result.in_app_install_available = available;
            }
            Err(error) => {
                log::warn!("Native updater check unavailable: {}", error);
                update::clear_pending_native_update(pending_update.inner());
            }
        }
    } else {
        update::clear_pending_native_update(pending_update.inner());
    }

    let mut updated_settings = current_settings;
    updated_settings.last_update_check_epoch_ms = Some(result.checked_at_epoch_ms);
    save_app_settings_file(&updated_settings)?;

    Ok(result)
}

#[tauri::command]
async fn install_app_update(
    app_handle: tauri::AppHandle,
    pending_update: tauri::State<'_, update::PendingNativeUpdate>,
) -> Result<(), String> {
    update::install_native_update(&app_handle, pending_update.inner()).await
}

#[tauri::command]
async fn resolve_close_request(
    action: String,
    remember_choice: bool,
    manager: tauri::State<'_, ManagerState>,
    app_handle: tauri::AppHandle,
) -> Result<AppSettings, String> {
    let close_action = match action.as_str() {
        "tray" => CloseActionOnX::Tray,
        "quit" => CloseActionOnX::Quit,
        "ask" => CloseActionOnX::Ask,
        other => return Err(format!("Unknown close action: {}", other)),
    };

    let settings = if remember_choice {
        let merged = merge_app_settings(AppSettingsPatch {
            close_action_on_x: Some(close_action),
            ..Default::default()
        });
        save_app_settings_file(&merged)?;
        merged
    } else {
        read_app_settings()
    };

    match close_action {
        CloseActionOnX::Tray => {
            if let Some(window) = app_handle.get_webview_window("main") {
                let _ = window.hide();
            }
        }
        CloseActionOnX::Quit => {
            quit_application(&app_handle, manager.inner()).await;
        }
        CloseActionOnX::Ask => {}
    }

    Ok(settings)
}

#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &url])
            .spawn()
            .map_err(|e| format!("Failed to open URL: {}", e))?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&url)
            .spawn()
            .map_err(|e| format!("Failed to open URL: {}", e))?;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(&url)
            .spawn()
            .map_err(|e| format!("Failed to open URL: {}", e))?;
    }
    Ok(())
}

#[tauri::command]
fn reveal_path(path: String) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("Path is empty".to_string());
    }

    let target = PathBuf::from(trimmed);
    if !target.exists() {
        return Err(format!("Path does not exist: {}", target.display()));
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;

        let mut command = std::process::Command::new("explorer.exe");
        command.creation_flags(CREATE_NO_WINDOW);
        if target.is_file() {
            command.arg("/select,").arg(&target);
        } else {
            command.arg(&target);
        }
        command
            .spawn()
            .map_err(|error| format!("Failed to reveal path: {}", error))?;
    }

    #[cfg(target_os = "macos")]
    {
        let mut command = std::process::Command::new("open");
        if target.is_file() {
            command.arg("-R");
        }
        command
            .arg(&target)
            .spawn()
            .map_err(|error| format!("Failed to reveal path: {}", error))?;
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let open_target = if target.is_file() {
            target.parent().unwrap_or(Path::new("."))
        } else {
            target.as_path()
        };
        std::process::Command::new("xdg-open")
            .arg(open_target)
            .spawn()
            .map_err(|error| format!("Failed to reveal path: {}", error))?;
    }

    Ok(())
}

#[cfg(test)]
mod shared_lora_tests;
