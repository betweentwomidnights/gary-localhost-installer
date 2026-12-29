use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;
pub const MELODYFLOW_MODEL_ID: &str = "facebook/melodyflow-t24-30secs";
pub const SA3_DECODER_LORA_MODEL_ID: &str = "thepatch/same-l-decoder-lora";
/// Foundation-1 is a directory of weights rather than a Hugging Face repo, so
/// it carries a synthetic id.
pub const FOUNDATION_MODEL_ID: &str = "foundation::foundation-1";

/// Every yuey component and tier lives in one repo, as plain files in one
/// folder that yue2-server scans by name.
pub const YUEY_REPO: &str = "thepatch/YuE2-3B-GGUF";
pub const YUEY_SHARED_MODEL_ID: &str = "yuey::shared";
/// Published generation tiers, smallest first. Q5_K_M is not published yet.
/// The GPU sizes are yue2-server's own conservative recommendation thresholds.
pub const YUEY_TIERS: &[(&str, &str)] = &[
    ("Q4_K_M", "compact · 2.5 GB file · 8 GB GPUs"),
    ("Q8_0", "high quality · 3.9 GB file · 12 GB GPUs"),
    ("BF16", "full quality · 7.3 GB file · 16 GB GPUs"),
];
/// What every tier needs beside its own GGUF: the VAE and tokenizer to
/// render, SheetSage2 to transcribe for cover and continue, and the adapters
/// and semantic tokenizer for instrumental and real-audio continuation.
const YUEY_SHARED_FILES: &[&str] = &[
    "yue2-vae-v1.0-F16.gguf",
    "yue2-qwen.tiktoken",
    "sheetsage2-mert2-0.7B-v1.0-F16.gguf",
    "yue2-semantic-tokenizer-0.7B-v1.0-F16.gguf",
    "yue2-instrumental-cot-full-v1.0-F16-LoRA.gguf",
    "yue2-realaudio-nar-v9-v1.0-F16-LoRA.gguf",
];

fn yuey_tier_file(encoding: &str) -> String {
    format!("yue2-3.6B-v1.0-{encoding}.gguf")
}

/// The files a yuey catalog entry stands for, or None for any other id.
pub fn yuey_files(model_id: &str) -> Option<Vec<String>> {
    if model_id == YUEY_SHARED_MODEL_ID {
        return Some(
            YUEY_SHARED_FILES
                .iter()
                .map(|file| file.to_string())
                .collect(),
        );
    }
    if model_id == crate::yuey_tokenizer::MODEL_ID {
        return Some(vec![crate::yuey_tokenizer::MODEL_FILE.to_string()]);
    }
    let encoding = model_id.strip_prefix("yuey::")?;
    YUEY_TIERS
        .iter()
        .any(|(tier, _)| *tier == encoding)
        .then(|| vec![yuey_tier_file(encoding)])
}

pub fn yuey_models_dir_in(models_dir: &Path) -> PathBuf {
    models_dir.join("yuey")
}

/// Tiers whose GGUF is present, smallest first.
pub fn yuey_installed_tiers(yuey_dir: &Path) -> Vec<&'static str> {
    YUEY_TIERS
        .iter()
        .map(|(tier, _)| *tier)
        .filter(|tier| regular_file_nonempty(&yuey_dir.join(yuey_tier_file(tier))))
        .collect()
}

fn hide_console_window(cmd: &mut tokio::process::Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn apply_runtime_env(cmd: &mut tokio::process::Command, runtime_root: &Path) {
    for (key, value) in crate::storage::runtime_env_vars(runtime_root) {
        cmd.env(key, value);
    }
}

fn regular_file_nonempty(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|metadata| metadata.is_file() && metadata.len() > 0)
        .unwrap_or(false)
}

fn known_hf_required_files(model_id: &str) -> Option<&'static [&'static str]> {
    if model_id == SA3_DECODER_LORA_MODEL_ID {
        return Some(&["squeakfix_v3.safetensors"]);
    }
    if model_id.starts_with("thepatch/") {
        return Some(&["state_dict.bin", "compression_state_dict.bin"]);
    }
    match model_id {
        MELODYFLOW_MODEL_ID => Some(&["state_dict.bin", "compression_state_dict.bin"]),
        "stabilityai/stable-audio-open-small" => Some(&["model_config.json", "model.safetensors"]),
        "stabilityai/stable-audio-3-medium" | "stabilityai/stable-audio-3-medium-base" => Some(&[
            "model_config.json",
            "model.safetensors",
            "t5gemma-b-b-ul2/config.json",
            "t5gemma-b-b-ul2/model.safetensors",
            "t5gemma-b-b-ul2/tokenizer.json",
            "t5gemma-b-b-ul2/tokenizer_config.json",
        ]),
        _ => None,
    }
}

fn path_size(path: &Path) -> u64 {
    let Ok(metadata) = std::fs::metadata(path) else {
        return 0;
    };
    if metadata.is_file() {
        return metadata.len();
    }
    if !metadata.is_dir() {
        return 0;
    }

    std::fs::read_dir(path)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| path_size(&entry.path()))
                .sum()
        })
        .unwrap_or(0)
}

fn hf_repo_downloaded_size(hub_dir: &Path, model_id: &str) -> Option<u64> {
    let repo_dir = hub_dir.join(format!("models--{}", model_id.replace('/', "--")));
    if !repo_dir.is_dir() {
        return None;
    }

    let blob_bytes = path_size(&repo_dir.join("blobs"));
    if blob_bytes > 0 {
        return Some(blob_bytes);
    }

    let largest_snapshot = std::fs::read_dir(repo_dir.join("snapshots"))
        .ok()?
        .flatten()
        .map(|entry| path_size(&entry.path()))
        .max()
        .unwrap_or(0);
    (largest_snapshot > 0).then_some(largest_snapshot)
}

/// A single model that can be downloaded
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,                    // e.g. "thepatch/bleeps-large-6"
    pub display_name: String,          // e.g. "bleeps-large-6"
    pub service: String,               // e.g. "gary"
    pub size_category: Option<String>, // "small", "medium", "large"
    pub group: Option<String>,         // checkpoint group name
    pub epoch: Option<u32>,            // checkpoint epoch number
    pub status: ModelStatus,
    pub downloaded_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ModelStatus {
    Available,
    Downloading,
    Downloaded,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub progress: f64, // 0.0 - 1.0
    pub status: ModelStatus,
    pub message: String,
    pub error: Option<String>,
}

/// A checkpoint file from a finetune repo (fetched dynamically)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointEntry {
    pub repo: String,
    pub filename: String,
    pub cached: bool,
}

pub struct ModelManager {
    /// Tracks download progress for active downloads
    downloads: HashMap<String, DownloadProgress>,
    /// Cache of known model statuses
    model_cache: HashMap<String, ModelStatus>,
    /// Dynamically fetched finetune checkpoints (repo → list of checkpoint entries)
    finetune_checkpoints: HashMap<String, Vec<CheckpointEntry>>,
    /// Root of gary4local's writable runtime storage.
    repo_root: PathBuf,
    darius_available: bool,
}

impl ModelManager {
    pub fn new(repo_root: PathBuf) -> Self {
        Self {
            downloads: HashMap::new(),
            model_cache: HashMap::new(),
            finetune_checkpoints: HashMap::new(),
            repo_root,
            darius_available: false,
        }
    }

    pub fn enable_darius_catalog(&mut self) {
        self.darius_available = true;
    }

    /// Get the selected writable runtime root.
    pub fn runtime_root(&self) -> PathBuf {
        self.repo_root.clone()
    }

    /// Get the effective Hugging Face home for this storage profile.
    pub fn hf_cache_dir(&self) -> PathBuf {
        crate::storage::effective_hf_home_dir(&self.repo_root)
    }

    /// Get the hub cache used by service processes for this storage profile.
    pub fn hf_hub_cache_dir(&self) -> PathBuf {
        crate::storage::effective_hf_hub_cache_dir(&self.repo_root)
    }

    fn hf_model_downloaded_size(&self, model_id: &str) -> Option<u64> {
        hf_repo_downloaded_size(&self.hf_hub_cache_dir(), model_id)
    }

    fn finetune_file_downloaded_size(&self, repo: &str, filename: &str) -> Option<u64> {
        let snapshots_dir = self
            .hf_hub_cache_dir()
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots");

        std::fs::read_dir(snapshots_dir)
            .ok()?
            .flatten()
            .find_map(|entry| {
                let path = entry.path().join(filename);
                std::fs::metadata(path)
                    .ok()
                    .filter(|metadata| metadata.is_file())
                    .map(|metadata| metadata.len())
            })
    }

    /// Get the full list of Gary models with their download status
    pub fn get_gary_models(&self) -> Vec<ModelEntry> {
        let models_by_size: Vec<(&str, &[&str])> = vec![
            (
                "small",
                &[
                    "thepatch/vanya_ai_dnb_0.1",
                    "thepatch/gary_orchestra_2",
                    "thepatch/keygen-gary-v2-small-8",
                    "thepatch/keygen-gary-v2-small-12",
                ][..],
            ),
            (
                "medium",
                &["thepatch/bleeps-medium", "thepatch/keygen-gary-medium-12"][..],
            ),
            (
                "large",
                &[
                    "thepatch/hoenn_lofi",
                    "thepatch/bleeps-large-6",
                    "thepatch/bleeps-large-8",
                    "thepatch/bleeps-large-10",
                    "thepatch/bleeps-large-14",
                    "thepatch/bleeps-large-20",
                    "thepatch/keygen-gary-v2-large-12",
                    "thepatch/keygen-gary-v2-large-16",
                ][..],
            ),
        ];

        let mut entries = Vec::new();

        for (size, model_list) in models_by_size {
            for model_path in model_list {
                let name = model_path.split('/').last().unwrap_or(model_path);

                // Parse checkpoint info
                let parts: Vec<&str> = name.rsplitn(2, '-').collect();
                let (group, epoch) = if parts.len() == 2 && parts[0].parse::<u32>().is_ok() {
                    (
                        Some(parts[1].to_string()),
                        Some(parts[0].parse::<u32>().unwrap()),
                    )
                } else {
                    (None, None)
                };

                let status = self.get_model_status_with_required_files(
                    model_path,
                    known_hf_required_files(model_path).unwrap(),
                );
                let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
                    .then(|| self.hf_model_downloaded_size(model_path))
                    .flatten();

                entries.push(ModelEntry {
                    id: model_path.to_string(),
                    display_name: name.to_string(),
                    service: "gary".to_string(),
                    size_category: Some(size.to_string()),
                    group,
                    epoch,
                    status,
                    downloaded_bytes,
                });
            }
        }

        entries
    }

    /// Get Terry's single MelodyFlow checkpoint.
    pub fn get_melodyflow_models(&self) -> Vec<ModelEntry> {
        let status = self.get_model_status_with_required_files(
            MELODYFLOW_MODEL_ID,
            known_hf_required_files(MELODYFLOW_MODEL_ID).unwrap(),
        );
        let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
            .then(|| self.hf_model_downloaded_size(MELODYFLOW_MODEL_ID))
            .flatten();
        vec![ModelEntry {
            id: MELODYFLOW_MODEL_ID.to_string(),
            display_name: "MelodyFlow 30 seconds".to_string(),
            service: "melodyflow".to_string(),
            size_category: Some("model".to_string()),
            group: None,
            epoch: None,
            status,
            downloaded_bytes,
        }]
    }

    /// Get Jerry (Stable Audio) base model + any fetched finetune checkpoints
    pub fn get_jerry_models(&self) -> Vec<ModelEntry> {
        let mut entries = Vec::new();

        // Base model
        let base_id = "stabilityai/stable-audio-open-small";
        let base_status = self.get_model_status_with_required_files(
            base_id,
            known_hf_required_files(base_id).unwrap(),
        );
        let base_downloaded_bytes = matches!(&base_status, ModelStatus::Downloaded)
            .then(|| self.hf_model_downloaded_size(base_id))
            .flatten();
        entries.push(ModelEntry {
            id: base_id.to_string(),
            display_name: "stable-audio-open-small (base)".to_string(),
            service: "stable-audio".to_string(),
            size_category: Some("base".to_string()),
            group: None,
            epoch: None,
            status: base_status,
            downloaded_bytes: base_downloaded_bytes,
        });

        // Any dynamically fetched finetune checkpoints
        for (repo, checkpoints) in &self.finetune_checkpoints {
            for ckpt in checkpoints {
                // Composite ID: "repo::filename" so we can identify it uniquely
                let composite_id = format!("{}::{}", repo, ckpt.filename);
                let status = self.get_model_status(&composite_id);
                let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
                    .then(|| self.finetune_file_downloaded_size(repo, &ckpt.filename))
                    .flatten();
                entries.push(ModelEntry {
                    id: composite_id,
                    display_name: ckpt.filename.clone(),
                    service: "stable-audio".to_string(),
                    size_category: Some("finetune".to_string()),
                    group: Some(repo.clone()),
                    epoch: None,
                    status,
                    downloaded_bytes,
                });
            }
        }

        entries
    }

    /// Get Stable Audio 3 required Hugging Face components.
    ///
    /// These use the normal Hugging Face cache. A saved token is reused, but
    /// the user still needs to accept access on each gated model page.
    pub fn get_sa3_models(&self) -> Vec<ModelEntry> {
        let components: Vec<(&str, &str, &str)> = vec![
            (
                "stabilityai/stable-audio-3-medium",
                "Stable Audio 3 Medium (inference)",
                "model",
            ),
            (
                "stabilityai/stable-audio-3-medium-base",
                "Stable Audio 3 Medium Base (LoRA training)",
                "model",
            ),
            (
                SA3_DECODER_LORA_MODEL_ID,
                "SAME-L decoder squeak fix",
                "decoder",
            ),
        ];

        components
            .iter()
            .map(|(id, display_name, category)| {
                let status = self
                    .get_model_status_with_required_files(id, known_hf_required_files(id).unwrap());
                let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
                    .then(|| self.hf_model_downloaded_size(id))
                    .flatten();
                ModelEntry {
                    id: id.to_string(),
                    display_name: display_name.to_string(),
                    service: "sa3".to_string(),
                    size_category: Some(category.to_string()),
                    group: None,
                    epoch: None,
                    status,
                    downloaded_bytes,
                }
            })
            .collect()
    }

    /// Get Carey (ACE-Step) shared components and DiT model checkpoints.
    /// Carey stores models in services/carey/checkpoints/ (not HF cache).
    pub fn get_carey_models(&self) -> Vec<ModelEntry> {
        let checkpoint_dir = self
            .repo_root
            .join("services")
            .join("carey")
            .join("checkpoints");

        let components: Vec<(&str, &str, &str, &[&str])> = vec![
            (
                "carey::acestep-v15-base",
                "acestep-v15-base (DiT)",
                "dit",
                &[
                    "acestep-v15-base/config.json",
                    "acestep-v15-base/model.safetensors",
                ],
            ),
            (
                "carey::acestep-v15-sft",
                "acestep-v15-sft (DiT)",
                "dit",
                &[
                    "acestep-v15-sft/config.json",
                    "acestep-v15-sft/model.safetensors",
                ],
            ),
            (
                "carey::acestep-v15-turbo",
                "acestep-v15-turbo (DiT)",
                "dit",
                &[
                    "acestep-v15-turbo/config.json",
                    "acestep-v15-turbo/model.safetensors",
                ],
            ),
            (
                "carey::acestep-v15-xl-base",
                "acestep-v15-xl-base (DiT)",
                "dit",
                &[
                    "acestep-v15-xl-base/config.json",
                    "acestep-v15-xl-base/model.safetensors.index.json",
                    "acestep-v15-xl-base/model-00001-of-00004.safetensors",
                    "acestep-v15-xl-base/model-00002-of-00004.safetensors",
                    "acestep-v15-xl-base/model-00003-of-00004.safetensors",
                    "acestep-v15-xl-base/model-00004-of-00004.safetensors",
                ],
            ),
            (
                "carey::acestep-v15-xl-sft",
                "acestep-v15-xl-sft (DiT)",
                "dit",
                &[
                    "acestep-v15-xl-sft/config.json",
                    "acestep-v15-xl-sft/model.safetensors.index.json",
                    "acestep-v15-xl-sft/model-00001-of-00004.safetensors",
                    "acestep-v15-xl-sft/model-00002-of-00004.safetensors",
                    "acestep-v15-xl-sft/model-00003-of-00004.safetensors",
                    "acestep-v15-xl-sft/model-00004-of-00004.safetensors",
                ],
            ),
            (
                "carey::acestep-v15-xl-turbo",
                "acestep-v15-xl-turbo (DiT)",
                "dit",
                &[
                    "acestep-v15-xl-turbo/config.json",
                    "acestep-v15-xl-turbo/model.safetensors.index.json",
                    "acestep-v15-xl-turbo/model-00001-of-00004.safetensors",
                    "acestep-v15-xl-turbo/model-00002-of-00004.safetensors",
                    "acestep-v15-xl-turbo/model-00003-of-00004.safetensors",
                    "acestep-v15-xl-turbo/model-00004-of-00004.safetensors",
                ],
            ),
            (
                "carey::vae",
                "VAE (encoder/decoder)",
                "shared",
                &["vae/config.json", "vae/diffusion_pytorch_model.safetensors"],
            ),
            (
                "carey::scrag-vae",
                "ScragVAE (alternate decoder)",
                "shared",
                &[
                    "scrag-vae/config.json",
                    "scrag-vae/diffusion_pytorch_model.safetensors",
                ],
            ),
            (
                "carey::Qwen3-Embedding-0.6B",
                "Qwen3 Embedding (text)",
                "shared",
                &[
                    "Qwen3-Embedding-0.6B/config.json",
                    "Qwen3-Embedding-0.6B/model.safetensors",
                    "Qwen3-Embedding-0.6B/tokenizer.json",
                    "Qwen3-Embedding-0.6B/tokenizer_config.json",
                ],
            ),
            (
                "carey::acestep-5Hz-lm-0.6B",
                "ACE-Step 5Hz LM 0.6B (captioner)",
                "lm",
                &[
                    "acestep-5Hz-lm-0.6B/config.json",
                    "acestep-5Hz-lm-0.6B/model.safetensors",
                    "acestep-5Hz-lm-0.6B/tokenizer.json",
                    "acestep-5Hz-lm-0.6B/tokenizer_config.json",
                ],
            ),
            (
                "carey::acestep-5Hz-lm-1.7B",
                "ACE-Step 5Hz LM 1.7B (captioner)",
                "lm",
                &[
                    "acestep-5Hz-lm-1.7B/config.json",
                    "acestep-5Hz-lm-1.7B/model.safetensors",
                    "acestep-5Hz-lm-1.7B/tokenizer.json",
                    "acestep-5Hz-lm-1.7B/tokenizer_config.json",
                ],
            ),
            (
                "carey::acestep-5Hz-lm-4B",
                "ACE-Step 5Hz LM 4B (captioner)",
                "lm",
                &[
                    "acestep-5Hz-lm-4B/config.json",
                    "acestep-5Hz-lm-4B/model.safetensors.index.json",
                    "acestep-5Hz-lm-4B/model-00001-of-00002.safetensors",
                    "acestep-5Hz-lm-4B/model-00002-of-00002.safetensors",
                    "acestep-5Hz-lm-4B/tokenizer.json",
                    "acestep-5Hz-lm-4B/tokenizer_config.json",
                ],
            ),
        ];

        components
            .iter()
            .map(|(id, name, category, check_files)| {
                let status = self.get_carey_component_status(id, &checkpoint_dir, check_files);
                let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
                    .then(|| {
                        check_files
                            .first()
                            .and_then(|file| Path::new(file).components().next())
                            .map(|component| path_size(&checkpoint_dir.join(component.as_os_str())))
                    })
                    .flatten()
                    .filter(|bytes| *bytes > 0);
                ModelEntry {
                    id: id.to_string(),
                    display_name: name.to_string(),
                    service: "carey".to_string(),
                    size_category: Some(category.to_string()),
                    group: None,
                    epoch: None,
                    status,
                    downloaded_bytes,
                }
            })
            .collect()
    }

    /// Check if a Carey model component is downloaded by looking in the checkpoints dir
    fn get_carey_component_status(
        &self,
        id: &str,
        checkpoint_dir: &std::path::Path,
        check_files: &[&str],
    ) -> ModelStatus {
        // Check active downloads first
        if let Some(dl) = self.downloads.get(id) {
            return dl.status.clone();
        }
        // Check if the required files exist on disk
        let all_present = check_files
            .iter()
            .all(|f| regular_file_nonempty(&checkpoint_dir.join(f)));
        if all_present {
            ModelStatus::Downloaded
        } else {
            ModelStatus::Available
        }
    }

    /// Get Foundation-1 model status from the selected runtime root.
    pub fn get_foundation_models(&self) -> Vec<ModelEntry> {
        let models_dir = self.foundation_models_dir();
        let model_dir = models_dir.join("foundation-1");

        let id = FOUNDATION_MODEL_ID;
        let status = self.get_foundation_status(id, &model_dir);
        let downloaded_bytes = matches!(&status, ModelStatus::Downloaded)
            .then(|| path_size(&model_dir))
            .filter(|bytes| *bytes > 0);

        vec![ModelEntry {
            id: id.to_string(),
            display_name: "Foundation-1 (RoyalCities)".to_string(),
            service: "foundation".to_string(),
            size_category: Some("large".to_string()),
            group: None,
            epoch: None,
            status,
            downloaded_bytes,
        }]
    }

    /// Get the Foundation models directory under the selected runtime root.
    pub fn foundation_models_dir(&self) -> std::path::PathBuf {
        crate::storage::models_dir(&self.repo_root)
    }

    pub fn yuey_models_dir(&self) -> PathBuf {
        yuey_models_dir_in(&crate::storage::models_dir(&self.repo_root))
    }

    /// Every model this manager tracks: each service's Python-era models,
    /// and the native components of every service with a migration.
    pub fn all_models(&self) -> Vec<ModelEntry> {
        let mut models = self.get_gary_models();
        models.extend(self.get_melodyflow_models());
        models.extend(self.get_jerry_models());
        models.extend(self.get_sa3_models());
        models.extend(self.get_carey_models());
        models.extend(self.get_foundation_models());
        models.extend(self.get_yuey_models());
        models.extend(self.get_native_models("acemusic"));
        if self.darius_available {
            models.extend(self.get_native_models("darius"));
            models.push(self.darius_audio_model());
        }
        for service in &crate::manifest::bundled().services {
            if service.migration.is_some() {
                models.extend(self.get_native_models(&service.id));
            }
        }
        models
    }

    /// Which of `ids` this manager reports as downloaded.
    pub fn downloaded(&self, ids: &[String]) -> Vec<String> {
        self.all_models()
            .into_iter()
            .filter(|model| ids.contains(&model.id) && matches!(model.status, ModelStatus::Downloaded))
            .map(|model| model.id)
            .collect()
    }

    /// A migrating service's native model components and their status.
    pub fn get_native_models(&self, service_id: &str) -> Vec<ModelEntry> {
        let Some((_, catalog)) = crate::native_models::service_catalog(service_id) else {
            return Vec::new();
        };
        let dir = catalog.models_dir(&self.repo_root);
        catalog
            .components()
            .iter()
            .map(|entry| {
                let status = match self.downloads.get(&entry.id) {
                    Some(download)
                        if matches!(
                            download.status,
                            ModelStatus::Downloading | ModelStatus::Failed
                        ) =>
                    {
                        download.status.clone()
                    }
                    _ if crate::native_models::Catalog::present(entry, &dir) => ModelStatus::Downloaded,
                    _ => ModelStatus::Available,
                };
                let downloaded_bytes = matches!(status, ModelStatus::Downloaded)
                    .then(|| entry.files.iter().map(|file| file.bytes).sum());
                ModelEntry {
                    id: entry.id.clone(),
                    display_name: entry.label.clone(),
                    service: service_id.into(),
                    size_category: Some("native".into()),
                    group: Some(entry.description.clone()),
                    epoch: None,
                    status,
                    downloaded_bytes,
                }
            })
            .collect()
    }

    /// darius's audio tools, whose model is one of yuey's and sits in its folder.
    fn darius_audio_model(&self) -> ModelEntry {
        let id = crate::darius_audio::COMPONENT;
        let status = match self.downloads.get(id) {
            Some(download) if matches!(download.status, ModelStatus::Downloading | ModelStatus::Failed) => {
                download.status.clone()
            }
            _ if crate::darius_audio::model_present(&self.yuey_models_dir()) => ModelStatus::Downloaded,
            _ => ModelStatus::Available,
        };
        let files = gary4local_core::model_catalog::darius_yuey_files();
        ModelEntry {
            id: id.into(),
            display_name: "Audio tools".into(),
            service: "darius".into(),
            size_category: Some("native".into()),
            group: Some("Turns recordings into notes for MRT2, with yuey's transcriber".into()),
            epoch: None,
            downloaded_bytes: matches!(status, ModelStatus::Downloaded).then(|| files.iter().map(|file| file.bytes).sum()),
            status,
        }
    }

    pub fn get_yuey_models(&self) -> Vec<ModelEntry> {
        let dir = self.yuey_models_dir();
        let entry = |id: String, display_name: String, category: &str, group: &str| {
            let files = yuey_files(&id).unwrap_or_default();
            let status = match self.downloads.get(&id) {
                Some(download) => download.status.clone(),
                None if files
                    .iter()
                    .all(|file| regular_file_nonempty(&dir.join(file))) =>
                {
                    ModelStatus::Downloaded
                }
                None => ModelStatus::Available,
            };
            let downloaded_bytes = matches!(status, ModelStatus::Downloaded)
                .then(|| files.iter().map(|file| path_size(&dir.join(file))).sum())
                .filter(|bytes: &u64| *bytes > 0);
            ModelEntry {
                id,
                display_name,
                service: "yuey".to_string(),
                size_category: Some(category.to_string()),
                group: Some(group.to_string()),
                epoch: None,
                status,
                downloaded_bytes,
            }
        };

        let mut models = vec![entry(
            YUEY_SHARED_MODEL_ID.to_string(),
            "shared components".to_string(),
            "shared",
            "VAE, tokenizer, transcription, and continuation · about 3.2 GB",
        )];
        models.extend(YUEY_TIERS.iter().map(|(tier, label)| {
            entry(
                format!("yuey::{tier}"),
                format!("yue2 3.6B {tier}"),
                "tier",
                label,
            )
        }));
        models.push(entry(
            crate::yuey_tokenizer::MODEL_ID.to_string(),
            "wannabe v3".to_string(),
            "tokenizer",
            "by ManyOtherFunctions · 1.7 GB download, 0.8 GB once converted",
        ));
        models
    }

    /// Check if Foundation-1 model files are present
    fn get_foundation_status(&self, id: &str, model_dir: &std::path::Path) -> ModelStatus {
        if let Some(dl) = self.downloads.get(id) {
            return dl.status.clone();
        }
        let ckpt = model_dir.join("Foundation_1.safetensors");
        let config = model_dir.join("model_config.json");
        if regular_file_nonempty(&ckpt) && regular_file_nonempty(&config) {
            ModelStatus::Downloaded
        } else {
            ModelStatus::Available
        }
    }

    /// Store fetched checkpoint list for a finetune repo
    pub fn set_finetune_checkpoints(&mut self, repo: &str, filenames: Vec<String>) {
        let entries: Vec<CheckpointEntry> = filenames
            .into_iter()
            .map(|f| {
                let cached = self.is_finetune_file_cached(repo, &f);
                CheckpointEntry {
                    repo: repo.to_string(),
                    filename: f,
                    cached,
                }
            })
            .collect();
        self.finetune_checkpoints.insert(repo.to_string(), entries);
    }

    /// Check if a specific file from a finetune repo is cached
    fn is_finetune_file_cached(&self, repo: &str, filename: &str) -> bool {
        let hub_dir = self.hf_hub_cache_dir();
        let folder_name = format!("models--{}", repo.replace('/', "--"));
        let snapshots_dir = hub_dir.join(&folder_name).join("snapshots");

        if !snapshots_dir.exists() {
            return false;
        }

        // Check all snapshot directories for this file
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            for entry in entries.flatten() {
                if regular_file_nonempty(&entry.path().join(filename)) {
                    return true;
                }
            }
        }
        false
    }

    /// Check if a model is downloaded by looking in the HF cache.
    /// Supports composite IDs like "repo::filename" for finetune checkpoints.
    fn get_model_status(&self, model_id: &str) -> ModelStatus {
        // Check active downloads first
        if let Some(dl) = self.downloads.get(model_id) {
            return dl.status.clone();
        }

        // Check the HF cache on disk
        if model_id.contains("::") {
            // Composite ID: "repo::filename"
            let parts: Vec<&str> = model_id.splitn(2, "::").collect();
            if parts.len() == 2 && self.is_finetune_file_cached(parts[0], parts[1]) {
                return ModelStatus::Downloaded;
            }
        } else if self.is_model_cached(model_id) {
            return ModelStatus::Downloaded;
        }

        ModelStatus::Available
    }

    fn get_model_status_with_required_files(
        &self,
        model_id: &str,
        required_files: &[&str],
    ) -> ModelStatus {
        if let Some(dl) = self.downloads.get(model_id) {
            return dl.status.clone();
        }

        if self.is_model_snapshot_complete(model_id, required_files) {
            ModelStatus::Downloaded
        } else {
            ModelStatus::Available
        }
    }

    fn is_model_snapshot_complete(&self, model_id: &str, required_files: &[&str]) -> bool {
        let folder_name = format!("models--{}", model_id.replace('/', "--"));
        let snapshots_dir = self.hf_hub_cache_dir().join(folder_name).join("snapshots");

        let Ok(entries) = std::fs::read_dir(snapshots_dir) else {
            return false;
        };

        entries.flatten().any(|entry| {
            let snapshot = entry.path();
            snapshot.is_dir()
                && required_files
                    .iter()
                    .all(|filename| regular_file_nonempty(&snapshot.join(filename)))
        })
    }

    /// Check if a model exists in the HuggingFace cache
    fn is_model_cached(&self, model_id: &str) -> bool {
        let hub_dir = self.hf_hub_cache_dir();

        // HF cache uses format: models--org--name
        let folder_name = format!("models--{}", model_id.replace('/', "--"));
        let model_dir = hub_dir.join(&folder_name);

        if !model_dir.exists() {
            return false;
        }

        // Check for snapshot directories (indicates completed download)
        let snapshots_dir = model_dir.join("snapshots");
        if snapshots_dir.exists() {
            if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
                return entries.count() > 0;
            }
        }

        false
    }

    fn downloaded_model_files_present(&self, model_id: &str) -> bool {
        if let Some((repo, filename)) = model_id.split_once("::") {
            return self.is_finetune_file_cached(repo, filename);
        }
        known_hf_required_files(model_id)
            .map(|required| self.is_model_snapshot_complete(model_id, required))
            .unwrap_or_else(|| self.is_model_cached(model_id))
    }

    /// Mark a download as started
    pub fn set_download_started(&mut self, model_id: &str) {
        self.downloads.insert(
            model_id.to_string(),
            DownloadProgress {
                model_id: model_id.to_string(),
                progress: 0.0,
                status: ModelStatus::Downloading,
                message: "Starting download...".to_string(),
                error: None,
            },
        );
    }

    /// Update download progress
    pub fn set_download_progress(&mut self, model_id: &str, progress: f64, message: &str) {
        if let Some(dl) = self.downloads.get_mut(model_id) {
            dl.progress = progress;
            dl.message = message.to_string();
        }
    }

    /// Mark download as complete
    pub fn set_download_done(&mut self, model_id: &str, error: Option<String>) {
        if let Some(err) = &error {
            self.downloads.insert(
                model_id.to_string(),
                DownloadProgress {
                    model_id: model_id.to_string(),
                    progress: 0.0,
                    status: ModelStatus::Failed,
                    message: err.clone(),
                    error: Some(err.clone()),
                },
            );
        } else {
            self.downloads.remove(model_id);
            self.model_cache
                .insert(model_id.to_string(), ModelStatus::Downloaded);
        }
    }

    /// Get all current download progress
    pub fn get_download_progress(&self) -> Vec<DownloadProgress> {
        self.downloads.values().cloned().collect()
    }

    pub fn is_downloading(&self, model_id: &str) -> bool {
        self.downloads
            .get(model_id)
            .is_some_and(|download| matches!(download.status, ModelStatus::Downloading))
    }

    /// True while any download is in flight, so storage cleanup can wait for a
    /// quiet moment rather than pulling files out from under one.
    pub fn any_downloading(&self) -> bool {
        self.downloads
            .values()
            .any(|download| matches!(download.status, ModelStatus::Downloading))
    }

    pub fn forget_model_status(&mut self, model_id: &str) {
        self.downloads.remove(model_id);
        self.model_cache.remove(model_id);
    }
}

/// The Python Carey components, each a folder of its checkpoints directory
/// known to the model manager as `carey::<component>`.
pub const CAREY_COMPONENTS: &[&str] = &[
    "acestep-v15-base",
    "acestep-v15-sft",
    "acestep-v15-turbo",
    "acestep-v15-xl-base",
    "acestep-v15-xl-sft",
    "acestep-v15-xl-turbo",
    "vae",
    "scrag-vae",
    "Qwen3-Embedding-0.6B",
    "acestep-5Hz-lm-0.6B",
    "acestep-5Hz-lm-1.7B",
    "acestep-5Hz-lm-4B",
];

pub fn carey_component_path(checkpoint_dir: &Path, model_id: &str) -> Result<PathBuf, String> {
    let component = model_id
        .strip_prefix("carey::")
        .ok_or_else(|| format!("'{}' is not a Carey model", model_id))?;
    if !CAREY_COMPONENTS.contains(&component) {
        return Err(format!("Unknown Carey component: {}", component));
    }
    Ok(checkpoint_dir.join(component))
}

pub(crate) fn carey_component_required_files(
    component: &str,
) -> Result<&'static [&'static str], String> {
    match component {
        "acestep-v15-base" => Ok(&[
            "acestep-v15-base/config.json",
            "acestep-v15-base/model.safetensors",
            "acestep-v15-base/silence_latent.pt",
        ]),
        "acestep-v15-sft" => Ok(&[
            "acestep-v15-sft/config.json",
            "acestep-v15-sft/model.safetensors",
            "acestep-v15-sft/silence_latent.pt",
        ]),
        "acestep-v15-turbo" => Ok(&[
            "acestep-v15-turbo/config.json",
            "acestep-v15-turbo/model.safetensors",
            "acestep-v15-turbo/silence_latent.pt",
        ]),
        "acestep-v15-xl-base" => Ok(&[
            "acestep-v15-xl-base/config.json",
            "acestep-v15-xl-base/model.safetensors.index.json",
            "acestep-v15-xl-base/model-00001-of-00004.safetensors",
            "acestep-v15-xl-base/model-00002-of-00004.safetensors",
            "acestep-v15-xl-base/model-00003-of-00004.safetensors",
            "acestep-v15-xl-base/model-00004-of-00004.safetensors",
            "acestep-v15-xl-base/silence_latent.pt",
        ]),
        "acestep-v15-xl-sft" => Ok(&[
            "acestep-v15-xl-sft/config.json",
            "acestep-v15-xl-sft/model.safetensors.index.json",
            "acestep-v15-xl-sft/model-00001-of-00004.safetensors",
            "acestep-v15-xl-sft/model-00002-of-00004.safetensors",
            "acestep-v15-xl-sft/model-00003-of-00004.safetensors",
            "acestep-v15-xl-sft/model-00004-of-00004.safetensors",
            "acestep-v15-xl-sft/silence_latent.pt",
        ]),
        "acestep-v15-xl-turbo" => Ok(&[
            "acestep-v15-xl-turbo/config.json",
            "acestep-v15-xl-turbo/model.safetensors.index.json",
            "acestep-v15-xl-turbo/model-00001-of-00004.safetensors",
            "acestep-v15-xl-turbo/model-00002-of-00004.safetensors",
            "acestep-v15-xl-turbo/model-00003-of-00004.safetensors",
            "acestep-v15-xl-turbo/model-00004-of-00004.safetensors",
            "acestep-v15-xl-turbo/silence_latent.pt",
        ]),
        "vae" => Ok(&["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
        "scrag-vae" => Ok(&[
            "scrag-vae/config.json",
            "scrag-vae/diffusion_pytorch_model.safetensors",
        ]),
        "Qwen3-Embedding-0.6B" => Ok(&[
            "Qwen3-Embedding-0.6B/config.json",
            "Qwen3-Embedding-0.6B/model.safetensors",
            "Qwen3-Embedding-0.6B/tokenizer.json",
            "Qwen3-Embedding-0.6B/tokenizer_config.json",
        ]),
        "acestep-5Hz-lm-0.6B" => Ok(&[
            "acestep-5Hz-lm-0.6B/config.json",
            "acestep-5Hz-lm-0.6B/model.safetensors",
            "acestep-5Hz-lm-0.6B/tokenizer.json",
            "acestep-5Hz-lm-0.6B/tokenizer_config.json",
        ]),
        "acestep-5Hz-lm-1.7B" => Ok(&[
            "acestep-5Hz-lm-1.7B/config.json",
            "acestep-5Hz-lm-1.7B/model.safetensors",
            "acestep-5Hz-lm-1.7B/tokenizer.json",
            "acestep-5Hz-lm-1.7B/tokenizer_config.json",
        ]),
        "acestep-5Hz-lm-4B" => Ok(&[
            "acestep-5Hz-lm-4B/config.json",
            "acestep-5Hz-lm-4B/model.safetensors.index.json",
            "acestep-5Hz-lm-4B/model-00001-of-00002.safetensors",
            "acestep-5Hz-lm-4B/model-00002-of-00002.safetensors",
            "acestep-5Hz-lm-4B/tokenizer.json",
            "acestep-5Hz-lm-4B/tokenizer_config.json",
        ]),
        other => Err(format!("Unknown Carey component: {}", other)),
    }
}

fn carey_download_source(
    component: &str,
) -> Result<(&'static str, &'static str, &'static [&'static str]), String> {
    match component {
        "acestep-v15-base" => Ok(("ACE-Step/acestep-v15-base", "", &[])),
        "acestep-v15-sft" => Ok(("ACE-Step/acestep-v15-sft", "", &[])),
        "acestep-v15-turbo" => Ok(("ACE-Step/Ace-Step1.5", "acestep-v15-turbo/**", &[])),
        "acestep-v15-xl-base" => Ok(("ACE-Step/acestep-v15-xl-base", "", &[])),
        "acestep-v15-xl-sft" => Ok(("ACE-Step/acestep-v15-xl-sft", "", &[])),
        "acestep-v15-xl-turbo" => Ok(("ACE-Step/acestep-v15-xl-turbo", "", &[])),
        "vae" => Ok(("ACE-Step/Ace-Step1.5", "vae/**", &[])),
        "scrag-vae" => Ok((
            "scragnog/Ace-Step-1.5-ScragVAE",
            "",
            &["config.json", "diffusion_pytorch_model.safetensors"],
        )),
        "Qwen3-Embedding-0.6B" => Ok(("ACE-Step/Ace-Step1.5", "Qwen3-Embedding-0.6B/**", &[])),
        "acestep-5Hz-lm-0.6B" => Ok(("ACE-Step/acestep-5Hz-lm-0.6B", "", &[])),
        "acestep-5Hz-lm-1.7B" => Ok(("ACE-Step/Ace-Step1.5", "acestep-5Hz-lm-1.7B/**", &[])),
        "acestep-5Hz-lm-4B" => Ok(("ACE-Step/acestep-5Hz-lm-4B", "", &[])),
        other => Err(format!("Unknown Carey component: {}", other)),
    }
}

fn friendly_hf_download_error(raw_detail: &str) -> String {
    let lower = raw_detail.to_ascii_lowercase();

    if lower.contains("enable access to public gated repositories")
        || lower.contains("read access to contents of all public gated repos")
    {
        return "Hugging Face token permission denied. Open Token settings and enable \
                \"Read access to contents of all public gated repos you can access,\" then retry."
            .to_string();
    }

    if lower.contains("401 unauthorized")
        || lower.contains("invalid username or password")
        || lower.contains("invalid token")
    {
        return "Hugging Face rejected the saved token. Remove it, create a new read token, \
                save it in Gary4local, and retry."
            .to_string();
    }

    if lower.contains("403 forbidden")
        || lower.contains("gatedrepoerror")
        || lower.contains("cannot access gated repo")
    {
        return "Hugging Face denied access to this gated model. Accept the model's access \
                terms and enable public gated-repository read access on the saved token, then retry."
            .to_string();
    }

    raw_detail.to_string()
}

/// Run a model download using the service's Python venv.
///
/// Supports two ID formats:
/// - "org/repo" — downloads the entire repo (all files)
/// - "org/repo::filename.ckpt" — downloads a single file from the repo
///
/// Uses streaming requests with byte-level progress reporting via JSON on stdout.
/// The Python that downloads a repository into the HF cache, reporting
/// progress as JSON lines. Where the service needs only some of a
/// repository's files, it fetches just those: SA3's medium-base repo also
/// carries svd_bases.pt, 3.8 GB of LoRA-XS bases nothing here reads, and every
/// download took it.
fn repository_download_script(repo_id: &str) -> String {
    // Let huggingface_hub own cache layout, Xet/LFS handling, authentication
    // and resume behavior. A small reporter thread keeps the existing
    // byte-level UI reasonably informative.
    let allow_patterns = match known_hf_required_files(repo_id) {
        Some(files) => serde_json::to_string(files).unwrap_or_else(|_| "None".into()),
        None => "None".into(),
    };
    format!(
        r#"
import sys, os, json, shutil, threading

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from huggingface_hub import HfApi, snapshot_download, constants

model_id = "{repo_id}"
allow_patterns = {allow_patterns}

def report(pct, msg):
    print(json.dumps({{"p": round(pct, 4), "m": msg}}), flush=True)

def fmt_size(b):
    if b < 1024: return str(b) + "B"
    if b < 1024**2: return f"{{b/1024:.0f}}KB"
    if b < 1024**3: return f"{{b/1024**2:.1f}}MB"
    return f"{{b/1024**3:.2f}}GB"

def cache_bytes(folder):
    total = 0
    if not os.path.isdir(folder):
        return total
    for root, _, files in os.walk(folder):
        for name in files:
            if name.endswith(".lock"):
                continue
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total

def exception_details(error):
    details = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details.append(type(current).__name__ + ": " + str(current))
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return "\n".join(details)

try:
    report(0.0, "Fetching repo info...")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    repo_info = api.repo_info(model_id, files_metadata=True)
    siblings = [s for s in repo_info.siblings if not s.rfilename.startswith(".")]
    if allow_patterns is not None:
        siblings = [s for s in siblings if s.rfilename in allow_patterns]
        missing = sorted(set(allow_patterns) - {{s.rfilename for s in siblings}})
        if missing:
            raise RuntimeError(
                model_id + " no longer has files this service needs: " + ", ".join(missing)
            )
    file_entries = [(s.rfilename, s.size or (s.lfs.size if s.lfs else 0) or 0) for s in siblings]
    total_bytes = sum(sz for _, sz in file_entries)

    if total_bytes == 0:
        report(1.0, "No files")
        print(json.dumps({{"status": "done"}}), flush=True)
        sys.exit(0)

    report(0.0, f"Downloading {{len(file_entries)}} files ({{fmt_size(total_bytes)}})")
    os.makedirs(constants.HF_HUB_CACHE, exist_ok=True)
    folder = os.path.join(
        constants.HF_HUB_CACHE,
        "models--" + model_id.replace("/", "--"),
    )
    blobs_dir = os.path.join(folder, "blobs")
    snapshot_dir = os.path.join(folder, "snapshots", repo_info.sha)
    existing_bytes = min(
        max(cache_bytes(blobs_dir), cache_bytes(snapshot_dir)),
        total_bytes,
    )
    remaining_bytes = max(total_bytes - existing_bytes, 0)
    free_bytes = shutil.disk_usage(constants.HF_HUB_CACHE).free
    reserve_bytes = 512 * 1024 * 1024
    if free_bytes < remaining_bytes + reserve_bytes:
        raise RuntimeError(
            "Not enough free disk space for this model. "
            f"Need about {{fmt_size(remaining_bytes + reserve_bytes)}} free, "
            f"but only {{fmt_size(free_bytes)}} is available."
        )

    stop_reporting = threading.Event()

    def report_cache_progress():
        last_bytes = -1
        while not stop_reporting.wait(1.0):
            current = min(
                max(cache_bytes(blobs_dir), cache_bytes(snapshot_dir)),
                total_bytes,
            )
            if current != last_bytes:
                report(
                    current / total_bytes,
                    f"Downloaded {{fmt_size(current)}}/{{fmt_size(total_bytes)}}",
                )
                last_bytes = current

    reporter = threading.Thread(target=report_cache_progress, daemon=True)
    reporter.start()
    try:
        snapshot_download(
            repo_id=model_id,
            token=token,
            revision=repo_info.sha,
            max_workers=4,
            allow_patterns=allow_patterns,
        )
    finally:
        stop_reporting.set()
        reporter.join(timeout=2)

    report(1.0, "done")
    print(json.dumps({{"status": "done"}}), flush=True)

except Exception as e:
    print(json.dumps({{
        "status": "error",
        "error": str(e),
        "details": exception_details(e),
    }}), flush=True)
    sys.exit(1)
"#,
        repo_id = repo_id,
        allow_patterns = allow_patterns,
    )
}

pub async fn download_model(
    model_id: String,
    python_exe: PathBuf,
    manager: Arc<Mutex<ModelManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    let (cache_dir, runtime_root) = {
        let mgr = manager.lock().await;
        (mgr.hf_cache_dir(), mgr.runtime_root())
    };

    if let Err(error) = std::fs::create_dir_all(&cache_dir) {
        let msg = format!("Cannot create cache dir: {}", error);
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, Some(msg.clone()));
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        return Err(msg);
    }

    // Parse composite ID: "repo::filename" means download a single file
    let (repo_id, single_file) = if model_id.contains("::") {
        let parts: Vec<&str> = model_id.splitn(2, "::").collect();
        (parts[0].to_string(), Some(parts[1].to_string()))
    } else {
        (model_id.clone(), None)
    };

    let script = if let Some(ref filename) = single_file {
        // Single-file download (for finetune checkpoints)
        format!(
            r#"
import sys, os, json

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from huggingface_hub import hf_hub_download, constants
import requests, hashlib

repo_id = "{repo_id}"
filename = "{filename}"

def report(pct, msg):
    print(json.dumps({{"p": round(pct, 4), "m": msg}}), flush=True)

def fmt_size(b):
    if b < 1024: return str(b) + "B"
    if b < 1024**2: return f"{{b/1024:.0f}}KB"
    if b < 1024**3: return f"{{b/1024**2:.1f}}MB"
    return f"{{b/1024**3:.2f}}GB"

def exception_details(error):
    details = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        details.append(type(current).__name__ + ": " + str(current))
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return "\n".join(details)

try:
    short = filename if len(filename) < 50 else "..." + filename[-47:]
    report(0.0, f"Downloading {{short}}...")

    # Get the download URL
    url = f"https://huggingface.co/{{repo_id}}/resolve/main/{{filename}}"
    headers = {{}}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {{token}}"

    resp = requests.get(url, headers=headers, stream=True, allow_redirects=True)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    hub_dir = constants.HF_HUB_CACHE
    folder = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"))
    blobs_dir = os.path.join(folder, "blobs")
    os.makedirs(blobs_dir, exist_ok=True)

    tmp_path = os.path.join(blobs_dir, filename.replace("/", "_") + ".downloading")
    received = 0
    last_pct = -1

    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            received += len(chunk)
            if total > 0:
                pct = int(received * 100 / total)
                if pct != last_pct:
                    report(received / total, f"{{short}} {{fmt_size(received)}}/{{fmt_size(total)}}")
                    last_pct = pct

    # Hash and place in blobs
    sha = hashlib.sha256()
    with open(tmp_path, "rb") as f:
        while True:
            data = f.read(1024 * 1024)
            if not data: break
            sha.update(data)
    blob_path = os.path.join(blobs_dir, sha.hexdigest())
    os.replace(tmp_path, blob_path)

    # Let hf_hub_download finalize cache structure (refs, snapshots)
    hf_hub_download(repo_id, filename=filename)

    report(1.0, "done")
    print(json.dumps({{"status": "done"}}), flush=True)

except Exception as e:
    print(json.dumps({{
        "status": "error",
        "error": str(e),
        "details": exception_details(e),
    }}), flush=True)
    sys.exit(1)
"#,
            repo_id = repo_id,
            filename = filename,
        )
    } else {
        repository_download_script(&repo_id)
    };

    let mut cmd = tokio::process::Command::new(python_exe.to_str().unwrap());
    cmd.args(["-u", "-c", &script])
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    apply_runtime_env(&mut cmd, &runtime_root);
    if let Some(token) = crate::read_hf_token() {
        cmd.env("HF_TOKEN", &token);
    }
    hide_console_window(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            let msg = format!("Failed to start download: {}", error);
            let mut mgr = manager.lock().await;
            mgr.set_download_done(&model_id, Some(msg.clone()));
            drop(mgr);
            emit_model_status(&manager, &handle).await;
            return Err(msg);
        }
    };

    // Read stdout for our JSON progress lines
    let stdout = child.stdout.take();
    let model_id_clone = model_id.clone();
    let mgr_out = manager.clone();
    let handle_out = handle.clone();
    let reported_error = Arc::new(Mutex::new(None::<String>));
    let reported_error_out = reported_error.clone();

    let stdout_task = tauri::async_runtime::spawn(async move {
        if let Some(stdout) = stdout {
            use tokio::io::{AsyncBufReadExt, BufReader};
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                // Parse our JSON progress: {"p": 0.45, "m": "Downloading ..."}
                if let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) {
                    if let Some(pct) = msg.get("p").and_then(|v| v.as_f64()) {
                        let label = msg
                            .get("m")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut mgr = mgr_out.lock().await;
                        mgr.set_download_progress(&model_id_clone, pct, &label);
                        drop(mgr);
                        emit_model_status(&mgr_out, &handle_out).await;
                    }
                    if msg.get("status").and_then(|v| v.as_str()) == Some("error") {
                        let detail = msg
                            .get("details")
                            .and_then(|v| v.as_str())
                            .filter(|value| !value.trim().is_empty())
                            .or_else(|| msg.get("error").and_then(|v| v.as_str()));
                        if let Some(detail) = detail {
                            *reported_error_out.lock().await = Some(detail.to_string());
                        }
                    }
                }
            }
        }
    });

    // Capture stderr so failures outside our JSON exception handler are still
    // actionable in the UI.
    let stderr = child.stderr.take();
    let stderr_task = tauri::async_runtime::spawn(async move {
        let mut output = String::new();
        if let Some(stderr) = stderr {
            use tokio::io::{AsyncReadExt, BufReader};
            let mut reader = BufReader::new(stderr);
            let _ = reader.read_to_string(&mut output).await;
        }
        output
    });

    let _ = stdout_task.await;
    let stderr_output = stderr_task.await.unwrap_or_default();

    let exit_status = match child.wait().await {
        Ok(status) => status,
        Err(error) => {
            let msg = format!("Download process error: {}", error);
            let mut mgr = manager.lock().await;
            mgr.set_download_done(&model_id, Some(msg.clone()));
            drop(mgr);
            emit_model_status(&manager, &handle).await;
            return Err(msg);
        }
    };

    if exit_status.success() {
        let complete = {
            let mgr = manager.lock().await;
            mgr.downloaded_model_files_present(&model_id)
        };
        if !complete {
            let msg = format!(
                "Download finished but {} is incomplete; required model files are missing",
                model_id
            );
            let mut mgr = manager.lock().await;
            mgr.set_download_done(&model_id, Some(msg.clone()));
            drop(mgr);
            emit_model_status(&manager, &handle).await;
            return Err(msg);
        }
        // Windows keeps a second full copy of everything it just downloaded,
        // because the hub cannot symlink without developer mode. Only do this
        // once the files are confirmed present, so a failed download is never
        // left with the snapshot gone and the blob reclaimed.
        let repo_dir = cache_dir.join(format!("models--{}", repo_id.replace('/', "--")));
        let reclaimed = crate::reclaim_duplicate_hf_blobs(&repo_dir);
        if reclaimed > 0 {
            log::info!(
                "Reclaimed {} bytes of duplicated blobs for {}",
                reclaimed,
                repo_id
            );
        }
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, None);
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Ok(())
    } else {
        let raw_detail = reported_error
            .lock()
            .await
            .clone()
            .or_else(|| {
                let trimmed = stderr_output.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            })
            .unwrap_or_else(|| "The download process exited without an error message.".to_string());
        let detail = friendly_hf_download_error(&raw_detail);
        let msg = format!("Download failed for {}: {}", model_id, detail);
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, Some(msg.clone()));
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Err(msg)
    }
}

/// Fetch checkpoint filenames from a HuggingFace repo using the service's API.
/// Falls back to listing .ckpt files via huggingface_hub if service is not running.
pub async fn fetch_checkpoints(repo: String, service_port: u16) -> Result<Vec<String>, String> {
    // Try the running service first (it has huggingface_hub available)
    let url = format!("http://127.0.0.1:{}/models/checkpoints", service_port);
    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&serde_json::json!({ "finetune_repo": repo }))
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => {
            let body: serde_json::Value =
                r.json().await.map_err(|e| format!("Bad response: {}", e))?;
            if let Some(arr) = body.get("checkpoints").and_then(|v| v.as_array()) {
                let names: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                return Ok(names);
            }
            Err(body
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown error")
                .to_string())
        }
        _ => Err("Jerry service is not running. Start it first to fetch checkpoints.".to_string()),
    }
}

/// Download a Carey (ACE-Step) model component to the checkpoints directory.
///
/// Carey models are stored in services/carey/checkpoints/ using snapshot_download.
/// The model_id format is "carey::component_name" (e.g. "carey::acestep-v15-base").
pub async fn download_carey_model(
    model_id: String,
    python_exe: PathBuf,
    runtime_root: PathBuf,
    checkpoint_dir: PathBuf,
    manager: Arc<Mutex<ModelManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    std::fs::create_dir_all(&checkpoint_dir)
        .map_err(|e| format!("Cannot create checkpoint dir: {}", e))?;

    // Extract component name from "carey::component_name"
    let component = model_id.strip_prefix("carey::").unwrap_or(&model_id);

    // Map component to HF repo, optional subfolder filters, and optional root allow-lists.
    let (repo_id, allow_pattern, root_allow_files) = carey_download_source(component)?;

    let ckpt_str = checkpoint_dir.to_string_lossy().to_string();
    let root_allow_files_json =
        serde_json::to_string(root_allow_files).unwrap_or_else(|_| "[]".to_string());

    // For separate repos (acestep-v15-base), download to checkpoints/component_name/
    // For unified repo components (vae, Qwen3), download matching files to checkpoints/
    // Separate repos may also provide an exact root file allow-list (ScragVAE skips GGUF).
    //
    // Uses streaming requests with byte-level progress (same approach as Gary),
    // placing files directly in the target directory instead of HF cache.
    let prefix_filter = if allow_pattern.is_empty() {
        // Separate repo — download all files
        String::new()
    } else {
        // Unified repo — only files under this component's subfolder
        component.to_string()
    };

    let script = format!(
        r#"
import sys, os, json, requests

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from huggingface_hub import HfApi

repo_id = "{repo_id}"
ckpt_dir = r"{ckpt_dir}"
component = "{component}"
prefix_filter = "{prefix_filter}"
root_allow_files = set(json.loads(r'''{root_allow_files_json}'''))

def report(pct, msg):
    print(json.dumps({{"p": round(pct, 4), "m": msg}}), flush=True)

def fmt_size(b):
    if b < 1024: return str(b) + "B"
    if b < 1024**2: return f"{{b/1024:.0f}}KB"
    if b < 1024**3: return f"{{b/1024**2:.1f}}MB"
    return f"{{b/1024**3:.2f}}GB"

try:
    report(0.0, "Fetching file list...")
    api = HfApi()
    repo_info = api.repo_info(repo_id, files_metadata=True)
    siblings = [s for s in repo_info.siblings if not s.rfilename.startswith(".")]

    # Filter to only the files we need
    if prefix_filter:
        siblings = [s for s in siblings if s.rfilename.startswith(prefix_filter + "/")]
    elif root_allow_files:
        siblings = [s for s in siblings if s.rfilename in root_allow_files]

    file_entries = [(s.rfilename, s.size or (s.lfs.size if s.lfs else 0) or 0) for s in siblings]
    total_bytes = sum(sz for _, sz in file_entries)
    completed_bytes = 0

    if not file_entries:
        raise RuntimeError(f"No files matched {{component}} in {{repo_id}}")

    report(0.0, f"Downloading {{len(file_entries)}} files ({{fmt_size(total_bytes)}})")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {{}}
    if token:
        headers["Authorization"] = f"Bearer {{token}}"

    for i, (filename, file_size) in enumerate(file_entries):
        # Determine output path
        if prefix_filter:
            # Unified repo: file is like "vae/config.json" -> checkpoints/vae/config.json
            out_path = os.path.join(ckpt_dir, filename)
        else:
            # Separate repo: file is like "config.json" -> checkpoints/component/config.json
            out_path = os.path.join(ckpt_dir, component, filename)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        short = filename if len(filename) < 40 else "..." + filename[-37:]

        # Small files: direct download
        if file_size < 5 * 1024 * 1024:
            report(completed_bytes / max(total_bytes, 1), f"{{short}} ({{fmt_size(file_size)}})")
            url = f"https://huggingface.co/{{repo_id}}/resolve/main/{{filename}}"
            resp = requests.get(url, headers=headers, allow_redirects=True)
            resp.raise_for_status()
            if file_size > 0 and len(resp.content) != file_size:
                raise RuntimeError(
                    f"Incomplete download for {{filename}}: received {{len(resp.content)}} of {{file_size}} bytes"
                )
            with open(out_path, "wb") as f:
                f.write(resp.content)
            completed_bytes += file_size
            report(completed_bytes / max(total_bytes, 1), f"{{short}} done")
            continue

        # Large files: stream with progress
        url = f"https://huggingface.co/{{repo_id}}/resolve/main/{{filename}}"
        resp = requests.get(url, headers=headers, stream=True, allow_redirects=True)
        resp.raise_for_status()

        received = 0
        last_pct = -1
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                received += len(chunk)
                current_total = completed_bytes + received
                pct = int(current_total * 100 / max(total_bytes, 1))
                if pct != last_pct:
                    report(current_total / max(total_bytes, 1), f"{{short}} {{fmt_size(current_total)}}/{{fmt_size(total_bytes)}}")
                    last_pct = pct

        if file_size > 0 and received != file_size:
            raise RuntimeError(
                f"Incomplete download for {{filename}}: received {{received}} of {{file_size}} bytes"
            )

        completed_bytes += file_size
        report(completed_bytes / max(total_bytes, 1), f"{{short}} done ({{i+1}}/{{len(file_entries)}})")

    report(1.0, "done")
    print(json.dumps({{"status": "done"}}), flush=True)

except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}), flush=True)
    sys.exit(1)
"#,
        repo_id = repo_id,
        ckpt_dir = ckpt_str,
        component = component,
        prefix_filter = prefix_filter,
        root_allow_files_json = root_allow_files_json,
    );

    let mut cmd = tokio::process::Command::new(python_exe.to_str().unwrap());
    cmd.args(["-u", "-c", &script])
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    apply_runtime_env(&mut cmd, &runtime_root);
    if let Some(token) = crate::read_hf_token() {
        cmd.env("HF_TOKEN", &token);
    }
    hide_console_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start download: {}", e))?;

    // Read stdout for JSON progress
    let stdout = child.stdout.take();
    let model_id_clone = model_id.clone();
    let mgr_out = manager.clone();
    let handle_out = handle.clone();

    let stdout_task = tauri::async_runtime::spawn(async move {
        if let Some(stdout) = stdout {
            use tokio::io::{AsyncBufReadExt, BufReader};
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) {
                    if let Some(pct) = msg.get("p").and_then(|v| v.as_f64()) {
                        let label = msg
                            .get("m")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut mgr = mgr_out.lock().await;
                        mgr.set_download_progress(&model_id_clone, pct, &label);
                        drop(mgr);
                        emit_model_status(&mgr_out, &handle_out).await;
                    }
                }
            }
        }
    });

    // Drain stderr
    let stderr = child.stderr.take();
    let stderr_task = tauri::async_runtime::spawn(async move {
        if let Some(stderr) = stderr {
            use tokio::io::{AsyncReadExt, BufReader};
            let mut reader = BufReader::new(stderr);
            let mut buf = [0u8; 4096];
            while let Ok(n) = reader.read(&mut buf).await {
                if n == 0 {
                    break;
                }
            }
        }
    });

    let _ = stdout_task.await;
    let _ = stderr_task.await;

    let exit_status = child
        .wait()
        .await
        .map_err(|e| format!("Download process error: {}", e))?;

    if exit_status.success() {
        let missing_files = carey_component_required_files(component)?
            .iter()
            .filter(|relative| !regular_file_nonempty(&checkpoint_dir.join(relative)))
            .copied()
            .collect::<Vec<_>>();
        if !missing_files.is_empty() {
            let msg = format!(
                "Download finished but {} is incomplete; missing: {}",
                model_id,
                missing_files.join(", ")
            );
            let mut mgr = manager.lock().await;
            mgr.set_download_done(&model_id, Some(msg.clone()));
            drop(mgr);
            emit_model_status(&manager, &handle).await;
            return Err(msg);
        }
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, None);
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Ok(())
    } else {
        let msg = format!("Download failed for {}", model_id);
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, Some(msg.clone()));
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Err(msg)
    }
}

/// Download Foundation-1 model files to the selected runtime models directory.
///
/// Uses streaming requests with byte-level progress (same approach as Gary/Carey).
/// Downloads Foundation_1.safetensors and model_config.json from RoyalCities/Foundation-1.
pub async fn download_foundation_model(
    model_id: String,
    python_exe: PathBuf,
    runtime_root: PathBuf,
    model_dir: PathBuf,
    manager: Arc<Mutex<ModelManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    std::fs::create_dir_all(&model_dir).map_err(|e| format!("Cannot create model dir: {}", e))?;

    let model_dir_str = model_dir.to_string_lossy().to_string();

    let script = format!(
        r#"
import sys, os, json, requests

repo_id = "RoyalCities/Foundation-1"
model_dir = r"{model_dir}"

files = [
    ("model_config.json", 0),
    ("Foundation_1.safetensors", 0),
]

def report(pct, msg):
    print(json.dumps({{"p": round(pct, 4), "m": msg}}), flush=True)

def fmt_size(b):
    if b < 1024: return str(b) + "B"
    if b < 1024**2: return f"{{b/1024:.0f}}KB"
    if b < 1024**3: return f"{{b/1024**2:.1f}}MB"
    return f"{{b/1024**3:.2f}}GB"

try:
    report(0.0, "Fetching file info...")

    from huggingface_hub import HfApi
    api = HfApi()
    info = api.repo_info(repo_id, files_metadata=True)

    # Build file list with real sizes
    size_map = {{}}
    for s in info.siblings:
        sz = s.size or (s.lfs.size if s.lfs else 0) or 0
        size_map[s.rfilename] = sz

    file_entries = [(f, size_map.get(f, 0)) for f, _ in files]
    total_bytes = sum(sz for _, sz in file_entries)
    completed_bytes = 0

    report(0.0, f"Downloading {{len(file_entries)}} files ({{fmt_size(total_bytes)}})")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {{}}
    if token:
        headers["Authorization"] = f"Bearer {{token}}"

    for i, (filename, file_size) in enumerate(file_entries):
        out_path = os.path.join(model_dir, filename)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        # Skip only a complete file. A previous interrupted transfer must be replaced.
        if file_size > 0 and os.path.exists(out_path) and os.path.getsize(out_path) == file_size:
            completed_bytes += file_size
            report(completed_bytes / max(total_bytes, 1), f"{{filename}} (cached)")
            continue

        # Small files: direct download
        if file_size < 5 * 1024 * 1024:
            report(completed_bytes / max(total_bytes, 1), f"{{filename}} ({{fmt_size(file_size)}})")
            url = f"https://huggingface.co/{{repo_id}}/resolve/main/{{filename}}"
            resp = requests.get(url, headers=headers, allow_redirects=True)
            resp.raise_for_status()
            if file_size > 0 and len(resp.content) != file_size:
                raise RuntimeError(
                    f"Incomplete download for {{filename}}: received {{len(resp.content)}} of {{file_size}} bytes"
                )
            with open(out_path, "wb") as f:
                f.write(resp.content)
            completed_bytes += file_size
            report(completed_bytes / max(total_bytes, 1), f"{{filename}} done")
            continue

        # Large files: stream with progress
        url = f"https://huggingface.co/{{repo_id}}/resolve/main/{{filename}}"
        resp = requests.get(url, headers=headers, stream=True, allow_redirects=True)
        resp.raise_for_status()

        received = 0
        last_pct = -1
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                received += len(chunk)
                current_total = completed_bytes + received
                pct = int(current_total * 100 / max(total_bytes, 1))
                if pct != last_pct:
                    report(current_total / max(total_bytes, 1), f"{{filename}} {{fmt_size(current_total)}}/{{fmt_size(total_bytes)}}")
                    last_pct = pct

        if file_size > 0 and received != file_size:
            raise RuntimeError(
                f"Incomplete download for {{filename}}: received {{received}} of {{file_size}} bytes"
            )

        completed_bytes += file_size
        report(completed_bytes / max(total_bytes, 1), f"{{filename}} done ({{i+1}}/{{len(file_entries)}})")

    report(1.0, "done")
    print(json.dumps({{"status": "done"}}), flush=True)

except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}), flush=True)
    sys.exit(1)
"#,
        model_dir = model_dir_str,
    );

    let mut cmd = tokio::process::Command::new(python_exe.to_str().unwrap());
    cmd.args(["-u", "-c", &script])
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    apply_runtime_env(&mut cmd, &runtime_root);
    if let Some(token) = crate::read_hf_token() {
        cmd.env("HF_TOKEN", &token);
    }
    hide_console_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start download: {}", e))?;

    // Read stdout for JSON progress
    let stdout = child.stdout.take();
    let model_id_clone = model_id.clone();
    let mgr_out = manager.clone();
    let handle_out = handle.clone();

    let stdout_task = tauri::async_runtime::spawn(async move {
        if let Some(stdout) = stdout {
            use tokio::io::{AsyncBufReadExt, BufReader};
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) {
                    if let Some(pct) = msg.get("p").and_then(|v| v.as_f64()) {
                        let label = msg
                            .get("m")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut mgr = mgr_out.lock().await;
                        mgr.set_download_progress(&model_id_clone, pct, &label);
                        drop(mgr);
                        emit_model_status(&mgr_out, &handle_out).await;
                    }
                }
            }
        }
    });

    // Drain stderr
    let stderr = child.stderr.take();
    let stderr_task = tauri::async_runtime::spawn(async move {
        if let Some(stderr) = stderr {
            use tokio::io::{AsyncReadExt, BufReader};
            let mut reader = BufReader::new(stderr);
            let mut buf = [0u8; 4096];
            while let Ok(n) = reader.read(&mut buf).await {
                if n == 0 {
                    break;
                }
            }
        }
    });

    let _ = stdout_task.await;
    let _ = stderr_task.await;

    let exit_status = child
        .wait()
        .await
        .map_err(|e| format!("Download process error: {}", e))?;

    if exit_status.success() {
        let required = ["model_config.json", "Foundation_1.safetensors"];
        let missing_files = required
            .iter()
            .filter(|relative| !regular_file_nonempty(&model_dir.join(relative)))
            .copied()
            .collect::<Vec<_>>();
        if !missing_files.is_empty() {
            let msg = format!(
                "Download finished but Foundation-1 is incomplete; missing: {}",
                missing_files.join(", ")
            );
            let mut mgr = manager.lock().await;
            mgr.set_download_done(&model_id, Some(msg.clone()));
            drop(mgr);
            emit_model_status(&manager, &handle).await;
            return Err(msg);
        }
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, None);
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Ok(())
    } else {
        let msg = format!("Download failed for {}", model_id);
        let mut mgr = manager.lock().await;
        mgr.set_download_done(&model_id, Some(msg.clone()));
        drop(mgr);
        emit_model_status(&manager, &handle).await;
        Err(msg)
    }
}

/// Emit model status update to the frontend
pub async fn emit_model_status(manager: &Arc<Mutex<ModelManager>>, handle: &tauri::AppHandle) {
    let mgr = manager.lock().await;
    emit_model_status_from(&mgr, handle);
}

/// The same events from a manager already locked, for callers that cannot
/// wait for the lock (a download's progress callback).
pub fn emit_model_status_from(mgr: &ModelManager, handle: &tauri::AppHandle) {
    let models = mgr.all_models();
    let progress = mgr.get_download_progress();

    use tauri::Emitter;
    let _ = handle.emit("models-updated", &models);
    let _ = handle.emit("download-progress", &progress);
}

#[cfg(test)]
mod tests {
    use super::{
        carey_component_path, carey_component_required_files, carey_download_source,
        friendly_hf_download_error, hf_repo_downloaded_size, known_hf_required_files, ModelManager,
        ModelStatus, MELODYFLOW_MODEL_ID, SA3_DECODER_LORA_MODEL_ID,
    };
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Parse a generated script with Python's own parser, so a broken
    /// format! (an indentation slip inside the raw string) fails here rather
    /// than as a download error. Skipped where no Python is on PATH.
    fn assert_python_parses(script: &str) {
        let Ok(mut child) = std::process::Command::new("python")
            .args(["-c", "import ast, sys; ast.parse(sys.stdin.read())"])
            .stdin(std::process::Stdio::piped())
            .spawn()
        else {
            return;
        };
        use std::io::Write;
        child.stdin.take().unwrap().write_all(script.as_bytes()).unwrap();
        assert!(child.wait().unwrap().success(), "generated Python does not parse");
    }

    #[test]
    fn repository_download_fetches_only_the_files_a_service_needs() {
        let base = super::repository_download_script("stabilityai/stable-audio-3-medium-base");
        let expected = serde_json::to_string(
            known_hf_required_files("stabilityai/stable-audio-3-medium-base").unwrap(),
        )
        .unwrap();
        assert!(base.contains(&format!("allow_patterns = {expected}")));
        assert!(!expected.contains("svd_bases.pt"));
        assert!(base.contains("allow_patterns=allow_patterns"));
        assert_python_parses(&base);

        // A repository with no known file list is still downloaded whole.
        let whole = super::repository_download_script("someone/unlisted-model");
        assert!(whole.contains("allow_patterns = None"));
        assert_python_parses(&whole);
    }

    #[test]
    fn explains_missing_public_gated_repo_permission() {
        let raw = r#"LocalEntryNotFoundError: An error happened while trying to locate the file
HfHubHTTPError: 403 Forbidden: Please enable access to public gated repositories in your
fine-grained token settings to view this repository."#;

        assert_eq!(
            friendly_hf_download_error(raw),
            "Hugging Face token permission denied. Open Token settings and enable \
             \"Read access to contents of all public gated repos you can access,\" then retry."
        );
    }

    #[test]
    fn explains_other_gated_repo_denials() {
        let raw = "GatedRepoError: 403 Forbidden: Cannot access gated repo";

        assert_eq!(
            friendly_hf_download_error(raw),
            "Hugging Face denied access to this gated model. Accept the model's access terms \
             and enable public gated-repository read access on the saved token, then retry."
        );
    }

    #[test]
    fn preserves_unclassified_download_errors() {
        let raw = "ConnectionError: connection timed out";

        assert_eq!(friendly_hf_download_error(raw), raw);
    }

    #[test]
    fn carey_catalog_includes_scrag_vae_as_optional_shared_component() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo_root = std::env::temp_dir().join(format!("gary-scrag-vae-catalog-{unique}"));
        let manager = ModelManager::new(repo_root);

        let scrag = manager
            .get_carey_models()
            .into_iter()
            .find(|model| model.id == "carey::scrag-vae")
            .expect("ScragVAE should be listed in the Carey model catalog");

        assert_eq!(scrag.display_name, "ScragVAE (alternate decoder)");
        assert_eq!(scrag.service, "carey");
        assert_eq!(scrag.size_category.as_deref(), Some("shared"));
        assert_eq!(scrag.status, ModelStatus::Available);
    }

    #[test]
    fn sa3_catalog_includes_decoder_squeak_fix() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo_root = std::env::temp_dir().join(format!("gary-sa3-decoder-{unique}"));
        let manager = ModelManager::new(repo_root);

        let decoder = manager
            .get_sa3_models()
            .into_iter()
            .find(|model| model.id == SA3_DECODER_LORA_MODEL_ID)
            .expect("decoder squeak fix should be listed in the SA3 catalog");

        assert_eq!(decoder.display_name, "SAME-L decoder squeak fix");
        assert_eq!(decoder.service, "sa3");
        assert_eq!(decoder.size_category.as_deref(), Some("decoder"));
        assert_eq!(decoder.status, ModelStatus::Available);
        assert_eq!(
            known_hf_required_files(SA3_DECODER_LORA_MODEL_ID).unwrap(),
            &["squeakfix_v3.safetensors"]
        );
    }

    #[test]
    fn sa3_decoder_status_requires_its_safetensors_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo_root = std::env::temp_dir().join(format!("gary-sa3-decoder-status-{unique}"));
        let snapshot = repo_root
            .join("models")
            .join("huggingface")
            .join("hub")
            .join("models--thepatch--same-l-decoder-lora")
            .join("snapshots")
            .join("test-revision");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("README.md"), b"not enough").unwrap();

        let manager = ModelManager::new(repo_root.clone());
        let status = || {
            manager
                .get_sa3_models()
                .into_iter()
                .find(|model| model.id == SA3_DECODER_LORA_MODEL_ID)
                .unwrap()
                .status
        };
        assert_eq!(status(), ModelStatus::Available);

        std::fs::write(snapshot.join("squeakfix_v3.safetensors"), b"adapter").unwrap();
        assert_eq!(status(), ModelStatus::Downloaded);
        std::fs::remove_dir_all(repo_root).unwrap();
    }

    #[test]
    fn carey_component_paths_are_catalog_owned() {
        let root = Path::new("D:\\gary4local-data\\services\\carey\\checkpoints");
        assert_eq!(
            carey_component_path(root, "carey::acestep-v15-base").unwrap(),
            root.join("acestep-v15-base")
        );
        assert!(carey_component_path(root, "carey::..\\outside").is_err());
        assert!(carey_component_path(root, "stabilityai/stable-audio-3-medium").is_err());
    }

    #[test]
    fn carey_4b_captioner_uses_its_sharded_repository() {
        let (repo, filter, _) = carey_download_source("acestep-5Hz-lm-4B").unwrap();
        assert_eq!(repo, "ACE-Step/acestep-5Hz-lm-4B");
        assert!(filter.is_empty());

        let required = carey_component_required_files("acestep-5Hz-lm-4B").unwrap();
        assert!(required.contains(&"acestep-5Hz-lm-4B/model.safetensors.index.json"));
        assert!(required.contains(&"acestep-5Hz-lm-4B/model-00001-of-00002.safetensors"));
        assert!(required.contains(&"acestep-5Hz-lm-4B/model-00002-of-00002.safetensors"));
        assert!(!required.contains(&"acestep-5Hz-lm-4B/model.safetensors"));
    }

    #[test]
    fn carey_status_does_not_trust_a_stale_download_cache() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary4local-carey-model-status-{}-{unique}",
            std::process::id()
        ));
        let mut manager = ModelManager::new(root);
        manager.set_download_started("carey::acestep-5Hz-lm-4B");
        manager.set_download_done("carey::acestep-5Hz-lm-4B", None);

        let model = manager
            .get_carey_models()
            .into_iter()
            .find(|model| model.id == "carey::acestep-5Hz-lm-4B")
            .unwrap();
        assert_eq!(model.status, ModelStatus::Available);
    }

    #[test]
    fn all_xl_dits_require_their_four_weight_shards() {
        for component in [
            "acestep-v15-xl-base",
            "acestep-v15-xl-sft",
            "acestep-v15-xl-turbo",
        ] {
            let required = carey_component_required_files(component).unwrap();
            let index = format!("{component}/model.safetensors.index.json");
            assert!(required.contains(&index.as_str()));
            for shard in 1..=4 {
                let filename = format!("{component}/model-{shard:05}-of-00004.safetensors");
                assert!(required.contains(&filename.as_str()));
            }
            let silence_latent = format!("{component}/silence_latent.pt");
            assert!(required.contains(&silence_latent.as_str()));
            let unsharded = format!("{component}/model.safetensors");
            assert!(!required.contains(&unsharded.as_str()));
        }
    }

    #[test]
    fn regular_dits_require_silence_latent() {
        for component in ["acestep-v15-base", "acestep-v15-sft", "acestep-v15-turbo"] {
            let required = carey_component_required_files(component).unwrap();
            let silence_latent = format!("{component}/silence_latent.pt");
            assert!(required.contains(&silence_latent.as_str()));
        }
    }

    #[test]
    fn shared_embedding_requires_weights_and_tokenizer() {
        let required = carey_component_required_files("Qwen3-Embedding-0.6B").unwrap();
        assert!(required.contains(&"Qwen3-Embedding-0.6B/model.safetensors"));
        assert!(required.contains(&"Qwen3-Embedding-0.6B/tokenizer.json"));
        assert!(required.contains(&"Qwen3-Embedding-0.6B/tokenizer_config.json"));
    }

    #[test]
    fn hf_and_foundation_statuses_do_not_trust_stale_success() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary4local-model-status-{}-{unique}",
            std::process::id()
        ));
        let mut manager = ModelManager::new(root);
        for model_id in [
            "thepatch/vanya_ai_dnb_0.1",
            MELODYFLOW_MODEL_ID,
            "stabilityai/stable-audio-open-small",
            "stabilityai/stable-audio-3-medium",
            "foundation::foundation-1",
        ] {
            manager.set_download_started(model_id);
            manager.set_download_done(model_id, None);
        }

        assert!(manager
            .get_gary_models()
            .iter()
            .all(|model| model.status == ModelStatus::Available));
        assert_eq!(
            manager.get_melodyflow_models()[0].status,
            ModelStatus::Available
        );
        assert_eq!(manager.get_jerry_models()[0].status, ModelStatus::Available);
        assert!(manager
            .get_sa3_models()
            .iter()
            .all(|model| model.status == ModelStatus::Available));
        assert_eq!(
            manager.get_foundation_models()[0].status,
            ModelStatus::Available
        );

        assert_eq!(
            known_hf_required_files("thepatch/vanya_ai_dnb_0.1").unwrap(),
            &["state_dict.bin", "compression_state_dict.bin"]
        );
        assert_eq!(
            known_hf_required_files(MELODYFLOW_MODEL_ID).unwrap(),
            &["state_dict.bin", "compression_state_dict.bin"]
        );
    }

    #[test]
    fn jerry_finetune_status_rejects_empty_checkpoint_files() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gary4local-jerry-finetune-status-{}-{unique}",
            std::process::id()
        ));
        let manager = ModelManager::new(root);
        let checkpoint = manager
            .hf_hub_cache_dir()
            .join("models--thepatch--jerry-test")
            .join("snapshots")
            .join("test-revision")
            .join("jerry-test.ckpt");
        std::fs::create_dir_all(checkpoint.parent().unwrap()).unwrap();
        std::fs::write(&checkpoint, []).unwrap();

        assert!(!manager.is_finetune_file_cached("thepatch/jerry-test", "jerry-test.ckpt"));

        std::fs::write(&checkpoint, b"checkpoint").unwrap();
        assert!(manager.is_finetune_file_cached("thepatch/jerry-test", "jerry-test.ckpt"));

        let _ = std::fs::remove_dir_all(manager.hf_hub_cache_dir());
    }

    #[test]
    fn hugging_face_size_uses_stored_blobs_without_counting_snapshot_links() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let hub = std::env::temp_dir().join(format!("gary-model-size-hf-{unique}"));
        let repo = hub.join("models--example--model");
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots").join("revision")).unwrap();
        std::fs::write(repo.join("blobs").join("weights"), vec![0; 7]).unwrap();
        std::fs::write(
            repo.join("snapshots").join("revision").join("weights"),
            vec![0; 13],
        )
        .unwrap();

        assert_eq!(hf_repo_downloaded_size(&hub, "example/model"), Some(7));
        let _ = std::fs::remove_dir_all(hub);
    }

    #[test]
    fn carey_catalog_reports_the_downloaded_component_folder_size() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo_root = std::env::temp_dir().join(format!("gary-model-size-carey-{unique}"));
        let model_dir = repo_root
            .join("services")
            .join("carey")
            .join("checkpoints")
            .join("acestep-v15-base");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("config.json"), vec![0; 3]).unwrap();
        std::fs::write(model_dir.join("model.safetensors"), vec![0; 5]).unwrap();

        let manager = ModelManager::new(repo_root.clone());
        let model = manager
            .get_carey_models()
            .into_iter()
            .find(|model| model.id == "carey::acestep-v15-base")
            .unwrap();

        assert_eq!(model.status, ModelStatus::Downloaded);
        assert_eq!(model.downloaded_bytes, Some(8));
        let _ = std::fs::remove_dir_all(repo_root);
    }
}
