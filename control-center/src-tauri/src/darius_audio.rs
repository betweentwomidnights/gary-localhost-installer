//! What darius needs to turn a recording into notes for MRT2: yuey's runtime,
//! for its transcriber, and the one yuey model it loads. yuey isn't set up or run.

use crate::{acemusic_audio, model_manager, storage, ManagerState, ModelState};
use gary4local_core::model_catalog::{self, PinnedHfFile};
use serde::Serialize;
use std::path::Path;

/// The Models entry these are downloaded and removed under. It isn't in darius's
/// catalog, because its file belongs in yuey's folder.
pub const COMPONENT: &str = "darius-native::audio::F16";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// darius looks for the tools on each request, so this needs no restart.
    ready: bool,
    /// yuey's runtime is there; `download_bytes` leaves it out when it isn't.
    runtime_installed: bool,
    download_bytes: u64,
}

fn missing(yuey_dir: &Path) -> Vec<PinnedHfFile> {
    acemusic_audio::missing(model_catalog::darius_yuey_files(), yuey_dir)
}

pub fn model_present(yuey_dir: &Path) -> bool {
    missing(yuey_dir).is_empty()
}

/// The file to remove with darius's audio tools, unless yuey or ACE Music uses it too.
pub fn removable_files(yuey_dir: &Path) -> Result<Vec<String>, String> {
    let ours: Vec<String> = model_catalog::darius_yuey_files().into_iter().map(|file| file.filename.clone()).collect();
    if !ours.iter().any(|file| yuey_dir.join(file).is_file()) {
        return Ok(Vec::new());
    }
    if acemusic_audio::removable_yuey_files(yuey_dir).is_empty() {
        return Err("yuey uses this model too. Remove yuey's shared components instead.".into());
    }
    if acemusic_audio::yuey_files_present(yuey_dir) {
        return Err("ACE Music uses this model too. Remove its audio tools instead.".into());
    }
    Ok(ours)
}

#[tauri::command]
pub async fn get_darius_audio_status(
    svc_mgr: tauri::State<'_, ManagerState>,
    model_mgr: tauri::State<'_, ModelState>,
) -> Result<Status, String> {
    let runtime_installed = svc_mgr.lock().await.yuey_has_audio_tools();
    let missing = missing(&model_mgr.lock().await.yuey_models_dir());
    Ok(Status {
        ready: runtime_installed && missing.is_empty(),
        runtime_installed,
        download_bytes: missing.iter().map(|file| file.bytes).sum(),
    })
}

#[tauri::command]
pub async fn install_darius_audio_tools(app_handle: tauri::AppHandle) -> Result<(), String> {
    install(app_handle).await
}

pub async fn install(handle: tauri::AppHandle) -> Result<(), String> {
    acemusic_audio::install_borrowed(handle, COMPONENT, "darius", |_, yuey_dir| {
        Ok(vec![(yuey_dir.to_path_buf(), missing(yuey_dir))])
    })
    .await
}

/// Remove the model, leaving yuey's runtime for its own card to remove.
pub async fn remove(model_mgr: &ModelState, handle: &tauri::AppHandle) -> Result<u64, String> {
    let mut models = model_mgr.lock().await;
    if storage::storage_info(&models.runtime_root()).pending_restart {
        return Err("Restart to use your chosen storage before removing the audio tools.".into());
    }
    if [COMPONENT, acemusic_audio::COMPONENT, model_manager::YUEY_SHARED_MODEL_ID].iter().any(|id| models.is_downloading(id)) {
        return Err("Wait for this model download to finish first.".into());
    }
    let yuey_dir = models.yuey_models_dir();
    let mut removed = 0;
    for file in removable_files(&yuey_dir)? {
        let dest = yuey_dir.join(file);
        for path in [&dest, &crate::native_runtime::partial_path(&dest)] {
            let bytes = crate::path_size(path);
            if crate::remove_managed_path(path, &yuey_dir)? {
                removed += bytes;
            }
        }
    }
    models.forget_model_status(COMPONENT);
    drop(models);
    model_manager::emit_model_status(model_mgr, handle).await;
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transcription_model_is_only_removed_when_nothing_else_uses_it() {
        let yuey = std::env::temp_dir().join(format!("gary-darius-audio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&yuey);
        std::fs::create_dir_all(&yuey).unwrap();
        let model = model_catalog::darius_yuey_files();
        assert_eq!(model.len(), 1);
        assert_eq!(model[0].filename, model_catalog::YUEY_TRANSCRIPTION_MODEL);
        assert!(!model_present(&yuey));
        assert!(removable_files(&yuey).unwrap().is_empty());

        std::fs::write(yuey.join(&model[0].filename), b"weights").unwrap();
        assert!(model_present(&yuey));
        assert_eq!(removable_files(&yuey).unwrap(), [model[0].filename.clone()]);

        for file in model_catalog::acemusic_yuey_files() {
            std::fs::write(yuey.join(&file.filename), b"weights").unwrap();
        }
        assert!(removable_files(&yuey).unwrap_err().contains("ACE Music"));
        for file in model_manager::yuey_files(model_manager::YUEY_SHARED_MODEL_ID).unwrap() {
            std::fs::write(yuey.join(file), b"weights").unwrap();
        }
        assert!(removable_files(&yuey).unwrap_err().contains("yuey uses"));
        std::fs::remove_dir_all(&yuey).unwrap();
    }
}
