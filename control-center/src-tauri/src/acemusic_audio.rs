//! What ACE Music needs to work from a recording. The transcriber and the VAE
//! encoder belong to yuey, so this installs yuey's runtime and only those two
//! weights, with ACE Music's own encoders, without setting yuey itself up.

use crate::{model_manager, native_models, storage, ManagerState, ModelState};
use gary4local_core::model_catalog::{self, PinnedHfFile};
use serde::Serialize;
use std::path::{Path, PathBuf};
use tauri::{Emitter, Manager};

/// The catalog entry for ACE Music's encoders. It stands for the whole install:
/// progress, failures and removal are all reported under it.
pub const COMPONENT: &str = model_catalog::ACEMUSIC_AUDIO_COMPONENT;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// Remix a recording, or continue its transcribed score.
    score_ready: bool,
    /// Continue the recording itself.
    audio_ready: bool,
    /// yuey's runtime is there; `download_bytes` leaves it out when it isn't.
    runtime_installed: bool,
    download_bytes: u64,
    /// ACE Music is running without tools that have been added since.
    restart_needed: bool,
}

pub(crate) fn missing<'a>(files: impl IntoIterator<Item = &'a PinnedHfFile>, dir: &Path) -> Vec<PinnedHfFile> {
    // The launch arguments look for the same thing: a nonempty regular file.
    files
        .into_iter()
        .filter(|file| {
            !std::fs::metadata(dir.join(&file.filename)).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
        })
        .cloned()
        .collect()
}

pub fn yuey_files_present(yuey_dir: &Path) -> bool {
    missing(model_catalog::acemusic_yuey_files(), yuey_dir).is_empty()
}

/// The yuey weights to remove with the audio tools: none once yuey has a tier
/// or all its shared components, because then they are yuey's.
pub fn removable_yuey_files(yuey_dir: &Path) -> Vec<String> {
    let shared = model_manager::yuey_files(model_manager::YUEY_SHARED_MODEL_ID).unwrap_or_default();
    if !model_manager::yuey_installed_tiers(yuey_dir).is_empty()
        || shared.iter().all(|file| yuey_dir.join(file).is_file())
    {
        return Vec::new();
    }
    model_catalog::acemusic_yuey_files().into_iter().map(|file| file.filename.clone()).collect()
}

fn encoders() -> &'static [PinnedHfFile] {
    model_catalog::companion_files(gary4local_core::service::Service::Acemusic)
}

#[tauri::command]
pub async fn get_acemusic_audio_status(
    svc_mgr: tauri::State<'_, ManagerState>,
    model_mgr: tauri::State<'_, ModelState>,
) -> Result<Status, String> {
    let (args, restart_needed, runtime_installed) = {
        let services = svc_mgr.lock().await;
        let (args, stale) = services.acemusic_audio();
        (args, stale, services.yuey_has_audio_tools())
    };
    let (root, yuey_dir) = {
        let models = model_mgr.lock().await;
        (models.runtime_root(), models.yuey_models_dir())
    };
    let ace_dir = native_models::acemusic_catalog().models_dir(&root);
    let has = |flag: &str| args.iter().any(|arg| arg == flag);
    Ok(Status {
        score_ready: has("--transcriber"),
        audio_ready: has("--semantic-model"),
        runtime_installed,
        download_bytes: missing(model_catalog::acemusic_yuey_files(), &yuey_dir)
            .iter()
            .chain(&missing(encoders(), &ace_dir))
            .map(|file| file.bytes)
            .sum(),
        restart_needed,
    })
}

#[tauri::command]
pub async fn install_acemusic_audio_tools(app_handle: tauri::AppHandle) -> Result<(), String> {
    install(app_handle).await
}

/// Fetch whatever is missing in the background. ACE Music keeps running: the
/// panel offers the restart it needs, rather than this ending a generation.
pub async fn install(handle: tauri::AppHandle) -> Result<(), String> {
    install_borrowed(handle, COMPONENT, "acemusic", |root, yuey_dir| {
        let ace_dir = native_models::acemusic_catalog().checked_models_dir(root)?;
        Ok(vec![
            (yuey_dir.to_path_buf(), missing(model_catalog::acemusic_yuey_files(), yuey_dir)),
            (ace_dir.clone(), missing(encoders(), &ace_dir)),
        ])
    })
    .await
}

/// Files to fetch into each folder, given the runtime root and yuey's models folder.
type MissingFiles = fn(&Path, &Path) -> Result<Vec<(PathBuf, Vec<PinnedHfFile>)>, String>;

/// Install yuey's runtime if it isn't there, then `files`, for a service that
/// borrows yuey's tools. All of it is reported as the download `component`.
pub(crate) async fn install_borrowed(
    handle: tauri::AppHandle,
    component: &'static str,
    service_id: &'static str,
    files: MissingFiles,
) -> Result<(), String> {
    let manager = handle.state::<ManagerState>().inner().clone();
    let model_mgr = handle.state::<ModelState>().inner().clone();
    let build = {
        let mut services = manager.lock().await;
        let mut models = model_mgr.lock().await;
        let root = models.runtime_root();
        storage::ensure_mutations_allowed(&root)?;
        if storage::storage_info(&root).pending_restart {
            return Err("Restart to use your chosen storage before adding the audio tools.".into());
        }
        // ACE Music and darius borrow the same transcriber, so one at a time.
        if models.is_downloading(COMPONENT) || models.is_downloading(crate::darius_audio::COMPONENT) {
            return Err("The audio tools are already downloading.".into());
        }
        if models.is_downloading(model_manager::YUEY_SHARED_MODEL_ID) {
            return Err("Wait for yuey's shared components to finish downloading first.".into());
        }
        let build = if services.yuey_has_audio_tools() {
            None
        } else {
            follow_backend(service_id)?;
            let info = services.get_build_info("yuey")?;
            services.set_build_started("yuey", info.total_steps());
            Some(info)
        };
        models.set_download_started(component);
        if build.is_some() {
            models.set_download_progress(component, 0.0, "Installing yuey's runtime...");
        }
        build
    };
    model_manager::emit_model_status(&model_mgr, &handle).await;

    tauri::async_runtime::spawn(async move {
        let result = async {
            if let Some(info) = build {
                let result = crate::run_build(info, manager.clone(), handle.clone()).await;
                let mut services = manager.lock().await;
                services.set_build_done("yuey", result.clone().err());
                let _ = handle.emit("services-updated", services.get_service_info());
                result.map_err(|error| format!("yuey's runtime did not install: {error}"))?;
            }
            let (root, yuey_dir) = {
                let models = model_mgr.lock().await;
                (models.runtime_root(), models.yuey_models_dir())
            };
            native_models::fetch_pinned_sets(component, files(&root, &yuey_dir)?, &model_mgr, &handle).await
        }
        .await;
        let _ = native_models::finish_download(component, result, &model_mgr, &handle).await;
        let _ = handle.emit("services-updated", manager.lock().await.get_service_info());
    });
    Ok(())
}

/// Install yuey's runtime for the backend picked for `service_id`, unless one was
/// picked for yuey. Someone who chose Vulkan shouldn't get the CUDA download.
fn follow_backend(service_id: &str) -> Result<(), String> {
    let mut settings = crate::read_app_settings();
    if let Some(backend) = settings.native_backends.get(service_id).cloned() {
        if !settings.native_backends.contains_key("yuey") {
            settings.native_backends.insert("yuey".into(), backend);
            crate::save_app_settings_file(&settings)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_borrowed_yuey_weights_are_fetched_named_and_removed() {
        let dir = std::env::temp_dir().join(format!("gary-ace-audio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let yuey = model_manager::yuey_models_dir_in(&dir);
        std::fs::create_dir_all(&yuey).unwrap();
        let borrowed = model_catalog::acemusic_yuey_files();
        assert_eq!(borrowed.len(), 2);
        assert_eq!(encoders().len(), 2);
        assert_eq!(missing(borrowed.clone(), &yuey).len(), 2);
        assert!(crate::yuey_missing_models(&dir).unwrap().starts_with("needs its models"));

        std::fs::write(yuey.join(&borrowed[0].filename), b"weights").unwrap();
        assert_eq!(missing(borrowed.clone(), &yuey).len(), 1);
        std::fs::write(yuey.join(&borrowed[1].filename), b"weights").unwrap();
        assert!(yuey_files_present(&yuey));
        assert!(crate::yuey_missing_models(&dir).unwrap().contains("ACE Music"));
        assert_eq!(removable_yuey_files(&yuey).len(), 2);

        // Once yuey is set up, they are its own.
        for file in model_manager::yuey_files(model_manager::YUEY_SHARED_MODEL_ID).unwrap() {
            std::fs::write(yuey.join(file), b"weights").unwrap();
        }
        assert!(removable_yuey_files(&yuey).is_empty());
        assert_eq!(crate::yuey_missing_models(&dir).unwrap(), "needs a generation tier");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
