//! Yuey's optional second audio tokenizer, WannabeTokenizer V3 by
//! ManyOtherFunctions. We don't host its weights: this downloads the author's
//! own checkpoint and yuey's converter turns it into the GGUF yue2-server
//! reads, on this machine.

use crate::model_manager::{self, ModelManager};
use crate::{native_models, native_runtime, storage, ManagerState, ModelState};
use gary4local_core::model_catalog::PinnedHfFile;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tauri::AppHandle;
use tokio::sync::Mutex;

/// yue2-server's names for the two.
pub const DEFAULT: &str = "mothersuperior-v9";
pub const WANNABE: &str = "wannabe-v3";

/// Its entry in yuey's model list, and the file the converter writes.
pub const MODEL_ID: &str = "yuey::wannabe-v3";
pub const MODEL_FILE: &str = "yue2-wannabe-tokenizer-v3-0.4B-v1.0-F16.gguf";

const CONVERTER: &str = "yue2-tokenizer-convert.exe";
/// Holds the download until it is converted. A subfolder, so nothing in it is
/// mistaken for one of yuey's models.
const SOURCE_FOLDER: &str = "wannabe-v3-source";

fn checkpoint() -> PinnedHfFile {
    PinnedHfFile {
        repo: "ManyOtherFunctions/Yue2-WannabeTokenizer".into(),
        revision: "2d1d4a0438be236479ecd380c52949270bca0249".into(),
        filename: "WannabeTokenizerV3.safetensors".into(),
        sha256: "a0b758a0e14398f6aa73f54e66656bc02fc49cdf3aebfccd07ea0217f9b878ca".into(),
        bytes: 1_698_038_056,
    }
}

/// What to launch yuey with: the chosen tokenizer, unless its file is gone.
/// yue2-server would refuse every continuation without it.
pub fn launch_name(chosen: &str, yuey_dir: &Path) -> &'static str {
    let present = std::fs::metadata(yuey_dir.join(MODEL_FILE)).is_ok_and(|meta| meta.is_file() && meta.len() > 0);
    if chosen == WANNABE && present { WANNABE } else { DEFAULT }
}

struct Converter {
    path: PathBuf,
    runtime_path: Option<std::ffi::OsString>,
}

async fn converter(manager: &ManagerState, root: &Path) -> Result<Converter, String> {
    let services = manager.lock().await;
    let installed = services
        .native_service("yuey")
        .and_then(|(def, dir)| native_runtime::installed("yuey", &dir, &def.executable))
        .ok_or("Install yuey's runtime first. It converts this tokenizer after the download.")?;
    let path = installed.executable(CONVERTER);
    if !path.is_file() {
        return Err("Update yuey's runtime to add this tokenizer.".into());
    }
    Ok(Converter { path, runtime_path: native_runtime::path_with_runtimes(root, &installed.runtimes) })
}

async fn convert(converter: &Converter, checkpoint: &Path, yuey_dir: &Path) -> Result<(), String> {
    let mut command = tokio::process::Command::new(&converter.path);
    command
        .arg("--checkpoint")
        .arg(checkpoint)
        .arg("--output-dir")
        .arg(yuey_dir)
        .kill_on_drop(true);
    if let Some(path) = &converter.runtime_path {
        command.env("PATH", path);
    }
    crate::hide_console_window(&mut command);
    let output = command.output().await.map_err(|error| format!("Cannot run {CONVERTER}: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let message = stderr.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("the converter failed");
        return Err(message.trim().trim_start_matches("yue2-tokenizer-convert:").trim().to_string());
    }
    if launch_name(WANNABE, yuey_dir) != WANNABE {
        return Err(format!("the converter did not write {MODEL_FILE}"));
    }
    Ok(())
}

/// Download, convert, and delete the download. A failed conversion keeps it,
/// so trying again doesn't fetch 1.7 GB twice.
async fn fetch(
    converter: Converter,
    yuey_dir: PathBuf,
    models: &Arc<Mutex<ModelManager>>,
    handle: &AppHandle,
) -> Result<(), String> {
    let source = yuey_dir.join(SOURCE_FOLDER);
    std::fs::create_dir_all(&source).map_err(|error| format!("Cannot prepare model storage: {error}"))?;
    let file = checkpoint();
    let downloaded = source.join(&file.filename);
    native_models::fetch_pinned_sets(MODEL_ID, vec![(source, vec![file])], models, handle).await?;
    models.lock().await.set_download_progress(MODEL_ID, 1.0, "Converting for yuey...");
    model_manager::emit_model_status(models, handle).await;
    convert(&converter, &downloaded, &yuey_dir).await?;
    remove_source(&yuey_dir)?;
    Ok(())
}

/// Delete what is left of a download, returning its size.
pub fn remove_source(yuey_dir: &Path) -> Result<u64, String> {
    let source = yuey_dir.join(SOURCE_FOLDER);
    let bytes = crate::path_size(&source);
    Ok(if crate::remove_managed_path(&source, yuey_dir)? { bytes } else { 0 })
}

pub async fn download(manager: &ManagerState, models: &ModelState, handle: AppHandle) -> Result<(), String> {
    let root = models.lock().await.runtime_root();
    let converter = converter(manager, &root).await?;
    let yuey_dir = {
        let mut models = models.lock().await;
        storage::ensure_mutations_allowed(&root)?;
        if models.is_downloading(MODEL_ID) {
            return Err("This model is already downloading.".into());
        }
        models.set_download_started(MODEL_ID);
        models.yuey_models_dir()
    };
    model_manager::emit_model_status(models, &handle).await;
    let models = models.clone();
    tauri::async_runtime::spawn(async move {
        let result = fetch(converter, yuey_dir, &models, &handle).await;
        let _ = native_models::finish_download(MODEL_ID, result, &models, &handle).await;
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("gary4local-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_checkpoint_is_a_valid_pin() {
        checkpoint().validate().unwrap();
    }

    #[test]
    fn yuey_launches_with_the_choice_only_while_its_file_is_there() {
        let dir = folder("tokenizer-choice");
        assert_eq!(launch_name(WANNABE, &dir), DEFAULT);
        std::fs::write(dir.join(MODEL_FILE), b"").unwrap();
        assert_eq!(launch_name(WANNABE, &dir), DEFAULT);
        std::fs::write(dir.join(MODEL_FILE), b"gguf").unwrap();
        assert_eq!(launch_name(WANNABE, &dir), WANNABE);
        assert_eq!(launch_name(DEFAULT, &dir), DEFAULT);
        assert_eq!(launch_name("anything else", &dir), DEFAULT);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn removing_the_source_leaves_yueys_models_alone() {
        let dir = folder("tokenizer-source");
        assert_eq!(remove_source(&dir).unwrap(), 0);
        std::fs::create_dir_all(dir.join(SOURCE_FOLDER)).unwrap();
        std::fs::write(dir.join(SOURCE_FOLDER).join("partial"), b"1234").unwrap();
        std::fs::write(dir.join(MODEL_FILE), b"gguf").unwrap();
        assert_eq!(remove_source(&dir).unwrap(), 4);
        assert!(!dir.join(SOURCE_FOLDER).exists());
        assert!(dir.join(MODEL_FILE).is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Downloads the real 1.7 GB checkpoint and converts it with a real build:
    /// set YUEY_TOKENIZER_CONVERTER to its yue2-tokenizer-convert, then
    /// `cargo test -- --ignored downloads_and_converts_the_real_checkpoint`
    #[tokio::test]
    #[ignore]
    async fn downloads_and_converts_the_real_checkpoint() {
        let dir = folder("tokenizer-convert");
        let converter = Converter { path: std::env::var_os("YUEY_TOKENIZER_CONVERTER").unwrap().into(), runtime_path: None };
        let source = dir.join(SOURCE_FOLDER);
        std::fs::create_dir_all(&source).unwrap();
        let file = checkpoint();
        let downloaded = source.join(&file.filename);
        native_models::transfer_pinned_files(&[file], &source, Default::default(), &mut |_, _| {}).await.unwrap();
        convert(&converter, &downloaded, &dir).await.unwrap();
        assert_eq!(launch_name(WANNABE, &dir), WANNABE);
        assert_eq!(remove_source(&dir).unwrap(), checkpoint().bytes);
        let refused = convert(&converter, &dir.join(MODEL_FILE), &dir).await.unwrap_err();
        assert!(!refused.starts_with("yue2-tokenizer-convert"), "{refused}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
