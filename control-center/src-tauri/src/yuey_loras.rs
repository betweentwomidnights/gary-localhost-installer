//! Yuey's LoRA list: styles trained here and YuE2 adapters imported from
//! elsewhere. yue2-lora-convert writes an import straight into Yuey's model
//! folder, where `/loras` lists it, so this module only keeps what it needs
//! to convert one again: the source files, each part's strength, the dice
//! prompts and the converter that made it.
use crate::{native_runtime, ManagerState};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
};
use tauri::{AppHandle, Emitter, State};

const WORKLOAD: &str = "lora-import";
const CONVERTER: &str = "yue2-lora-convert.exe";
const IMPORTED: &str = "yue2-imported-style-v1";
const TRAINED: &str = "yue2-trained-style-v1";
static EDITS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// One adapter file the converter reads. `expert` is "ar" (semantic), "nar"
/// (acoustic) or "any" (one file covering both).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Source {
    pub expert: String,
    pub path: String,
    #[serde(default)]
    pub config: Option<String>,
    pub strength: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Import {
    pub id: String,
    pub name: String,
    pub sources: Vec<Source>,
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default)]
    pub instrumental: bool,
    #[serde(default)]
    pub converter_sha256: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    /// A Yuey GGUF installed as it is, not converted: its one source is that
    /// file (part "gguf"), and its strengths are baked in.
    #[serde(default)]
    pub copied: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Style {
    /// The name `/loras` lists and a request's `render_loras` sends.
    pub id: String,
    pub name: String,
    /// "imported" or "trained".
    pub kind: &'static str,
    pub adapter: Option<String>,
    pub prompts: usize,
    /// The dice prompts themselves, to edit.
    pub prompt_list: Vec<String>,
    pub instrumental: bool,
    /// Trained on the instrumental companion, so it renders only
    /// instrumental requests.
    pub requires_companion: bool,
    pub import: Option<Import>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoraState {
    pub styles: Vec<Style>,
    pub adapters_dir: String,
    /// The installed runtime's converter, so an import an older one made can
    /// be offered for preparing again. None when the runtime has none.
    pub converter_sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportRequest {
    pub name: String,
    pub sources: Vec<Source>,
    #[serde(default)]
    pub prompts: Vec<String>,
    #[serde(default)]
    pub instrumental: bool,
}

/// A GGUF Yuey already trained or converted, to install as it is.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallRequest {
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub prompts: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Change {
    /// New strengths by expert ("ar", "nar" or "any").
    Strengths { values: BTreeMap<String, f64> },
    Prompts { prompts: Vec<String> },
    Remove,
}

fn registry_path(root: &Path) -> Result<PathBuf, String> {
    Ok(gary4local_core::lora_library::checked_dir(root, &["yuey", "loras"])?.join("imports.json"))
}

fn read_registry(root: &Path) -> Result<BTreeMap<String, Import>, String> {
    let path = registry_path(root)?;
    match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|error| format!("Cannot read {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(error) => Err(format!("Cannot read {}: {error}", path.display())),
    }
}

fn save_registry(root: &Path, entries: &BTreeMap<String, Import>) -> Result<(), String> {
    let path = registry_path(root)?;
    let staged = path.with_extension("json.partial");
    let text = serde_json::to_vec_pretty(entries).map_err(|error| error.to_string())?;
    fs::write(&staged, text).map_err(|error| format!("Cannot save {}: {error}", staged.display()))?;
    fs::rename(&staged, &path).map_err(|error| format!("Cannot save {}: {error}", path.display()))
}

/// The name yue2-server lists for an adapter file: the file name without
/// `-<ENCODING>-LoRA.gguf` and without a trailing `-v...` revision.
fn adapter_name(file_name: &str) -> Option<String> {
    let stem = file_name.strip_suffix("-LoRA.gguf")?;
    let stem = match stem.rsplit_once('-') {
        Some((head, encoding))
            if !encoding.is_empty()
                && encoding
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') =>
        {
            head
        }
        _ => stem,
    };
    let stem = match stem.rsplit_once('-') {
        Some((head, revision)) if revision.starts_with('v') => head,
        _ => stem,
    };
    (!stem.is_empty()).then(|| stem.to_string())
}

/// What an import's id must be: what Yuey lists the adapter by, and a name
/// the converter accepts.
fn import_id(name: &str) -> Result<String, String> {
    let id = gary4local_core::training::sanitize_lora_name(name)
        .ok_or("Use letters, digits, - and _ for the LoRA name.")?;
    if id.len() > 64 {
        return Err("Use a LoRA name up to 64 characters long.".into());
    }
    if id.starts_with("yue2-") {
        return Err("Names starting with yue2- are reserved for Yuey's own adapters.".into());
    }
    if id
        .rsplit_once('-')
        .is_some_and(|(_, last)| last.starts_with('v'))
    {
        return Err(
            "Yuey reads a last part starting with v as a version, so it would list this LoRA under another name. Rename it, for example keygen_v2 instead of keygen-v2.".into(),
        );
    }
    Ok(id)
}

fn validate(request: &ImportRequest) -> Result<(), String> {
    let experts: Vec<&str> = request.sources.iter().map(|s| s.expert.as_str()).collect();
    let pair = experts.iter().all(|e| matches!(*e, "ar" | "nar"));
    let single = experts == ["any"];
    if experts.is_empty() || !(pair || single) || experts.windows(2).any(|w| w[0] == w[1]) {
        return Err("Choose the semantic and/or acoustic adapter, or one file covering both.".into());
    }
    for source in &request.sources {
        let path = Path::new(source.path.trim());
        if !path.is_file() {
            return Err(format!("Cannot find {}", path.display()));
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            return Err("Choose PEFT-style .safetensors adapters.".into());
        }
        if let Some(config) = source.config.as_deref().filter(|c| !c.trim().is_empty()) {
            if !Path::new(config.trim()).is_file() {
                return Err(format!("Cannot find {config}"));
            }
        }
        if !(source.strength > 0.0 && source.strength <= 4.0) {
            return Err("Use a strength above 0 and up to 4.".into());
        }
    }
    Ok(())
}

fn clean_prompts(prompts: &[String]) -> Vec<String> {
    prompts
        .iter()
        .map(|prompt| prompt.trim().to_string())
        .filter(|prompt| !prompt.is_empty())
        .collect()
}

/// The converter's arguments for `entry`, reading its prompts from
/// `prompts_file` so no prompt can be taken for an option.
fn converter_args(entry: &Import, output_dir: &Path, prompts_file: &Path, overwrite: bool) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        "--id".into(),
        entry.id.clone().into(),
        "--name".into(),
        entry.name.clone().into(),
        "--output-dir".into(),
        output_dir.into(),
    ];
    for source in &entry.sources {
        let flag = match source.expert.as_str() {
            "ar" => "--ar",
            "nar" => "--nar",
            _ => "--adapter",
        };
        args.push(flag.into());
        args.push(source.path.clone().into());
        if let Some(config) = &source.config {
            args.push(format!("{flag}-config").into());
            args.push(config.clone().into());
        }
        args.push(format!("{flag}-strength").into());
        args.push(source.strength.to_string().into());
    }
    if !entry.prompts.is_empty() {
        args.push("--prompts-file".into());
        args.push(prompts_file.into());
    }
    if entry.instrumental {
        args.push("--instrumental".into());
    }
    if overwrite {
        args.push("--overwrite".into());
    }
    args
}

struct Converter {
    path: PathBuf,
    sha256: String,
    runtime_path: Option<OsString>,
}

async fn convert(root: &Path, models: &Path, converter: &Converter, entry: &mut Import, overwrite: bool) -> Result<(), String> {
    let prompts_file = registry_path(root)?.with_file_name(format!("{}.prompts.json", entry.id));
    fs::write(
        &prompts_file,
        serde_json::to_vec(&entry.prompts).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("Cannot write {}: {error}", prompts_file.display()))?;
    let mut command = tokio::process::Command::new(&converter.path);
    command
        .args(converter_args(entry, models, &prompts_file, overwrite))
        .kill_on_drop(true);
    if let Some(path) = &converter.runtime_path {
        command.env("PATH", path);
    }
    crate::hide_console_window(&mut command);
    let output = command
        .output()
        .await
        .map_err(|error| format!("Cannot run {CONVERTER}: {error}"));
    let _ = fs::remove_file(&prompts_file);
    let output = output?;
    if output.status.success() {
        entry.converter_sha256 = Some(converter.sha256.clone());
        entry.error = None;
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let message = stderr
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("the converter failed")
        .trim()
        .trim_start_matches("yue2-lora-convert:")
        .trim()
        .to_string();
    entry.error = Some(message.clone());
    Err(message)
}

fn read_sidecar(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// An import gary4local has no record of, such as one made with
/// yue2-lora-convert directly, rebuilt from what its sidecar records: each
/// source's file, part and strength, the name, prompts and instrumental flag.
/// Its configs are the adapter_config.json beside each file, as at import.
fn adopted(id: &str, sidecar: &Value) -> Option<Import> {
    if sidecar["format"] != IMPORTED {
        return None;
    }
    let sources = sidecar["sources"]
        .as_array()?
        .iter()
        .map(|source| {
            Some(Source {
                expert: source["expert"].as_str()?.to_string(),
                path: source["file"].as_str()?.to_string(),
                config: None,
                strength: source["strength"].as_f64().unwrap_or(1.0),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    if sources.is_empty() {
        return None;
    }
    Some(Import {
        id: id.to_string(),
        name: sidecar["name"].as_str().unwrap_or(id).to_string(),
        sources,
        prompts: sidecar["prompts"]
            .as_array()
            .map(|prompts| prompts.iter().filter_map(|p| p.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
        instrumental: sidecar["instrumental"].as_bool().unwrap_or(false),
        converter_sha256: None,
        error: None,
        copied: false,
    })
}

/// The sidecar the server lists under `id`, if any.
fn sidecar_for(models: &Path, id: &str) -> Option<Value> {
    fs::read_dir(models).into_iter().flatten().flatten().find_map(|entry| {
        let file = entry.file_name().to_string_lossy().into_owned();
        let adapter = format!("{}.gguf", file.strip_suffix(".training.json")?);
        (adapter_name(&adapter).as_deref() == Some(id)).then(|| read_sidecar(&entry.path()))?
    })
}

/// Every style in `models`, with this module's record of each import.
pub fn state(root: &Path, models: &Path, converter_sha256: Option<String>) -> Result<LoraState, String> {
    let mut registry = read_registry(root)?;
    let mut styles = Vec::new();
    for entry in fs::read_dir(models).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let Some(adapter_file) = file.strip_suffix(".training.json").map(|stem| format!("{stem}.gguf")) else {
            continue;
        };
        let Some(id) = adapter_name(&adapter_file) else { continue };
        let Some(sidecar) = read_sidecar(&entry.path()) else { continue };
        let format = sidecar["format"].as_str().unwrap_or_default();
        if format != IMPORTED && format != TRAINED {
            continue;
        }
        let adapter = models.join(&adapter_file);
        let recorded = registry.remove(&id);
        let import = if format == IMPORTED {
            recorded.or_else(|| adopted(&id, &sidecar))
        } else {
            // A trained style shows a record only when it was installed here.
            recorded.filter(|import| import.copied)
        };
        styles.push(Style {
            name: sidecar["name"].as_str().unwrap_or(&id).to_string(),
            kind: if format == IMPORTED { "imported" } else { "trained" },
            adapter: adapter.is_file().then(|| adapter.to_string_lossy().into_owned()),
            prompts: sidecar["prompts"].as_array().map_or(0, Vec::len),
            prompt_list: sidecar["prompts"]
                .as_array()
                .map(|prompts| prompts.iter().filter_map(|p| p.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            instrumental: sidecar["instrumental"].as_bool().unwrap_or(false),
            // A trained sidecar without the key predates the choice and was
            // trained on the companion.
            requires_companion: format == TRAINED
                && sidecar.get("companion").is_none_or(|companion| !companion.is_null()),
            import,
            id,
        });
    }
    // An import whose conversion failed, or whose files were deleted, still
    // shows so it can be converted again or removed.
    for (id, import) in registry {
        styles.push(Style {
            id,
            name: import.name.clone(),
            kind: "imported",
            adapter: None,
            prompts: import.prompts.len(),
            prompt_list: import.prompts.clone(),
            instrumental: import.instrumental,
            requires_companion: false,
            import: Some(import),
        });
    }
    styles.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(LoraState {
        styles,
        adapters_dir: models.to_string_lossy().into_owned(),
        converter_sha256,
    })
}

fn models_dir(root: &Path) -> PathBuf {
    crate::model_manager::yuey_models_dir_in(&crate::storage::models_dir(root))
}

async fn converter(manager: &ManagerState, root: &Path) -> Option<Converter> {
    let (path, runtimes) = {
        let services = manager.lock().await;
        let (def, dir) = services.native_service("yuey")?;
        let installed = native_runtime::installed("yuey", &dir, &def.executable)?;
        (installed.executable(CONVERTER), installed.runtimes)
    };
    if !path.is_file() {
        return None;
    }
    Some(Converter {
        sha256: native_runtime::sha256_file(&path).await.ok()?,
        runtime_path: native_runtime::path_with_runtimes(root, &runtimes),
        path,
    })
}

/// Reserve Yuey for an edit: nothing may be loading or writing its adapters.
async fn reserve(manager: &ManagerState, root: &Path) -> Result<(), String> {
    if crate::storage::storage_info(root).pending_restart {
        return Err("Restart to use your selected storage before changing LoRAs.".into());
    }
    let mut services = manager.lock().await;
    if let Some(blocker) = services.native_model_blocker("yuey") {
        return Err(format!("Cannot change Yuey LoRAs: {blocker}."));
    }
    services.begin_native_workload("yuey", WORKLOAD, "Yuey LoRA import")
}

async fn installed_converter(manager: &ManagerState, root: &Path) -> Result<Converter, String> {
    converter(manager, root)
        .await
        .ok_or_else(|| "Update Yuey's runtime to import LoRAs. This one has no yue2-lora-convert.".into())
}

/// Reserve Yuey for an edit that converts.
async fn begin(manager: &ManagerState, root: &Path) -> Result<Converter, String> {
    let converter = installed_converter(manager, root).await?;
    reserve(manager, root).await?;
    Ok(converter)
}

async fn finish(manager: &ManagerState, root: &Path, app: &AppHandle) -> Result<LoraState, String> {
    manager.lock().await.end_native_workload("yuey", WORKLOAD);
    let sha = converter(manager, root).await.map(|c| c.sha256);
    let state = state(root, &models_dir(root), sha)?;
    let _ = app.emit("yuey-loras-updated", &state);
    Ok(state)
}

#[tauri::command]
pub async fn yuey_lora_state(
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
) -> Result<LoraState, String> {
    let sha = converter(manager.inner(), root.inner()).await.map(|c| c.sha256);
    state(root.inner(), &models_dir(root.inner()), sha)
}

#[tauri::command]
pub async fn yuey_import_lora(
    request: ImportRequest,
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
    app: AppHandle,
) -> Result<LoraState, String> {
    let _edit = EDITS.try_lock().map_err(|_| "A Yuey LoRA change is already running.")?;
    let id = import_id(&request.name)?;
    validate(&request)?;
    let root = root.inner();
    let models = models_dir(root);
    if state(root, &models, None)?.styles.iter().any(|style| style.id == id) {
        return Err(format!("A Yuey LoRA named {id} already exists. Choose another name."));
    }
    let converter = begin(manager.inner(), root).await?;
    let mut entry = Import {
        id: id.clone(),
        name: request.name.trim().to_string(),
        sources: request
            .sources
            .iter()
            .map(|source| Source {
                expert: source.expert.clone(),
                path: source.path.trim().to_string(),
                config: source
                    .config
                    .as_deref()
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .map(str::to_string),
                strength: source.strength,
            })
            .collect(),
        prompts: clean_prompts(&request.prompts),
        instrumental: request.instrumental,
        converter_sha256: None,
        error: None,
        copied: false,
    };
    let converted = fs::create_dir_all(&models)
        .map_err(|error| format!("Cannot create {}: {error}", models.display()));
    let converted = match converted {
        Ok(()) => convert(root, &models, &converter, &mut entry, false).await,
        Err(error) => Err(error),
    };
    // Only a successful import is kept: a failed one has nothing to show.
    let saved = converted.and_then(|()| {
        let mut registry = read_registry(root)?;
        registry.insert(id, entry);
        save_registry(root, &registry)
    });
    let state = finish(manager.inner(), root, &app).await;
    saved.and(state)
}

#[tauri::command]
pub async fn yuey_update_lora(
    id: String,
    change: Change,
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
    app: AppHandle,
) -> Result<LoraState, String> {
    let _edit = EDITS.try_lock().map_err(|_| "A Yuey LoRA change is already running.")?;
    let root = root.inner();
    let models = models_dir(root);
    let mut registry = read_registry(root)?;
    let found = registry
        .get(&id)
        .cloned()
        .or_else(|| adopted(&id, &sidecar_for(&models, &id)?));
    let Some(mut entry) = found else {
        return change_trained(&id, change, root, &models, manager.inner(), &app).await;
    };
    reserve(manager.inner(), root).await?;
    let result = match change {
        Change::Remove => {
            remove_files(&models, &id, entry.copied);
            registry.remove(&id);
            save_registry(root, &registry)
        }
        Change::Strengths { .. } if entry.copied => Err(
            "A GGUF's strengths are baked in. The plugin's strength slider scales the whole style.".into(),
        ),
        Change::Prompts { prompts } if entry.copied => {
            entry.prompts = clean_prompts(&prompts);
            let written = rewrite_prompts(&models, &id, &entry.prompts);
            registry.insert(id.clone(), entry);
            written.and(save_registry(root, &registry))
        }
        change => match installed_converter(manager.inner(), root).await {
            Err(error) => Err(error),
            Ok(converter) => {
            match change {
                Change::Strengths { values } => {
                    for source in &mut entry.sources {
                        if let Some(value) = values.get(&source.expert) {
                            source.strength = *value;
                        }
                    }
                }
                Change::Prompts { prompts } => entry.prompts = clean_prompts(&prompts),
                Change::Remove => unreachable!(),
            }
            let request = ImportRequest {
                name: entry.name.clone(),
                sources: entry.sources.clone(),
                prompts: entry.prompts.clone(),
                instrumental: entry.instrumental,
            };
            match validate(&request) {
                Err(error) => Err(error),
                Ok(()) => {
                    let converted = convert(root, &models, &converter, &mut entry, true).await;
                    registry.insert(id.clone(), entry);
                    save_registry(root, &registry).and(converted)
                }
            }
            }
        },
    };
    let state = finish(manager.inner(), root, &app).await;
    result.and(state)
}

/// A style trained here: its prompts can change, and deleting it deletes its
/// training run too, when that run sits in gary4local's own run folder. Its
/// strengths are part of its training.
async fn change_trained(
    id: &str,
    change: Change,
    root: &Path,
    models: &Path,
    manager: &ManagerState,
    app: &AppHandle,
) -> Result<LoraState, String> {
    let sidecar = sidecar_for(models, id)
        .filter(|sidecar| sidecar["format"] == TRAINED)
        .ok_or("This LoRA can't be changed here.")?;
    reserve(manager, root).await?;
    let result = match change {
        Change::Prompts { prompts } => rewrite_prompts(models, id, &clean_prompts(&prompts)),
        Change::Strengths { .. } => Err(
            "A trained style's strengths are part of its training. The plugin's strength slider scales the whole style.".into(),
        ),
        Change::Remove => {
            remove_files(models, id, true);
            match sidecar["run"].as_str().and_then(|run| crate::yuey_training::managed_run(root, Path::new(run))) {
                Some(run) => fs::remove_dir_all(&run).map_err(|error| format!("Cannot delete {}: {error}", run.display())),
                None => Ok(()),
            }
        }
    };
    let state = finish(manager, root, app).await;
    result.and(state)
}

/// Convert again every import an older converter made, or that failed.
#[tauri::command]
pub async fn yuey_prepare_loras(
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
    app: AppHandle,
) -> Result<LoraState, String> {
    let _edit = EDITS.try_lock().map_err(|_| "A Yuey LoRA change is already running.")?;
    let root = root.inner();
    let models = models_dir(root);
    let converter = begin(manager.inner(), root).await?;
    let present = state(root, &models, None)?;
    let mut registry = read_registry(root).unwrap_or_default();
    let mut failed = Vec::new();
    for (id, entry) in registry.iter_mut() {
        if entry.copied {
            continue;
        }
        let converted = present
            .styles
            .iter()
            .any(|style| &style.id == id && style.adapter.is_some());
        if converted && entry.error.is_none() && entry.converter_sha256.as_deref() == Some(&converter.sha256) {
            continue;
        }
        if let Err(error) = convert(root, &models, &converter, entry, true).await {
            failed.push(format!("{id}: {error}"));
        }
    }
    let saved = save_registry(root, &registry);
    let state = finish(manager.inner(), root, &app).await;
    saved?;
    if failed.is_empty() {
        state
    } else {
        Err(failed.join("\n"))
    }
}

/// After a Yuey runtime update, convert again every import the old converter
/// made, while the install still holds Yuey stopped. The converter writes
/// beside the installed file and swaps it in only on success, so an import it
/// can't handle stays on its working copy with its record unchanged, where
/// `yuey_prepare_loras` would mark it failed. Returns how many now use the
/// new converter.
pub async fn refresh_outdated(manager: &ManagerState, root: &Path, app: &AppHandle) -> Result<usize, String> {
    let _edit = EDITS.try_lock().map_err(|_| "A Yuey LoRA change is already running.")?;
    let Some(converter) = converter(manager, root).await else {
        return Ok(0);
    };
    let refreshed = refresh_with(root, &converter).await?;
    if refreshed > 0 {
        let state = state(root, &models_dir(root), Some(converter.sha256))?;
        let _ = app.emit("yuey-loras-updated", &state);
    }
    Ok(refreshed)
}

async fn refresh_with(root: &Path, converter: &Converter) -> Result<usize, String> {
    let models = models_dir(root);
    let present = state(root, &models, None)?;
    let mut registry = read_registry(root).unwrap_or_default();
    let mut refreshed = 0;
    for (id, entry) in registry.iter_mut() {
        let installed = present.styles.iter().any(|style| &style.id == id && style.adapter.is_some());
        let stale = entry
            .converter_sha256
            .as_ref()
            .is_some_and(|made| *made != converter.sha256);
        if entry.copied || !installed || entry.error.is_some() || !stale {
            continue;
        }
        let mut candidate = entry.clone();
        match convert(root, &models, converter, &mut candidate, true).await {
            Ok(()) => {
                *entry = candidate;
                refreshed += 1;
            }
            Err(error) => log::warn!("Keeping Yuey LoRA {id} as it is; the new converter failed: {error}"),
        }
    }
    if refreshed > 0 {
        save_registry(root, &registry)?;
    }
    Ok(refreshed)
}

/// Write an installed style's dice prompts into its sidecar.
fn rewrite_prompts(models: &Path, id: &str, prompts: &[String]) -> Result<(), String> {
    for entry in fs::read_dir(models).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = file.strip_suffix(".training.json") else { continue };
        if adapter_name(&format!("{stem}.gguf")).as_deref() != Some(id) {
            continue;
        }
        let mut sidecar = read_sidecar(&entry.path()).ok_or("Cannot read the style's record")?;
        sidecar["prompts"] = serde_json::json!(prompts);
        let text = serde_json::to_vec_pretty(&sidecar).map_err(|error| error.to_string())?;
        return fs::write(entry.path(), text).map_err(|error| format!("Cannot save {}: {error}", entry.path().display()));
    }
    Err("Cannot find the style's record".into())
}

/// What an installed GGUF is called: `<id>-<ENCODING>-LoRA.gguf`, keeping the
/// source's encoding segment when it has one, so Yuey lists it as `id`.
fn installed_file_name(id: &str, source: &Path) -> String {
    let name = source.file_name().unwrap_or_default().to_string_lossy();
    let encoding = name
        .strip_suffix("-LoRA.gguf")
        .and_then(|stem| stem.rsplit_once('-'))
        .map(|(_, encoding)| encoding)
        .filter(|encoding| {
            !encoding.is_empty()
                && encoding.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        })
        .unwrap_or("F32");
    format!("{id}-{encoding}-LoRA.gguf")
}

fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    fs::File::open(path).and_then(|mut file| file.read_exact(&mut magic)).is_ok() && &magic == b"GGUF"
}

/// The record installed beside a GGUF: its own `.training.json` when one sits
/// beside it, renamed to this id, or a new one, so the plugin lists it.
fn install_sidecar(id: &str, name: &str, source: &Path, adapter: &Path, sha256: &str, prompts: &[String]) -> Result<Value, String> {
    let beside = source.with_extension("training.json");
    let mut sidecar = if beside.is_file() {
        let sidecar = read_sidecar(&beside).ok_or_else(|| format!("Cannot read {}", beside.display()))?;
        if sidecar["format"] != IMPORTED && sidecar["format"] != TRAINED {
            return Err(format!("{} isn't a Yuey style record.", beside.display()));
        }
        sidecar
    } else {
        serde_json::json!({
            "format": IMPORTED,
            "instrumental": false,
            "companion": null,
            "prompts": [],
            "installed_from": source.to_string_lossy(),
        })
    };
    sidecar["name"] = serde_json::json!(name);
    sidecar["id"] = serde_json::json!(id);
    sidecar["adapter"] = serde_json::json!(adapter.to_string_lossy());
    sidecar["sha256"] = serde_json::json!(sha256);
    if !prompts.is_empty() {
        sidecar["prompts"] = serde_json::json!(prompts);
    }
    Ok(sidecar)
}

/// Copy a GGUF into `models` under `id`, check it arrived whole, and write its
/// record. Returns what the registry keeps.
async fn install_gguf(models: &Path, id: &str, request: &InstallRequest) -> Result<Import, String> {
    let source = Path::new(request.path.trim());
    if !source.is_file() || !source.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) || !is_gguf(source) {
        return Err("Choose a Yuey LoRA .gguf file.".into());
    }
    fs::create_dir_all(models).map_err(|error| format!("Cannot create {}: {error}", models.display()))?;
    let adapter = models.join(installed_file_name(id, source));
    if adapter.exists() {
        return Err(format!("{} already exists. Choose another name.", adapter.display()));
    }
    let expected = native_runtime::sha256_file(source).await?;
    let partial = adapter.with_extension("gguf.partial");
    tokio::fs::copy(source, &partial)
        .await
        .map_err(|error| format!("Cannot copy {}: {error}", source.display()))?;
    if native_runtime::sha256_file(&partial).await? != expected {
        let _ = fs::remove_file(&partial);
        return Err("The copy didn't match the original. Try again.".into());
    }
    let prompts = clean_prompts(&request.prompts);
    let sidecar = install_sidecar(id, request.name.trim(), source, &adapter, &expected, &prompts)?;
    fs::rename(&partial, &adapter).map_err(|error| format!("Cannot install {}: {error}", adapter.display()))?;
    let record = adapter.with_extension("training.json");
    let text = serde_json::to_vec_pretty(&sidecar).map_err(|error| error.to_string())?;
    if let Err(error) = fs::write(&record, text) {
        let _ = fs::remove_file(&adapter);
        return Err(format!("Cannot save {}: {error}", record.display()));
    }
    Ok(Import {
        id: id.to_string(),
        name: request.name.trim().to_string(),
        sources: vec![Source { expert: "gguf".into(), path: source.to_string_lossy().into_owned(), config: None, strength: 1.0 }],
        prompts: sidecar["prompts"]
            .as_array()
            .map(|prompts| prompts.iter().filter_map(|p| p.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
        instrumental: sidecar["instrumental"].as_bool().unwrap_or(false),
        converter_sha256: None,
        error: None,
        copied: true,
    })
}

#[tauri::command]
pub async fn yuey_install_gguf(
    request: InstallRequest,
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
    app: AppHandle,
) -> Result<LoraState, String> {
    let _edit = EDITS.try_lock().map_err(|_| "A Yuey LoRA change is already running.")?;
    let id = import_id(&request.name)?;
    let root = root.inner();
    let models = models_dir(root);
    if state(root, &models, None)?.styles.iter().any(|style| style.id == id) {
        return Err(format!("A Yuey LoRA named {id} already exists. Choose another name."));
    }
    reserve(manager.inner(), root).await?;
    let saved = match install_gguf(&models, &id, &request).await {
        Ok(entry) => read_registry(root).and_then(|mut registry| {
            registry.insert(id, entry);
            save_registry(root, &registry)
        }),
        Err(error) => Err(error),
    };
    let state = finish(manager.inner(), root, &app).await;
    saved.and(state)
}

/// Delete an import's adapter and sidecar. The sources stay where they are.
/// Only files written for this id are touched: the converter's, or with
/// `copied` the ones installed here.
fn remove_files(models: &Path, id: &str, copied: bool) {
    for entry in fs::read_dir(models).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = file.strip_suffix(".training.json") else { continue };
        let adapter = format!("{stem}.gguf");
        if adapter_name(&adapter).as_deref() != Some(id) {
            continue;
        }
        let imported = read_sidecar(&entry.path())
            .is_some_and(|sidecar| sidecar["format"] == IMPORTED);
        if imported || copied {
            let _ = fs::remove_file(models.join(&adapter));
            let _ = fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gary-yuey-loras-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Runs the real converter. Set YUEY_LORA_CONVERTER to a
    /// yue2-lora-convert, YUEY_LORA_AR and YUEY_LORA_NAR to a PEFT pair, and
    /// optionally YUEY_LORA_EXPECT_SHA256 to the adapter that pair at 0.8/0.5
    /// should produce.
    #[tokio::test]
    #[ignore]
    async fn imports_converts_again_and_removes_a_real_pair() {
        let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        let converter_path = PathBuf::from(var("YUEY_LORA_CONVERTER"));
        let converter = Converter {
            sha256: native_runtime::sha256_file(&converter_path).await.unwrap(),
            path: converter_path,
            runtime_path: None,
        };
        let root = temp("real");
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        let mut entry = Import {
            id: "keygen".into(),
            name: "keygen music".into(),
            sources: vec![
                Source { expert: "ar".into(), path: var("YUEY_LORA_AR"), config: None, strength: 0.8 },
                Source { expert: "nar".into(), path: var("YUEY_LORA_NAR"), config: None, strength: 0.5 },
            ],
            prompts: vec!["keygen chiptune, 8-bit demoscene tracker music".into()],
            instrumental: true,
            converter_sha256: None,
            error: None,
            copied: false,
        };
        convert(&root, &models, &converter, &mut entry, false).await.unwrap();
        assert_eq!(entry.converter_sha256.as_deref(), Some(converter.sha256.as_str()));
        let adapter = models.join("keygen-F32-LoRA.gguf");
        let first = native_runtime::sha256_file(&adapter).await.unwrap();
        if let Ok(expected) = std::env::var("YUEY_LORA_EXPECT_SHA256") {
            assert_eq!(first, expected);
        }
        // Importing the same id again without overwrite is refused.
        assert!(convert(&root, &models, &converter, &mut entry.clone(), false).await.is_err());

        let mut registry = BTreeMap::new();
        registry.insert("keygen".to_string(), entry.clone());
        save_registry(&root, &registry).unwrap();
        let listed = state(&root, &models, Some(converter.sha256.clone())).unwrap();
        assert_eq!(listed.styles.len(), 1);
        assert_eq!(listed.styles[0].name, "keygen music");
        assert_eq!(listed.styles[0].prompts, 1);
        assert!(listed.styles[0].instrumental);

        entry.sources[1].strength = 0.3;
        convert(&root, &models, &converter, &mut entry, true).await.unwrap();
        assert_ne!(native_runtime::sha256_file(&adapter).await.unwrap(), first);

        remove_files(&models, "keygen", false);
        assert!(!adapter.exists());
        assert!(!models.join("keygen-F32-LoRA.training.json").exists());
        assert!(Path::new(&entry.sources[0].path).is_file());
        fs::remove_dir_all(root).unwrap();
    }

    /// Lists a real Yuey models folder without writing to it. Set
    /// YUEY_MODELS to the folder.
    #[test]
    #[ignore]
    fn lists_a_real_models_folder() {
        let models = PathBuf::from(std::env::var("YUEY_MODELS").expect("set YUEY_MODELS"));
        let root = temp("real-list");
        for style in state(&root, &models, None).unwrap().styles {
            println!(
                "{} | {} | {} | prompts {} | companion {} | adapter {} | import {:?}",
                style.id,
                style.name,
                style.kind,
                style.prompts,
                style.requires_companion,
                style.adapter.is_some(),
                style.import.map(|i| i.sources.iter().map(|s| format!("{} {}", s.expert, s.strength)).collect::<Vec<_>>())
            );
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_import_made_elsewhere_is_adopted_from_its_sidecar() {
        let root = temp("adopt");
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("keygen-F32-LoRA.gguf"), b"g").unwrap();
        fs::write(
            models.join("keygen-F32-LoRA.training.json"),
            r#"{"format":"yue2-imported-style-v1","name":"keygen music","id":"keygen","instrumental":true,
                "companion":null,"prompts":["chiptune","tracker music"],
                "sources":[{"expert":"ar","file":"C:\\l\\ar\\lora.safetensors","sha256":"a","rank":16,"alpha":16.0,"strength":0.8,"targets":196},
                           {"expert":"nar","file":"C:\\l\\nar\\lora.safetensors","sha256":"b","rank":32,"alpha":32.0,"strength":0.5,"targets":198}]}"#,
        )
        .unwrap();
        let listed = state(&root, &models, Some("now".into())).unwrap();
        let import = listed.styles[0].import.as_ref().expect("adopted");
        assert_eq!(import.name, "keygen music");
        assert_eq!(import.prompts, ["chiptune", "tracker music"]);
        assert!(import.instrumental);
        assert_eq!(import.converter_sha256, None);
        let parts: Vec<(&str, &str, f64)> = import
            .sources
            .iter()
            .map(|s| (s.expert.as_str(), s.path.as_str(), s.strength))
            .collect();
        assert_eq!(parts, [("ar", "C:\\l\\ar\\lora.safetensors", 0.8), ("nar", "C:\\l\\nar\\lora.safetensors", 0.5)]);
        // The same as an update would find it.
        assert_eq!(adopted("keygen", &sidecar_for(&models, "keygen").unwrap()).as_ref(), Some(import));
        assert!(sidecar_for(&models, "other").is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn a_gguf_installs_as_it_is_with_its_record_renamed() {
        let root = temp("gguf");
        let models = root.join("models");
        let downloads = root.join("downloads");
        fs::create_dir_all(&downloads).unwrap();
        // A style trained elsewhere, with its record beside it.
        let source = downloads.join("billie-whole-v2-F32-LoRA.gguf");
        fs::write(&source, b"GGUF\x03\x00\x00\x00weights").unwrap();
        fs::write(
            downloads.join("billie-whole-v2-F32-LoRA.training.json"),
            r#"{"format":"yue2-trained-style-v1","name":"billie-whole-v2","trigger":"billie","companion":null,
                "instrumental":false,"prompts":["billie. dark pop."],"adapter":"/elsewhere/billie.gguf","sha256":"old"}"#,
        )
        .unwrap();
        let request = InstallRequest { name: "billie".into(), path: source.to_string_lossy().into_owned(), prompts: vec![] };
        let entry = install_gguf(&models, "billie", &request).await.unwrap();
        let adapter = models.join("billie-F32-LoRA.gguf");
        assert_eq!(fs::read(&adapter).unwrap(), fs::read(&source).unwrap());
        assert!(source.is_file());
        let sidecar = read_sidecar(&models.join("billie-F32-LoRA.training.json")).unwrap();
        assert_eq!(sidecar["format"], TRAINED);
        assert_eq!(sidecar["trigger"], "billie");
        assert_eq!(sidecar["name"], "billie");
        assert_eq!(sidecar["id"], "billie");
        assert_eq!(sidecar["adapter"], adapter.to_string_lossy().as_ref());
        assert_eq!(sidecar["sha256"], native_runtime::sha256_file(&source).await.unwrap().as_str());
        assert!(entry.copied && entry.prompts == ["billie. dark pop."] && entry.sources[0].expert == "gguf");

        let mut registry = BTreeMap::new();
        registry.insert("billie".to_string(), entry);
        save_registry(&root, &registry).unwrap();
        let listed = state(&root, &models, None).unwrap();
        let style = &listed.styles[0];
        assert_eq!((style.id.as_str(), style.kind), ("billie", "trained"));
        assert!(style.import.as_ref().is_some_and(|import| import.copied));
        // The same name again is refused rather than overwritten.
        assert!(install_gguf(&models, "billie", &request).await.is_err());

        rewrite_prompts(&models, "billie", &["new prompt".into()]).unwrap();
        assert_eq!(read_sidecar(&models.join("billie-F32-LoRA.training.json")).unwrap()["prompts"], serde_json::json!(["new prompt"]));
        remove_files(&models, "billie", true);
        assert!(!adapter.exists() && !models.join("billie-F32-LoRA.training.json").exists());
        assert!(source.is_file());

        // A bare GGUF gets a record of its own, so the plugin lists it.
        let bare = downloads.join("adapter.gguf");
        fs::write(&bare, b"GGUF\x03\x00\x00\x00more").unwrap();
        let request = InstallRequest { name: "koan_early".into(), path: bare.to_string_lossy().into_owned(), prompts: vec![" koan palette ".into(), "".into()] };
        install_gguf(&models, "koan_early", &request).await.unwrap();
        let sidecar = read_sidecar(&models.join("koan_early-F32-LoRA.training.json")).unwrap();
        assert_eq!(sidecar["format"], IMPORTED);
        assert!(sidecar["companion"].is_null());
        assert_eq!(sidecar["prompts"], serde_json::json!(["koan palette"]));
        assert!(adopted("koan_early", &sidecar).is_none());

        // Anything that isn't a GGUF is refused.
        let text = downloads.join("notes.gguf");
        fs::write(&text, b"not a model").unwrap();
        let request = InstallRequest { name: "notes".into(), path: text.to_string_lossy().into_owned(), prompts: vec![] };
        assert!(install_gguf(&models, "notes", &request).await.is_err());
        assert!(!models.join("notes-F32-LoRA.gguf").exists());
        fs::remove_dir_all(root).unwrap();
    }

    /// Installs a real Yuey GGUF into a scratch models folder. Set YUEY_GGUF
    /// to the file; its .training.json beside it is used when present.
    #[tokio::test]
    #[ignore]
    async fn installs_a_real_gguf() {
        let source = std::env::var("YUEY_GGUF").expect("set YUEY_GGUF");
        let root = temp("real-gguf");
        let models = root.join("models");
        let request = InstallRequest { name: "billie".into(), path: source.clone(), prompts: vec![] };
        let entry = install_gguf(&models, "billie", &request).await.unwrap();
        let listed = state(&root, &models, None).unwrap();
        let sidecar = read_sidecar(&models.join("billie-F32-LoRA.training.json")).unwrap();
        println!(
            "listed {:?} | format {} | trigger {} | prompts {} | companion {} | sha matches {}",
            listed.styles.iter().map(|s| (&s.id, s.kind)).collect::<Vec<_>>(),
            sidecar["format"],
            sidecar["trigger"],
            entry.prompts.len(),
            sidecar["companion"],
            sidecar["sha256"] == native_runtime::sha256_file(Path::new(&source)).await.unwrap().as_str()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn installed_names_keep_the_encoding() {
        assert_eq!(installed_file_name("billie", Path::new("x/billie-whole-v2-F32-LoRA.gguf")), "billie-F32-LoRA.gguf");
        assert_eq!(installed_file_name("mix", Path::new("x/mix-v1.0-F16-LoRA.gguf")), "mix-F16-LoRA.gguf");
        assert_eq!(installed_file_name("koan", Path::new("x/adapter.gguf")), "koan-F32-LoRA.gguf");
    }

    #[test]
    fn adapter_names_match_the_server() {
        assert_eq!(adapter_name("keygen-F32-LoRA.gguf").as_deref(), Some("keygen"));
        assert_eq!(adapter_name("style_kev_4030-F32-LoRA.gguf").as_deref(), Some("style_kev_4030"));
        assert_eq!(adapter_name("yue2-instrumental-cot-full-v1.0-F16-LoRA.gguf").as_deref(), Some("yue2-instrumental-cot-full"));
        assert_eq!(adapter_name("billie-whole-F32-LoRA.gguf").as_deref(), Some("billie-whole"));
        assert_eq!(adapter_name("notes.gguf"), None);
    }

    #[test]
    fn import_ids_are_names_yuey_lists_them_by() {
        assert_eq!(import_id("Keygen").unwrap(), "keygen");
        assert_eq!(import_id("keygen_v2").unwrap(), "keygen_v2");
        assert!(import_id("keygen-v2").is_err());
        assert!(import_id("yue2-mine").is_err());
        assert!(import_id("two words").is_err());
    }

    #[test]
    fn a_pair_passes_each_part_and_its_strength() {
        let entry = Import {
            id: "keygen".into(),
            name: "keygen music".into(),
            sources: vec![
                Source { expert: "ar".into(), path: "a/ar.safetensors".into(), config: None, strength: 0.8 },
                Source { expert: "nar".into(), path: "a/nar.safetensors".into(), config: Some("a/c.json".into()), strength: 0.5 },
            ],
            prompts: vec!["chiptune".into()],
            instrumental: true,
            converter_sha256: None,
            error: None,
            copied: false,
        };
        let args: Vec<String> = converter_args(&entry, Path::new("out"), Path::new("p.json"), true)
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "--id", "keygen", "--name", "keygen music", "--output-dir", "out",
                "--ar", "a/ar.safetensors", "--ar-strength", "0.8",
                "--nar", "a/nar.safetensors", "--nar-config", "a/c.json", "--nar-strength", "0.5",
                "--prompts-file", "p.json", "--instrumental", "--overwrite",
            ]
        );
    }

    #[test]
    fn sources_must_be_a_pair_or_one_file() {
        let dir = temp("sources");
        let file = dir.join("a.safetensors");
        fs::write(&file, b"x").unwrap();
        let path = file.to_string_lossy().into_owned();
        let request = |experts: &[&str], strength: f64| ImportRequest {
            name: "x".into(),
            sources: experts
                .iter()
                .map(|expert| Source { expert: (*expert).into(), path: path.clone(), config: None, strength })
                .collect(),
            prompts: vec![],
            instrumental: false,
        };
        assert!(validate(&request(&["ar", "nar"], 1.0)).is_ok());
        assert!(validate(&request(&["nar"], 0.5)).is_ok());
        assert!(validate(&request(&["any"], 1.0)).is_ok());
        assert!(validate(&request(&["any", "ar"], 1.0)).is_err());
        assert!(validate(&request(&["ar", "ar"], 1.0)).is_err());
        assert!(validate(&request(&[], 1.0)).is_err());
        assert!(validate(&request(&["ar"], 0.0)).is_err());
        assert!(validate(&request(&["ar"], 4.5)).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn state_lists_trained_and_imported_styles_and_keeps_failed_imports() {
        let root = temp("state");
        let models = root.join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("keygen-F32-LoRA.gguf"), b"g").unwrap();
        fs::write(
            models.join("keygen-F32-LoRA.training.json"),
            r#"{"format":"yue2-imported-style-v1","name":"keygen music","prompts":["a","b"],"instrumental":true,"companion":null}"#,
        )
        .unwrap();
        fs::write(models.join("style_kev_1-F32-LoRA.gguf"), b"g").unwrap();
        fs::write(
            models.join("style_kev_1-F32-LoRA.training.json"),
            r#"{"format":"yue2-trained-style-v1","name":"kev","prompts":["k"],"instrumental":true,"companion":{"name":"c"}}"#,
        )
        .unwrap();
        fs::write(
            models.join("free-F32-LoRA.training.json"),
            r#"{"format":"yue2-trained-style-v1","name":"free","prompts":[],"instrumental":true,"companion":null}"#,
        )
        .unwrap();
        let import = |id: &str| Import {
            id: id.into(),
            name: id.into(),
            sources: vec![],
            prompts: vec!["p".into()],
            instrumental: false,
            converter_sha256: Some("old".into()),
            error: None,
            copied: false,
        };
        let mut registry = BTreeMap::new();
        registry.insert("keygen".into(), import("keygen"));
        registry.insert("lost".into(), import("lost"));
        save_registry(&root, &registry).unwrap();

        let listed = state(&root, &models, Some("new".into())).unwrap();
        let names: Vec<(&str, &str)> = listed.styles.iter().map(|s| (s.id.as_str(), s.kind)).collect();
        // Sorted by display name: free, kev, keygen music, lost.
        assert_eq!(names, [("free", "trained"), ("style_kev_1", "trained"), ("keygen", "imported"), ("lost", "imported")]);
        let by_id = |id: &str| listed.styles.iter().find(|s| s.id == id).unwrap();
        assert!(by_id("free").adapter.is_none());
        assert!(!by_id("free").requires_companion);
        assert!(by_id("style_kev_1").requires_companion);
        assert_eq!(by_id("keygen").prompts, 2);
        assert!(by_id("keygen").import.is_some());
        assert!(by_id("style_kev_1").import.is_none());
        // A recorded import with no files still shows, to convert or remove.
        assert!(by_id("lost").adapter.is_none());
        assert_eq!(by_id("lost").prompts, 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn a_failed_refresh_keeps_the_working_import() {
        let root = temp("refresh");
        let models = models_dir(&root);
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("keygen-F32-LoRA.gguf"), b"converted by the old runtime").unwrap();
        fs::write(
            models.join("keygen-F32-LoRA.training.json"),
            r#"{"format":"yue2-imported-style-v1","name":"keygen","prompts":["a"],"instrumental":true,"companion":null}"#,
        )
        .unwrap();
        let import = Import {
            id: "keygen".into(),
            name: "keygen".into(),
            sources: vec![],
            prompts: vec!["a".into()],
            instrumental: true,
            converter_sha256: Some("old".into()),
            error: None,
            copied: false,
        };
        save_registry(&root, &BTreeMap::from([("keygen".to_string(), import.clone())])).unwrap();
        // Installed and made by an older converter, so the refresh tries it.
        assert!(state(&root, &models, None).unwrap().styles[0].adapter.is_some());
        // Not a program, so the new "converter" can't run.
        let path = root.join(CONVERTER);
        fs::write(&path, b"not a program").unwrap();
        let converter = Converter { sha256: "new".into(), path, runtime_path: None };
        assert_eq!(refresh_with(&root, &converter).await.unwrap(), 0);
        assert_eq!(read_registry(&root).unwrap()["keygen"], import);
        assert_eq!(fs::read(models.join("keygen-F32-LoRA.gguf")).unwrap(), b"converted by the old runtime");
        // Up to date, copied or failed imports aren't touched at all.
        let current = Converter { sha256: "old".into(), ..converter };
        assert_eq!(refresh_with(&root, &current).await.unwrap(), 0);
        fs::remove_dir_all(root).unwrap();
    }
}
