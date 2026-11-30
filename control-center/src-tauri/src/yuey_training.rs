//! Desktop integration for Yuey's durable native training workflow.
use crate::{
    carey_caption, migration_verify::PrivateServer, native_runtime::NativeLaunch, ManagerState,
};
use gary4local_core::{carey_caption as caption, dataset};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        LazyLock, Mutex,
    },
    time::Duration,
};
use tauri::{AppHandle, Emitter, State};

pub const TRAINING: &str = "yuey-training";
pub const CAPTION: &str = "yuey-caption";
static CAPTION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static CANCEL_CAPTION: AtomicBool = AtomicBool::new(false);

pub(crate) struct Session {
    id: String,
    server: Option<PrivateServer>,
    stopping: bool,
    stop_pending: bool,
}

pub fn runtime_path(root: &Path) -> PathBuf {
    root.join("yuey/training/runtime.json")
}

fn run_root(root: &Path) -> PathBuf {
    root.join("yuey/training/runs")
}

pub fn configuration(
    root: &Path,
    bin: &Path,
    models: &Path,
    device: &str,
    current_tier: Option<&str>,
) -> Result<Value, String> {
    if !cfg!(any(target_os = "windows", target_os = "linux")) {
        return Err("This Yuey runtime supports training on Windows and Linux.".into());
    }
    for tool in [
        "yue2-train-run",
        "yue2-ar-train",
        "yue2-train",
        "yue2-score",
        "yue2-transcribe",
        "yue2-semantic-tokenize",
        "yue2-vae-encode",
    ] {
        if !bin
            .join(format!("{tool}{}", std::env::consts::EXE_SUFFIX))
            .is_file()
        {
            return Err(format!(
                "Yuey training needs {tool}. Update or reinstall the Yuey runtime."
            ));
        }
    }
    let model = |filename: &str| {
        let path = models.join(filename);
        fs::metadata(&path)
            .is_ok_and(|m| m.is_file() && m.len() > 0)
            .then_some(path)
    };
    let bf16 = model("yue2-3.6B-v1.0-BF16.gguf");
    let q4 = model("yue2-3.6B-v1.0-Q4_K_M.gguf");
    let base = if current_tier == Some("BF16") {
        bf16.or(q4)
    } else {
        q4.or(bf16)
    }
    .ok_or("Download Yuey's Q4_K_M or BF16 model for training.")?;
    let required = |filename| {
        model(filename).ok_or_else(|| format!("Download Yuey's shared models. Missing {filename}."))
    };
    let mut config = json!({
        "bin": bin, "run_root": run_root(root), "models_dir": models,
        "device": device, "threads": 6,
        "models": {
            "base": base, "vae": required("yue2-vae-v1.0-F16.gguf")?,
            "semantic": required("yue2-semantic-tokenizer-0.7B-v1.0-F16.gguf")?,
            "transcriber": required("sheetsage2-mert2-0.7B-v1.0-F16.gguf")?,
            "tokenizer": required("yue2-qwen.tiktoken")?,
        }
    });
    // Only a run trained on top of the instrumental companion reads it, and
    // that is no longer the default, so a missing companion blocks just those.
    if let Some(companion) = model(COMPANION) {
        config["models"]["companion"] = json!(companion);
    }
    Ok(config)
}

const COMPANION: &str = "yue2-instrumental-cot-full-v1.0-F16-LoRA.gguf";

/// A request without the key trains on the companion, as yuey does.
fn trains_on_companion(request: &Value) -> bool {
    request["companion"].as_str() != Some("none")
}

fn has_companion(config: &Value) -> bool {
    config["models"]["companion"].is_string()
}

pub fn write_configuration(root: &Path, config: &Value) -> Result<PathBuf, String> {
    gary4local_core::lora_library::checked_dir(root, &["yuey", "training", "runs"])?;
    let path = runtime_path(root);
    gary4local_core::sa3_prompts::save_with_policy(&path, config, true)?;
    Ok(path)
}

async fn api(server: &PrivateServer, route: &str, body: Option<Value>) -> Result<Value, String> {
    let url = format!("{}/training/api/runs{route}", server.base);
    let request = match body {
        Some(value) => server.client.post(url).json(&value),
        None => server.client.get(url),
    };
    let response = request
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("Could not reach Yuey: {e}"))?;
    let status = response.status();
    let result: Value = response
        .json()
        .await
        .map_err(|e| format!("Yuey returned {status}: {e}"))?;
    if status.is_success() {
        Ok(result)
    } else {
        let error = result["error"]["message"]
            .as_str()
            .or_else(|| result["error"].as_str())
            .or_else(|| result["message"].as_str())
            .unwrap_or("Yuey rejected the request");
        Err(error.into())
    }
}

fn has_active(status: &Value) -> bool {
    status["runs"]
        .as_array()
        .is_some_and(|runs| runs.iter().any(|run| run["active"] == true))
}

fn read_run_file(path: &Path) -> Result<Option<Value>, String> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| format!("Cannot read {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("Cannot read {}: {error}", path.display())),
    }
}

fn read_history(root: &Path) -> Result<Vec<Value>, String> {
    let dir = run_root(root);
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("Cannot read {}: {error}", dir.display())),
    };
    let mut runs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let Some(id) = name.to_str().filter(|id| id_segment(id).is_ok()) else {
            continue;
        };
        if !entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            continue;
        }
        let path = entry.path();
        if let Some(request) = read_run_file(&path.join("request.json"))? {
            let state = read_run_file(&path.join("state.json"))?.unwrap_or_else(|| json!({}));
            runs.push(json!({"id": id, "request": request, "state": state, "active": false}));
        }
    }
    Ok(runs)
}

fn training_log(run: &Path) -> Result<String, String> {
    const MAX_BYTES: usize = 24 * 1024;
    let entries = match fs::read_dir(run) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(error) => return Err(format!("Cannot read Yuey training logs: {error}")),
    };
    let mut logs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "log")
            && entry.file_type().is_ok_and(|file_type| file_type.is_file())
        {
            let modified = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .ok();
            logs.push((modified, path));
        }
    }
    logs.sort();
    let mut chunks = Vec::new();
    let mut remaining = MAX_BYTES;
    for (_, path) in logs.iter().rev() {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let header = format!("── {name} ──\n");
        let text = crate::read_text_tail(path, remaining.saturating_sub(header.len() + 2));
        if text.is_empty() {
            continue;
        }
        remaining = remaining.saturating_sub(header.len() + text.len() + 2);
        chunks.push(format!("{header}{}", text.trim_end()));
        if remaining < 256 {
            break;
        }
    }
    chunks.reverse();
    let mut output = chunks.join("\n\n");
    if let Some(state) = read_run_file(&run.join("state.json"))? {
        if let Some(error) = state["error"]
            .as_str()
            .filter(|error| !error.is_empty() && !output.contains(error))
        {
            if !output.is_empty() {
                output.push_str("\n\n");
            }
            output.push_str(error);
        }
    }
    Ok(output)
}

#[tauri::command]
pub async fn yuey_training_log(root: State<'_, PathBuf>, id: String) -> Result<String, String> {
    let parent = run_root(root.inner());
    let run = parent.join(id_segment(&id)?);
    if !fs::symlink_metadata(&run).is_ok_and(|metadata| metadata.is_dir()) {
        return Ok(String::new());
    }
    if run
        .canonicalize()
        .ok()
        .and_then(|path| path.parent().map(Path::to_owned))
        != parent.canonicalize().ok()
    {
        return Err("Yuey training log is outside the run directory.".into());
    }
    training_log(&run)
}

/// `run` as a folder directly inside gary4local's Yuey run root, or None for
/// anywhere else: only those are ours to delete.
pub(crate) fn managed_run(root: &Path, run: &Path) -> Option<PathBuf> {
    let parent = run_root(root).canonicalize().ok()?;
    let run = run.canonicalize().ok()?;
    (run.parent() == Some(parent.as_path()) && run.is_dir()).then_some(run)
}

/// Delete a run's folder: its prepared data, checkpoints and logs. A style it
/// published stays in Yuey's models folder, and the dataset is untouched.
#[tauri::command]
pub async fn yuey_training_delete_run(
    manager: State<'_, ManagerState>,
    root: State<'_, PathBuf>,
    id: String,
) -> Result<(), String> {
    let id = id_segment(&id)?.to_owned();
    let root = root.inner();
    crate::storage::ensure_mutations_allowed(root)?;
    let services = manager.lock().await;
    if services.has_native_workload("yuey", TRAINING)
        || services.yuey_training.as_ref().is_some_and(|session| session.id == id)
    {
        return Err("Wait for Yuey's training to finish before deleting a run.".into());
    }
    let run = managed_run(root, &run_root(root).join(&id)).ok_or("This run has no data left.")?;
    fs::remove_dir_all(&run).map_err(|error| format!("Cannot delete {}: {error}", run.display()))
}

#[tauri::command]
pub async fn yuey_training_status(
    manager: State<'_, ManagerState>,
    root: State<'_, PathBuf>,
) -> Result<Value, String> {
    let services = manager.lock().await;
    let session = services.yuey_training.as_ref();
    let mut value = if let Some(server) = session.and_then(|session| session.server.as_ref()) {
        api(server, "", None).await?
    } else {
        json!({"runs": read_history(root.inner())?})
    };
    match services.yuey_training_context() {
        Ok((_, config)) => {
            value["configured"] = json!(true);
            value["base"] = config["models"]["base"].clone();
            value["device"] = config["device"].clone();
            value["companion"] = json!(has_companion(&config));
        }
        Err(message) => {
            value["configured"] = json!(false);
            value["message"] = json!(message);
        }
    }
    value["running"] = json!(services.is_running("yuey"));
    value["supervising"] = json!(services.has_native_workload("yuey", TRAINING));
    value["supervisingId"] = json!(session.map(|session| &session.id));
    value["stopping"] = json!(session.is_some_and(|session| session.stopping));
    value["captioning"] = json!(services.has_native_workload("yuey", CAPTION));
    Ok(value)
}

#[tauri::command]
pub async fn yuey_training_capabilities(
    manager: State<'_, ManagerState>,
    root: State<'_, PathBuf>,
) -> Result<Value, String> {
    let (mut launch, config_path) = {
        let services = manager.lock().await;
        let (launch, config) = services.yuey_training_context()?;
        let path = if services.has_native_workload("yuey", TRAINING) {
            runtime_path(root.inner())
        } else {
            crate::storage::ensure_mutations_allowed(root.inner())?;
            write_configuration(root.inner(), &config)?
        };
        (launch, path)
    };
    launch
        .program
        .set_file_name(gary4local_core::runtime::executable_name(
            "yue2-train-run.exe",
        ));
    launch.args.clear();
    let mut command = launch.tokio_command();
    command
        .args(["capabilities", "--runtime"])
        .arg(config_path)
        .kill_on_drop(true);
    crate::hide_console_window(&mut command);
    let output = tokio::time::timeout(Duration::from_secs(15), command.output())
        .await
        .map_err(|_| "Yuey's training capability check timed out")?
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "Could not check Yuey training modes. {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())
}

fn run_id(name: &str) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    if name.is_empty() || name.len() > 80 {
        return Err("Enter a LoRA name up to 80 bytes long.".into());
    }
    // The native catalog derives its lookup key from the filename. Keep the
    // display name in the sidecar and avoid its -vVERSION filename convention.
    let slug: String = name
        .chars()
        .flat_map(char::to_lowercase)
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(40)
        .collect();
    let hash = format!("{:x}", Sha256::digest(name.to_lowercase().as_bytes()));
    Ok(format!("style_{}_{}", slug.trim_matches('_'), &hash[..12]))
}

fn id_segment(id: &str) -> Result<&str, String> {
    if (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        Ok(id)
    } else {
        Err("Invalid Yuey run ID".into())
    }
}

#[tauri::command]
pub async fn yuey_training_action(
    manager: State<'_, ManagerState>,
    root: State<'_, PathBuf>,
    action: String,
    id: Option<String>,
    request: Option<Value>,
) -> Result<Value, String> {
    let (route, body, id) = match action.as_str() {
        "start" => {
            let mut body = request.ok_or("Missing Yuey training settings")?;
            if !body.is_object() {
                return Err("Yuey training settings must be an object.".into());
            }
            let name = body["name"].as_str().unwrap_or_default().trim().to_owned();
            let id = run_id(&name)?;
            let dataset = dataset_root(body["dataset"].as_str().unwrap_or_default())?;
            let files = audio_files(&dataset)?;
            if files.len() < 2 {
                return Err(
                    "Choose a folder with at least two distinct WAV or FLAC recordings.".into(),
                );
            }
            for audio in files {
                if read_caption(&audio)?.is_none_or(|caption| caption.is_empty()) {
                    return Err(format!(
                        "Add a TXT caption for {}.",
                        audio.file_name().unwrap_or_default().to_string_lossy()
                    ));
                }
            }
            body["name"] = json!(name);
            body["id"] = json!(id);
            body["dataset"] = json!(dataset::user_facing_windows_path(&dataset));
            (String::new(), body, id)
        }
        "stop" | "resume" => {
            let id = id_segment(id.as_deref().unwrap_or_default())?.to_owned();
            let native_action = if action == "resume" {
                let path = run_root(root.inner()).join(&id).join("state.json");
                match read_run_file(&path)?
                    .as_ref()
                    .and_then(|state| state["status"].as_str())
                {
                    Some("ready") => "train",
                    Some("review") => "publish",
                    Some("published") => return Err("This run is already registered.".into()),
                    _ => "resume",
                }
            } else {
                "stop"
            };
            (format!("/{id}/{native_action}"), json!({}), id)
        }
        _ => return Err("Unknown Yuey training action".into()),
    };
    let mut services = manager.lock().await;
    if action == "stop" {
        let session = services
            .yuey_training
            .as_mut()
            .filter(|session| session.id == id)
            .ok_or("This Yuey run is not active.")?;
        if let Some(server) = &session.server {
            let status = api(server, "", None).await?;
            if let Some(run) = find_run(&status, &id) {
                if matches!(
                    run["state"]["status"].as_str(),
                    Some("review" | "published")
                ) {
                    return Err("Wait for Yuey to finish registering this LoRA.".into());
                }
                if run["active"] == true {
                    if let Err(error) = api(server, &route, Some(body)).await {
                        // The worker can finish between the status read and the stop request.
                        let status = api(server, "", None).await?;
                        if find_run(&status, &id).is_some_and(|run| run["active"] == true) {
                            return Err(error);
                        }
                    }
                }
            }
        } else {
            session.stop_pending = true;
        }
        session.stopping = true;
        return Ok(json!({"id": id}));
    }
    if services.is_running("yuey") {
        return Err("Stop Yuey generation before training.".into());
    }
    if services.has_native_workload("yuey", TRAINING) {
        return Err("Wait for the current Yuey training stage to finish.".into());
    }
    if services.has_native_workload("yuey", CAPTION) {
        return Err("Wait for Yuey auto-labeling to finish.".into());
    }
    crate::storage::ensure_mutations_allowed(root.inner())?;
    let (mut launch, config) = services.yuey_training_context()?;
    if action == "start" && trains_on_companion(&body) && !has_companion(&config) {
        return Err(format!(
            "Training on the instrumental companion needs {COMPANION}. Download it from Yuey's models, or train on the base model."
        ));
    }
    let runtime = write_configuration(root.inner(), &config)?;
    let logs = runtime
        .parent()
        .ok_or("Missing Yuey training directory")?
        .to_owned();
    launch.args.extend([
        "--training-config".into(),
        runtime.to_string_lossy().into_owned(),
    ]);
    services.begin_native_workload("yuey", TRAINING, "Yuey training")?;
    services.yuey_training = Some(Session {
        id: id.clone(),
        server: None,
        stopping: false,
        stop_pending: false,
    });
    drop(services);
    let manager = manager.inner().clone();
    let run = run_root(root.inner()).join(&id);
    tauri::async_runtime::spawn(async move {
        let server = match start_trainer(&launch, &logs).await {
            Ok(server) => server,
            Err(error) => {
                let mut services = manager.lock().await;
                services.yuey_training = None;
                services.end_native_workload("yuey", TRAINING);
                return Err(error);
            }
        };
        let mut services = manager.lock().await;
        let session = services
            .yuey_training
            .as_mut()
            .ok_or("Yuey training session is missing")?;
        let result = if session.stopping {
            Err("Yuey training was stopped before launch.".into())
        } else {
            api(&server, &route, Some(body)).await
        };
        session.server = Some(server);
        drop(services);
        // A lost response can still have started a worker. Consult the native
        // registry before releasing the runtime and storage reservation.
        let first_stage = route
            .rsplit('/')
            .next()
            .filter(|stage| matches!(*stage, "train" | "publish"))
            .map(str::to_owned);
        tauri::async_runtime::spawn(watch(
            manager,
            launch,
            logs,
            run,
            id,
            result.is_ok(),
            first_stage,
        ));
        result
    })
    .await
    .map_err(|error| format!("Yuey trainer launch failed: {error}"))?
}

async fn start_trainer(launch: &NativeLaunch, logs: &Path) -> Result<PrivateServer, String> {
    let server = PrivateServer::start(launch, logs, "Yuey training", &[])
        .await
        .map_err(|e| {
            format!(
                "Could not start Yuey's training coordinator. See logs in {}. {e}",
                logs.display()
            )
        })?;
    if api(&server, "", None).await?["configured"] != true {
        return Err("The installed Yuey runtime did not activate its trainer.".into());
    }
    Ok(server)
}

fn find_run<'a>(status: &'a Value, id: &str) -> Option<&'a Value> {
    status["runs"]
        .as_array()?
        .iter()
        .find(|run| run["id"] == id)
}

fn follow_up(state: Option<&str>) -> Option<&'static str> {
    match state {
        Some("ready") => Some("train"),
        Some("review") => Some("publish"),
        _ => None,
    }
}

fn next_stage(
    run: Option<&Value>,
    last_post: Option<&str>,
    can_advance: bool,
) -> Option<&'static str> {
    let run = run.filter(|run| can_advance && run["active"] != true)?;
    follow_up(run["state"]["status"].as_str()).filter(|next| Some(*next) != last_post)
}

fn log_coordinator_error(run: &Path, message: &str) {
    use std::io::Write;
    log::warn!("{message}");
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(run.join("control-center.log"))
    {
        let _ = writeln!(file, "{message}");
    }
}

async fn watch(
    manager: ManagerState,
    launch: NativeLaunch,
    logs: PathBuf,
    run_dir: PathBuf,
    id: String,
    advance: bool,
    mut last_post: Option<String>,
) {
    let mut attempts = 0;
    loop {
        let mut services = manager.lock().await;
        let Some(session) = &mut services.yuey_training else {
            return;
        };
        let Some(server) = &mut session.server else {
            // The coordinator can adopt a worker if its original server
            // exited. Hold the reservation until the registry is reachable.
            drop(services);
            match start_trainer(&launch, &logs).await {
                Ok(server) => {
                    if let Some(session) = &mut manager.lock().await.yuey_training {
                        session.server = Some(server);
                    }
                }
                Err(error) => log::warn!("{error}"),
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        };
        if let Ok(status) = api(server, "", None).await {
            let run = find_run(&status, &id);
            if session.stop_pending
                && run.is_some_and(|run| {
                    run["active"] == true
                        && !matches!(
                            run["state"]["status"].as_str(),
                            Some("review" | "published")
                        )
                })
                && api(server, &format!("/{id}/stop"), Some(json!({})))
                    .await
                    .is_ok()
            {
                session.stop_pending = false;
            }
            if !has_active(&status) {
                // A stop near the end of fitting can arrive after both experts finished.
                let fit_complete = run.is_some_and(|run| run["state"]["status"] == "review");
                let can_advance = advance && (!session.stopping || fit_complete);
                if let Some(next) = next_stage(run, last_post.as_deref(), can_advance) {
                    match api(server, &format!("/{id}/{next}"), Some(json!({}))).await {
                        Ok(_) => {
                            last_post = Some(next.into());
                            attempts = 0;
                        }
                        Err(error) => {
                            attempts += 1;
                            if attempts == 5 {
                                log_coordinator_error(
                                    &run_dir,
                                    &format!("Yuey could not start {next} for {id}. {error}"),
                                );
                                last_post = Some(next.into());
                            }
                        }
                    }
                } else {
                    if let Some(server) = services
                        .yuey_training
                        .take()
                        .and_then(|session| session.server)
                    {
                        if let Err(error) = server.stop().await {
                            log::warn!("Stopping Yuey's training coordinator: {error}");
                        }
                    }
                    services.end_native_workload("yuey", TRAINING);
                    return;
                }
            }
        } else if server.has_exited().unwrap_or(false) {
            session.server = None;
        }
        drop(services);
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

#[derive(Serialize)]
pub struct Track {
    name: String,
    caption: Option<String>,
    /// The recording has lyrics, so a lyrics run trains it as vocal music.
    lyrics: bool,
}

fn dataset_root(path: &str) -> Result<PathBuf, String> {
    if path.trim().is_empty() || !Path::new(path.trim()).is_absolute() {
        return Err("Choose an absolute dataset folder path.".into());
    }
    dataset::canonical_sa3_dataset_root(path)
}

fn audio_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stems = HashSet::new();
    for path in dataset::read_dir_sorted(root)? {
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default();
        if !matches!(extension.to_ascii_lowercase().as_str(), "wav" | "flac") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("A recording name is not UTF-8")?;
        if !fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_file()) {
            return Err(format!(
                "{name} must be a regular recording in the dataset folder."
            ));
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let stem = if cfg!(any(windows, target_os = "macos")) {
            stem.to_lowercase()
        } else {
            stem.into_owned()
        };
        if !stems.insert(stem) {
            return Err(format!(
                "{name} shares a TXT sidecar with another recording."
            ));
        }
        files.push(path);
    }
    Ok(files)
}

fn read_caption(audio: &Path) -> Result<Option<String>, String> {
    let path = audio.with_extension("txt");
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() => fs::read_to_string(&path)
            .map(|text| Some(text.trim_start_matches('\u{feff}').trim().to_owned()))
            .map_err(|error| format!("Could not read {}: {error}", path.display())),
        Ok(_) => Err(format!("{} must be a regular TXT file.", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

/// Yuey reads a recording's lyrics from `<stem>.lyrics.txt` beside it.
fn lyrics_path(audio: &Path) -> PathBuf {
    audio.with_extension("lyrics.txt")
}

/// A recording's lyrics, as written, without a BOM or trailing blank lines.
/// Empty when it has none.
fn read_lyrics(audio: &Path) -> Result<String, String> {
    let path = lyrics_path(audio);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() => fs::read_to_string(&path)
            .map(|text| text.trim_start_matches('\u{feff}').replace("\r\n", "\n").trim().to_owned())
            .map_err(|error| format!("Could not read {}: {error}", path.display())),
        Ok(_) => Err(format!("{} must be a regular TXT file.", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(error.to_string()),
    }
}

#[tauri::command]
pub async fn yuey_dataset_tracks(dataset: String) -> Result<Vec<Track>, String> {
    audio_files(&dataset_root(&dataset)?)?
        .into_iter()
        .map(|audio| {
            Ok(Track {
                name: audio
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into(),
                caption: read_caption(&audio)?,
                lyrics: !read_lyrics(&audio)?.is_empty(),
            })
        })
        .collect()
}

// The prompt editor is SA3's, so these speak its sidecar and auto-label
// shapes. Yuey reads only the WAV and FLAC files at the top of the folder.

/// SA3's sidecar entry, plus the recording's lyrics.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarEntry {
    #[serde(flatten)]
    caption: dataset::Sa3DatasetSidecarEntry,
    lyrics: String,
    lyrics_path: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarUpdate {
    audio_path: String,
    content: String,
    /// New lyrics, or none to leave them as they are. Empty removes them.
    #[serde(default)]
    lyrics: Option<String>,
}

#[derive(Serialize)]
pub struct SidecarSaveResult {
    saved: usize,
    removed: usize,
    entries: Vec<SidecarEntry>,
}

fn sidecar_entries(dataset: &Path) -> Result<Vec<SidecarEntry>, String> {
    audio_files(dataset)?
        .into_iter()
        .map(|audio| {
            let sidecar = audio.with_extension("txt");
            let content = read_caption(&audio)?;
            Ok(SidecarEntry {
                caption: dataset::Sa3DatasetSidecarEntry {
                    relative_path: audio
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into(),
                    audio_path: dataset::user_facing_windows_path(&audio),
                    sidecar_path: dataset::user_facing_windows_path(&sidecar),
                    exists: content.is_some(),
                    content: content.unwrap_or_default(),
                    json_sidecar_exists: false,
                },
                lyrics: read_lyrics(&audio)?,
                lyrics_path: dataset::user_facing_windows_path(&lyrics_path(&audio)),
            })
        })
        .collect()
}

#[tauri::command]
pub async fn yuey_dataset_sidecars(dataset_path: String) -> Result<Vec<SidecarEntry>, String> {
    sidecar_entries(&dataset_root(&dataset_path)?)
}

/// Write `text` to `path` with a trailing newline, or remove the file when
/// it's empty. Returns (saved, removed).
fn write_sidecar(path: &Path, text: &str) -> Result<(usize, usize), String> {
    dataset::check_writable_sidecar(path).map_err(|e| format!("Cannot update {}: {e}", path.display()))?;
    if text.is_empty() {
        if path.is_file() {
            fs::remove_file(path).map_err(|e| format!("Cannot remove {}: {e}", path.display()))?;
            return Ok((0, 1));
        }
        return Ok((0, 0));
    }
    fs::write(path, format!("{text}\n")).map_err(|e| format!("Could not save {}: {e}", path.display()))?;
    Ok((1, 0))
}

#[tauri::command]
pub async fn yuey_save_dataset_sidecars(
    manager: State<'_, ManagerState>,
    dataset_path: String,
    sidecars: Vec<SidecarUpdate>,
) -> Result<SidecarSaveResult, String> {
    let root = dataset_root(&dataset_path)?;
    let files = audio_files(&root)?;
    let services = manager.lock().await;
    if services.has_native_workload("yuey", CAPTION)
        || services.has_native_workload("yuey", TRAINING)
    {
        return Err("Wait for Yuey's active job to finish before editing captions.".into());
    }
    let (mut saved, mut removed) = (0, 0);
    for update in sidecars {
        let name = Path::new(update.audio_path.trim()).file_name();
        let audio = files
            .iter()
            .find(|path| name.is_some() && path.file_name() == name)
            .ok_or("The recording is missing from the dataset")?;
        let (s, r) = write_sidecar(&audio.with_extension("txt"), update.content.trim())?;
        saved += s;
        removed += r;
        if let Some(lyrics) = &update.lyrics {
            let (s, r) = write_sidecar(&lyrics_path(audio), lyrics.replace("\r\n", "\n").trim())?;
            saved += s;
            removed += r;
        }
    }
    drop(services);
    Ok(SidecarSaveResult {
        saved,
        removed,
        entries: sidecar_entries(&root)?,
    })
}

static AUTOLABEL: LazyLock<Mutex<crate::Sa3AutolabelState>> = LazyLock::new(Default::default);

fn autolabel_state() -> crate::Sa3AutolabelState {
    AUTOLABEL.lock().map(|state| state.clone()).unwrap_or_default()
}

fn update_autolabel(update: impl FnOnce(&mut crate::Sa3AutolabelState)) {
    if let Ok(mut state) = AUTOLABEL.lock() {
        update(&mut state);
    }
}

#[tauri::command]
pub async fn yuey_autolabel_availability(
    caption_lm_model: String,
    manager: State<'_, ManagerState>,
    root: State<'_, PathBuf>,
) -> Result<crate::Sa3AutolabelAvailability, String> {
    let model = crate::validate_carey_caption_lm_model(&caption_lm_model)?;
    let mut availability = crate::native_sa3_autolabel_availability(root.inner(), model);
    if manager
        .lock()
        .await
        .migration_launch("carey", crate::carey_models::TIERS[0])
        .is_err()
    {
        availability.carey_built = false;
        availability.available = false;
        availability.blocker =
            Some("Install Carey's C++ runtime from Carey before auto-labeling.".into());
    }
    Ok(availability)
}

#[tauri::command]
pub fn yuey_autolabel_state() -> crate::Sa3AutolabelState {
    autolabel_state()
}

#[tauri::command]
pub fn yuey_cancel_autolabel() -> crate::Sa3AutolabelState {
    if matches!(autolabel_state().status.as_str(), "starting" | "running") {
        CANCEL_CAPTION.store(true, Ordering::Relaxed);
        update_autolabel(|state| state.message = "Cancelling after the current recording".into());
    }
    autolabel_state()
}

/// Caption every recording, replacing its sidecar, as SA3's "auto-label all"
/// does. The editor polls `yuey_autolabel_state` for progress.
#[tauri::command]
pub async fn yuey_start_autolabel(
    dataset_path: String,
    caption_lm_model: String,
    app: AppHandle,
    root: State<'_, PathBuf>,
    manager: State<'_, ManagerState>,
) -> Result<crate::Sa3AutolabelState, String> {
    let caption = CAPTION_LOCK
        .try_lock()
        .map_err(|_| "Yuey auto-labeling is already running.")?;
    CANCEL_CAPTION.store(false, Ordering::Relaxed);
    let root = root.inner();
    crate::storage::ensure_mutations_allowed(root)?;
    let lm_size = crate::carey_caption_lm_size(crate::validate_carey_caption_lm_model(
        &caption_lm_model,
    )?)
    .to_owned();
    let dataset = dataset_root(&dataset_path)?;
    let files = audio_files(&dataset)?;
    if files.is_empty() {
        let state = crate::Sa3AutolabelState {
            status: "completed".into(),
            phase: "done".into(),
            message: "No WAV or FLAC recordings found".into(),
            ..Default::default()
        };
        update_autolabel(|current| *current = state.clone());
        return Ok(state);
    }
    if matches!(
        crate::read_carey_ace_lora_training_state().status.as_str(),
        "starting" | "running"
    ) {
        return Err("Wait for Carey's training to finish before auto-labeling.".into());
    }
    let options = caption::Options {
        dataset,
        lm: carey_caption::lm_file(root, &lm_size)?,
        dit: carey_caption::caption_dit(root)?,
        vae: carey_caption::caption_vae(root)?,
        overwrite: true,
        bpm_analysis: true,
        key_analysis: true,
        trigger: String::new(),
    };
    let scratch =
        gary4local_core::lora_library::checked_dir(root, &["yuey", "training", "caption"])?;
    let launch = {
        let mut services = manager.lock().await;
        if services.is_running("yuey") {
            return Err("Stop Yuey generation before auto-labeling.".into());
        }
        if services.has_native_workload("yuey", TRAINING) {
            return Err("Wait for Yuey's active run to finish before auto-labeling.".into());
        }
        let (_, _, launch) = services.migration_launch("carey", crate::carey_models::TIERS[0])?;
        if services.is_running("carey") {
            services.stop("carey")?;
        }
        if let Some(blocker) = services.native_mutation_blocker("carey") {
            return Err(format!("Cannot auto-label: {blocker}."));
        }
        services.begin_native_workload("yuey", CAPTION, "Yuey auto-label")?;
        if let Err(error) =
            services.begin_native_workload("carey", "native-autolabel", "Yuey auto-label")
        {
            services.end_native_workload("yuey", CAPTION);
            return Err(error);
        }
        let _ = app.emit("services-updated", services.get_service_info());
        launch
    };
    let total = files.len() as u32;
    update_autolabel(|state| {
        *state = crate::Sa3AutolabelState {
            status: "running".into(),
            phase: "loading-model".into(),
            message: "Loading caption models".into(),
            total,
            ..Default::default()
        }
    });
    let manager = manager.inner().clone();
    tauri::async_runtime::spawn(async move {
        let _caption = caption;
        let result = async {
            let server = PrivateServer::start(&launch, &scratch, "Yuey captioner", &[]).await?;
            let endpoint = caption::CaptionEndpoint {
                client: &server.client,
                base: &server.base,
            };
            let labeled = caption::label_yuey_dataset(
                &endpoint,
                &options,
                &files,
                &scratch,
                |event| {
                    if CANCEL_CAPTION.load(Ordering::Relaxed) {
                        return;
                    }
                    let current = dataset::user_facing_windows_path(&files[event.index - 1]);
                    update_autolabel(|state| {
                        state.phase = "analyzing".into();
                        state.message = format!("Analyzing {}", event.name);
                        state.current_path = current;
                        state.done = (event.index - 1) as u32;
                    });
                },
                || CANCEL_CAPTION.load(Ordering::Relaxed),
            )
            .await;
            let stopped = server.stop().await;
            labeled.and(stopped)
        }
        .await;
        let cancelled = CANCEL_CAPTION.load(Ordering::Relaxed);
        update_autolabel(|state| {
            state.current_path.clear();
            match result {
                _ if cancelled => {
                    state.status = "cancelled".into();
                    state.phase = "cancelled".into();
                    state.message = "Auto-label cancelled".into();
                }
                Ok(()) => {
                    state.status = "completed".into();
                    state.phase = "done".into();
                    state.message =
                        format!("Auto-labeled {total} recording{}", if total == 1 { "" } else { "s" });
                    state.done = total;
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
        services.end_native_workload("yuey", CAPTION);
        let _ = app.emit("services-updated", services.get_service_info());
    });
    Ok(autolabel_state())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_run_advances_through_idle_boundaries_and_honors_stop() {
        let mut run = json!({"active": true, "state": {"status": "ready"}});
        assert_eq!(next_stage(Some(&run), None, true), None);
        run["active"] = json!(false);
        assert_eq!(next_stage(Some(&run), None, true), Some("train"));
        assert_eq!(next_stage(Some(&run), None, false), None);
        assert_eq!(next_stage(Some(&run), Some("train"), true), None);
        run["state"]["status"] = json!("review");
        assert_eq!(next_stage(Some(&run), Some("train"), true), Some("publish"));
        assert_eq!(next_stage(Some(&run), Some("publish"), true), None);
        for status in ["failed", "stopped", "published"] {
            run["state"]["status"] = json!(status);
            assert_eq!(next_stage(Some(&run), None, true), None);
        }
    }

    #[test]
    fn only_an_explicit_none_trains_without_the_companion() {
        assert!(!trains_on_companion(&json!({"companion": "none"})));
        assert!(trains_on_companion(&json!({"companion": "instrumental"})));
        // Older runtimes ignore the key and always train on the companion.
        assert!(trains_on_companion(&json!({})));
        assert!(has_companion(&json!({"models": {"companion": "/m/c.gguf"}})));
        assert!(!has_companion(&json!({"models": {}})));
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gary-yuey-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn only_folders_in_our_run_root_count_as_runs() {
        let root = temp("managed");
        let run = run_root(&root).join("style_kev_1");
        fs::create_dir_all(&run).unwrap();
        assert_eq!(managed_run(&root, &run), Some(run.canonicalize().unwrap()));
        // Nested folders, the run root itself, folders elsewhere and
        // missing ones are never deleted.
        let nested = run.join("data");
        fs::create_dir_all(&nested).unwrap();
        assert_eq!(managed_run(&root, &nested), None);
        assert_eq!(managed_run(&root, &run_root(&root)), None);
        let elsewhere = root.join("datasets").join("billie");
        fs::create_dir_all(&elsewhere).unwrap();
        assert_eq!(managed_run(&root, &elsewhere), None);
        assert_eq!(managed_run(&root, &run_root(&root).join("gone")), None);
        assert_eq!(managed_run(&root, &run.join("..").join("..").join("..").join("..").join("datasets").join("billie")), None);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn lyrics_sidecars_round_trip_beside_the_recording() {
        let root = temp("lyrics");
        let audio = root.join("bad guy.wav");
        fs::write(&audio, b"RIFF").unwrap();
        assert_eq!(lyrics_path(&audio), root.join("bad guy.lyrics.txt"));
        assert_eq!(read_lyrics(&audio).unwrap(), "");
        let written = "[Verse]\r\nfirst line\r\n\r\n[Chorus]\r\nsecond line";
        assert_eq!(write_sidecar(&lyrics_path(&audio), written.replace("\r\n", "\n").trim()).unwrap(), (1, 0));
        assert_eq!(fs::read_to_string(lyrics_path(&audio)).unwrap(), "[Verse]\nfirst line\n\n[Chorus]\nsecond line\n");
        fs::write(lyrics_path(&audio), "\u{feff}[Verse]\r\nla\r\n\r\n").unwrap();
        assert_eq!(read_lyrics(&audio).unwrap(), "[Verse]\nla");
        assert_eq!(write_sidecar(&lyrics_path(&audio), "").unwrap(), (0, 1));
        assert!(!lyrics_path(&audio).exists());
        assert_eq!(write_sidecar(&lyrics_path(&audio), "").unwrap(), (0, 0));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn history_is_readable_without_a_running_server_or_installed_runtime() {
        let root = std::env::temp_dir().join(format!(
            "gary-yuey-offline-history-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        assert!(read_history(&root).unwrap().is_empty());
        let run = run_root(&root).join("saved_style");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("request.json"), r#"{"name":"Saved style"}"#).unwrap();
        fs::write(
            run.join("state.json"),
            r#"{"status":"ready","stage":"dataset-review"}"#,
        )
        .unwrap();
        let history = read_history(&root).unwrap();
        assert_eq!(
            history,
            vec![json!({
                "id": "saved_style",
                "request": {"name": "Saved style"},
                "state": {"status": "ready", "stage": "dataset-review"},
                "active": false,
            })]
        );
        fs::write(run.join("ar-fit-1.log"), "AR step 28\n").unwrap();
        fs::write(
            run.join("state.json"),
            r#"{"status":"failed","error":"Native checkpoint failed"}"#,
        )
        .unwrap();
        let log = training_log(&run).unwrap();
        assert!(log.contains("ar-fit-1.log"));
        assert!(log.contains("AR step 28"));
        assert!(log.ends_with("Native checkpoint failed"));
        fs::remove_dir_all(root).unwrap();
    }
}
