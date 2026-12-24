//! Native services: prebuilt GGML servers that gary4local downloads for the
//! machine's GPU instead of building a Python environment.
//!
//! A service's package is a core zip (the executable, ggml, and every CPU
//! variant) plus at most one GPU backend zip unpacked beside it. ggml loads
//! whichever backend DLL sits next to the executable, so an NVIDIA machine and
//! an AMD machine run the same binary with a different DLL. Shared runtimes
//! such as the CUDA redistributables are installed once, outside any service,
//! and put on PATH for the services that need them.

use crate::manifest::{NativeDef, NativePackage};
use crate::service_manager::{BuildInfo, ServiceInfo, ServiceManager};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::Emitter;
use tokio::sync::Mutex;

pub const NATIVE_DIR: &str = "native";
const STAMP_FILE: &str = "gary-native.json";
const PROPS_FILE: &str = "props.json";
const RUNTIMES_DIR: &str = "native-runtimes";
const RUNTIME_STAMP_FILE: &str = "gary-runtime.json";
/// Detect the GPU, fetch the core, fetch the backend, unpack, check it runs.
pub const INSTALL_STEPS: usize = 5;
// Shared CUDA packs and verified download files must not be staged/swapped by
// two service installers concurrently. Build statuses still reserve each
// consumer's bundle before an install waits here.
static INSTALL_LOCK: Mutex<()> = Mutex::const_new(());

pub async fn mutation_guard() -> tokio::sync::MutexGuard<'static, ()> {
    INSTALL_LOCK.lock().await
}

const NATIVE_APPLICATION_CONTROL_HELP: &str = "Windows got a little overprotective and blocked this service's runtime from starting.\n\nOpen Windows Security -> App & browser control -> Smart App Control settings, temporarily turn Smart App Control off, then install the runtime again. You can turn it back on afterward.";

/// Engine versions can stay the same across numbered Linux previews. New
/// installs also pin their archive identities; legacy stamps retain their
/// version-based compatibility until they are next installed.
pub fn installed_packages_match(native_dir: &Path, def: &NativeDef) -> bool {
    let Some(stamp) = read_stamp(native_dir) else {
        return false;
    };
    if stamp.core_sha256.is_none() && stamp.backend_sha256.is_none() {
        return true;
    }
    let (Some(core), Some(backend)) = (&stamp.core_sha256, &stamp.backend_sha256) else {
        return false;
    };
    let Some(platform) = def.platforms.get(current_platform()) else {
        return false;
    };
    let Some(expected) = platform.backends.get(&stamp.backend) else {
        return false;
    };
    core.eq_ignore_ascii_case(&platform.core.sha256)
        && backend.eq_ignore_ascii_case(&expected.sha256)
}

pub use gary4local_core::runtime::current_platform;

// ---------------------------------------------------------------------------
// What is installed

/// Written beside the executable once a runtime is unpacked and checked.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NativeStamp {
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub requested_backend: String,
    #[serde(default)]
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub runtimes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_sha256: Option<String>,
}

fn read_stamp(native_dir: &Path) -> Option<NativeStamp> {
    let raw = std::fs::read_to_string(native_dir.join(STAMP_FILE)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub use gary4local_core::runtime::{NativeInstall, NativeLaunch};

fn env_suffix(service_id: &str) -> String {
    service_id.to_ascii_uppercase().replace('-', "_")
}

/// A developer can point a service at a local build instead of a downloaded
/// package, e.g. `GARY4LOCAL_NATIVE_DIR_YUEY=C:\dev\yue2.cpp\build-cuda\bin\Release`.
/// `GARY4LOCAL_NATIVE_BACKEND_YUEY` then picks the device; it defaults to auto.
fn dev_override(service_id: &str, executable: &str) -> Option<NativeInstall> {
    let suffix = env_suffix(service_id);
    let dir = std::env::var_os(format!("GARY4LOCAL_NATIVE_DIR_{suffix}")).map(PathBuf::from)?;
    if !dir.join(gary4local_core::runtime::executable_name(executable)).is_file() {
        return None;
    }
    let backend = std::env::var(format!("GARY4LOCAL_NATIVE_BACKEND_{suffix}"))
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| "auto".to_string());
    Some(NativeInstall {
        dir,
        backend,
        runtimes: Vec::new(),
        version: None,
        fallback_reason: None,
    })
}

pub fn installed(service_id: &str, native_dir: &Path, executable: &str) -> Option<NativeInstall> {
    if let Some(install) = dev_override(service_id, executable) {
        return Some(install);
    }
    let stamp = read_stamp(native_dir)?;
    if !native_dir.join(gary4local_core::runtime::executable_name(executable)).is_file() {
        return None;
    }
    Some(NativeInstall {
        dir: native_dir.to_path_buf(),
        backend: stamp.backend,
        runtimes: stamp.runtimes,
        version: Some(stamp.version),
        fallback_reason: stamp.fallback_reason,
    })
}

pub fn runtime_dir(runtime_root: &Path, name: &str) -> PathBuf {
    runtimes_root(runtime_root).join(name)
}

/// Where the shared runtimes (the CUDA pack) are installed, one folder each.
pub fn runtimes_root(runtime_root: &Path) -> PathBuf {
    runtime_root.join(RUNTIMES_DIR)
}

/// The shared runtimes an installed native service was set up with, from its
/// stamp. Empty when nothing is installed there.
pub fn installed_runtimes(native_dir: &Path) -> Vec<String> {
    read_stamp(native_dir)
        .map(|stamp| stamp.runtimes)
        .unwrap_or_default()
}

/// The service's env with `${NATIVE_BACKEND}` filled in. Anything still
/// holding a template is dropped, as for Python services.
pub fn launch_env(template: &[(String, String)], backend: &str) -> Vec<(String, String)> {
    template
        .iter()
        .map(|(key, value)| (key.clone(), value.replace("${NATIVE_BACKEND}", backend)))
        .filter(|(_, value)| !value.is_empty() && !value.contains("${"))
        .collect()
}

/// PATH with the named shared runtimes in front, so a backend DLL's imports
/// (cudart, cuBLAS) resolve from them. None when nothing needs adding.
pub fn path_with_runtimes(runtime_root: &Path, runtimes: &[String]) -> Option<OsString> {
    if runtimes.is_empty() {
        return None;
    }
    let mut dirs: Vec<PathBuf> = runtimes
        .iter()
        .map(|name| runtime_dir(runtime_root, name))
        .collect();
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    std::env::join_paths(dirs).ok()
}

pub fn spawn_error_message(service: &str, error: &std::io::Error) -> String {
    let message = error.to_string();
    if crate::is_windows_application_control_block(&message) {
        NATIVE_APPLICATION_CONTROL_HELP.to_string()
    } else {
        format!("Failed to start {service}: {message}")
    }
}

// ---------------------------------------------------------------------------
// Choosing a backend

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuAdapter {
    pub name: String,
    pub vendor: GpuVendor,
}

fn vendor_of(pnp_device_id: &str, name: &str) -> GpuVendor {
    let pnp = pnp_device_id.to_ascii_uppercase();
    if let Some(index) = pnp.find("VEN_") {
        match pnp.get(index + 4..index + 8) {
            Some("10DE") => return GpuVendor::Nvidia,
            Some("1002") | Some("1022") => return GpuVendor::Amd,
            Some("8086") => return GpuVendor::Intel,
            _ => {}
        }
    }
    let name = name.to_ascii_lowercase();
    if name.contains("nvidia") || name.contains("geforce") {
        GpuVendor::Nvidia
    } else if name.contains("radeon") || name.contains("amd ") {
        GpuVendor::Amd
    } else if name.contains("intel") {
        GpuVendor::Intel
    } else {
        GpuVendor::Other
    }
}

/// Parse `Get-CimInstance Win32_VideoController | ConvertTo-Json`, which is a
/// bare object for one adapter and an array for several.
fn parse_video_controllers(raw: &str) -> Result<Vec<GpuAdapter>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let value: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|error| format!("could not read the GPU list ({error})"))?;
    let items = match value {
        serde_json::Value::Array(items) => items,
        other => vec![other],
    };
    Ok(items
        .iter()
        .map(|item| {
            let name = item
                .get("Name")
                .and_then(|value| value.as_str())
                .unwrap_or("unknown display adapter")
                .trim()
                .to_string();
            let pnp = item
                .get("PNPDeviceID")
                .and_then(|value| value.as_str())
                .unwrap_or("");
            GpuAdapter {
                vendor: vendor_of(pnp, &name),
                name,
            }
        })
        .collect())
}

#[cfg(target_os = "windows")]
pub async fn detect_gpus() -> Result<Vec<GpuAdapter>, String> {
    let mut cmd = tokio::process::Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-CimInstance -ClassName Win32_VideoController | Select-Object Name, PNPDeviceID | ConvertTo-Json -Compress",
    ]);
    crate::hide_console_window(&mut cmd);
    let output = tokio::time::timeout(Duration::from_secs(30), cmd.output())
        .await
        .map_err(|_| "the GPU query did not answer within 30 seconds".to_string())?
        .map_err(|error| format!("the GPU query could not run: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "the GPU query failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    parse_video_controllers(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(target_os = "macos")]
pub async fn detect_gpus() -> Result<Vec<GpuAdapter>, String> {
    Ok(vec![GpuAdapter {
        name: "Apple GPU".to_string(),
        vendor: GpuVendor::Apple,
    }])
}

/// PCI sysfs works without a display server, Vulkan tools, or nvidia-smi.
/// Only display-class devices count: NVIDIA PCI bridges on Spark are not GPUs.
#[cfg(any(target_os = "linux", test))]
fn linux_gpus(pci_devices: &Path) -> Result<Vec<GpuAdapter>, String> {
    let entries = std::fs::read_dir(pci_devices)
        .map_err(|error| format!("cannot enumerate {}: {error}", pci_devices.display()))?;
    let mut adapters = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot read a PCI device: {error}"))?;
        let dir = entry.path();
        let class = std::fs::read_to_string(dir.join("class")).unwrap_or_default();
        if !class.trim().starts_with("0x03") {
            continue;
        }
        let vendor_id = std::fs::read_to_string(dir.join("vendor")).unwrap_or_default();
        let (vendor, label) = match vendor_id.trim() {
            "0x10de" => (GpuVendor::Nvidia, "NVIDIA"),
            "0x1002" => (GpuVendor::Amd, "AMD"),
            "0x8086" => (GpuVendor::Intel, "Intel"),
            _ => (GpuVendor::Other, "Unknown"),
        };
        adapters.push(GpuAdapter {
            name: format!("{label} GPU (PCI {})", entry.file_name().to_string_lossy()),
            vendor,
        });
    }
    adapters.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(adapters)
}

#[cfg(target_os = "linux")]
pub async fn detect_gpus() -> Result<Vec<GpuAdapter>, String> {
    linux_gpus(Path::new("/sys/bus/pci/devices"))
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
pub async fn detect_gpus() -> Result<Vec<GpuAdapter>, String> {
    Ok(Vec::new())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendChoice {
    pub backend: String,
    pub reason: String,
}

/// Used when a service's manifest names no preference.
const DEFAULT_BACKEND_ORDER: &[&str] = &["cuda", "metal", "vulkan"];

/// The backends to try, best first. A backend chosen in settings is the only
/// candidate, so if it fails the install fails loudly. "auto" lists every
/// published backend this machine's GPUs can run, in the service's `prefer`
/// order, so a backend that does not come up falls through to the next.
///
/// There is no CPU runtime. The native models take minutes per song on a GPU,
/// so on a CPU they would only look broken; a machine without a supported GPU
/// is told so instead.
pub fn resolve_backends(
    preference: &str,
    adapters: &[GpuAdapter],
    offered: &[String],
    prefer: &[String],
) -> Result<Vec<BackendChoice>, String> {
    let offers = |backend: &str| offered.iter().any(|name| name == backend);
    let preference = preference.trim().to_ascii_lowercase();
    if !preference.is_empty() && preference != "auto" {
        if offers(&preference) {
            return Ok(vec![BackendChoice {
                backend: preference,
                reason: "chosen in settings".to_string(),
            }]);
        }
        let mut available = offered.to_vec();
        available.sort();
        return Err(format!(
            "the {preference} backend is not published for {} (available: {})",
            current_platform(),
            available.join(", ")
        ));
    }

    let first = |vendor: GpuVendor| adapters.iter().find(|adapter| adapter.vendor == vendor);
    // The GPU each backend would run on here, if any.
    let runs_on = |backend: &str| match backend {
        "cuda" => first(GpuVendor::Nvidia),
        "metal" => first(GpuVendor::Apple),
        "vulkan" => first(GpuVendor::Amd)
            .or_else(|| first(GpuVendor::Nvidia))
            .or_else(|| first(GpuVendor::Intel)),
        _ => None,
    };
    let order: Vec<&str> = if prefer.is_empty() {
        DEFAULT_BACKEND_ORDER.to_vec()
    } else {
        prefer.iter().map(String::as_str).collect()
    };

    let mut choices: Vec<BackendChoice> = Vec::new();
    for &backend in &order {
        if !offers(backend) || choices.iter().any(|choice| choice.backend == backend) {
            continue;
        }
        if let Some(gpu) = runs_on(backend) {
            choices.push(BackendChoice {
                backend: backend.to_string(),
                reason: format!("GPU: {}", gpu.name),
            });
        }
    }
    if choices.is_empty() && adapters.is_empty() {
        // Listing GPUs failed, which says nothing about whether one is here.
        // Try each backend and let the runtime check decide.
        for &backend in &order {
            if offers(backend) && !choices.iter().any(|choice| choice.backend == backend) {
                choices.push(BackendChoice {
                    backend: backend.to_string(),
                    reason: "no GPU was listed, so trying each backend".to_string(),
                });
            }
        }
    }
    if choices.is_empty() {
        let found: Vec<&str> = adapters
            .iter()
            .map(|adapter| adapter.name.as_str())
            .collect();
        return Err(format!(
            "this needs an NVIDIA, AMD, or Intel GPU, and none was found (found: {})",
            found.join(", ")
        ));
    }
    Ok(choices)
}

// ---------------------------------------------------------------------------
// Downloading and verifying

pub(crate) use gary4local_core::download::partial_path;
pub use gary4local_core::download::{download_verified, is_sha256, parse_sha256sums, sha256_file};

/// Unpack every entry of `archive` under `into`, refusing any entry whose path
/// would land outside it.
pub use gary4local_core::runtime::extract_zip;

/// Move `staging` to `target`, keeping the old `target` until the new one is
/// in place so a failed swap leaves a working install behind.
fn replace_dir(staging: &Path, target: &Path) -> Result<(), String> {
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let retired = target.with_file_name(format!("{name}.old"));
    if retired.exists() {
        std::fs::remove_dir_all(&retired)
            .map_err(|error| format!("cannot clear {}: {error}", retired.display()))?;
    }
    if target.exists() {
        std::fs::rename(target, &retired).map_err(|error| {
            format!(
                "cannot replace {}: {error}. Stop anything using it and try again.",
                target.display()
            )
        })?;
    }
    if let Err(error) = std::fs::rename(staging, target) {
        let _ = std::fs::rename(&retired, target);
        return Err(format!("cannot move the new runtime into place: {error}"));
    }
    let _ = std::fs::remove_dir_all(&retired);
    Ok(())
}

// ---------------------------------------------------------------------------
// Checking what came up

/// Run the executable's one-shot `--props` probe, which reports the GGML
/// devices that actually initialised without starting the service.
async fn probe(
    exe: &Path,
    env: &[(String, String)],
    path: Option<OsString>,
    ace_legacy: bool,
) -> Result<serde_json::Value, String> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg(if ace_legacy { "--help" } else { "--props" })
        .envs(
            env.iter()
                .map(|(key, value)| (key.as_str(), value.as_str())),
        )
        .kill_on_drop(true);
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    crate::hide_console_window(&mut cmd);
    let output = tokio::time::timeout(Duration::from_secs(120), cmd.output())
        .await
        .map_err(|_| "the runtime check did not finish within two minutes".to_string())?
        .map_err(|error| spawn_error_message("the runtime check", &error))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    if let Some(reason) = loader_failure(output.status.code()) {
        return Err(format!("the runtime check could not start: {reason}"));
    }
    if !output.status.success() {
        return Err(format!(
            "the runtime check exited with {}: {}",
            output.status,
            tail(&stderr, 1500)
        ));
    }
    if ace_legacy { return gary4local_core::runtime::acemusic_legacy_probe(&output); }
    serde_json::from_slice(&output.stdout).map_err(|error| {
        format!(
            "the runtime check printed something other than JSON ({error}): {}",
            tail(&String::from_utf8_lossy(&output.stdout), 500)
        )
    })
}

/// Why Windows' loader refused to start a native executable, from the
/// status it exits with when a DLL it imports is missing or wrong, before any
/// of the service's own code runs. Packages carry their Visual C++ runtime,
/// so this means a damaged install or a package from before they did.
pub fn loader_failure(code: Option<i32>) -> Option<&'static str> {
    match code? as u32 {
        0xC000_0135 => Some("Windows could not find a DLL it needs. Reinstall the runtime."),
        0xC000_0139 => Some(
            "a DLL it loaded is missing a function it needs, usually an outdated copy. Reinstall the runtime.",
        ),
        0xC000_007B => Some("a DLL it loaded is not a 64-bit Windows DLL. Reinstall the runtime."),
        _ => None,
    }
}

fn tail(text: &str, max: usize) -> &str {
    let text = text.trim();
    if text.len() <= max {
        return text;
    }
    let mut start = text.len() - max;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

fn devices(props: &serde_json::Value) -> Vec<&serde_json::Value> {
    props
        .get("devices")
        .and_then(|value| value.as_array())
        .map(|devices| devices.iter().collect())
        .unwrap_or_default()
}

/// ggml names its registries CUDA, Vulkan, Metal, and CPU.
fn props_has_backend(props: &serde_json::Value, backend: &str) -> bool {
    devices(props).iter().any(|device| {
        gary4local_core::runtime::is_generation_gpu(device) && device
            .get("backend")
            .and_then(|value| value.as_str())
            .is_some_and(|name| gary4local_core::runtime::backend_matches(name, backend))
    })
}

fn describe_devices(props: &serde_json::Value) -> Vec<String> {
    devices(props)
        .iter()
        .map(|device| {
            let text = |key: &str| {
                device
                    .get(key)
                    .and_then(|value| value.as_str())
                    .unwrap_or("?")
            };
            let total = device
                .get("memory_total_bytes")
                .and_then(|value| value.as_u64())
                .unwrap_or(0);
            format!(
                "  {} {} ({}, {:.1} GiB)",
                text("backend"),
                text("description"),
                text("type"),
                total as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// What the UI shows

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeDevice {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub memory_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeRuntimeInfo {
    pub service_id: String,
    pub installed: bool,
    pub dev_override: bool,
    pub version: Option<String>,
    pub manifest_version: String,
    pub backend: Option<String>,
    pub preference: String,
    pub fallback_reason: Option<String>,
    pub offered_backends: Vec<String>,
    pub devices: Vec<NativeDevice>,
    pub recommended_encoding: Option<String>,
    /// Memory on the device the server selected, when its probe reports it.
    pub selected_memory_bytes: Option<u64>,
    /// That device's name, e.g. "NVIDIA GeForce RTX 5070 Laptop GPU".
    pub selected_device_name: Option<String>,
}

pub fn runtime_info(
    service_id: &str,
    native_dir: &Path,
    def: &NativeDef,
    preference: String,
) -> NativeRuntimeInfo {
    let install = installed(service_id, native_dir, &def.executable);
    let props: Option<serde_json::Value> = install
        .as_ref()
        .and_then(|install| std::fs::read_to_string(install.dir.join(PROPS_FILE)).ok())
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let mut offered_backends: Vec<String> = def
        .platforms
        .get(current_platform())
        .map(|platform| platform.backends.keys().cloned().collect())
        .unwrap_or_default();
    offered_backends.sort();

    let devices = props
        .as_ref()
        .map(|props| {
            devices(props)
                .iter()
                .map(|device| {
                    let text = |key: &str| {
                        device
                            .get(key)
                            .and_then(|value| value.as_str())
                            .unwrap_or("")
                            .to_string()
                    };
                    NativeDevice {
                        name: text("description"),
                        backend: text("backend"),
                        device_type: text("type"),
                        memory_total_bytes: device
                            .get("memory_total_bytes")
                            .and_then(|value| value.as_u64())
                            .unwrap_or(0),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let recommended_encoding = props.as_ref().and_then(|props| {
        props
            .pointer("/hardware/recommended_encoding")
            .and_then(|value| value.as_str())
            .map(str::to_string)
    });

    NativeRuntimeInfo {
        service_id: service_id.to_string(),
        installed: install.is_some(),
        dev_override: install
            .as_ref()
            .is_some_and(|install| install.version.is_none()),
        version: install.as_ref().and_then(|install| install.version.clone()),
        manifest_version: def.version.clone(),
        backend: install.as_ref().map(|install| install.backend.clone()),
        preference,
        fallback_reason: install.and_then(|install| install.fallback_reason),
        offered_backends,
        devices,
        recommended_encoding,
        selected_memory_bytes: props
            .as_ref()
            .and_then(|props| props.pointer("/hardware/memory_total_bytes"))
            .and_then(|value| value.as_u64())
            .filter(|bytes| *bytes > 0),
        selected_device_name: props.as_ref().and_then(|props| {
            let selected = props.pointer("/hardware/selected_device")?.as_str()?;
            self::devices(props)
                .into_iter()
                .find(|device| device.get("name").and_then(|name| name.as_str()) == Some(selected))?
                .get("description")?
                .as_str()
                .map(str::to_string)
        }),
    }
}

/// Memory on the GPU the installed backend runs on, from the install probe:
/// the device the server selected when the probe names it. Otherwise the
/// largest dedicated GPU of that backend, which a server picks before an
/// integrated one; an integrated GPU reports shared system memory, which
/// would recommend models no dedicated card beside it could hold.
pub fn accelerator_memory(info: &NativeRuntimeInfo) -> Option<u64> {
    if let Some(bytes) = info.selected_memory_bytes {
        return Some(bytes);
    }
    let backend = info.backend.as_deref()?.to_ascii_lowercase();
    let largest = |kind: &str| {
        info.devices
            .iter()
            .filter(|device| {
                gary4local_core::runtime::backend_matches(&device.backend, &backend)
                    && device.device_type.eq_ignore_ascii_case(kind)
            })
            .map(|device| device.memory_total_bytes)
            .max()
            .filter(|bytes| *bytes > 0)
    };
    largest("gpu").or_else(|| largest("igpu"))
}

/// The encoding the last runtime check recommended for this machine's memory.
pub fn recommended_encoding(native_dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(native_dir.join(PROPS_FILE)).ok()?;
    let props: serde_json::Value = serde_json::from_str(&raw).ok()?;
    props
        .pointer("/hardware/recommended_encoding")
        .and_then(|value| value.as_str())
        .map(str::to_string)
}

// ---------------------------------------------------------------------------
// Installing

/// Build-log and status plumbing shared with the Python build pipeline.
#[derive(Clone)]
struct Reporter {
    manager: Arc<Mutex<ServiceManager>>,
    event_sink: Option<ServiceEventSink>,
    service_id: String,
}

type ServiceEventSink = Arc<dyn Fn(Vec<ServiceInfo>) + Send + Sync>;

impl Reporter {
    async fn emit(&self) {
        let info = self.manager.lock().await.get_service_info();
        if let Some(sink) = &self.event_sink {
            sink(info);
        }
    }

    async fn step(&self, step: usize, label: &str) {
        {
            let mut mgr = self.manager.lock().await;
            mgr.set_build_step(&self.service_id, step, label);
            mgr.append_build_log(&self.service_id, &format!("\n--- {label} ---"));
        }
        self.emit().await;
    }

    async fn log(&self, line: &str) {
        self.manager
            .lock()
            .await
            .append_build_log(&self.service_id, line);
        self.emit().await;
    }

    /// A download callback that rewrites the step label at most a few times a
    /// second. It never waits for the lock: a skipped update costs nothing.
    fn progress(&self, step: usize, label: String) -> impl FnMut(u64, Option<u64>) + Send {
        let reporter = self.clone();
        let mut last = Instant::now() - Duration::from_secs(1);
        move |received, total| {
            if last.elapsed() < Duration::from_millis(250) && total != Some(received) {
                return;
            }
            last = Instant::now();
            let text = match total {
                Some(total) if total > 0 => format!(
                    "{label} {:.0}% ({:.0}/{:.0} MB)",
                    received as f64 * 100.0 / total as f64,
                    received as f64 / 1e6,
                    total as f64 / 1e6
                ),
                _ => format!("{label} ({:.0} MB)", received as f64 / 1e6),
            };
            if let Ok(mut mgr) = reporter.manager.try_lock() {
                mgr.set_build_step(&reporter.service_id, step, &text);
                let info = mgr.get_service_info();
                drop(mgr);
                if let Some(sink) = &reporter.event_sink {
                    sink(info);
                }
            }
        }
    }
}

/// Where a package comes from and the hash it must have.
struct PackageSource {
    file_name: String,
    url: String,
    sha256: String,
    /// Set when `GARY4LOCAL_NATIVE_PACKAGE_DIR` supplies the file.
    local: Option<PathBuf>,
}

/// The entry in a local package folder's SHA256SUMS for `file_name`. A runtime
/// pack built on a developer's machine is named for that machine's toolkit
/// (`cudart-12.8.0-...`), not the one the manifest pins (`cudart-12.8.1-...`),
/// so for a runtime the one pack named for its compatibility class stands in.
fn local_entry<'a>(
    sums: &'a HashMap<String, String>,
    file_name: &str,
    runtime: Option<&str>,
) -> Option<(&'a String, &'a String)> {
    if let Some(found) = sums.get_key_value(file_name) {
        return Some(found);
    }
    let runtime = runtime?;
    let suffix = format!("-{}.zip", current_platform());
    let mut matches = sums.iter().filter(|(name, _)| {
        name.strip_prefix(runtime)
            .is_some_and(|rest| rest.starts_with(['-', '.']) && rest.ends_with(&suffix))
    });
    let found = matches.next()?;
    if matches.next().is_some() {
        return None; // two candidates: better to say so than to guess
    }
    Some(found)
}

/// `GARY4LOCAL_NATIVE_PACKAGE_DIR` names a folder of packages built by a
/// repo's `ci/package-windows.ps1`, so the install flow can be exercised
/// before a release exists. Hashes then come from that folder's SHA256SUMS.
/// `runtime` names the shared runtime a package is, if it is one.
fn package_source(package: &NativePackage, runtime: Option<&str>) -> Result<PackageSource, String> {
    let file_name = package
        .url
        .rsplit('/')
        .next()
        .filter(|name| !name.is_empty())
        .ok_or_else(|| format!("the manifest has no file name in {}", package.url))?
        .to_string();

    if let Some(dir) = std::env::var_os("GARY4LOCAL_NATIVE_PACKAGE_DIR").map(PathBuf::from) {
        let sums = read_local_package_sums(&dir, current_platform())?;
        let (name, sha256) = local_entry(&sums, &file_name, runtime)
            .ok_or_else(|| format!("{} has no entry for {file_name}", dir.display()))?;
        return Ok(PackageSource {
            local: Some(dir.join(name)),
            url: package.url.clone(),
            file_name: name.clone(),
            sha256: sha256.clone(),
        });
    }

    if !is_sha256(&package.sha256) {
        return Err(format!(
            "{file_name} has no published checksum in this build's manifest, so it will not be installed. This build was made before that release was pinned."
        ));
    }
    Ok(PackageSource {
        url: package.url.clone(),
        sha256: package.sha256.to_ascii_lowercase(),
        file_name,
        local: None,
    })
}

fn read_local_package_sums(dir: &Path, platform: &str) -> Result<HashMap<String, String>, String> {
    let specific = dir.join(format!("SHA256SUMS-{platform}"));
    let path = if specific.is_file() { specific } else { dir.join("SHA256SUMS") };
    std::fs::read_to_string(&path)
        .map(|raw| parse_sha256sums(&raw))
        .map_err(|error| format!("cannot read {}: {error}", path.display()))
}

/// Make the darius card available for a developer's verified local runtime pair,
/// using the same override as the other desktop runtime installers.
pub(crate) fn local_darius_preview(dir: &Path, platform: &str) -> Option<crate::manifest::ServiceDef> {
    if !matches!(platform, "windows-x64" | "linux-x64" | "linux-arm64") {
        return None;
    }
    let mut service = gary4local_core::service::Service::Darius.definition().clone();
    let native = service.native.as_mut()?;
    let sums = read_local_package_sums(dir, platform).ok()?;
    let file = |suffix| {
        let name = format!("darius-{}-{platform}-{suffix}.zip", native.version);
        let sha256 = sums.get(&name)?.clone();
        (is_sha256(&sha256) && dir.join(&name).is_file()).then_some(NativePackage {
            url: name,
            sha256,
            requires: Vec::new(),
        })
    };
    let core = file("core")?;
    let vulkan = file("vulkan")?;
    native.platforms.insert(platform.to_string(), crate::manifest::NativePlatform {
        core,
        backends: HashMap::from([("vulkan".into(), vulkan)]),
        prefer: vec!["vulkan".into()],
    });
    Some(service)
}

async fn fetch(
    reporter: &Reporter,
    client: &reqwest::Client,
    source: &PackageSource,
    downloads: &Path,
    step: usize,
    label: &str,
    fetched: &mut Vec<PathBuf>,
) -> Result<PathBuf, String> {
    reporter.step(step, label).await;
    if let Some(local) = &source.local {
        reporter
            .log(&format!("using local package {}", local.display()))
            .await;
        let actual = sha256_file(local).await?;
        if actual != source.sha256 {
            return Err(format!(
                "{} does not match its SHA256SUMS entry",
                local.display()
            ));
        }
        return Ok(local.clone());
    }

    reporter.log(&format!("$ GET {}", source.url)).await;
    let dest = downloads.join(&source.file_name);
    let mut on_progress = reporter.progress(step, label.to_string());
    download_verified(
        client,
        &source.url,
        reqwest::header::HeaderMap::new(),
        &source.sha256,
        &dest,
        &mut on_progress,
    )
    .await?;
    reporter
        .log(&format!(
            "{} verified ({})",
            source.file_name, source.sha256
        ))
        .await;
    fetched.push(dest.clone());
    Ok(dest)
}

fn read_runtime_stamp(dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(dir.join(RUNTIME_STAMP_FILE)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&raw).ok()?;
    value
        .get("sha256")
        .and_then(|value| value.as_str())
        .map(str::to_string)
}

#[allow(clippy::too_many_arguments)]
async fn ensure_runtime(
    reporter: &Reporter,
    client: &reqwest::Client,
    name: &str,
    package: &NativePackage,
    runtime_root: &Path,
    downloads: &Path,
    step: usize,
    fetched: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let source = package_source(package, Some(name))?;
    let dir = runtime_dir(runtime_root, name);
    if read_runtime_stamp(&dir).as_deref() == Some(source.sha256.as_str()) {
        reporter
            .log(&format!("{name} is already installed at {}", dir.display()))
            .await;
        return Ok(());
    }

    // The reservation and native launches/tools share the manager lock. Keep
    // the lease inside the blocking mutation so task cancellation cannot open
    // a launch race while extraction or directory replacement is still running.
    let runtime_lease = reporter
        .manager
        .lock()
        .await
        .begin_shared_runtime_replacement(name)?;
    let archive = fetch(
        reporter,
        client,
        &source,
        downloads,
        step,
        &format!("Downloading shared runtime {name} (reused by all compatible services)"),
        fetched,
    )
    .await?;
    let staging = dir.with_file_name(format!("{name}.staging"));
    let target = dir.clone();
    let sha256 = source.sha256.clone();
    let runtime_name = name.to_string();
    tokio::task::spawn_blocking(move || {
        let _runtime_lease = runtime_lease;
        if staging.exists() {
            std::fs::remove_dir_all(&staging)
                .map_err(|error| format!("cannot clear {}: {error}", staging.display()))?;
        }
        std::fs::create_dir_all(&staging)
            .map_err(|error| format!("cannot create {}: {error}", staging.display()))?;
        extract_zip(&archive, &staging)?;
        let stamp = serde_json::json!({ "name": runtime_name, "sha256": sha256 });
        std::fs::write(staging.join(RUNTIME_STAMP_FILE), stamp.to_string())
            .map_err(|error| format!("cannot write the runtime stamp: {error}"))?;
        replace_dir(&staging, &target)
    })
    .await
    .map_err(|error| format!("unpacking {name} failed: {error}"))??;
    reporter
        .log(&format!("{name} installed at {}", dir.display()))
        .await;
    Ok(())
}

/// Unpack the core and any separate backend into a fresh staging folder.
/// The caller probes this candidate before replacing the installed runtime.
async fn stage(
    core: &Path,
    backend: Option<&Path>,
    stamp: &NativeStamp,
    native_dir: &Path,
) -> Result<PathBuf, String> {
    let core = core.to_path_buf();
    let backend = backend.map(Path::to_path_buf);
    let stamp = serde_json::to_string_pretty(stamp)
        .map_err(|error| format!("cannot write the runtime stamp: {error}"))?;
    let staging = native_dir.with_file_name(format!("{NATIVE_DIR}.staging"));
    tokio::task::spawn_blocking(move || {
        if staging.exists() {
            std::fs::remove_dir_all(&staging)
                .map_err(|error| format!("cannot clear {}: {error}", staging.display()))?;
        }
        std::fs::create_dir_all(&staging)
            .map_err(|error| format!("cannot create {}: {error}", staging.display()))?;
        gary4local_core::runtime::extract_native_archive(&core, &staging)?;
        if let Some(backend) = backend {
            gary4local_core::runtime::extract_native_archive(&backend, &staging)?;
        }
        std::fs::write(staging.join(STAMP_FILE), stamp)
            .map_err(|error| format!("cannot write the runtime stamp: {error}"))?;
        Ok(staging)
    })
    .await
    .map_err(|error| format!("unpacking failed: {error}"))?
}

/// The whole "install runtime" flow behind a native service's build button.
pub async fn install(
    info: BuildInfo,
    manager: Arc<Mutex<ServiceManager>>,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    let sink: ServiceEventSink = Arc::new(move |info| {
        let _ = handle.emit("services-updated", &info);
    });
    install_reported(info, manager, Some(sink)).await
}

async fn install_reported(
    info: BuildInfo,
    manager: Arc<Mutex<ServiceManager>>,
    event_sink: Option<ServiceEventSink>,
) -> Result<(), String> {
    let _install_lock = INSTALL_LOCK.lock().await;
    let reporter = Reporter {
        manager,
        event_sink,
        service_id: info.service_id.clone(),
    };
    let mut fetched = Vec::new();
    let result = install_inner(&reporter, &info, &mut fetched).await;
    // Packages are unpacked by now or will be fetched again; the verified
    // `.partial` resume path covers an interrupted download either way.
    for path in fetched {
        let _ = tokio::fs::remove_file(&path).await;
    }
    if let Err(error) = &result {
        reporter.log(&format!("\nERROR: {error}")).await;
    }
    result
}

async fn install_inner(
    reporter: &Reporter,
    info: &BuildInfo,
    fetched: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let def = info
        .native
        .as_ref()
        .ok_or_else(|| format!("{} has no native definition", info.service_id))?;
    let platform = current_platform();
    let packages = def.platforms.get(platform).ok_or_else(|| {
        format!(
            "{} {} has no package for {platform}",
            info.service_id, def.version
        )
    })?;
    let offered: Vec<String> = packages.backends.keys().cloned().collect();

    // 1. What GPU is here, and which backend it gets.
    reporter.step(0, "Detecting GPU...").await;
    let adapters = match detect_gpus().await {
        Ok(adapters) => adapters,
        Err(error) => {
            reporter
                .log(&format!(
                    "could not list GPUs ({error}); continuing without"
                ))
                .await;
            Vec::new()
        }
    };
    for adapter in &adapters {
        reporter
            .log(&format!("found {} ({:?})", adapter.name, adapter.vendor))
            .await;
    }
    let preference = crate::native_backend_preference(&info.service_id);
    let candidates = resolve_backends(&preference, &adapters, &offered, &packages.prefer)?;
    reporter
        .log(&format!(
            "backend: {} ({})",
            candidates[0].backend, candidates[0].reason
        ))
        .await;
    if candidates.len() > 1 {
        let rest: Vec<&str> = candidates[1..]
            .iter()
            .map(|choice| choice.backend.as_str())
            .collect();
        reporter
            .log(&format!("if it does not start: {}", rest.join(", then ")))
            .await;
    }

    let client = reqwest::Client::builder()
        .build()
        .map_err(|error| format!("cannot create an HTTP client: {error}"))?;
    let downloads = crate::storage::cache_dir(&info.runtime_root).join("native-downloads");

    // 2. The core runs anywhere by itself.
    let core_source = package_source(&packages.core, None)?;
    let core = fetch(
        reporter,
        &client,
        &core_source,
        &downloads,
        1,
        &format!("Downloading {} {}", info.service_id, def.version),
        fetched,
    )
    .await?;

    // 3-5. For each candidate in turn: fetch its backend and any shared
    // runtime, unpack it over the core, and check that it came up.
    let mut failures: Vec<String> = Vec::new();
    for (index, choice) in candidates.iter().enumerate() {
        // resolve_backends only returns published backends.
        let package = &packages.backends[&choice.backend];
        // The macOS universal archive already contains the Metal plugin.
        let (backend_archive, backend_sha256) = if package.url == packages.core.url && package.sha256 == packages.core.sha256 {
            (None, core_source.sha256.clone())
        } else {
            let source = package_source(package, None)?;
            let sha256 = source.sha256.clone();
            (Some(fetch(
                reporter,
                &client,
                &source,
                &downloads,
                2,
                &format!("Downloading {}'s {} backend (engine-specific plugin)", info.service_id, choice.backend),
                fetched,
            ).await?), sha256)
        };
        for name in &package.requires {
            let runtime = info.native_runtimes.get(name).ok_or_else(|| {
                format!(
                    "the {} backend needs {name}, which the manifest does not define",
                    choice.backend
                )
            })?;
            ensure_runtime(
                reporter,
                &client,
                name,
                runtime,
                &info.runtime_root,
                &downloads,
                2,
                fetched,
            )
            .await?;
        }
        let runtimes = package.requires.clone();

        reporter.step(3, "Unpacking...").await;
        // The hashes the archives were checked against: the manifest's, or a
        // local package folder's SHA256SUMS under GARY4LOCAL_NATIVE_PACKAGE_DIR.
        let stamp = NativeStamp {
            core_sha256: Some(core_source.sha256.clone()),
            backend_sha256: Some(backend_sha256),
            version: def.version.clone(),
            platform: platform.to_string(),
            backend: choice.backend.clone(),
            requested_backend: preference.clone(),
            // Loud on purpose: the service works, but not the way it was meant to.
            fallback_reason: (!failures.is_empty()).then(|| failures.join(" ")),
            runtimes,
        };
        let staging = stage(&core, backend_archive.as_deref(), &stamp, &info.env_dir).await?;
        let exe = staging.join(gary4local_core::runtime::executable_name(&def.executable));

        reporter
            .step(4, &format!("Checking the {} backend...", stamp.backend))
            .await;
        match check(reporter, info, &exe, &stamp).await {
            Ok(props) => {
                let target = info.env_dir.clone();
                tokio::task::spawn_blocking(move || replace_dir(&staging, &target))
                    .await
                    .map_err(|error| format!("runtime swap failed: {error}"))??;
                let recommended = props
                    .pointer("/hardware/recommended_encoding")
                    .and_then(|value| value.as_str())
                    .unwrap_or("unknown");
                reporter
                    .log(&format!(
                        "\n=== {} {} installed on {} (recommended tier: {recommended}) ===",
                        info.service_id, def.version, stamp.backend
                    ))
                    .await;
                return Ok(());
            }
            Err(error) => {
                let Some(next) = candidates.get(index + 1) else {
                    return Err(error);
                };
                let reason = fallback_reason(&choice.backend, &error, &next.backend);
                reporter.log(&format!("WARNING: {reason}")).await;
                failures.push(reason);
            }
        }
    }
    Err("no backend could be installed".to_string())
}

fn fallback_reason(failed: &str, error: &str, next: &str) -> String {
    let hint = if failed == "cuda" {
        " Updating the NVIDIA driver usually fixes CUDA."
    } else {
        ""
    };
    format!("{failed} did not start on this machine ({error}). Running on {next} instead.{hint}")
}

/// Run the probe with the env the service will launch with, confirm the
/// chosen backend is among the devices, and keep its answer for the UI.
async fn check(
    reporter: &Reporter,
    info: &BuildInfo,
    exe: &Path,
    stamp: &NativeStamp,
) -> Result<serde_json::Value, String> {
    let env = launch_env(&info.service_env, &stamp.backend);
    let path = path_with_runtimes(&info.runtime_root, &stamp.runtimes);
    let ace_legacy = info.service_id == "acemusic"
        && stamp.version == gary4local_core::runtime::ACEMUSIC_LEGACY_PROBE_VERSION;
    let props = probe(exe, &env, path, ace_legacy).await?;
    if ace_legacy {
        reporter.log("ACE Music v0.1.1 launcher passed. The first generation checks the selected backend.").await;
    }
    for line in describe_devices(&props) {
        reporter.log(&line).await;
    }
    if !ace_legacy && !props_has_backend(&props, &stamp.backend) {
        return Err(format!(
            "the {} backend did not initialise; the runtime saw only: {}",
            stamp.backend,
            describe_devices(&props).join(";").trim()
        ));
    }
    let serialized = serde_json::to_string_pretty(&props)
        .map_err(|error| format!("cannot keep the runtime check: {error}"))?;
    let props_dir = if info.service_id == "acemusic" { exe.parent().and_then(Path::parent) } else { exe.parent() };
    if let Some(dir) = props_dir {
        std::fs::write(dir.join(PROPS_FILE), serialized)
            .map_err(|error| format!("cannot keep the runtime check: {error}"))?;
    }
    Ok(props)
}

#[cfg(test)]
mod loader_tests {
    use super::loader_failure;

    #[test]
    fn loader_statuses_are_explained_and_ordinary_exits_are_not() {
        // How Rust reports NTSTATUS exit codes: as negative i32s.
        assert!(loader_failure(Some(-1073741515)).unwrap().contains("could not find a DLL"));
        assert!(loader_failure(Some(-1073741511)).unwrap().contains("outdated"));
        assert!(loader_failure(Some(-1073741701)).unwrap().contains("64-bit"));
        assert_eq!(loader_failure(Some(1)), None);
        assert_eq!(loader_failure(Some(-1073741819)), None); // access violation
        assert_eq!(loader_failure(None), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_linux_gpu_discovery_ignores_bridges_and_non_display_devices() {
        let root = std::env::temp_dir().join(format!("gary-pci-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        for (address, class, vendor) in [
            ("000f:00:00.0", "0x060400", "0x10de"),
            ("000f:01:00.0", "0x030000", "0x10de"),
            ("0000:02:00.0", "0x030200", "0x1002"),
            ("0000:03:00.0", "0x030000", "0x8086"),
            ("0000:04:00.0", "0x020000", "0x8086"),
        ] {
            // Windows cannot create ':' in fixture filenames.
            let device = root.join(address.replace(':', "_"));
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("class"), format!("{class}\n")).unwrap();
            std::fs::write(device.join("vendor"), format!("{vendor}\n")).unwrap();
        }
        // Hot-unplugged or incomplete entries must not invent adapters.
        std::fs::create_dir_all(root.join("vanished")).unwrap();
        let adapters = linux_gpus(&root).unwrap();
        assert_eq!(adapters.len(), 3);
        assert_eq!(adapters.iter().map(|gpu| gpu.vendor).collect::<Vec<_>>(),
            [GpuVendor::Amd, GpuVendor::Intel, GpuVendor::Nvidia]);
        assert!(adapters[2].name.contains("000f_01_00.0"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn extracted_native_servers_keep_executable_permissions() {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("gary-zip-mode-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&root).unwrap();
        let archive = root.join("core.zip");
        let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
        writer.start_file("server", zip::write::SimpleFileOptions::default().unix_permissions(0o755)).unwrap();
        writer.write_all(b"#!/bin/sh\nexit 0\n").unwrap();
        writer.start_file("data", zip::write::SimpleFileOptions::default().unix_permissions(0o644)).unwrap();
        writer.write_all(b"data").unwrap();
        writer.finish().unwrap();
        let into = root.join("unpacked");
        extract_zip(&archive, &into).unwrap();
        assert_eq!(std::fs::metadata(into.join("server")).unwrap().permissions().mode() & 0o7777, 0o755);
        assert_eq!(std::fs::metadata(into.join("data")).unwrap().permissions().mode() & 0o7777, 0o644);
        assert!(std::process::Command::new(into.join("server")).status().unwrap().success());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn buffered_download_flushes_resumes_reuses_and_rejects_corruption() {
        use std::io::{Read, Write};
        let root = std::env::temp_dir().join(format!("gary-download-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&root).unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let client = reqwest::Client::builder().timeout(Duration::from_secs(10)).build().unwrap();
        let payload: Vec<u8> = (0..1_500_123).map(|index| (index % 251) as u8).collect();
        let expected = format!("{:x}", Sha256::digest(&payload));
        for (resume, corrupt) in [(false, false), (true, false), (false, true)] {
            let dest = root.join(format!("model-{resume}-{corrupt}.gguf"));
            let offset = if resume { 12345 } else { 0 };
            if resume { std::fs::write(partial_path(&dest), &payload[..offset]).unwrap(); }
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/model", listener.local_addr().unwrap());
            listener.set_nonblocking(true).unwrap();
            let body = payload.clone();
            let server = std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
                        Err(error) => panic!("fixture did not receive request: {error}"),
                    }
                };
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                stream.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    let mut byte = [0];
                    stream.read_exact(&mut byte).unwrap();
                    request.push(byte[0]);
                }
                if resume { assert!(String::from_utf8(request).unwrap().to_lowercase().contains("range: bytes=12345-")); }
                let status = if resume { "206 Partial Content" } else { "200 OK" };
                write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len() - offset).unwrap();
                for chunk in body[offset..].chunks(4096) { stream.write_all(chunk).unwrap(); }
            });
            let hash = if corrupt { "0".repeat(64) } else { expected.clone() };
            let result = runtime.block_on(download_verified(&client, &url, Default::default(), &hash, &dest, &mut |_, _| {}));
            server.join().unwrap();
            assert_eq!(result.is_ok(), !corrupt);
            assert!(!partial_path(&dest).exists());
            if corrupt {
                assert!(!dest.exists());
            } else {
                assert_eq!(std::fs::read(&dest).unwrap(), payload);
                // Verified existing files must be reused without any network.
                runtime.block_on(download_verified(&client, "http://127.0.0.1:1/unavailable", Default::default(), &hash, &dest, &mut |_, _| {})).unwrap();
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn recommendations_use_the_selected_gpu_not_shared_integrated_memory() {
        let device = |name: &str, kind: &str, gib: u64| NativeDevice {
            name: name.into(),
            backend: "Vulkan".into(),
            device_type: kind.into(),
            memory_total_bytes: gib << 30,
        };
        // A laptop's Intel GPU reports 36 GiB of shared memory beside an 8 GB RTX 5070.
        let mut info = NativeRuntimeInfo {
            service_id: "carey".into(),
            installed: true,
            dev_override: false,
            version: None,
            manifest_version: String::new(),
            backend: Some("vulkan".into()),
            preference: "vulkan".into(),
            fallback_reason: None,
            offered_backends: Vec::new(),
            devices: vec![device("Vulkan0", "igpu", 36), device("Vulkan1", "gpu", 8)],
            recommended_encoding: None,
            selected_memory_bytes: None,
            selected_device_name: None,
        };
        assert_eq!(accelerator_memory(&info), Some(8 << 30));
        info.selected_memory_bytes = Some(7 << 30);
        assert_eq!(accelerator_memory(&info), Some(7 << 30));
        info.selected_memory_bytes = None;
        info.devices = vec![device("Vulkan0", "igpu", 36)];
        assert_eq!(accelerator_memory(&info), Some(36 << 30), "an integrated GPU alone is what runs");
    }

    #[test]
    fn a_native_launch_layers_storage_then_template_then_shared_runtimes() {
        let profile = std::env::temp_dir().join("gary-launch-profile");
        let root = profile.as_path();
        let install = NativeInstall {
            dir: root.join("services").join("sa3").join("native"),
            backend: "vulkan".into(),
            runtimes: vec!["cudart-12.8".into()],
            version: Some("v0.1.3".into()),
            fallback_reason: None,
        };
        let launch = NativeLaunch::new(
            root,
            "sa3-server.exe",
            &install,
            vec!["--encoding".into(), "f16".into()],
            vec![("HF_HOME".into(), "storage".into()), ("SA3_DEVICE".into(), "storage".into())],
            &[("SA3_DEVICE".into(), "${NATIVE_BACKEND}".into())],
        );
        assert_eq!(launch.program, install.dir.join(gary4local_core::runtime::executable_name("sa3-server.exe")));
        assert_eq!(launch.dir, install.dir);
        let command = launch.std_command();
        let env: HashMap<_, _> = command
            .get_envs()
            .map(|(key, value)| (key.to_os_string(), value.map(|value| value.to_os_string())))
            .collect();
        assert_eq!(env[OsString::from("HF_HOME").as_os_str()], Some("storage".into()));
        // The service's template overrides the profile's variables...
        assert_eq!(env[OsString::from("SA3_DEVICE").as_os_str()], Some("vulkan".into()));
        // ...and PATH, applied last, puts the shared runtimes first.
        let path = env[OsString::from("PATH").as_os_str()].clone().unwrap();
        assert!(path.to_string_lossy().starts_with(
            &runtimes_root(root).join("cudart-12.8").to_string_lossy().to_string()
        ));
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            ["--encoding", "f16"]
        );
    }

    fn gpu(name: &str, vendor: GpuVendor) -> GpuAdapter {
        GpuAdapter {
            name: name.to_string(),
            vendor,
        }
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn backends(choices: Vec<BackendChoice>) -> Vec<String> {
        choices.into_iter().map(|choice| choice.backend).collect()
    }

    fn hybrid_laptop() -> [GpuAdapter; 2] {
        [
            gpu("Intel(R) UHD Graphics", GpuVendor::Intel),
            gpu("NVIDIA GeForce RTX 5070 Laptop GPU", GpuVendor::Nvidia),
        ]
    }

    #[test]
    fn without_a_preference_nvidia_tries_cuda_then_vulkan() {
        let choices =
            resolve_backends("auto", &hybrid_laptop(), &names(&["cuda", "vulkan"]), &[]).unwrap();
        assert_eq!(backends(choices), ["cuda", "vulkan"]);
    }

    #[test]
    fn a_service_that_prefers_vulkan_takes_it_on_nvidia_and_keeps_cuda_behind() {
        let choices = resolve_backends(
            "auto",
            &hybrid_laptop(),
            &names(&["cuda", "vulkan"]),
            &names(&["vulkan", "cuda"]),
        )
        .unwrap();
        assert_eq!(backends(choices), ["vulkan", "cuda"]);
    }

    #[test]
    fn amd_and_intel_get_vulkan_alone() {
        for adapter in [
            gpu("AMD Radeon(TM) 8060S Graphics", GpuVendor::Amd),
            gpu("Intel(R) Arc(TM) Graphics", GpuVendor::Intel),
        ] {
            let choices = resolve_backends(
                "",
                &[adapter],
                &names(&["cuda", "vulkan"]),
                &names(&["vulkan", "cuda"]),
            )
            .unwrap();
            assert_eq!(backends(choices), ["vulkan"]);
        }
    }

    #[test]
    fn no_supported_gpu_is_an_error_not_a_cpu_runtime() {
        let adapters = [gpu("Microsoft Basic Render Driver", GpuVendor::Other)];
        let error =
            resolve_backends("auto", &adapters, &names(&["cuda", "vulkan"]), &[]).unwrap_err();
        assert!(error.contains("Microsoft Basic Render Driver"));
        // "cpu" saved in settings by an earlier build is not published either.
        let offered = names(&["cuda", "vulkan"]);
        assert!(resolve_backends("cpu", &hybrid_laptop(), &offered, &[]).is_err());
    }

    #[test]
    fn an_empty_gpu_list_tries_every_backend() {
        let offered = names(&["cuda", "vulkan"]);
        let choices = resolve_backends("auto", &[], &offered, &offered).unwrap();
        assert_eq!(backends(choices), ["cuda", "vulkan"]);
    }

    #[test]
    fn nvidia_without_a_cuda_package_uses_vulkan() {
        let adapters = [gpu("NVIDIA GeForce RTX 3060", GpuVendor::Nvidia)];
        let choices = resolve_backends("auto", &adapters, &names(&["vulkan"]), &[]).unwrap();
        assert_eq!(backends(choices), ["vulkan"]);
    }

    #[test]
    fn a_chosen_backend_is_the_only_candidate() {
        let choices = resolve_backends(
            "CUDA",
            &hybrid_laptop(),
            &names(&["cuda", "vulkan"]),
            &names(&["vulkan", "cuda"]),
        )
        .unwrap();
        assert_eq!(backends(choices), ["cuda"]);
    }

    #[test]
    fn an_unpublished_backend_is_refused() {
        let error = resolve_backends("metal", &[], &names(&["cuda", "vulkan"]), &[]).unwrap_err();
        assert!(error.contains("metal"));
    }

    #[test]
    fn a_failed_cuda_says_what_usually_fixes_it() {
        let reason = fallback_reason("cuda", "no CUDA device", "vulkan");
        assert!(reason.contains("Running on vulkan instead"));
        assert!(reason.contains("NVIDIA driver"));
        assert!(!fallback_reason("vulkan", "no Vulkan device", "cuda").contains("driver"));
    }

    #[test]
    fn video_controllers_parse_from_one_object_or_many() {
        let one = r#"{"Name":"AMD Radeon(TM) 8060S Graphics","PNPDeviceID":"PCI\\VEN_1002&DEV_1586&SUBSYS"}"#;
        let adapters = parse_video_controllers(one).unwrap();
        assert_eq!(adapters.len(), 1);
        assert_eq!(adapters[0].vendor, GpuVendor::Amd);

        let many = r#"[{"Name":"Intel(R) UHD Graphics","PNPDeviceID":"PCI\\VEN_8086&DEV_A7A0"},
                      {"Name":"NVIDIA GeForce RTX 5070 Laptop GPU","PNPDeviceID":"PCI\\VEN_10DE&DEV_2F58"},
                      {"Name":"Microsoft Basic Render Driver","PNPDeviceID":"ROOT\\BasicRender\\0000"}]"#;
        let vendors: Vec<GpuVendor> = parse_video_controllers(many)
            .unwrap()
            .into_iter()
            .map(|adapter| adapter.vendor)
            .collect();
        assert_eq!(
            vendors,
            [GpuVendor::Intel, GpuVendor::Nvidia, GpuVendor::Other]
        );
    }

    #[test]
    fn sha256sums_parse_both_text_and_binary_markers() {
        let hash = "a".repeat(64);
        let sums = parse_sha256sums(&format!(
            "{hash}  yuey-core.zip\n{hash} *cudart.zip\nnot a line\n"
        ));
        assert_eq!(sums.get("yuey-core.zip"), Some(&hash));
        assert_eq!(sums.get("cudart.zip"), Some(&hash));
        assert_eq!(sums.len(), 2);
    }

    #[test]
    fn an_unpinned_package_is_refused_before_any_download() {
        std::env::remove_var("GARY4LOCAL_NATIVE_PACKAGE_DIR");
        let package = NativePackage {
            url: "https://example.invalid/yuey-v0.2.0-windows-x64-core.zip".to_string(),
            sha256: "unpublished".to_string(),
            requires: Vec::new(),
        };
        let error = package_source(&package, None).err().unwrap();
        assert!(error.contains("no published checksum"));
    }

    #[test]
    fn a_local_runtime_pack_stands_in_by_its_compatibility_class() {
        let hash = "b".repeat(64);
        let platform = current_platform();
        let sums = parse_sha256sums(&format!(
            "{hash}  cudart-12.8.0-{platform}.zip\n{hash}  yuey-v0.2.0-{platform}-core.zip\n"
        ));
        let pinned = format!("cudart-12.8.1-{platform}.zip");
        // A service package has to match exactly; a runtime by its class.
        assert!(local_entry(&sums, &pinned, None).is_none());
        let (name, _) = local_entry(&sums, &pinned, Some("cudart-12.8")).unwrap();
        assert_eq!(name, &format!("cudart-12.8.0-{platform}.zip"));
        // The versionless name an older yuey build writes matches too.
        let older = parse_sha256sums(&format!("{hash}  cudart-12.8-{platform}.zip\n"));
        assert!(local_entry(&older, &pinned, Some("cudart-12.8")).is_some());
        // A different class, or two candidates, is not a match.
        assert!(local_entry(&sums, &pinned, Some("cudart-12.9")).is_none());
        assert!(local_entry(
            &sums,
            &format!("cudart-12.80-{platform}.zip"),
            Some("cudart-12.80")
        )
        .is_none());
        let two = parse_sha256sums(&format!(
            "{hash}  cudart-12.8.0-{platform}.zip\n{hash}  cudart-12.8.1-{platform}.zip\n"
        ));
        assert!(local_entry(&two, "cudart-12.8.2.zip", Some("cudart-12.8")).is_none());
    }

    #[test]
    fn the_backend_template_is_filled_and_unresolved_values_are_dropped() {
        let template = vec![
            ("YUE2_DEVICE".to_string(), "${NATIVE_BACKEND}".to_string()),
            ("YUE2_PORT".to_string(), "8007".to_string()),
            ("LEFT_OVER".to_string(), "${SOMETHING_ELSE}".to_string()),
        ];
        let env: HashMap<_, _> = launch_env(&template, "vulkan").into_iter().collect();
        assert_eq!(env.get("YUE2_DEVICE").map(String::as_str), Some("vulkan"));
        assert_eq!(env.get("YUE2_PORT").map(String::as_str), Some("8007"));
        assert!(!env.contains_key("LEFT_OVER"));
    }

    #[test]
    fn a_probe_counts_a_backend_only_when_a_device_reports_it() {
        let props = serde_json::json!({
            "devices": [
                {"backend": "CPU", "description": "AMD Ryzen", "type": "cpu"},
                {"backend": "Vulkan", "description": "Radeon 8060S", "type": "integrated_gpu"}
            ]
        });
        assert!(props_has_backend(&props, "vulkan"));
        assert!(!props_has_backend(&props, "cuda"));
        assert!(!props_has_backend(&serde_json::json!({"devices":[
            {"backend":"Vulkan","type":"gpu","description":"llvmpipe (LLVM 20.1.2, 256 bits)"}
        ]}), "vulkan"));
    }

    fn temp_dir(label: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gary4local-native-{label}-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn darius_preview_requires_a_matching_core_and_vulkan_pair() {
        let dir = temp_dir("darius-preview");
        let version = &gary4local_core::service::Service::Darius.definition().native.as_ref().unwrap().version;
        let core = &format!("darius-{version}-linux-arm64-core.zip");
        let vulkan = &format!("darius-{version}-linux-arm64-vulkan.zip");
        let digest = "a".repeat(64);
        std::fs::write(dir.join("SHA256SUMS-linux-arm64"), format!("{digest}  {core}\n{digest}  {vulkan}\n")).unwrap();
        std::fs::write(dir.join(core), b"test archive name").unwrap();
        assert!(local_darius_preview(&dir, "linux-arm64").is_none());
        std::fs::write(dir.join(vulkan), b"test archive name").unwrap();
        let service = local_darius_preview(&dir, "linux-arm64").unwrap();
        assert_eq!(service.id, "darius");
        assert_eq!(service.env["MRT_MUSICCOCA"], "${MODELS_DIR}/darius/resources/musiccoca");
        let package = &service.native.unwrap().platforms["linux-arm64"];
        assert_eq!(&package.core.url, core);
        assert_eq!(&package.backends["vulkan"].url, vulkan);
        assert!(local_darius_preview(&dir, "windows-x64").is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn staging_a_broken_candidate_preserves_the_installed_runtime() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                use std::io::Write;
                let root = temp_dir("failed-probe");
                let target = root.join("native");
                std::fs::create_dir_all(&target).unwrap();
                std::fs::write(target.join("last-good.exe"), b"last good").unwrap();
                let core = root.join("core.zip");
                let backend = root.join("backend.zip");
                for (archive, name) in [(&core, "broken.exe"), (&backend, "backend.dll")] {
                    let mut writer = zip::ZipWriter::new(std::fs::File::create(archive).unwrap());
                    writer
                        .start_file(name, zip::write::SimpleFileOptions::default())
                        .unwrap();
                    writer.write_all(b"invalid executable").unwrap();
                    writer.finish().unwrap();
                }
                let stamp = NativeStamp {
                    core_sha256: None,
                    backend_sha256: None,
                    version: "candidate".to_string(),
                    platform: current_platform().to_string(),
                    backend: "cuda".to_string(),
                    requested_backend: "auto".to_string(),
                    fallback_reason: None,
                    runtimes: Vec::new(),
                };
                let staging = stage(&core, Some(&backend), &stamp, &target).await.unwrap();
                assert_ne!(staging, target);
                assert!(probe(&staging.join("broken.exe"), &[], None, false).await.is_err());
                assert_eq!(
                    std::fs::read(target.join("last-good.exe")).unwrap(),
                    b"last good"
                );
                assert!(!target.join(STAMP_FILE).exists());
                assert!(!target.join("broken.exe").exists());
                std::fs::remove_dir_all(root).unwrap();
            });
    }

    /// Exercises the exact production downloader/stager/prober on the host GPU.
    /// Keep this explicit: it downloads release assets and retains its runtime.
    #[test]
    #[ignore = "downloads the published SA3 bundle and requires a supported GPU"]
    fn installs_published_sa3_bundle() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let root =
                    PathBuf::from(std::env::var_os("GARY4LOCAL_SA3_SMOKE_ROOT").expect(
                        "set GARY4LOCAL_SA3_SMOKE_ROOT to an isolated validation directory",
                    ));
                assert!(root.is_absolute());
                let manifest = crate::manifest::load_manifest(
                    &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("../../services/manifests/services.json"),
                )
                .unwrap();
                let mut manager = ServiceManager::new(manifest.services, root.clone());
                manager.set_native_runtimes(manifest.native_runtimes);
                let info = manager.get_native_build_info("sa3").unwrap();
                let expected_version = info.native.as_ref().unwrap().version.clone();
                let native = info.env_dir.clone();
                manager.set_build_started("sa3", info.total_steps());
                let manager = Arc::new(Mutex::new(manager));
                let result = install_reported(info, manager.clone(), None).await;
                let services = manager.lock().await.get_service_info();
                println!(
                    "{}",
                    services
                        .iter()
                        .find(|service| service.id == "sa3")
                        .unwrap()
                        .build_status
                        .as_ref()
                        .unwrap()
                        .log
                );
                result.unwrap();
                let install = installed("sa3", &native, "sa3-server.exe").unwrap();
                assert_eq!(install.version.as_deref(), Some(expected_version.as_str()));
                for executable in [
                    "sa3-server.exe",
                    "sat-server.exe",
                    "sa3-train.exe",
                    "sa3-lora-convert.exe",
                ] {
                    assert!(native.join(executable).is_file(), "missing {executable}");
                }
                let props: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(native.join(PROPS_FILE)).unwrap(),
                )
                .unwrap();
                assert!(props_has_backend(&props, &install.backend));
                assert!(!root.join("services/sa3/env").exists());
                println!("Validated {} at {}", install.backend, native.display());
            });
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires local darius and shared CUDA archives plus an NVIDIA GPU"]
    fn installs_darius_cuda_with_the_shared_runtime() {
        let root = crate::storage::active_runtime_root();
        assert!(std::env::var_os("GARY4LOCAL_ACTIVE_RUNTIME_ROOT").is_some(), "set an isolated runtime root");
        assert!(std::env::var_os("GARY4LOCAL_NATIVE_PACKAGE_DIR").is_some(), "set the local package directory");
        assert_eq!(crate::native_backend_preference("darius"), "cuda");

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let manifest = crate::manifest::load_manifest(&root.join("services/manifests/services.json")).unwrap();
                let mut manager = ServiceManager::new(manifest.services, root.clone());
                manager.set_native_runtimes(manifest.native_runtimes);
                let info = manager.get_native_build_info("darius").unwrap();
                let native = info.env_dir.clone();
                manager.set_build_started("darius", info.total_steps());
                let manager = Arc::new(Mutex::new(manager));
                let result = install_reported(info, manager.clone(), None).await;
                let services = manager.lock().await.get_service_info();
                let service = services.iter().find(|service| service.id == "darius").unwrap();
                println!("{}", service.build_status.as_ref().unwrap().log);
                result.unwrap();

                let install = installed("darius", &native, "darius-server.exe").unwrap();
                assert_eq!(install.backend, "cuda");
                assert_eq!(install.runtimes, ["cudart-12.8"]);
                assert!(native.join("ggml-cuda.dll").is_file());
                let shared = runtime_dir(&root, "cudart-12.8");
                for dll in ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"] {
                    assert!(shared.join(dll).is_file(), "missing shared {dll}");
                    assert!(!native.join(dll).exists(), "duplicated {dll} in the service directory");
                }
            });
    }

    /// The backend comes from the isolated root's app_settings.json, so each can be checked.
    #[cfg(windows)]
    #[test]
    #[ignore = "downloads the ACE Music packages into an isolated runtime root"]
    fn installs_acemusic_on_the_chosen_backend() {
        let root = crate::storage::active_runtime_root();
        assert!(std::env::var_os("GARY4LOCAL_ACTIVE_RUNTIME_ROOT").is_some(), "set an isolated runtime root");
        let backend = crate::native_backend_preference("acemusic");
        assert!(matches!(backend.as_str(), "cuda" | "vulkan"), "choose a backend in app_settings.json");

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let manifest = crate::manifest::load_manifest(&root.join("services/manifests/services.json")).unwrap();
                let mut manager = ServiceManager::new(manifest.services, root.clone());
                manager.set_native_runtimes(manifest.native_runtimes);
                let info = manager.get_native_build_info("acemusic").unwrap();
                let native = info.env_dir.clone();
                manager.set_build_started("acemusic", info.total_steps());
                let manager = Arc::new(Mutex::new(manager));
                let result = install_reported(info, manager.clone(), None).await;
                let services = manager.lock().await.get_service_info();
                let service = services.iter().find(|service| service.id == "acemusic").unwrap();
                println!("{}", service.build_status.as_ref().unwrap().log);
                result.unwrap();

                let install = installed("acemusic", &native, "bin/acemusic-server.exe").unwrap();
                assert_eq!(install.backend, backend);
                let cuda = backend == "cuda";
                assert_eq!(install.runtimes, if cuda { vec!["cudart-12.8"] } else { vec![] });
                assert_eq!(native.join("bin/ggml-cuda.dll").is_file(), cuda);
                assert_eq!(native.join("bin/ggml-vulkan.dll").is_file(), !cuda);
                assert!(!native.join("bin/cublas64_12.dll").exists(), "duplicated the shared CUDA runtime");
            });
    }

    /// The backend comes from the isolated root's app_settings.json, so each can be checked.
    #[cfg(windows)]
    #[test]
    #[ignore = "downloads the yuey packages into an isolated runtime root"]
    fn installs_yuey_on_the_chosen_backend() {
        let root = crate::storage::active_runtime_root();
        assert!(std::env::var_os("GARY4LOCAL_ACTIVE_RUNTIME_ROOT").is_some(), "set an isolated runtime root");
        let backend = crate::native_backend_preference("yuey");
        assert!(matches!(backend.as_str(), "cuda" | "vulkan"), "choose a backend in app_settings.json");

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let manifest = crate::manifest::load_manifest(&root.join("services/manifests/services.json")).unwrap();
                let mut manager = ServiceManager::new(manifest.services, root.clone());
                manager.set_native_runtimes(manifest.native_runtimes);
                let info = manager.get_native_build_info("yuey").unwrap();
                let version = info.native.as_ref().unwrap().version.clone();
                let native = info.env_dir.clone();
                manager.set_build_started("yuey", info.total_steps());
                let manager = Arc::new(Mutex::new(manager));
                let result = install_reported(info, manager.clone(), None).await;
                let services = manager.lock().await.get_service_info();
                let service = services.iter().find(|service| service.id == "yuey").unwrap();
                println!("{}", service.build_status.as_ref().unwrap().log);
                result.unwrap();

                let install = installed("yuey", &native, "yue2-server.exe").unwrap();
                assert_eq!(install.backend, backend);
                assert_eq!(install.version.as_deref(), Some(version.as_str()));
                let cuda = backend == "cuda";
                assert_eq!(install.runtimes, if cuda { vec!["cudart-12.8"] } else { vec![] });
                assert_eq!(native.join("ggml-cuda.dll").is_file(), cuda);
                assert_eq!(native.join("ggml-vulkan.dll").is_file(), !cuda);
                assert!(native.join("yue2-tokenizer-convert.exe").is_file(), "no tokenizer converter");
            });
    }

    #[test]
    fn replacing_a_runtime_keeps_only_the_new_one() {
        let root = temp_dir("replace");
        let target = root.join("native");
        let staging = root.join("native.staging");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("old.dll"), b"old").unwrap();
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::write(staging.join("new.dll"), b"new").unwrap();

        replace_dir(&staging, &target).unwrap();

        assert!(target.join("new.dll").is_file());
        assert!(!target.join("old.dll").exists());
        assert!(!staging.exists());
        assert!(!root.join("native.old").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_stamped_runtime_with_its_executable_is_installed() {
        let root = temp_dir("stamp");
        let native = root.join("native");
        std::fs::create_dir_all(&native).unwrap();
        assert!(installed("stamp-test", &native, "yue2-server.exe").is_none());

        let stamp = NativeStamp {
            core_sha256: None,
            backend_sha256: None,
            version: "v0.2.0".to_string(),
            platform: "windows-x64".to_string(),
            backend: "cuda".to_string(),
            requested_backend: "auto".to_string(),
            fallback_reason: None,
            runtimes: vec!["cudart-12.8".to_string()],
        };
        std::fs::write(
            native.join(STAMP_FILE),
            serde_json::to_string(&stamp).unwrap(),
        )
        .unwrap();
        // A stamp without the executable is a broken install, not an install.
        assert!(installed("stamp-test", &native, "yue2-server.exe").is_none());

        std::fs::write(native.join(gary4local_core::runtime::executable_name("yue2-server.exe")), b"").unwrap();
        let install = installed("stamp-test", &native, "yue2-server.exe").unwrap();
        assert_eq!(install.backend, "cuda");
        assert_eq!(install.version.as_deref(), Some("v0.2.0"));
        assert_eq!(install.runtimes, ["cudart-12.8"]);
        let _ = std::fs::remove_dir_all(&root);
    }
}
