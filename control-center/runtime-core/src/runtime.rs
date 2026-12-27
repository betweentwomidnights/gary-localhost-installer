//! Shared native package and launch primitives for desktop and headless hosts.
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Allow a stopped server's TIME_WAIT sockets without sharing an active port.
pub fn bind_loopback(port: u16) -> std::io::Result<std::net::TcpListener> {
    let socket = socket2::Socket::new(
        socket2::Domain::IPV4,
        socket2::Type::STREAM,
        Some(socket2::Protocol::TCP),
    )?;
    #[cfg(unix)]
    socket.set_reuse_address(true)?;
    socket.bind(&std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port)).into())?;
    socket.listen(128)?;
    Ok(socket.into())
}

pub fn current_platform() -> &'static str {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "windows-x64"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "macos-arm64"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "macos-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "linux-arm64"
    } else {
        "unsupported"
    }
}

/// How a native server process starts: program, arguments, folder and every
/// environment variable it gets. The service and any private copy started to
/// verify it are built from the same value, so what a migration proves is what
/// the service then runs. Callers add only their own output handling, process
/// group and, for a private copy, its port.
#[derive(Debug, Clone)]
pub struct NativeLaunch {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub dir: PathBuf,
    /// Applied in order, later entries winning.
    pub env: Vec<(OsString, OsString)>,
}

impl NativeLaunch {
    /// `storage_env` is the profile's runtime variables, then the service's
    /// resolved template with `${NATIVE_BACKEND}` filled in, then PATH with
    /// the install's shared runtimes ahead of the system's.
    pub fn new(
        runtime_root: &Path,
        executable: &str,
        install: &NativeInstall,
        args: Vec<String>,
        storage_env: Vec<(String, String)>,
        template: &[(String, String)],
    ) -> Self {
        let mut env: Vec<(OsString, OsString)> = storage_env
            .into_iter()
            .chain(launch_env(template, &install.backend))
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        if let Some(path) = path_with_runtimes(runtime_root, &install.runtimes) {
            env.push(("PATH".into(), path));
        }
        Self {
            program: install.executable(executable),
            args,
            dir: install.dir.clone(),
            env,
        }
    }

    pub fn std_command(&self) -> std::process::Command {
        let mut command = std::process::Command::new(&self.program);
        command.args(&self.args).current_dir(&self.dir);
        command.envs(self.env.iter().map(|(key, value)| (key, value)));
        command
    }

    pub fn tokio_command(&self) -> tokio::process::Command {
        let mut command = tokio::process::Command::new(&self.program);
        command.args(&self.args).current_dir(&self.dir);
        command.envs(self.env.iter().map(|(key, value)| (key, value)));
        command
    }
}

/// A runnable native service: where it is and how to launch it.
#[derive(Debug, Clone)]
pub struct NativeInstall {
    pub dir: PathBuf,
    /// The value `${NATIVE_BACKEND}` resolves to in the service's env.
    pub backend: String,
    pub runtimes: Vec<String>,
    /// None for a developer build named by `GARY4LOCAL_NATIVE_DIR_<ID>`.
    pub version: Option<String>,
    pub fallback_reason: Option<String>,
}

impl NativeInstall {
    /// Resolve a manifest/tool name the same way as the service launcher.
    /// Windows keeps `.exe`; Linux and macOS packages omit that suffix.
    pub fn executable(&self, name: &str) -> PathBuf {
        self.dir.join(executable_name(name))
    }
}

/// The service's env with `${NATIVE_BACKEND}` filled in. Anything still
/// holding a template is dropped, as for Python services.
pub fn launch_env(template: &[(String, String)], backend: &str) -> Vec<(String, String)> {
    // Audiocraft's released device selector expects ggml's registry name.
    let device_backend = if backend.eq_ignore_ascii_case("metal") { "MTL" } else { backend };
    template
        .iter()
        .map(|(key, value)| (key.clone(), value.replace("${NATIVE_BACKEND}", device_backend)))
        .filter(|(_, value)| !value.is_empty() && !value.contains("${"))
        .collect()
}

/// PATH with the named shared runtimes in front, so a backend DLL's imports
/// (cudart, cuBLAS) resolve from them. None when nothing needs adding.
pub fn path_with_runtimes(runtime_root: &Path, runtimes: &[String]) -> Option<OsString> {
    path_with_dirs(runtimes.iter().map(|name| shared_runtime_dir(runtime_root, name)).collect())
}

pub fn shared_runtime_dir(runtime_root: &Path, name: &str) -> PathBuf {
    runtime_root.join("native-runtimes").join(name)
}

/// PATH with these folders in front. None when there are none to add.
pub fn path_with_dirs(mut dirs: Vec<PathBuf>) -> Option<OsString> {
    if dirs.is_empty() {
        return None;
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    std::env::join_paths(dirs).ok()
}

/// A path as the C++ servers take it, without Windows' verbatim prefix.
fn server_path(path: &Path) -> String {
    let path = path.to_string_lossy();
    #[cfg(windows)]
    let path = if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
        std::borrow::Cow::Owned(format!(r"\\{unc}"))
    } else if let Some(disk) = path.strip_prefix(r"\\?\")
        .filter(|rest| rest.as_bytes().get(1..3) == Some(b":\\"))
    {
        // v0.1.1 joins tokenizer paths containing slashes, which Win32
        // does not normalize inside a verbatim path.
        std::borrow::Cow::Owned(disk.to_owned())
    } else {
        path
    };
    path.into_owned()
}

/// ACE Music takes its model path as an argument and selects the device via the environment.
pub fn acemusic_launch_args(models: &Path, port: u16) -> Vec<String> {
    vec!["--port".into(), port.to_string(), "--models".into(), server_path(models)]
}

/// The arguments for audio continuation and score transcription, each only when
/// all its files are there. They use YuE's tools and weights, plus the two
/// encoders in ACE Music's own models folder.
pub fn acemusic_audio_args(models: &Path, yuey: &NativeInstall, yuey_models: &Path) -> Vec<String> {
    let raw = [
        ("--semantic-model", models.join("flash-tokenizer.gguf")),
        ("--translator", models.join("flash-translator.gguf")),
        ("--vae-encoder", yuey.executable("yue2-vae-encode.exe")),
        ("--vae", yuey_models.join("yue2-vae-v1.0-F16.gguf")),
    ];
    let score = [
        ("--transcriber", yuey.executable("yue2-transcribe.exe")),
        ("--transcription-model", yuey_models.join(crate::model_catalog::YUEY_TRANSCRIPTION_MODEL)),
    ];
    let present = |files: &[(&str, PathBuf)]| {
        files.iter().all(|(_, path)| {
            std::fs::metadata(path).is_ok_and(|file| file.is_file() && file.len() > 0)
        })
    };
    let mut args = Vec::new();
    if present(&raw) {
        for (flag, path) in &raw {
            args.extend([(*flag).to_owned(), server_path(path)]);
        }
        let device = match yuey.backend.as_str() {
            "cuda" | "vulkan" | "metal" => yuey.backend.as_str(),
            _ => "cpu",
        };
        args.extend(["--vae-device".into(), device.into()]);
    }
    if present(&score) {
        for (flag, path) in &score {
            args.extend([(*flag).to_owned(), server_path(path)]);
        }
    }
    args
}

/// Where darius looks for YuE's transcriber and its model. darius checks for them
/// on each request, so it can start before they are there.
pub fn darius_transcriber_env(yuey_dir: &Path, yuey_models: &Path) -> [(&'static str, String); 2] {
    [
        ("MRT_TRANSCRIBER", server_path(&yuey_dir.join(executable_name("yue2-transcribe.exe")))),
        ("MRT_TRANSCRIPTION_MODEL", server_path(&yuey_models.join(crate::model_catalog::YUEY_TRANSCRIPTION_MODEL))),
    ]
}

/// The natural lengths, in seconds, that ACE Music's server can be set to offer.
pub const ACEMUSIC_NATURAL_MAX_SECONDS: std::ops::RangeInclusive<u32> = 120..=600;

pub const ACEMUSIC_REPLAY_ENV: &str = "ACEMUSIC_LM_CUDA_REPLAY";

/// Replay nearly doubles the language model's speed on CUDA, with the same
/// output. A value already in gary4local's environment wins, so `0` turns it off.
pub fn acemusic_uses_replay(backend: &str, inherited: Option<&std::ffi::OsStr>) -> bool {
    inherited.is_none() && backend.to_ascii_lowercase().starts_with("cuda")
}

pub const ACEMUSIC_LEGACY_PROBE_VERSION: &str = "v0.1.1";

pub fn acemusic_legacy_probe(output: &std::process::Output) -> Result<serde_json::Value, String> {
    let help = String::from_utf8_lossy(&output.stdout);
    if output.status.success() && help.starts_with("usage: acemusic-server ") {
        Ok(serde_json::json!({"service":"acemusic", "probe":"launcher-only", "devices":[]}))
    } else {
        Err(format!("ACE Music launcher check failed ({}): {}", output.status,
                    String::from_utf8_lossy(&output.stderr)))
    }
}

/// Native releases can be ZIPs or gzip tarballs. The download cache names files
/// by digest, so detect the archive format from its header.
pub fn extract_native_archive(archive: &Path, into: &Path) -> Result<(), String> {
    use std::io::{Read, Seek};
    let error = |error: std::io::Error| format!("{}: {error}", archive.display());
    let mut file = std::fs::File::open(archive).map_err(error)?;
    let mut header = [0; 2];
    file.read_exact(&mut header).map_err(error)?;
    if header != [0x1f, 0x8b] {
        return extract_zip(archive, into);
    }
    file.rewind().map_err(error)?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    for entry in tar.entries().map_err(error)? {
        let mut entry = entry.map_err(error)?;
        let ty = entry.header().entry_type();
        if ty.is_symlink() {
            let link = entry.link_name().map_err(error)?
                .ok_or_else(|| "tar symlink missing its target".to_string())?;
            let mut components = link.components();
            if !matches!(components.next(), Some(std::path::Component::Normal(_)))
                || components.next().is_some() {
                return Err(format!("unsafe tar symlink: {}", link.display()));
            }
        } else if !(ty.is_file() || ty.is_dir()) {
            return Err(format!("unsupported native tar entry: {ty:?}"));
        }
        if !entry.unpack_in(into).map_err(error)? {
            return Err("native tar entry escapes the installation directory".into());
        }
    }
    Ok(())
}

pub fn extract_zip(archive: &Path, into: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive)
        .map_err(|error| format!("cannot open {}: {error}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|error| format!("{} is not a readable zip: {error}", archive.display()))?;
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|error| format!("cannot read {}: {error}", archive.display()))?;
        let relative = entry.enclosed_name().ok_or_else(|| {
            format!(
                "{} contains an unsafe path: {}",
                archive.display(),
                entry.name()
            )
        })?;
        let target = into.join(relative);
        if entry.is_dir() {
            std::fs::create_dir_all(&target)
                .map_err(|error| format!("cannot create {}: {error}", target.display()))?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
        }
        let mut out = std::fs::File::create(&target)
            .map_err(|error| format!("cannot write {}: {error}", target.display()))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|error| format!("cannot write {}: {error}", target.display()))?;
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            // Keep executable bits, without granting setuid/setgid privileges.
            std::fs::set_permissions(&target, std::fs::Permissions::from_mode(mode & 0o777))
                .map_err(|error| {
                    format!("cannot set permissions on {}: {error}", target.display())
                })?;
        }
    }
    Ok(())
}

/// Manifests retain Windows executable names; Unix packages omit that suffix.
pub fn executable_name(name: &str) -> &str {
    if cfg!(windows) {
        name
    } else {
        name.strip_suffix(".exe").unwrap_or(name)
    }
}

/// Some Vulkan software drivers are exposed as GPU devices by ggml. They
/// cannot satisfy an installation that requires GPU generation.
pub fn is_generation_gpu(device: &serde_json::Value) -> bool {
    let kind = device["type"].as_str().unwrap_or("").to_ascii_lowercase();
    if !matches!(kind.as_str(), "gpu" | "igpu" | "integrated_gpu" | "discrete_gpu") {
        return false;
    }
    let description = format!("{} {}", device["name"].as_str().unwrap_or(""),
        device["description"].as_str().unwrap_or("")).to_ascii_lowercase();
    !["llvmpipe", "lavapipe", "swiftshader", "software rasterizer"]
        .iter().any(|name| description.contains(name))
}

/// ggml reports Metal's registry as `MTL`; package manifests call it `metal`.
pub fn backend_matches(reported: &str, requested: &str) -> bool {
    let normalized = |name: &str| match name.trim().to_ascii_lowercase().as_str() {
        "metal" | "mtl" => "metal".to_string(),
        other => other.to_string(),
    };
    normalized(reported).contains(&normalized(requested))
}

#[cfg(test)]
mod executable_tests {
    use super::*;

    #[test]
    fn native_tool_paths_match_the_service_launcher_on_this_platform() {
        let install = NativeInstall {
            dir: PathBuf::from("native runtime with spaces"),
            backend: "vulkan".into(), runtimes: Vec::new(), version: None, fallback_reason: None,
        };
        for name in ["sa3-server", "sa3-train", "sa3-audio-analyze", "sa3-lora-convert", "ace-train", "ace-server", "sat-server", "musicgen-server", "melodyflow-server", "yue2-server"] {
            let manifest_name = format!("{name}.exe");
            let expected = install.dir.join(if cfg!(windows) { manifest_name.clone() } else { name.into() });
            assert_eq!(install.executable(&manifest_name), expected);
            let launch = NativeLaunch::new(Path::new("profile"), &manifest_name, &install, Vec::new(), Vec::new(), &[]);
            assert_eq!(launch.program, expected);
            assert_eq!(install.executable(name), install.dir.join(name));
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    #[test]
    fn metal_registry_alias_preserves_other_backend_choices() {
        for name in ["MTL", "mtl", "Metal", "metal"] {
            assert!(super::backend_matches(name, "metal"));
            assert!(super::backend_matches(name, "MTL"));
            assert!(!super::backend_matches(name, "cuda"));
            assert!(!super::backend_matches(name, "vulkan"));
        }
        assert!(super::backend_matches("CUDA", "cuda"));
        assert!(super::backend_matches("Vulkan", "vulkan"));
        assert!(!super::backend_matches("CPU", "metal"));
        let template = vec![("AC_DEVICE".into(), "${NATIVE_BACKEND}".into())];
        assert_eq!(super::launch_env(&template, "metal"), vec![("AC_DEVICE".into(), "MTL".into())]);
        assert_eq!(super::launch_env(&template, "cuda"), vec![("AC_DEVICE".into(), "cuda".into())]);
    }
    use super::is_generation_gpu;
    use serde_json::json;

    #[test]
    fn software_vulkan_does_not_count_as_a_generation_gpu() {
        for description in ["llvmpipe (LLVM 20.1.2, 256 bits)", "lavapipe", "SwiftShader Device"] {
            assert!(!is_generation_gpu(&json!({"type":"gpu", "backend":"Vulkan", "description":description})));
        }
        assert!(!is_generation_gpu(&json!({"type":"cpu", "description":"AMD Ryzen"})));
        for (kind, description) in [("gpu", "NVIDIA GeForce RTX 5070 Laptop GPU"), ("gpu", "NVIDIA GB10"), ("integrated_gpu", "AMD Radeon 8060S")] {
            assert!(is_generation_gpu(&json!({"type":kind,"description":description})));
        }
    }
}
