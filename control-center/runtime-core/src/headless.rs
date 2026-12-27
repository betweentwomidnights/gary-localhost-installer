//! GUI-free native service host with independent runtime profiles and an optional
//! desktop-compatible LoRA library.
use crate::runtime::{self, NativeInstall, NativeLaunch};
use crate::sa3_adapter::{AdapterListener, AdapterOptions};
use crate::service::Service;
use crate::workload_job::ManagedChild;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub path: PathBuf,
    pub sha256: String,
    #[serde(skip)]
    url: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub service: Service,
    #[serde(default = "default_root")]
    pub runtime_root: PathBuf,
    #[serde(default)]
    pub models_dir: PathBuf,
    /// Managed model storage shared with desktop: absolute, or desktop to follow desktop's selected
    /// storage. None keeps the profile's own runtime_root/models.
    #[serde(default)]
    pub models_root: Option<PathBuf>,
    /// Desktop-compatible LoRA and training storage. None preserves an isolated legacy profile.
    #[serde(default)]
    pub library_root: Option<PathBuf>,
    #[serde(default)]
    pub core: Package,
    #[serde(default)]
    pub backend: Package,
    /// Omit for the manifest pinned in this build. Local archive pairs override it.
    #[serde(default)]
    pub manifest: Option<PathBuf>,
    #[serde(skip)]
    expected_version: Option<String>,
    /// Exact GPU name returned by --props, e.g. CUDA0 or Vulkan0.
    pub device: String,
    pub public_port: u16,
    pub model: String,
    pub encoding: String,
    #[serde(default)]
    pub selected_models: std::collections::BTreeMap<String, String>,
    #[serde(default = "f16")]
    pub t5_encoding: String,
    #[serde(default = "f16")]
    pub ae_encoding: String,
    #[serde(default = "threads")]
    pub threads: usize,
    #[serde(default)]
    pub defaults: Map<String, Value>,
    /// ACE Music only: the longest song it may choose for itself, in seconds.
    #[serde(default)]
    pub natural_max_seconds: Option<u32>,
    /// ACE Music only: the YuE config whose tools and weights score remix and audio
    /// continuation use. Defaults to a yuey.json beside this config.
    #[serde(default)]
    pub yuey_config: Option<PathBuf>,
    /// Shared runtimes the backend needs on PATH, by name. Resolved from the manifest.
    #[serde(skip)]
    shared_runtimes: Vec<(String, Package)>,
}
fn f16() -> String {
    "f16".into()
}
fn threads() -> usize {
    4
}
pub(crate) fn default_root() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let base =
        std::env::var_os("HOME").map(|p| PathBuf::from(p).join("Library/Application Support"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".local/share")));
    base.map(|p| p.join("gary4local/headless"))
        .unwrap_or_default()
}

#[derive(Debug)]
pub struct ConfigError {
    pub code: &'static str,
    pub message: String,
    pub hint: &'static str,
}
impl std::fmt::Display for ConfigError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(&self.message)
    }
}

impl Config {
    pub fn read(path: &Path) -> Result<Self, String> {
        Self::read_checked(path).map_err(|error| error.to_string())
    }
    pub fn read_checked(path: &Path) -> Result<Self, ConfigError> {
        let raw = std::fs::read(path).map_err(|error| ConfigError {
            code: "config_unreadable",
            message: format!("Cannot read config {}: {error}", path.display()),
            hint: "Check the config path and permissions, or create a config with init.",
        })?;
        let mut config = Self::from_bytes(&raw)?;
        if config.service == Service::Acemusic && config.yuey_config.is_none() {
            // The console keeps every service's config in one folder.
            config.yuey_config = std::path::absolute(path.with_file_name("yuey.json")).ok()
                .filter(|path| Self::read_checked(path).is_ok_and(|yuey| yuey.service == Service::Yuey));
        }
        Ok(config)
    }
    pub fn from_bytes(raw: &[u8]) -> Result<Self, ConfigError> {
        let mut config: Self = serde_json::from_slice(raw).map_err(|error| ConfigError {
            code: "config_invalid_json",
            message: format!("Invalid headless config: {error}"),
            hint: "Use schema to inspect the config fields; unknown fields are rejected.",
        })?;
        if config.library_root.as_deref() == Some(Path::new("desktop")) {
            config.library_root = Some(crate::lora_library::desktop_root().map_err(|message| ConfigError {
                code: "library_unavailable", message,
                hint: "Check desktop storage settings or set an absolute library_root.",
            })?);
        }
        if config.models_root.as_deref() == Some(Path::new("desktop")) {
            config.models_root = Some(crate::model_store::desktop_models_root().map_err(|message| ConfigError {
                code: "models_unavailable", message,
                hint: "Check desktop storage settings or set an absolute models_root.",
            })?);
        }
        if config.models_root.is_some() && !config.models_dir.as_os_str().is_empty() {
            return Err(ConfigError {
                code: "config_invalid",
                message: "Use either models_dir for external weights or models_root for shared managed storage, not both.".into(),
                hint: "Omit models_dir to share desktop's models.",
            });
        }
        if config.models_dir.as_os_str().is_empty() {
            config.models_dir = config.managed_models_dir();
        }
        config.resolve_packages().map_err(|message| ConfigError {
            code: "config_package_resolution", message,
            hint: "Inspect capabilities for published backends, or provide a verified local archive pair.",
        })?;
        config.validate().map_err(|message| ConfigError {
            code: "config_invalid", message,
            hint: "Use absolute paths, a dedicated runtime root, a nonzero port and an exact GPU device name.",
        })?;
        Ok(config)
    }
    pub fn log_path(&self) -> PathBuf {
        self.runtime_root
            .join("logs")
            .join(format!("{}-native.log", self.service.id()))
    }
    pub fn managed_models_dir(&self) -> PathBuf {
        self.models_root.as_ref().map_or_else(
            || self.private_models_dir(),
            |root| root.join(self.service.id()),
        )
    }
    /// Where this profile kept its own models before it shared desktop's.
    pub fn private_models_dir(&self) -> PathBuf {
        self.runtime_root.join("models").join(self.service.id())
    }
    /// True when managed weights live in storage other profiles and desktop also use.
    pub fn shares_models(&self) -> bool {
        self.models_root.is_some() && self.models_dir == self.managed_models_dir()
    }
    pub fn adapters_dir(&self) -> PathBuf {
        self.library_root.as_ref().map_or_else(
            || self.runtime_root.join("adapters"),
            |root| crate::lora_library::adapters_dir(root, self.service),
        )
    }
    pub fn prompts_dir(&self) -> PathBuf {
        self.library_root.as_ref().map_or_else(
            || self.runtime_root.join("prompts"),
            |root| root.join(self.service.id()).join("prompts"),
        )
    }
    pub fn training_dir(&self) -> PathBuf {
        self.library_root.as_ref().map_or_else(
            || self.runtime_root.join("training"),
            |root| root.join(self.service.id()).join("training"),
        )
    }
    pub fn model_files(&self) -> Result<Vec<&'static crate::model_catalog::PinnedHfFile>, String> {
        if self.service == Service::Sa3 {
            return crate::model_catalog::sa3_medium_files(
                &self.model,
                &self.encoding,
                &self.t5_encoding,
                &self.ae_encoding,
            );
        }
        let mut files =
            crate::model_catalog::service_files(self.service, &self.model, &self.encoding)?;
        let mut names: std::collections::HashSet<_> =
            files.iter().map(|file| file.filename.as_str()).collect();
        for (model, encoding) in &self.selected_models {
            files.extend(
                crate::model_catalog::service_files(self.service, model, encoding)?
                    .into_iter()
                    .filter(|file| names.insert(&file.filename)),
            );
        }
        Ok(files)
    }

    pub fn recommended_tier(&self, model: &str) -> Option<&'static str> {
        use crate::model_catalog::{recommended_model_precision, recommended_yuey_tier};
        let props: Value =
            serde_json::from_slice(&std::fs::read(self.installed_dir().join("props.json")).ok()?)
                .ok()?;
        let device = self.selected_gpu(&props)?;
        let memory = device["memory_total_bytes"]
            .as_u64()
            .filter(|&bytes| bytes > 0)?;
        match self.service {
            Service::Gary | Service::Carey => {
                Some(recommended_model_precision(self.service, model, memory))
                    .filter(|tier| !tier.is_empty())
            }
            Service::Yuey => {
                let hardware = &props["hardware"];
                if hardware["memory_total_bytes"].as_u64() != Some(memory) {
                    return None;
                }
                recommended_yuey_tier(hardware["recommended_encoding"].as_str()?)
            }
            _ => None,
        }
    }

    fn selected_gpu<'a>(&self, props: &'a Value) -> Option<&'a Value> {
        props["devices"]
            .as_array()?
            .iter()
            .filter(|device| {
                device["backend"]
                    .as_str()
                    .is_some_and(|backend| runtime::backend_matches(backend, self.backend_name()))
            })
            .enumerate()
            .find_map(|(index, device)| {
                let matches = self.service == Service::Acemusic && self.device == "Metal"
                    || device["name"] == self.device
                    || (device["name"].is_null()
                        && format!("{}{}", device["backend"].as_str().unwrap_or(""), index)
                            == self.device);
                (matches && runtime::is_generation_gpu(device)).then_some(device)
            })
    }
    pub fn summary(&self) -> Value {
        json!({"service":self.service, "platform":runtime::current_platform(), "runtime_root":self.runtime_root,
            "models_dir":self.models_dir, "models_root":self.models_root, "model":self.model, "encoding":self.encoding, "selected_models":self.selected_models,
            "t5_encoding":self.t5_encoding, "ae_encoding":self.ae_encoding,
            "natural_max_seconds":self.natural_max_seconds, "yuey_config":self.yuey_config,
            "shared_runtimes":self.shared_runtimes.iter().map(|(name, package)| json!({"name":name,"sha256":package.sha256,"url":package.url})).collect::<Vec<_>>(),
            "device":self.device, "library_root":self.library_root, "public_port":self.public_port,"expected_version":self.expected_version,
            "public_url":format!("http://127.0.0.1:{}",self.public_port),
            "runtime_directory":self.installed_dir(),
            "packages":{"core":{"path":self.core.path,"sha256":self.core.sha256,"url":self.core.url},
                "backend":{"path":self.backend.path,"sha256":self.backend.sha256,"url":self.backend.url}}})
    }
    fn resolve_packages(&mut self) -> Result<(), String> {
        let local =
            !self.core.path.as_os_str().is_empty() || !self.backend.path.as_os_str().is_empty();
        if local {
            if self.manifest.is_some() {
                return Err("Choose a manifest or a local archive pair".into());
            }
            return Ok(());
        }
        let manifest = if let Some(path) = &self.manifest {
            if !path.is_absolute() {
                return Err("Use an absolute manifest path".into());
            }
            crate::manifest::load_manifest(path)?
        } else {
            let mut manifest: crate::manifest::Manifest =
                serde_json::from_str(crate::manifest::BUNDLED_JSON).map_err(err)?;
            manifest.resolve_native_bundles()?;
            manifest
        };
        let native = manifest
            .services
            .iter()
            .find(|s| s.id == self.service.id())
            .and_then(|s| s.native.as_ref())
            .ok_or(if self.service == Service::Darius {
                "darius preview setup requires a verified local core and backend archive pair"
            } else {
                "The manifest lacks this native service"
            })?;
        let platform = runtime::current_platform();
        let packages = native
            .platforms
            .get(platform)
            .ok_or_else(|| format!("No published native package for {platform}"))?;
        let backend = packages.backends.get(self.backend_name()).ok_or_else(|| {
            format!(
                "No published {} package for {platform}; Linux previews currently offer Vulkan",
                self.backend_name()
            )
        })?;
        let resolve = |package: &crate::manifest::NativePackage| -> Result<Package, String> {
            if !crate::download::is_sha256(&package.sha256) {
                return Err("Manifest packages need a full SHA256".into());
            }
            let url = reqwest::Url::parse(&package.url).map_err(err)?;
            if url.scheme() != "https" {
                return Err("Manifest runtime downloads require HTTPS".into());
            }
            Ok(Package {
                path: self
                    .runtime_root
                    .join("downloads")
                    .join(format!("{}.zip", package.sha256.to_ascii_lowercase())),
                sha256: package.sha256.clone(),
                url: Some(package.url.clone()),
            })
        };
        self.core = resolve(&packages.core)?;
        self.backend = resolve(backend)?;
        for name in packages.core.requires.iter().chain(&backend.requires) {
            if self.shared_runtimes.iter().any(|(known, _)| known == name) {
                continue;
            }
            if !crate::manifest::valid_runtime_name(name) {
                return Err(format!("Invalid shared runtime name: {name}"));
            }
            let package = manifest
                .native_runtimes
                .get(name)
                .ok_or_else(|| format!("The manifest lacks the shared runtime {name}"))?;
            self.shared_runtimes.push((name.clone(), resolve(package)?));
        }
        self.expected_version = Some(native.version.clone());
        Ok(())
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        for path in [
            &self.runtime_root,
            &self.models_dir,
            &self.core.path,
            &self.backend.path,
        ] {
            if !path.is_absolute() {
                return Err(format!("Use an absolute path: {}", path.display()));
            }
            if path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err("Use normalized paths without '..'".into());
            }
        }
        if self.runtime_root.parent().is_none() || self.runtime_root == self.models_dir {
            return Err(
                "Use a dedicated runtime root, separate from the existing models directory".into(),
            );
        }
        if !self.selected_models.is_empty() {
            if !matches!(self.service, Service::Gary | Service::Carey)
                || self.models_dir != self.managed_models_dir()
            {
                return Err(
                    "Multiple model selections require managed Gary or Carey storage.".into(),
                );
            }
            if self.selected_models.get(&self.model) != Some(&self.encoding) {
                return Err(
                    "The primary model and encoding must match its selected_models entry.".into(),
                );
            }
            self.model_files()?;
        }
        if let Some(root) = &self.library_root {
            if !root.is_absolute() || root.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Err("Use an absolute normalized library_root".into());
            }
        }
        if let Some(root) = &self.models_root {
            if !root.is_absolute() || root.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Err("Use an absolute normalized models_root".into());
            }
            if root.starts_with(&self.runtime_root) || self.runtime_root.starts_with(root) {
                return Err("Use a models_root outside the runtime root".into());
            }
        }
        if self.public_port == 0 {
            return Err("Use a nonzero public loopback port".into());
        }
        if matches!(self.service, Service::Darius | Service::Acemusic) {
            self.model_files()?;
        }
        if !(self.device.starts_with("CUDA") || self.device.starts_with("Vulkan")
            || self.service == Service::Acemusic && matches!(self.device.as_str(), "Metal" | "MTL0"))
            || self.threads == 0
            || self.threads > 256
        {
            return Err("Select an exact CUDA/Vulkan GPU name and 1..=256 threads".into());
        }
        if self.service != Service::Acemusic && (self.natural_max_seconds.is_some() || self.yuey_config.is_some()) {
            return Err("natural_max_seconds and yuey_config are ACE Music settings".into());
        }
        let natural = runtime::ACEMUSIC_NATURAL_MAX_SECONDS;
        if self.natural_max_seconds.is_some_and(|seconds| !natural.contains(&seconds)) {
            return Err(format!("Use a natural_max_seconds from {} to {}", natural.start(), natural.end()));
        }
        if self.yuey_config.as_ref().is_some_and(|path| !path.is_absolute()) {
            return Err("Use an absolute yuey_config path".into());
        }
        for package in [&self.core, &self.backend] {
            if package.sha256.len() != 64 || !package.sha256.bytes().all(|c| c.is_ascii_hexdigit())
            {
                return Err("Both archives require their full SHA256".into());
            }
        }
        Ok(())
    }
    fn backend_name(&self) -> &str {
        if matches!(self.device.as_str(), "Metal" | "MTL0") {
            "metal"
        } else if self.device.starts_with("CUDA") {
            "cuda"
        } else {
            "vulkan"
        }
    }
    pub(crate) fn installed_dir(&self) -> PathBuf {
        let package = self.service.package();
        let core = self.core.sha256.to_ascii_lowercase();
        let backend = self.backend.sha256.to_ascii_lowercase();
        let runtimes = self.runtime_root.join("runtimes");
        let directory = runtimes.join(format!("{package}-{core}-{backend}"));
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            const MAX_PATH: usize = 260;
            // ggml skips a CPU backend whose path is any longer, falling back to a slower
            // one or none at all. This is the longest name the packages carry.
            const MAX_BACKEND_PATH: usize = 250;
            const LONGEST_BACKEND: &str = "ggml-cpu-sandybridge.dll";
            let len = |path: PathBuf| path.as_os_str().encode_wide().count();
            // Keep all members of a shared bundle on the same runtime path.
            let too_long = Service::ALL.into_iter()
                .filter(|service| service.package() == package)
                .any(|service| {
                    let executable = directory.join(service.executable());
                    len(executable.with_file_name(LONGEST_BACKEND)) > MAX_BACKEND_PATH || len(executable) >= MAX_PATH
                });
            if too_long {
                let digest = Sha256::digest(format!("{core}:{backend}").as_bytes());
                return runtimes.join(format!("{package}-{digest:x}"));
            }
        }
        directory
    }
    fn shared_runtime_dirs(&self) -> Vec<PathBuf> {
        self.shared_runtimes
            .iter()
            .map(|(name, _)| runtime::shared_runtime_dir(&self.runtime_root, name))
            .collect()
    }
    /// The YuE setup ACE Music borrows its transcriber and audio encoder from.
    fn yuey(&self) -> Result<Option<Self>, String> {
        let Some(path) = &self.yuey_config else {
            return Ok(None);
        };
        let yuey = Self::read(path)?;
        if yuey.service != Service::Yuey {
            return Err(format!("{} is not a YuE config", path.display()));
        }
        Ok(Some(yuey))
    }
    /// ACE Music's arguments for audio continuation and score transcription, and the
    /// shared runtimes YuE's tools need. Empty until YuE is installed.
    fn acemusic_audio(&self) -> (Vec<String>, Vec<PathBuf>) {
        let Ok(Some(yuey)) = self.yuey() else {
            return Default::default();
        };
        let dir = yuey.installed_dir();
        if metadata(&yuey, &dir).is_err() || !missing_shared_runtimes(&yuey).is_empty() {
            return Default::default();
        }
        let install = NativeInstall {
            dir,
            backend: yuey.backend_name().into(),
            runtimes: Vec::new(),
            version: None,
            fallback_reason: None,
        };
        let args = runtime::acemusic_audio_args(&self.models_dir, &install, &yuey.models_dir);
        let dirs = if args.is_empty() { Vec::new() } else { yuey.shared_runtime_dirs() };
        (args, dirs)
    }
    pub(crate) fn launch(&self, directory: PathBuf, native_port: u16) -> NativeLaunch {
        let install = NativeInstall {
            dir: directory,
            backend: self.device.clone(),
            runtimes: self.shared_runtimes.iter().map(|(name, _)| name.clone()).collect(),
            version: None,
            fallback_reason: None,
        };
        if self.service == Service::Acemusic {
            let mut env = vec![
                ("ACEMUSIC_DEVICE".into(), self.device.clone()),
                ("ACEMUSIC_THREADS".into(), self.threads.to_string()),
            ];
            let inherited = std::env::var_os(runtime::ACEMUSIC_REPLAY_ENV);
            if runtime::acemusic_uses_replay(&self.device, inherited.as_deref()) {
                env.push((runtime::ACEMUSIC_REPLAY_ENV.into(), "1".into()));
            }
            let natural = self.natural_max_seconds.unwrap_or(*runtime::ACEMUSIC_NATURAL_MAX_SECONDS.start());
            env.push(("ACEMUSIC_NATURAL_MAX_SECONDS".into(), natural.to_string()));
            let (audio_args, yuey_dirs) = self.acemusic_audio();
            let mut args = runtime::acemusic_launch_args(&self.models_dir, native_port);
            args.extend(audio_args);
            let mut launch = NativeLaunch::new(
                &self.runtime_root, self.service.executable(), &install, args, env, &[],
            );
            if !yuey_dirs.is_empty() {
                let dirs = self.shared_runtime_dirs().into_iter().chain(yuey_dirs).collect();
                if let Some(path) = runtime::path_with_dirs(dirs) {
                    launch.env.push(("PATH".into(), path));
                }
            }
            return launch;
        }
        if self.service == Service::Darius {
            // An mrt2-base or mrt2-small profile names MRT2's file instead, and has no MRT3.
            let encoding = self.encoding.to_ascii_uppercase();
            let (variable, model) = match self.model.strip_prefix("mrt2-") {
                Some("base") => ("MRT2_MODEL", format!("magenta-realtime-2-base-{encoding}.gguf")),
                // darius finds the small one in MRT_MODELS_DIR by itself.
                _ => ("MRT_MODEL", format!("magenta-realtime-3-base-{encoding}.gguf")),
            };
            return NativeLaunch::new(
                &self.runtime_root,
                self.service.executable(),
                &install,
                Vec::new(),
                vec![
                    ("MRT_PORT".into(), native_port.to_string()),
                    ("MRT_BACKEND".into(), self.device.clone()),
                    ("MRT_MODELS_DIR".into(), self.models_dir.to_string_lossy().into()),
                    (variable.into(), self.models_dir.join(model).to_string_lossy().into()),
                    ("MRT_MUSICCOCA".into(), self.models_dir.join("resources/musiccoca").to_string_lossy().into()),
                ],
                &[],
            );
        }
        if self.service != Service::Sa3 {
            let mut args = vec![
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                native_port.to_string(),
                "--device".into(),
                self.device.clone(),
                if self.service == Service::Carey {
                    "--models"
                } else {
                    "--models-dir"
                }
                .into(),
                self.models_dir.to_string_lossy().into_owned(),
            ];
            match self.service {
                Service::StableAudio | Service::Foundation => args.extend([
                    "--model".into(),
                    self.model.clone(),
                    "--encoding".into(),
                    self.encoding.clone(),
                ]),
                Service::Yuey => args.extend(["--encoding".into(), self.encoding.clone()]),
                Service::Carey => args.extend([
                    "--adapters".into(),
                    self.adapters_dir()
                        .to_string_lossy()
                        .into_owned(),
                ]),
                Service::Gary | Service::Melodyflow => args.extend([
                    "--adapters-dir".into(),
                    self.adapters_dir()
                        .to_string_lossy()
                        .into_owned(),
                ]),
                Service::Sa3 | Service::Darius | Service::Acemusic => unreachable!(),
            }
            let mut env = vec![
                (
                    "TMPDIR".into(),
                    self.runtime_root.join("tmp").to_string_lossy().into_owned(),
                ),
                (
                    "XDG_CACHE_HOME".into(),
                    self.runtime_root
                        .join("cache")
                        .to_string_lossy()
                        .into_owned(),
                ),
            ];
            if self.service == Service::Yuey {
                // Desktop's default ceiling. Without it the server used its own
                // 180, which also lets a continuation source run to 170 s.
                env.push((
                    "YUE2_NATURAL_MAX_SECONDS".into(),
                    YUEY_NATURAL_MAX_SECONDS.into(),
                ));
                // As in desktop's manifest: services share the GPU, so no
                // request may keep yuey's models loaded.
                env.push(("YUE2_FORCE_UNLOAD".into(), "1".into()));
            }
            return NativeLaunch::new(
                &self.runtime_root,
                self.service.executable(),
                &install,
                args,
                env,
                &[],
            );
        }
        NativeLaunch::new(
            &self.runtime_root,
            "sa3-server.exe",
            &install,
            vec![
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                native_port.to_string(),
                "--models-dir".into(),
                self.models_dir.to_string_lossy().into(),
                "--model".into(),
                self.model.clone(),
                "--encoding".into(),
                self.encoding.clone(),
                "--t5-encoding".into(),
                self.t5_encoding.clone(),
                "--ae-encoding".into(),
                self.ae_encoding.clone(),
                "--threads".into(),
                self.threads.to_string(),
            ],
            vec![
                ("SA3_DEVICE".into(), self.device.clone()),
                (
                    "SA3_ADAPTERS_DIR".into(),
                    self.adapters_dir().to_string_lossy().into(),
                ),
                (
                    "SA3_PROMPTS_DIR".into(),
                    self.prompts_dir().to_string_lossy().into(),
                ),
                (
                    "TMPDIR".into(),
                    self.runtime_root.join("tmp").to_string_lossy().into(),
                ),
                (
                    "TMP".into(),
                    self.runtime_root.join("tmp").to_string_lossy().into(),
                ),
                (
                    "TEMP".into(),
                    self.runtime_root.join("tmp").to_string_lossy().into(),
                ),
                (
                    "XDG_CACHE_HOME".into(),
                    self.runtime_root.join("cache").to_string_lossy().into(),
                ),
                (
                    "CUDA_CACHE_PATH".into(),
                    self.runtime_root
                        .join("cache/cuda")
                        .to_string_lossy()
                        .into(),
                ),
                (
                    "__GL_SHADER_DISK_CACHE_PATH".into(),
                    self.runtime_root
                        .join("cache/nvidia")
                        .to_string_lossy()
                        .into(),
                ),
            ],
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config(root: PathBuf) -> Config {
        let absolute = std::env::temp_dir().canonicalize().unwrap();
        Config {
            service: Service::Sa3,
            library_root: None,
            models_root: None,
            runtime_root: root,
            models_dir: absolute.join("existing-models"),
            core: Package {
                path: absolute.join("core.zip"),
                sha256: "a".repeat(64),
                url: None,
            },
            backend: Package {
                path: absolute.join("vulkan.zip"),
                sha256: "b".repeat(64),
                url: None,
            },
            device: "Vulkan0".into(),
            public_port: 28101,
            model: "medium".into(),
            encoding: "f16".into(),
            selected_models: Default::default(),
            t5_encoding: f16(),
            ae_encoding: f16(),
            threads: 4,
            defaults: Map::new(),
            manifest: None,
            expected_version: None,
            natural_max_seconds: None,
            yuey_config: None,
            shared_runtimes: Vec::new(),
        }
    }
    #[test]
    fn darius_profiles_choose_mrt3_or_mrt2() {
        let root = std::env::temp_dir().canonicalize().unwrap().join("darius-profile");
        let mut config = config(root.clone());
        config.service = Service::Darius;
        for (model, encoding, variable, file) in [
            ("base", "q4_k_m", "MRT_MODEL", "magenta-realtime-3-base-Q4_K_M.gguf"),
            ("mrt2-base", "q8_0", "MRT2_MODEL", "magenta-realtime-2-base-Q8_0.gguf"),
        ] {
            config.model = model.into();
            config.encoding = encoding.into();
            let launch = config.launch(root.join("runtime"), 28104);
            let chosen: Vec<_> = launch.env.iter().filter(|(key, _)| key == "MRT_MODEL" || key == "MRT2_MODEL").collect();
            assert_eq!(chosen.len(), 1);
            assert_eq!(chosen[0].0, variable);
            assert_eq!(std::path::Path::new(&chosen[0].1), config.models_dir.join(file));
            // The file it points at is one the profile downloads.
            assert!(crate::model_catalog::service_files(Service::Darius, model, encoding).unwrap().iter().any(|pinned| pinned.filename == file));
        }
        assert!(crate::model_catalog::service_files(Service::Darius, "mrt2-small", "q8_0").is_ok());
        assert!(crate::model_catalog::service_files(Service::Darius, "mrt2-small", "q4_k_m").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn headless_runtime_compacts_long_windows_paths_without_aliasing_packages() {
        use std::os::windows::ffi::OsStrExt;

        let root = PathBuf::from(r"C:\gary4local");
        let mut config = config(root.clone());
        config.service = Service::Darius;
        let legacy = format!("darius-{}-{}", "a".repeat(64), "b".repeat(64));
        assert_eq!(config.installed_dir(), root.join("runtimes").join(&legacy));

        config.runtime_root = root.join("x".repeat(88));
        let runtimes = config.runtime_root.join("runtimes");
        let old_executable = runtimes.join(&legacy).join(config.service.executable());
        assert!(old_executable.as_os_str().encode_wide().count() >= 260);
        let compact = config.installed_dir();
        assert_eq!(compact.parent(), Some(runtimes.as_path()));
        assert!(compact.join(config.service.executable()).as_os_str().encode_wide().count() < 260);
        config.core.sha256 = "A".repeat(64);
        assert_eq!(config.installed_dir(), compact);
        config.backend.sha256 = "c".repeat(64);
        assert_ne!(config.installed_dir(), compact);

        // The CPU backends have longer names than the servers, and ggml's limit is lower.
        for service in [Service::Yuey, Service::Acemusic] {
            config.service = service;
            let backend_len = |config: &Config| {
                config.installed_dir().join(service.executable()).with_file_name("ggml-cpu-sandybridge.dll")
                    .as_os_str().encode_wide().count()
            };
            config.runtime_root = root.clone();
            let room = 250 - backend_len(&config);
            config.runtime_root = PathBuf::from(format!("{}{}", root.display(), "x".repeat(room)));
            assert_eq!(backend_len(&config), 250);
            config.runtime_root = PathBuf::from(format!("{}{}", root.display(), "x".repeat(room + 1)));
            assert!(backend_len(&config) < 200);
        }
    }

    #[test]
    fn acemusic_uses_a_dedicated_port_and_packaged_bin_layout() {
        let root = std::env::temp_dir().join(format!("gary-ace-music-{}", serial()));
        let mut config = config(root.clone());
        config.service = Service::Acemusic;
        config.device = "CUDA0".into();
        #[cfg(windows)]
        { config.models_dir = PathBuf::from(r"\\?\C:\ACE Music models"); }
        let launch = config.launch(root.join("runtime"), 28103);
        assert_eq!(launch.program, root.join("runtime").join(runtime::executable_name("bin/acemusic-server.exe")));
        assert_eq!(&launch.args[..3], ["--port", "28103", "--models"]);
        #[cfg(windows)]
        assert_eq!(launch.args[3], r"C:\ACE Music models");
        assert!(launch.env.iter().any(|(key, value)| key == "ACEMUSIC_DEVICE" && value == "CUDA0"));
        assert!(launch.env.iter().any(|(key, value)| key == runtime::ACEMUSIC_REPLAY_ENV && value == "1"));
        config.device = "Vulkan1".into();
        let launch = config.launch(root.join("runtime"), 28103);
        assert!(!launch.env.iter().any(|(key, _)| key == runtime::ACEMUSIC_REPLAY_ENV));
    }

    #[test]
    fn acemusic_replay_is_on_for_cuda_unless_the_user_chose() {
        assert!(runtime::acemusic_uses_replay("cuda", None));
        assert!(!runtime::acemusic_uses_replay("vulkan", None));
        assert!(!runtime::acemusic_uses_replay("metal", None));
        assert!(!runtime::acemusic_uses_replay("cuda", Some("0".as_ref())));
    }

    fn env_value(launch: &NativeLaunch, name: &str) -> Option<std::ffi::OsString> {
        launch.env.iter().rev().find(|(key, _)| key == name).map(|(_, value)| value.clone())
    }

    #[test]
    fn a_pinned_cuda_backend_brings_its_shared_runtime() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-pinned-cuda-{}", serial()));
        let pinned = json!({"services":[{"id":"yuey","native":{"platforms":{(runtime::current_platform()):{
            "core":{"url":"https://example.com/core.zip","sha256":"a".repeat(64)},
            "backends":{"cuda":{"url":"https://example.com/cuda.zip","sha256":"b".repeat(64),"requires":["cudart-12.8"]}}}}}}]});
        let mut manifest: Value = serde_json::from_str(crate::manifest::BUNDLED_JSON).unwrap();
        let service = manifest["services"].as_array_mut().unwrap().iter_mut().find(|service| service["id"] == "yuey").unwrap();
        service["native"]["platforms"] = pinned["services"][0]["native"]["platforms"].clone();
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("manifest.json");
        let body = json!({"service":"yuey","runtime_root":root.join("runtime"),"models_dir":root.join("models"),
            "manifest":path,"device":"CUDA0","public_port":28104,"model":"yue2","encoding":"q4_k_m"});
        let read = |manifest: &Value| {
            std::fs::write(&path, manifest.to_string()).unwrap();
            Config::from_bytes(body.to_string().as_bytes()).map_err(|error| error.message)
        };
        let config = read(&manifest).unwrap();
        assert_eq!(config.shared_runtimes[0].0, "cudart-12.8");
        assert_eq!(config.shared_runtimes[0].1.sha256, manifest["nativeRuntimes"]["cudart-12.8"]["sha256"]);
        let launch = config.launch(root.join("bin"), 28105);
        let first = std::env::split_paths(&env_value(&launch, "PATH").unwrap()).next().unwrap();
        assert_eq!(first, root.join("runtime/native-runtimes/cudart-12.8"));

        manifest["nativeRuntimes"] = json!({});
        assert!(read(&manifest).err().unwrap().contains("lacks the shared runtime"));
        let service = manifest["services"].as_array_mut().unwrap().iter_mut().find(|service| service["id"] == "yuey").unwrap();
        service["native"]["platforms"][runtime::current_platform()]["backends"]["cuda"]["requires"] = json!(["../outside"]);
        assert!(read(&manifest).err().unwrap().contains("Invalid shared runtime name"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn shared_runtimes_install_once_and_follow_their_pin() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-shared-runtime-{}", serial()));
        let mut config = config(root.clone());
        owned_root(&config).unwrap();
        let archive = |name: &str, dll: &str| {
            let path = root.join(name);
            let mut zip = zip::ZipWriter::new(File::create(&path).unwrap());
            zip.start_file(dll, zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(b"runtime").unwrap();
            zip.finish().unwrap();
            let sha256 = hash_file(&path).unwrap();
            Package { path, sha256, url: None }
        };
        let dir = runtime::shared_runtime_dir(&root, "cudart-12.8");
        config.shared_runtimes = vec![("cudart-12.8".into(), archive("one.zip", "one.dll"))];
        assert_eq!(missing_shared_runtimes(&config).len(), 1);
        install_shared_runtimes(&config).await.unwrap();
        assert!(dir.join("one.dll").is_file() && missing_shared_runtimes(&config).is_empty());
        assert!(!root.join("one.zip").exists());
        // Nothing to fetch the second time: the archive is gone.
        install_shared_runtimes(&config).await.unwrap();

        // A corrupt candidate leaves the installed copy alone; a new pin replaces it.
        let mut next = archive("two.zip", "two.dll");
        let sha256 = std::mem::replace(&mut next.sha256, "c".repeat(64));
        config.shared_runtimes = vec![("cudart-12.8".into(), next.clone())];
        assert!(install_shared_runtimes(&config).await.is_err());
        assert!(dir.join("one.dll").is_file());
        next.sha256 = sha256;
        config.shared_runtimes = vec![("cudart-12.8".into(), next)];
        install_shared_runtimes(&config).await.unwrap();
        assert!(dir.join("two.dll").is_file() && !dir.join("one.dll").exists());
        assert_eq!(std::fs::read_dir(dir.parent().unwrap()).unwrap().count(), 1);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn acemusic_borrows_yueys_tools_once_they_are_installed() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-ace-yuey-{}", serial()));
        let package = |name: &str, digit: &str| json!({"path":root.join(name),"sha256":digit.repeat(64)});
        let body = |service: &str, model: &str, encoding: &str, port: u16| json!({
            "service":service,"runtime_root":root.join(service),"models_dir":root.join(format!("{service}-models")),
            "core":package("core.zip", "a"),"backend":package("cuda.zip", "b"),
            "device":"CUDA0","public_port":port,"model":model,"encoding":encoding});
        for dir in ["acemusic-models", "yuey-models"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        let ace_path = root.join("acemusic.json");
        write_json(&ace_path, &body("acemusic", "flash", "mixed", 28106)).unwrap();
        let args = || Config::read(&ace_path).unwrap().launch(root.join("bin"), 28107).args;
        let base = args();
        assert_eq!(base.len(), 4);
        assert_eq!(Config::read(&ace_path).unwrap().yuey_config, None);

        // Found beside ACE Music's config, but unused until YuE is installed.
        write_json(&root.join("yuey.json"), &body("yuey", "yue2", "q4_k_m", 28108)).unwrap();
        let ace = Config::read(&ace_path).unwrap();
        assert_eq!(ace.yuey_config, Some(root.join("yuey.json")));
        assert_eq!(args(), base);
        let bin = ace.yuey().unwrap().unwrap().installed_dir();
        std::fs::create_dir_all(&bin).unwrap();
        write_json(&bin.join("BUILD-INFO.json"), &json!({"service":"yuey","platform":runtime::current_platform(),
            "dirty":false,"tests_run":true,"commit":"c","ggml_commit":"g"})).unwrap();
        let file = |path: PathBuf| std::fs::write(path, b"fixture").unwrap();
        for tool in ["yue2-transcribe.exe", "yue2-vae-encode.exe"] {
            file(bin.join(runtime::executable_name(tool)));
        }
        file(root.join("yuey-models/sheetsage2-mert2-0.7B-v1.0-F16.gguf"));
        file(root.join("yuey-models/yue2-vae-v1.0-F16.gguf"));
        let score = args();
        assert!(score.iter().any(|arg| arg == "--transcriber") && !score.iter().any(|arg| arg == "--semantic-model"));
        file(root.join("acemusic-models/flash-tokenizer.gguf"));
        file(root.join("acemusic-models/flash-translator.gguf"));
        let both = args();
        assert!(both.windows(2).any(|pair| pair == ["--vae-device", "cuda"]));
        assert!(both.iter().any(|arg| arg == "--semantic-model") && both.iter().any(|arg| arg == "--transcription-model"));
        assert!(!both.iter().any(|arg| arg.starts_with(r"\\?\")));

        let mut named = body("acemusic", "flash", "mixed", 28106);
        named["yuey_config"] = json!(root.join("missing.json"));
        write_json(&ace_path, &named).unwrap();
        assert!(Config::read(&ace_path).unwrap().yuey().is_err());
        named["yuey_config"] = json!(ace_path);
        write_json(&ace_path, &named).unwrap();
        assert!(Config::read(&ace_path).unwrap().yuey().err().unwrap().contains("not a YuE config"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn acemusic_keeps_its_audio_tools_out_of_its_own_model_download() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-ace-encoders-{}", serial()));
        let mut config = config(root.clone());
        config.service = Service::Acemusic;
        config.model = "flash".into();
        config.encoding = "mixed".into();
        let names = |files: Vec<&crate::model_catalog::PinnedHfFile>| files.iter().map(|file| file.filename.clone()).collect::<Vec<_>>();
        let required = names(config.model_files().unwrap());
        let encoders = ["flash-tokenizer.gguf", "flash-translator.gguf"];
        assert!(!required.iter().any(|name| encoders.contains(&name.as_str())));
        assert_eq!(model_plan(&config).unwrap()["missing"].as_array().unwrap().len(), required.len());
        let missing = install_audio_tools(&config).await.unwrap_err();
        assert!(missing.contains("init yuey"), "{missing}");
        // Removing the model takes the encoders with it.
        config.models_dir = config.managed_models_dir();
        owned_root(&config).unwrap();
        std::fs::create_dir_all(&config.models_dir).unwrap();
        std::fs::write(config.models_dir.join(encoders[0]), b"weights").unwrap();
        assert_eq!(model_removal(&config, "flash", "mixed").unwrap().bytes(), 7);
        config.service = Service::Carey;
        assert!(install_audio_tools(&config).await.unwrap_err().contains("ACE Music"));
        assert!(crate::model_catalog::companion_files(config.service).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_bundled_packages_may_leave_out_their_test_record() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-test-record-{}", serial()));
        let mut config = config(root.clone());
        config.service = Service::Yuey;
        std::fs::create_dir_all(&root).unwrap();
        let accepts = |config: &Config, tests_run: Value| {
            let mut info = json!({"service":"yuey","platform":runtime::current_platform(),"dirty":false,"commit":"c","ggml_commit":"g"});
            if !tests_run.is_null() {
                info["tests_run"] = tests_run;
            }
            write_json(&root.join("BUILD-INFO.json"), &info).unwrap();
            metadata(config, &root).is_ok()
        };
        assert!(accepts(&config, json!(true)));
        assert!(!accepts(&config, Value::Null) && !accepts(&config, json!(false)));
        config.core.url = Some("https://example.com/core.zip".into());
        config.backend.url = Some("https://example.com/backend.zip".into());
        assert!(accepts(&config, Value::Null) && !accepts(&config, json!(false)));
        config.manifest = Some(root.join("other.json"));
        assert!(!accepts(&config, Value::Null));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn acemusic_takes_a_natural_length_within_desktops_range() {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!("gary-ace-natural-{}", serial()));
        let mut config = config(root.clone());
        config.service = Service::Acemusic;
        (config.model, config.encoding) = ("flash".into(), "mixed".into());
        let natural = |config: &Config| env_value(&config.launch(root.join("bin"), 28109), "ACEMUSIC_NATURAL_MAX_SECONDS").unwrap();
        assert_eq!(natural(&config), "120");
        for (seconds, valid) in [(119, false), (120, true), (600, true), (601, false)] {
            config.natural_max_seconds = Some(seconds);
            assert_eq!(config.validate().is_ok(), valid, "{seconds}");
        }
        config.natural_max_seconds = Some(300);
        assert_eq!(natural(&config), "300");
        config.service = Service::Yuey;
        assert!(config.validate().unwrap_err().contains("ACE Music settings"));
    }

    #[test]
    fn yuey_launches_with_desktops_natural_length_ceiling() {
        let root = std::env::temp_dir().join(format!("gary-headless-{}", serial()));
        let mut config = config(root.clone());
        config.service = Service::Yuey;
        let launch = config.launch(root.join("runtime"), 28102);
        let ceiling: Vec<_> = launch
            .env
            .iter()
            .filter(|(key, _)| key == "YUE2_NATURAL_MAX_SECONDS")
            .map(|(_, value)| value.to_string_lossy().into_owned())
            .collect();
        assert_eq!(ceiling, ["96"]);
        assert!(launch
            .env
            .iter()
            .any(|(key, value)| key == "YUE2_FORCE_UNLOAD" && value == "1"));

        config.service = Service::Carey;
        let launch = config.launch(root.join("runtime"), 28102);
        assert!(!launch
            .env
            .iter()
            .any(|(key, _)| key == "YUE2_NATURAL_MAX_SECONDS"));
    }
    #[test]
    fn refuses_unowned_data_and_prevents_concurrent_owners() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("gary-headless-{}", serial()));
        std::fs::create_dir(&root).unwrap();
        let config = config(root.clone());
        std::fs::write(root.join("keep"), "user data").unwrap();
        assert!(owned_root(&config).is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("keep")).unwrap(),
            "user data"
        );
        std::fs::remove_file(root.join("keep")).unwrap();
        owned_root(&config).unwrap();
        let lease = lock(&config).unwrap();
        assert!(active(&config).unwrap());
        assert!(lock(&config).is_err());
        drop(lease);
        assert!(!active(&config).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn rejects_corrupt_archive_and_cpu_generation_configuration() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("gary-headless-{}", serial()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("archive.zip");
        std::fs::write(&path, b"corrupt").unwrap();
        assert!(verify_archive(&Package {
            path,
            sha256: "a".repeat(64),
            url: None,
        })
        .is_err());
        let mut config = config(root.clone());
        config.validate().unwrap();
        config.device = "CPU".into();
        assert!(config.validate().is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn manifest_resolution_selects_only_pinned_gpu_packages() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("gary-manifest-{}", serial()));
        std::fs::create_dir(&root).unwrap();
        let manifest = root.join("services.json");
        let mut body = json!({"services":[{"id":"sa3","displayName":"SA3","port":8005,"workingDir":"services/sa3",
            "native":{"bundle":"sa3","executable":"sa3-server.exe"}}],
            "nativeBundles":{"sa3":{"version":"v1.2.3","platforms":{runtime::current_platform():{
                "core":{"url":"https://example.invalid/core.zip","sha256":"a".repeat(64)},
                "backends":{"vulkan":{"url":"https://example.invalid/vulkan.zip","sha256":"b".repeat(64)}},"prefer":["vulkan"]}}}}});
        std::fs::write(&manifest, body.to_string()).unwrap();
        let mut cfg = config(root.join("data"));
        cfg.core = Package::default();
        cfg.backend = Package::default();
        cfg.manifest = Some(manifest.clone());
        let mut resolved = cfg.clone();
        resolved.resolve_packages().unwrap();
        resolved.validate().unwrap();
        assert_eq!(resolved.expected_version.as_deref(), Some("v1.2.3"));
        assert_eq!(resolved.core.sha256, "a".repeat(64));
        assert_eq!(
            resolved.backend.url.as_deref(),
            Some("https://example.invalid/vulkan.zip")
        );
        assert!(resolved.core.path.starts_with(root.join("data/downloads")));
        let mut cuda = cfg.clone();
        cuda.device = "CUDA0".into();
        assert!(cuda.resolve_packages().is_err());
        body["nativeBundles"]["sa3"]["platforms"][runtime::current_platform()]["core"]["sha256"] =
            json!("");
        std::fs::write(&manifest, body.to_string()).unwrap();
        assert!(cfg.resolve_packages().is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[tokio::test]
    async fn expected_session_fences_stop_and_uses_no_pid_signals() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("gary-stop-fence-{}", serial()));
        let config = config(root.clone());
        owned_root(&config).unwrap();
        let lease = lock(&config).unwrap();
        let session = lease.session.clone();
        write_json(
            &root.join("state.json"),
            &State {
                service: config.service,
                session: session.clone(),
                pid: std::process::id(),
                native_pid: std::process::id(),
                status: "running".into(),
                public_port: config.public_port,
                native_port: 28102,
                device: config.device.clone(),
            },
        )
        .unwrap();
        assert!(matches!(
            stop(&config, Some("a stale session")).await,
            Err(StopError::SessionMismatch { .. })
        ));
        assert!(active(&config).unwrap());
        assert!(!root.join("stop.request").exists());
        let request = root.join("stop.request");
        let expected = session.clone();
        let owner = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            // Match the serving loop: creation can precede the nonce write.
            while std::fs::read_to_string(&request).ok().as_ref() != Some(&expected) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "Timed out waiting for the matching stop request"
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(lease);
        });
        assert_eq!(
            stop(&config, Some(&session)).await.unwrap()["stopped"],
            true
        );
        owner.join().unwrap();
        assert!(!active(&config).unwrap());
        assert_eq!(
            stop(&config, Some(&session)).await.unwrap()["stopped"],
            true
        );
        assert_eq!(
            status(&config).await.unwrap()["running"],
            false,
            "stale state does not imply a live owner"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn readable_owner_record_is_required_and_legacy_unix_nonce_is_supported() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("gary-owner-record-{}", serial()));
        let config = config(root.clone());
        owned_root(&config).unwrap();
        let lease = lock(&config).unwrap();
        assert_eq!(
            owner_session(&config).as_deref(),
            Some(lease.session.as_str())
        );
        std::fs::write(root.join("owner.json"), b"invalid").unwrap();
        assert_eq!(
            owner_session(&config),
            None,
            "malformed owner must not fall back to an old nonce"
        );
        std::fs::remove_file(root.join("owner.json")).unwrap();
        #[cfg(unix)]
        assert_eq!(
            owner_session(&config).as_deref(),
            Some(lease.session.as_str())
        );
        drop(lease);
        std::fs::remove_dir_all(root).unwrap();
    }
}
fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}
/// A name no other call in any running process has used. The clock alone isn't enough:
/// Windows can hand two threads the same timestamp, so a counter separates them.
pub(crate) fn serial() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

const MARKER: &str = ".gary4local-headless";
fn owned_root(config: &Config) -> Result<(), String> {
    let root = &config.runtime_root;
    if root.exists()
        && !root.join(MARKER).is_file()
        && std::fs::read_dir(root).map_err(err)?.next().is_some()
    {
        return Err(format!(
            "Refusing a nonempty, unowned runtime root: {}",
            root.display()
        ));
    }
    if root.exists() {
        reject_symlinks(root)?;
    }
    std::fs::create_dir_all(root).map_err(err)?;
    if !root.join(MARKER).exists() {
        std::fs::write(root.join(MARKER), "gary4local-server v1\n").map_err(err)?;
    }
    for name in [
        "runtimes",
        "logs",
        "tmp",
        "cache/cuda",
        "cache/nvidia",
        "adapters",
        "prompts",
        "uploads",
    ] {
        std::fs::create_dir_all(root.join(name)).map_err(err)?;
    }
    Ok(())
}

// ace-train atomically publishes these relative directory links inside the
// job's run folder. Walk the generation directories themselves, never links.
fn native_checkpoint_pointer(root: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root.join("training/jobs")) else {
        return false;
    };
    let parts: Vec<_> = relative.iter().collect();
    if !matches!(parts.len(), 3 | 4) || parts[1] != "run" {
        return false;
    }
    let name = parts[parts.len() - 1].to_string_lossy();
    if name != "checkpoint.current" && !name.starts_with("checkpoint.current-") {
        return false;
    }
    let Ok(target) = std::fs::read_link(path) else {
        return false;
    };
    let mut pieces = target.components();
    matches!(pieces.next(), Some(std::path::Component::Normal(name)) if name == ".checkpoint-generations")
        && matches!(pieces.next(), Some(std::path::Component::Normal(name)) if name.to_string_lossy().starts_with("generation-"))
        && pieces.next().is_none()
}

fn reject_symlinks(root: &Path) -> Result<(), String> {
    let mut pending = vec![root.to_path_buf()];
    while let Some(path) = pending.pop() {
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && path != root => continue,
            Err(error) => return Err(err(error)),
        };
        if metadata.file_type().is_symlink() {
            if native_checkpoint_pointer(root, &path) {
                continue;
            }
            return Err(format!(
                "Runtime-owned paths cannot be symlinks: {}",
                path.display()
            ));
        }
        if metadata.is_dir() {
            for entry in std::fs::read_dir(path).map_err(err)? {
                pending.push(entry.map_err(err)?.path());
            }
        }
    }
    Ok(())
}

/// Inspect the same ownership boundary as install/serve without creating or
/// adopting anything. Status/stop must not follow an unrelated root's links.
fn inspect_root(config: &Config) -> Result<&'static str, String> {
    let root = &config.runtime_root;
    match std::fs::symlink_metadata(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok("missing"),
        Err(error) => return Err(err(error)),
        Ok(metadata) if !metadata.is_dir() || metadata.file_type().is_symlink() => {
            return Err("Runtime root must be a real directory, not a symlink".into())
        }
        _ => {}
    }
    reject_symlinks(root)?;
    if root.join(MARKER).is_file() {
        return Ok("owned");
    }
    if std::fs::read_dir(root).map_err(err)?.next().is_none() {
        return Ok("empty");
    }
    Err(format!(
        "Refusing a nonempty, unowned runtime root: {}",
        root.display()
    ))
}

fn model_file_present(config: &Config, file: &crate::model_catalog::PinnedHfFile) -> bool {
    std::fs::metadata(config.models_dir.join(&file.filename))
        .is_ok_and(|m| m.is_file() && m.len() == file.bytes)
}

pub fn model_plan(config: &Config) -> Result<Value, String> {
    let files = config.model_files()?;
    let total: u64 = files.iter().map(|file| file.bytes).sum();
    let missing: Vec<_> = files.iter().filter(|file| !model_file_present(config, file)).collect();
    let missing_bytes: u64 = missing.iter().map(|file| file.bytes).sum();
    let missing_names: Vec<_> = missing.iter().map(|file| &file.filename).collect();
    Ok(
        json!({"service":config.service,"model":config.model,"missing":missing_names,"missing_bytes":missing_bytes,"models_dir":config.models_dir, "managed": config.models_dir == config.managed_models_dir(),
        "encoding":config.encoding,"selected_models":config.selected_models,"bytes":total,"files":files}),
    )
}

pub async fn download_models(config: &Config) -> Result<Value, String> {
    let files = config.model_files()?;
    if config.models_dir != config.managed_models_dir() {
        return Err("This config uses external weights. To enable managed downloads, omit models_dir in your config.".into());
    }
    inspect_root(config)?;
    owned_root(config)?;
    let _lease = lock(config)?;
    fetch_model_files(config, files).await?;
    model_plan(config)
}

/// What ACE Music needs to work from a recording: YuE's runtime, the two YuE
/// weights its tools load, and ACE Music's encoders. YuE itself is not set up.
pub async fn install_audio_tools(config: &Config) -> Result<Value, String> {
    if config.service != Service::Acemusic {
        return Err("audio-tools is an ACE Music command.".into());
    }
    let yuey = config.yuey()?.ok_or("ACE Music borrows these tools from YuE, which has no config yet. Run gary init yuey, then try again.")?;
    for (owner, files) in [
        (&yuey, crate::model_catalog::acemusic_yuey_files()),
        (config, crate::model_catalog::companion_files(Service::Acemusic).iter().collect::<Vec<_>>()),
    ] {
        if owner.service == Service::Yuey
            && (metadata(owner, &owner.installed_dir()).is_err() || !missing_shared_runtimes(owner).is_empty())
        {
            eprintln!("Installing YuE's runtime");
            install(owner).await?;
        }
        if files.iter().all(|file| model_file_present(owner, file)) {
            continue;
        }
        if owner.models_dir != owner.managed_models_dir() {
            return Err(format!("{} uses an external models folder, which Gary never writes to. Add {} there yourself.",
                owner.service.id(), files.iter().map(|file| file.filename.as_str()).collect::<Vec<_>>().join(" and ")));
        }
        inspect_root(owner)?;
        owned_root(owner)?;
        let _lease = lock(owner)?;
        fetch_model_files(owner, files).await?;
    }
    let (args, _) = config.acemusic_audio();
    let has = |flag: &str| args.iter().any(|arg| arg == flag);
    Ok(json!({"service":config.service,"score_from_audio":has("--transcriber"),"continue_from_audio":has("--semantic-model"),
        "yuey_config":config.yuey_config,"yuey_models_dir":yuey.models_dir,"models_dir":config.models_dir}))
}

pub(crate) async fn fetch_model_files(
    config: &Config,
    files: Vec<&crate::model_catalog::PinnedHfFile>,
) -> Result<(), String> {
    let client = reqwest::Client::new();
    for file in files {
        eprintln!(
            "Checking {} ({:.2} GiB)",
            file.filename,
            file.bytes as f64 / 1073741824.0
        );
        let mut last = None;
        crate::download::download_verified(
            &client,
            &file.url(),
            Default::default(),
            &file.sha256,
            &config.models_dir.join(&file.filename),
            &mut |done, _| {
                let percent = done.saturating_mul(100) / file.bytes;
                if last != Some(percent / 10) {
                    eprintln!("{}: {percent}%", file.filename);
                    last = Some(percent / 10);
                }
            },
        )
        .await?;
    }
    Ok(())
}

/// Download the selected checkpoint with its shared components, then commit
/// the preference. A failed download or changed config leaves the previous
/// choice intact. The lease prevents racing serve/install/download operations.
pub async fn select_model(
    path: &Path,
    original: &[u8],
    previous: &Config,
    candidate: &Config,
    download: bool,
) -> Result<Config, String> {
    if previous.models_dir != previous.managed_models_dir() {
        return Err("Use managed storage to select a model from the catalog.".into());
    }
    let files = candidate.model_files()?;
    let mut updated = previous.clone();
    updated.model = candidate.model.clone();
    updated.encoding = candidate.encoding.clone();
    if matches!(previous.service, Service::Gary | Service::Carey) {
        if updated.selected_models.is_empty()
            && model_plan(previous).is_ok_and(|plan| plan["missing_bytes"] == 0)
        {
            updated
                .selected_models
                .insert(previous.model.clone(), previous.encoding.clone());
        }
        updated
            .selected_models
            .insert(updated.model.clone(), updated.encoding.clone());
    }
    updated.validate()?;
    inspect_root(previous)?;
    owned_root(previous)?;
    let _lease = lock(previous)?;
    if !std::fs::symlink_metadata(path).map_err(err)?.is_file() {
        return Err("Model selection requires a regular service config file.".into());
    }
    if std::fs::read(path).map_err(err)? != original {
        return Err("The service config changed. Reopen /models and try again.".into());
    }
    if download {
        fetch_model_files(previous, files).await?;
    } else {
        for file in files {
            if crate::download::sha256_file(&previous.models_dir.join(&file.filename)).await?
                != file.sha256
            {
                return Err(format!(
                    "{} failed verification. Use verified model weights and reopen /models.",
                    file.filename
                ));
            }
        }
    }
    if std::fs::read(path).map_err(err)? != original {
        return Err("The service config changed. Reopen /models and try again.".into());
    }
    let mut body: Value = serde_json::from_slice(original).map_err(err)?;
    body["model"] = json!(updated.model);
    body["encoding"] = json!(updated.encoding);
    if !updated.selected_models.is_empty() {
        body["selected_models"] = json!(updated.selected_models);
    }
    write_json(path, &body)?;
    Ok(updated)
}

#[derive(PartialEq, Eq)]
pub struct ModelRemoval {
    files: Vec<(PathBuf, u64)>,
}

impl ModelRemoval {
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|(_, bytes)| bytes).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

pub fn model_removal(config: &Config, model: &str, encoding: &str) -> Result<ModelRemoval, String> {
    if config.models_dir != config.managed_models_dir() {
        return Err("Model removal requires managed storage.".into());
    }
    inspect_root(config)?;
    if !crate::model_catalog::variants(config.service)
        .iter()
        .any(|&(name, tier)| name == model && tier.eq_ignore_ascii_case(encoding))
    {
        return Err("Unknown catalog variant.".into());
    }
    let mut files = Vec::new();
    let mut weights = crate::model_catalog::removable_variant_files(
        config.service,
        model,
        encoding,
        &config.models_dir,
    )?;
    weights.extend(crate::model_catalog::companion_files(config.service));
    for file in weights {
        let weight = config.models_dir.join(&file.filename);
        let partial = crate::download::partial_path(&weight);
        for path in [weight, partial] {
            match std::fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_file() => files.push((path, meta.len())),
                Ok(_) => {
                    return Err(format!(
                        "Cannot remove a non-regular weight file at {}",
                        path.display()
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(err(e)),
            }
        }
    }
    Ok(ModelRemoval { files })
}

pub fn remove_model(
    path: &Path,
    original: &[u8],
    config: &Config,
    model: &str,
    encoding: &str,
    plan: &ModelRemoval,
) -> Result<(), String> {
    inspect_root(config)?;
    let _lease = lock(config)?;
    if !std::fs::symlink_metadata(path).map_err(err)?.is_file()
        || std::fs::read(path).map_err(err)? != original
        || model_removal(config, model, encoding)? != *plan
    {
        return Err("The model inventory or config changed. Reopen /models and try again.".into());
    }
    let mut updated = config.clone();
    updated
        .selected_models
        .retain(|name, tier| name != model || !tier.eq_ignore_ascii_case(encoding));
    if updated.model == model && updated.encoding.eq_ignore_ascii_case(encoding) {
        if let Some((name, tier)) = updated.selected_models.iter().next() {
            updated.model = name.clone();
            updated.encoding = tier.clone();
        }
    }
    updated.validate()?;
    let mut body: Value = serde_json::from_slice(original).map_err(err)?;
    body["model"] = json!(updated.model);
    body["encoding"] = json!(updated.encoding);
    if updated.selected_models.is_empty() {
        body.as_object_mut()
            .expect("validated config")
            .remove("selected_models");
    } else {
        body["selected_models"] = json!(updated.selected_models);
    }
    // Shared weights may be downloading in desktop; refuse rather than pull them out from under it.
    let mut claims = Vec::new();
    for (file, _) in &plan.files {
        let weight = if file.extension().is_some_and(|ext| ext == "partial") {
            file.with_extension("")
        } else {
            file.clone()
        };
        if !claims.iter().any(|(path, _)| path == &weight) {
            let claim = crate::download::DestinationLock::try_acquire(&weight)?;
            claims.push((weight, claim));
        }
    }
    // Keep originals recoverable until every move and the config update succeed. Staging sits
    // beside the weights so each move is a rename, even when desktop's storage is another disk.
    let scratch = crate::model_store::scratch_dir(config);
    std::fs::create_dir_all(&scratch).map_err(err)?;
    let staged = scratch.join(format!(".remove-model-{}", serial()));
    std::fs::create_dir(&staged).map_err(err)?;
    let mut moved = Vec::new();
    let result = (|| -> Result<(), String> {
        for (original, _) in &plan.files {
            let relative = original.strip_prefix(&config.models_dir).map_err(err)?;
            let saved = staged.join(relative);
            if let Some(parent) = saved.parent() {
                std::fs::create_dir_all(parent).map_err(err)?;
            }
            std::fs::rename(original, &saved).map_err(err)?;
            moved.push((original, saved));
        }
        write_json(path, &body)
    })();
    if let Err(error) = result {
        let mut failures = Vec::new();
        for (original, saved) in moved.into_iter().rev() {
            if let Err(e) = std::fs::rename(&saved, original) {
                failures.push(format!("{} → {}: {e}", saved.display(), original.display()));
            }
        }
        if failures.is_empty() {
            let _ = std::fs::remove_dir_all(&staged);
            return Err(error);
        }
        return Err(format!(
            "{error}\nCould not restore all model files:\n{}",
            failures.join("\n")
        ));
    }
    for (_, claim) in claims {
        claim.finish();
    }
    std::fs::remove_dir_all(&staged).map_err(|e| {
        format!(
            "Removed model from the catalog. Could not clear {}: {e}",
            staged.display()
        )
    })
}

/// Filesystem/ownership/port inspection only. No adoption, downloads, GPU probe,
/// model load or persistent listener. Size checks are not a model hash proof.
pub async fn doctor(config: &Config) -> Result<Value, String> {
    let mut checks = Vec::new();
    let root_state = inspect_root(config);
    let root_safe = root_state.is_ok();
    checks.push(match &root_state {
        Ok(state) => json!({"code":"runtime_root","status":"ok","state":state,"path":config.runtime_root}),
        Err(message) => json!({"code":"runtime_root","status":"error","message":message,"hint":"Choose an empty dedicated runtime root; do not remove unrelated data or forge an ownership marker."}),
    });
    let service = if root_safe {
        status(config).await?
    } else {
        json!({"running":false,"operation_active":false})
    };
    let running = service["running"] == true;
    let busy = service["operation_active"] == true;
    checks.push(json!({"code":"owner_lock","status":if busy {"error"} else {"ok"},
        "message":if running {"This owned serving session is already running; use status or stop, not a second serve."}
            else if busy {"Another operation owns this root; wait for it to finish."} else {"No active owner."}}));

    let runtime = config.installed_dir();
    let installed = if root_safe && runtime.is_dir() {
        let result = metadata(config, &runtime).and_then(|info| {
            let stamp: Value = serde_json::from_slice(&std::fs::read(runtime.join("package-checksums.json")).map_err(err)?).map_err(err)?;
            if stamp != json!({"core":config.core.sha256.to_ascii_lowercase(),"backend":config.backend.sha256.to_ascii_lowercase()}) {
                return Err("Runtime package provenance does not match this config".into());
            }
            if !runtime.join(runtime::executable_name(config.service.executable())).is_file() { return Err("Installed runtime is missing its native server".into()); }
            Ok(info)
        });
        checks.push(match result {
            Ok(info) => json!({"code":"installed_runtime","status":"ok","directory":runtime,"build":info}),
            Err(message) => json!({"code":"installed_runtime","status":"error","message":message,"hint":"Inspect this owned runtime and run install to check the candidate. No files are changed by doctor."}),
        });
        checks.last().unwrap()["status"] == "ok"
    } else {
        checks.push(json!({"code":"installed_runtime","status":"error","directory":runtime,"message":"A matching runtime is not installed or could not be safely inspected.","hint":"After resolving ownership issues, explicitly run install --config FILE."}));
        false
    };

    let missing_runtimes: Vec<_> = missing_shared_runtimes(config).into_iter().map(|(name, _)| name).collect();
    if root_safe && !config.shared_runtimes.is_empty() {
        checks.push(if missing_runtimes.is_empty() {
            json!({"code":"shared_runtimes","status":"ok"})
        } else {
            json!({"code":"shared_runtimes","status":"error","missing":missing_runtimes,"message":"A shared GPU runtime this backend needs is missing or out of date.","hint":"Run install --config FILE."})
        });
    }
    if config.service == Service::Acemusic {
        checks.push(match config.yuey() {
            Err(message) => json!({"code":"audio_features","status":"error","message":message,"hint":"Correct yuey_config, or remove it to use a yuey.json beside this config."}),
            Ok(yuey) => {
                let (args, _) = config.acemusic_audio();
                let has = |flag: &str| args.iter().any(|arg| arg == flag);
                let (score, audio) = (has("--transcriber"), has("--semantic-model"));
                json!({"code":"audio_features","status":if score && audio {"ok"} else {"warning"},"score_from_audio":score,"continue_from_audio":audio,
                    "yuey_config":yuey.is_some().then_some(&config.yuey_config),
                    "message":if score && audio {"Audio can be transcribed and continued."} else {"Create works. Some audio features are off."},
                    "hint":"Run audio-tools to add what is missing. It borrows YuE's transcriber and VAE encoder; YuE doesn't have to be set up or running."})
            }
        });
    }

    if !config.models_dir.is_dir() {
        checks.push(json!({"code":"models_directory","status":"error","path":config.models_dir,"hint":"Check your configured model directory. Managed storage can be populated with download-models."}));
    } else {
        checks.push(json!({"code":"models_directory","status":"ok","path":config.models_dir}));
        if let Ok(expected) = config.model_files() {
            let mut files = Vec::new();
            for file in expected {
                let path = config.models_dir.join(&file.filename);
                let metadata = std::fs::metadata(&path)
                    .ok()
                    .filter(|metadata| metadata.is_file());
                files.push(json!({"path":path,"present":metadata.as_ref().is_some_and(|metadata| metadata.len()>0),
                    "actual_bytes":metadata.as_ref().map(|metadata| metadata.len()),"expected_bytes":file.bytes,
                    "sha256":file.sha256,"repo":file.repo,"revision":file.revision}));
            }
            let missing = files.iter().any(|file| file["present"] != true);
            let size_mismatch = files
                .iter()
                .any(|file| file["actual_bytes"] != file["expected_bytes"]);
            checks.push(json!({"code":"model_files","status":if missing || (size_mismatch && config.models_dir==config.managed_models_dir()) {"error"} else if size_mismatch {"warning"} else {"ok"},
                "files":files,"verification":"presence and size only; contents were not hashed or loaded",
                "message":if missing {"Required model files are missing. Provide existing weights or complete model preparation separately."}
                    else if size_mismatch {"This model layout differs from the pinned catalog; compatibility is unverified."}
                    else {"Expected model components are present."}}));
        } else {
            checks.push(json!({"code":"model_files","status":"warning","message":"This model/component encoding combination has no catalog preflight. Native startup remains the compatibility check; no weights have been loaded."}));
        }
    }
    if root_safe && !busy {
        checks.push(match runtime::bind_loopback(config.public_port) {
            Ok(socket) => { drop(socket); json!({"code":"public_port","status":"ok","port":config.public_port}) },
            Err(error) => json!({"code":"public_port","status":"error","port":config.public_port,"message":error.to_string(),"hint":"Choose an unused client port or stop its owner deliberately. doctor does not stop other processes."}),
        });
    }
    checks.push(json!({"code":"gpu_probe","status":"not_checked","message":"doctor never probes the GPU or loads a model. install probes the selected GPU; serve verifies model startup."}));
    let can_attempt_serve = checks.iter().all(|check| check["status"] != "error");
    let mut next_actions = Vec::new();
    if !root_safe {
        next_actions.push(json!({"action":"edit_config","field":"runtime_root","reason":"ownership boundary must be resolved first"}));
    } else if busy {
        next_actions.push(json!({"action":if running {"status_or_stop"} else {"wait_for_owner"},"automatic":false}));
    } else if !installed || !missing_runtimes.is_empty() {
        next_actions.push(json!({"action":"install","requires_explicit_action":true}));
    }
    if checks.iter().any(|check| {
        matches!(
            check["code"].as_str(),
            Some("models_directory" | "model_files")
        ) && check["status"] == "error"
    }) {
        let managed =
            config.models_dir == config.managed_models_dir() && config.model_files().is_ok();
        next_actions.push(json!({"action":if managed {"download-models"} else {"provide_required_model_files"},"model_download_command_available":managed}));
    }
    if checks
        .iter()
        .any(|check| check["code"] == "public_port" && check["status"] == "error")
    {
        next_actions.push(
            json!({"action":"edit_config","field":"public_port","reason":"port is occupied"}),
        );
    }
    if can_attempt_serve {
        next_actions.push(json!({"action":"serve","requires_explicit_action":true,"readiness_reported_only_after_model_load":config.service==Service::Sa3}));
    }
    Ok(
        json!({"can_attempt_serve":can_attempt_serve,"checks":checks,"next_actions":next_actions,
        "service":service,"resolved":config.summary(),"read_only":true,
        "limitations":["Model contents and GPU execution were not verified.","Port availability is a snapshot, not a reservation."]}),
    )
}
pub(crate) struct Lease {
    _file: File,
    _library: Option<crate::lora_library::Lease>,
    session: String,
}
impl Drop for Lease {
    fn drop(&mut self) {
        // A concurrent fork can briefly inherit this open file description
        // before close-on-exec. Explicit unlock releases ownership immediately
        // rather than waiting for every inherited descriptor to close.
        let _ = self._file.unlock();
    }
}
pub(crate) fn lock(config: &Config) -> Result<Lease, String> {
    let library = config.library_root.as_ref()
        .map(|root| crate::lora_library::lease(root, config.service))
        .transpose()?.flatten();
    if let Some(root) = config.library_root.as_ref().filter(|_| matches!(config.service, Service::Sa3 | Service::Carey)) {
        let adapters = if config.service == Service::Sa3 { "native-loras" } else { "adapters" };
        crate::lora_library::checked_dir(root, &[config.service.id(), adapters])?;
        crate::lora_library::checked_dir(root, &[config.service.id(), "prompts"])?;
        crate::lora_library::checked_dir(root, &[config.service.id(), "training", "jobs"])?;
    }
    let mut lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(config.runtime_root.join("manager.lock"))
        .map_err(err)?;
    lock.try_lock()
        .map_err(|_| "This runtime root already has an active operation".to_string())?;
    let session = serial();
    // Write through the locked inode; replacing the lock file would break
    // mutual exclusion. The nonce distinguishes a serving session from a
    // new install/start operation holding the same root after a crash.
    lock.set_len(0).map_err(err)?;
    lock.write_all(
        serde_json::to_string(&json!({"session":session}))
            .map_err(err)?
            .as_bytes(),
    )
    .map_err(err)?;
    lock.sync_data().map_err(err)?;
    // Windows byte-range locks also deny reads through a second handle. Keep
    // the readable nonce separate from the OS-held lock; the matching nonce
    // still distinguishes a new owner from stale state after a crash.
    write_json(
        &config.runtime_root.join("owner.json"),
        &json!({"session":session}),
    )?;
    Ok(Lease {
        _file: lock,
        _library: library,
        session,
    })
}
fn owner_session(config: &Config) -> Option<String> {
    let path = config.runtime_root.join("owner.json");
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        // Compatibility with older Unix hosts that stored the readable nonce
        // only inside manager.lock. An invalid new record must not fall back.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::read(config.runtime_root.join("manager.lock")).ok()?
        }
        Err(_) => return None,
    };
    let body: Value = serde_json::from_slice(&raw).ok()?;
    body["session"].as_str().map(str::to_owned)
}
pub(crate) fn active(config: &Config) -> Result<bool, String> {
    let path = config.runtime_root.join("manager.lock");
    if !path.exists() {
        return Ok(false);
    }
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(err)?;
    match lock.try_lock() {
        Ok(()) => {
            lock.unlock().map_err(err)?;
            Ok(false)
        }
        Err(std::fs::TryLockError::WouldBlock) => Ok(true),
        Err(error) => Err(err(error)),
    }
}
pub(crate) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let temporary = path.with_extension(format!("{}.tmp", serial()));
    let bytes = serde_json::to_vec_pretty(value).map_err(err)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary).map_err(err)?;
    let written = file
        .write_all(&bytes)
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all());
    drop(file);
    let result = written.and_then(|_| std::fs::rename(&temporary, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(err)
}
fn hash_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(err)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(err)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn verify_archive(package: &Package) -> Result<(), String> {
    if hash_file(&package.path)? != package.sha256.to_ascii_lowercase() {
        return Err(format!("SHA256 mismatch: {}", package.path.display()));
    }
    Ok(())
}
/// yuey's natural-length ceiling, the same 96 s desktop gary4local defaults to.
/// It also bounds a continuation as a whole, source included.
const YUEY_NATURAL_MAX_SECONDS: &str = "96";

pub(crate) fn clean_command_env(command: &mut std::process::Command, launch: &NativeLaunch) {
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy();
        if ["AC_", "ACE_", "YUE2_"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            || name.starts_with("SA3_")
            || name.starts_with("SAT_")
            || name.starts_with("MRT_")
            || name.starts_with("ACEMUSIC_")
            || name.starts_with("GGML_")
            || name == "LD_LIBRARY_PATH"
        {
            command.env_remove(key);
        }
    }
    command.envs(launch.env.iter().map(|(k, v)| (k, v)));
}

async fn probe(config: &Config, dir: &Path) -> Result<Value, String> {
    let launch = config.launch(dir.to_path_buf(), 0);
    // The installation probe never starts a listener or loads weights.
    let mut command = std::process::Command::new(&launch.program);
    let ace_legacy = pinned_acemusic_version(config) == Some(runtime::ACEMUSIC_LEGACY_PROBE_VERSION);
    command.arg(if ace_legacy { "--help" } else { "--props" }).current_dir(dir);
    if config.service == Service::Carey {
        command.args(["--device", &config.device]);
    }
    clean_command_env(&mut command, &launch);
    let mut command = tokio::process::Command::from(command);
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    crate::workload_job::configure_tokio_command(&mut command);
    let mut child = command.spawn().map_err(err)?;
    if let Err(error) = crate::workload_job::enroll_tokio_child(&child) {
        let _ = child.kill().await;
        return Err(error);
    }
    let output = tokio::time::timeout(Duration::from_secs(30), child.wait_with_output())
        .await
        .map_err(|_| "GPU probe timed out".to_string())?
        .map_err(err)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.contains("createDevice")
            || stderr.contains("InitializationFailedError")
        {
            "Vulkan could not initialize the GPU. If another GPU workload is active, try again after it finishes."
        } else {
            "The GPU probe exited before it could confirm the device."
        };
        let path = config.log_path();
        let result = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .and_then(|mut log| {
                writeln!(
                    log,
                    "\nGPU probe --props failed at {:?} ({}):\n{}\n{}",
                    SystemTime::now(),
                    output.status,
                    stderr,
                    stdout
                )
            });
        let message = format!(
            "{} probe failed ({}). {detail}",
            config.device, output.status
        );
        return Err(match result {
            Ok(()) => format!("{message} Details: {}", path.display()),
            Err(error) => format!(
                "{message} Could not write {}: {error}\n{stderr}",
                path.display()
            ),
        });
    }
    if ace_legacy { return runtime::acemusic_legacy_probe(&output); }
    let props: Value = serde_json::from_slice(&output.stdout).map_err(err)?;
    if props["service"] != config.service.probe_id() || config.selected_gpu(&props).is_none() {
        return Err(format!(
            "Selected GPU {} is unavailable in the installed runtime",
            config.device
        ));
    }
    Ok(props)
}
// ACE Music archives identify their release through the manifest's digest.
fn pinned_acemusic_version(config: &Config) -> Option<&'static str> {
    if config.service != Service::Acemusic { return None; }
    let native = config.service.definition().native.as_ref()?;
    let platform = native.platforms.get(runtime::current_platform())?;
    let backend = platform.backends.get(config.backend_name())?;
    (platform.core.sha256.eq_ignore_ascii_case(&config.core.sha256)
        && backend.sha256.eq_ignore_ascii_case(&config.backend.sha256))
        .then_some(native.version.as_str())
}

fn metadata(config: &Config, dir: &Path) -> Result<Value, String> {
    if let Some(version) = pinned_acemusic_version(config) {
        if !dir.join(runtime::executable_name(config.service.executable())).is_file() {
            return Err("Installed runtime is missing its ACE Music server".into());
        }
        return Ok(json!({"service":"acemusic", "version":version,
                         "platform":runtime::current_platform(), "core_sha256":config.core.sha256}));
    }
    let info: Value =
        serde_json::from_slice(&std::fs::read(dir.join("BUILD-INFO.json")).map_err(err)?)
            .map_err(err)?;
    // Some Windows packages leave tests_run out. The manifest built into this binary
    // vouches for those by checksum; other archives have to say so themselves.
    let pinned = config.manifest.is_none() && config.core.url.is_some() && config.backend.url.is_some();
    if info["service"] != config.service.package()
        || info["platform"] != runtime::current_platform()
        || info["dirty"] != false
        || !(info["tests_run"] == true || pinned && info["tests_run"].is_null())
        || info["commit"].as_str().is_none_or(str::is_empty)
        || info["ggml_commit"].as_str().is_none_or(str::is_empty)
        || config
            .expected_version
            .as_ref()
            .is_some_and(|v| info["version"] != v.as_str())
    {
        return Err(
            "Package metadata does not identify a clean, tested engine build for this platform"
                .into(),
        );
    }
    Ok(info)
}

pub(crate) fn reserve_tool(config: &Config) -> Result<Lease, String> {
    owned_root(config)?;
    let lease = lock(config)?;
    metadata(config, &config.installed_dir())?;
    Ok(lease)
}

async fn acquire(package: &Package) -> Result<(), String> {
    if let Some(url) = &package.url {
        eprintln!("Downloading verified runtime package...");
        let client = reqwest::Client::builder().build().map_err(err)?;
        crate::download::download_verified(
            &client,
            url,
            reqwest::header::HeaderMap::new(),
            &package.sha256,
            &package.path,
            &mut |_, _| {},
        )
        .await?;
    }
    verify_archive(package)
}

const SHARED_RUNTIME_STAMP: &str = "runtime-checksum.json";
/// The configured shared runtimes that aren't installed at their pinned checksum.
fn missing_shared_runtimes(config: &Config) -> Vec<&(String, Package)> {
    config
        .shared_runtimes
        .iter()
        .filter(|(name, package)| {
            let dir = runtime::shared_runtime_dir(&config.runtime_root, name);
            let stamp: Option<Value> = std::fs::read(dir.join(SHARED_RUNTIME_STAMP))
                .ok()
                .and_then(|raw| serde_json::from_slice(&raw).ok());
            !stamp.is_some_and(|stamp| {
                stamp["sha256"].as_str().is_some_and(|sha| sha.eq_ignore_ascii_case(&package.sha256))
            })
        })
        .collect()
}
/// Needs the profile's lock, so nothing of this profile is running from the old copy.
async fn install_shared_runtimes(config: &Config) -> Result<(), String> {
    for (name, package) in missing_shared_runtimes(config) {
        eprintln!("Installing the shared runtime {name}...");
        acquire(package).await?;
        let target = runtime::shared_runtime_dir(&config.runtime_root, name);
        let staging = target.with_file_name(format!(".install-{}", serial()));
        std::fs::create_dir_all(&staging).map_err(err)?;
        let result = (|| {
            runtime::extract_native_archive(&package.path, &staging)?;
            write_json(&staging.join(SHARED_RUNTIME_STAMP), &json!({"name":name,"sha256":package.sha256.to_ascii_lowercase()}))?;
            if target.exists() {
                std::fs::remove_dir_all(&target).map_err(err)?;
            }
            std::fs::rename(&staging, &target).map_err(err)
        })();
        if staging.exists() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        result?;
        // The archive is hundreds of megabytes and the stamp now vouches for its contents.
        let _ = std::fs::remove_file(&package.path);
    }
    Ok(())
}

pub async fn install(config: &Config) -> Result<Value, String> {
    config.validate()?;
    owned_root(config)?;
    let _lock = lock(config)?;
    acquire(&config.core).await?;
    if config.core.path != config.backend.path || !config.core.sha256.eq_ignore_ascii_case(&config.backend.sha256) {
        acquire(&config.backend).await?;
    }
    install_shared_runtimes(config).await?;
    let target = config.installed_dir();
    if target.exists() {
        let stamp: Value = serde_json::from_slice(
            &std::fs::read(target.join("package-checksums.json")).map_err(err)?,
        )
        .map_err(err)?;
        if stamp
            != json!({"core":config.core.sha256.to_ascii_lowercase(),"backend":config.backend.sha256.to_ascii_lowercase()})
        {
            return Err("Existing runtime has different package provenance".into());
        }
        metadata(config, &target)?;
        let props = probe(config, &target).await?;
        write_json(&target.join("props.json"), &props)?;
    } else {
        let staging = config
            .runtime_root
            .join("runtimes")
            .join(format!(".install-{}", serial()));
        std::fs::create_dir(&staging).map_err(err)?;
        let result=async {
            runtime::extract_native_archive(&config.core.path,&staging)?;
            if !config.core.sha256.eq_ignore_ascii_case(&config.backend.sha256) {
                runtime::extract_native_archive(&config.backend.path,&staging)?;
            }
            let info=metadata(config,&staging)?;
            let props=probe(config,&staging).await?;
            write_json(&staging.join("props.json"),&props)?;
            write_json(&staging.join("package-checksums.json"),&json!({"core":config.core.sha256.to_ascii_lowercase(),"backend":config.backend.sha256.to_ascii_lowercase()}))?;
            std::fs::rename(&staging,&target).map_err(err)?;
            Ok::<_,String>(info)
        }.await;
        // Only this freshly created staging directory is owned by this operation.
        if staging.exists() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        result?;
    }
    Ok(json!({"service":config.service,"installed":true,"runtime":target,"backend":config.device}))
}

#[derive(Serialize, Deserialize)]
struct State {
    #[serde(default)]
    service: Service,
    session: String,
    pid: u32,
    native_pid: u32,
    status: String,
    public_port: u16,
    native_port: u16,
    device: String,
}
fn state(config: &Config) -> Result<State, String> {
    serde_json::from_slice(&std::fs::read(config.runtime_root.join("state.json")).map_err(err)?)
        .map_err(err)
}
struct StateGuard<'a> {
    config: &'a Config,
    state: State,
}
impl Drop for StateGuard<'_> {
    fn drop(&mut self) {
        self.state.status = "stopped".into();
        let _ = write_json(&self.config.runtime_root.join("state.json"), &self.state);
    }
}
async fn termination() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        tokio::select! { _=tokio::signal::ctrl_c()=>{}, _=term.recv()=>{} }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

// Keep the client port restartable even when the C++ listener does not set
// SO_REUSEADDR. Passing bytes through preserves uploads, audio and streaming.
async fn forward_native(listener: tokio::net::TcpListener, port: u16) -> std::io::Result<()> {
    let mut connections = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            accepted=listener.accept()=>{
                let (mut client,_) = accepted?;
                connections.spawn(async move {
                    let mut native=tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST,port)).await?;
                    tokio::io::copy_bidirectional(&mut client,&mut native).await
                });
            }
            Some(_)=connections.join_next(), if !connections.is_empty()=>{}
        }
    }
}

struct ModelDirectory(PathBuf);

impl Drop for ModelDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn selected_model_directory(config: &Config) -> Result<Option<ModelDirectory>, String> {
    if config.selected_models.is_empty() {
        return Ok(None);
    }
    // Hard links need the weights' file system, which is desktop's when models are shared.
    // Each profile owns one folder there; its lease makes any view left in it stale.
    let profile = format!("{:x}", Sha256::digest(config.runtime_root.to_string_lossy().as_bytes()));
    let views = crate::model_store::scratch_dir(config).join(format!("views-{}-{}", config.service.id(), &profile[..16]));
    let _ = std::fs::remove_dir_all(&views);
    std::fs::create_dir_all(&views).map_err(err)?;
    let path = views.join(format!("selected-models-{}", serial()));
    std::fs::create_dir(&path).map_err(err)?;
    let view = ModelDirectory(path);
    let mut files = config.model_files()?;
    if config.service == Service::Carey {
        files.extend(crate::model_catalog::installed_carey_lms(
            &config.models_dir,
        ));
    }
    for file in files {
        let source = config.models_dir.join(&file.filename);
        let dest = view.0.join(&file.filename);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(err)?;
        }
        std::fs::hard_link(&source, &dest)
            .map_err(|e| format!("Cannot expose selected model {}: {e}", source.display()))?;
    }
    Ok(Some(view))
}

pub enum Sa3Startup {
    Cold,
    PrepareModel,
}

pub async fn serve(
    config: &Config,
    sa3_startup: Sa3Startup,
    ready: impl Fn(Value) -> Result<(), String>,
) -> Result<Value, String> {
    config.validate()?;
    owned_root(config)?;
    let lease = lock(config)?;
    if !config.models_dir.is_dir() {
        return Err("The configured model directory is missing".into());
    }
    if config.service != Service::Sa3 && config.models_dir == config.managed_models_dir() {
        if !config.model_files()?.iter().all(|file| model_file_present(config, file)) {
            return Err(format!(
                "Missing or incomplete {} weights. Run gary download-models {}.",
                config.service.id(),
                config.service.id()
            ));
        }
    }
    let dir = config.installed_dir();
    eprintln!(
        "Checking the installed {} runtime and GPU...",
        config.service.id()
    );
    metadata(config, &dir)?;
    if let Some((name, _)) = missing_shared_runtimes(config).first() {
        return Err(format!("The shared runtime {name} is missing or out of date. Run install."));
    }
    probe(config, &dir).await?;
    if config.service == Service::Acemusic {
        config.yuey()?;
        for file in config.model_files()? {
            if !model_file_present(config, file) {
                let path = config.models_dir.join(&file.filename);
                return Err(format!("Missing or incomplete ACE Music model: {}. Run download-models.", path.display()));
            }
        }
    }
    let public = runtime::bind_loopback(config.public_port).map_err(|e| {
        format!(
            "Cannot bind {} on port {}: {e}",
            config.service.id(),
            config.public_port
        )
    })?;
    let reservation = runtime::bind_loopback(0).map_err(err)?;
    let native_port = reservation.local_addr().map_err(err)?.port();
    let view = selected_model_directory(config)?;
    let mut launch_config = config.clone();
    if let Some(view) = &view {
        launch_config.models_dir = view.0.clone();
    }
    let launch = launch_config.launch(dir, native_port);
    let mut command = launch.std_command();
    clean_command_env(&mut command, &launch);
    // Output paths, temporary files and caches belong to this root, not weights.
    command.current_dir(&config.runtime_root);
    let logfile = File::create(config.log_path()).map_err(err)?;
    command
        .stdout(logfile.try_clone().map_err(err)?)
        .stderr(logfile);
    drop(reservation);
    let mut child = ManagedChild::spawn(command)?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(err)?;
    let native_url = format!("http://127.0.0.1:{native_port}/health");
    let grace = config
        .service
        .definition()
        .health_check
        .as_ref()
        .map(|check| check.startup_grace_seconds as u64)
        .unwrap_or(30);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(grace);
    loop {
        if let Some(exit) = child.0.try_wait().map_err(err)? {
            return Err(format!(
                "Native server exited during startup: {exit}; inspect the service log"
            ));
        }
        if let Ok(response) = client.get(&native_url).send().await {
            if response.status().is_success() {
                let health: Value = response.json().await.map_err(err)?;
                if config.service == Service::Sa3 {
                    for capability in crate::sa3_adapter::REQUIRED_CAPABILITIES {
                        if health["capabilities"][capability] != true {
                            return Err(format!(
                                "Native SA3 lacks the required {capability} control"
                            ));
                        }
                    }
                }
                break;
            }
            // A server that is up but cannot find its weights says so at
            // once; waiting out the grace period would only hide why.
            if let Ok(health) = response.json::<Value>().await {
                if health["status"] == "model_missing" {
                    // sat-server appends a models.sh hint in parentheses; the
                    // console's /models is the way to fetch them here.
                    let detail = health["error"].as_str().unwrap_or("model files are missing");
                    let detail = detail.split(" (").next().unwrap_or(detail);
                    let id = config.service.id();
                    return Err(format!("{id} cannot start: {detail}. Download its models with /models {id}."));
                }
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("Native health check timed out; inspect the service log".into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    // Scripted serve verifies the model before reporting readiness. The
    // interactive console starts the listener cold, like the desktop app.
    if config.service == Service::Sa3 && matches!(sa3_startup, Sa3Startup::PrepareModel) {
        eprintln!("Preparing SA3 from the local model files...");
        let loaded = client
            .post(format!("http://127.0.0.1:{native_port}/load"))
            .timeout(Duration::from_secs(180))
            .send()
            .await
            .map_err(err)?;
        let load_status = loaded.status();
        let loaded: Value = loaded.json().await.map_err(err)?;
        if !load_status.is_success() || loaded["success"] == false {
            return Err(format!("SA3 model preparation failed: {loaded}"));
        }
    }
    let guard = StateGuard {
        config,
        state: State {
            service: config.service,
            session: lease.session.clone(),
            pid: std::process::id(),
            native_pid: child.0.id(),
            status: "running".into(),
            public_port: config.public_port,
            native_port,
            device: config.device.clone(),
        },
    };
    write_json(&config.runtime_root.join("state.json"), &guard.state)?;
    let mut adapter_tasks = tokio::task::JoinSet::new();
    if config.service == Service::Sa3 {
        let adapter = AdapterListener::from_listener(
            public,
            native_port,
            config.runtime_root.join("uploads"),
            config.defaults.clone(),
            AdapterOptions {
                registry: Some(match &config.library_root {
                    Some(root) => std::sync::Arc::new(crate::lora_library::Registry(root.clone())),
                    None => std::sync::Arc::new(crate::training_job::AdapterDirectory(config.adapters_dir())),
                }),
                ..AdapterOptions::default()
            },
        )?;
        adapter_tasks.spawn(adapter.serve());
    } else {
        public.set_nonblocking(true).map_err(err)?;
        let listener = tokio::net::TcpListener::from_std(public).map_err(err)?;
        adapter_tasks.spawn(forward_native(listener, native_port));
    }
    ready(
        json!({"status":"running","service":config.service,"pid":std::process::id(),"public_port":config.public_port,
        "native_port":native_port,"device":config.device,"session":lease.session,
        "public_url":format!("http://127.0.0.1:{}",config.public_port),
        "log_path":config.log_path()}),
    )?;
    let result=async {
        let mut tick=tokio::time::interval(Duration::from_millis(200));
        let termination=termination(); tokio::pin!(termination);
        loop {
            tokio::select! {
                _=&mut termination => return Ok(()),
                result=adapter_tasks.join_next() => return Err(format!("Client adapter stopped unexpectedly: {result:?}")),
                _=tick.tick() => {
                    if let Some(exit)=child.0.try_wait().map_err(err)? { return Err(format!("Native server exited: {exit}")); }
                    let request=std::fs::read_to_string(config.runtime_root.join("stop.request")).unwrap_or_default();
                    if request==guard.state.session { return Ok(()); }
                }
            }
        }
    }.await;
    adapter_tasks.shutdown().await;
    child.stop();
    drop(guard);
    result?;
    Ok(json!({"stopped":true,"service":config.service,"session":lease.session}))
}

pub async fn status(config: &Config) -> Result<Value, String> {
    inspect_root(config)?;
    let operation_active = active(config)?;
    let state = state(config).ok();
    let running = operation_active
        && state.as_ref().is_some_and(|s| {
            s.service == config.service
                && s.status == "running"
                && owner_session(config).as_deref() == Some(&s.session)
        });
    let health = if running {
        if let Some(state) = &state {
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(2))
                .build()
                .map_err(err)?;
            match client
                .get(format!("http://127.0.0.1:{}/health", state.public_port))
                .send()
                .await
            {
                Ok(response) => response.json::<Value>().await.ok(),
                Err(_) => None,
            }
        } else {
            None
        }
    } else {
        None
    };
    Ok(
        json!({"service":config.service,"running":running,"operation_active":operation_active,"state":state,"health":health,
        "public_url":format!("http://127.0.0.1:{}",config.public_port),
        "log_path":config.log_path()}),
    )
}

#[derive(Debug)]
pub enum StopError {
    SessionMismatch { expected: String, actual: String },
    Failed(String),
}
impl From<String> for StopError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}
impl From<&str> for StopError {
    fn from(message: &str) -> Self {
        Self::Failed(message.into())
    }
}
impl std::fmt::Display for StopError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SessionMismatch { expected, actual } => write!(
                out,
                "Refusing to stop session {actual}: expected {expected}"
            ),
            Self::Failed(message) => out.write_str(message),
        }
    }
}

pub async fn stop(config: &Config, expected_session: Option<&str>) -> Result<Value, StopError> {
    inspect_root(config)?;
    if !active(config)? {
        return Ok(json!({"service":config.service,"running":false,"stopped":true}));
    }
    let current = state(config)?;
    if current.service != config.service
        || current.status != "running"
        || owner_session(config).as_deref() != Some(&current.session)
    {
        return Err("The active operation is not a serving session".into());
    }
    if let Some(expected) = expected_session {
        if current.session != expected {
            return Err(StopError::SessionMismatch {
                expected: expected.into(),
                actual: current.session,
            });
        }
    }
    let session = current.session;
    std::fs::write(config.runtime_root.join("stop.request"), session.as_bytes()).map_err(err)?;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while active(config)? {
        if state(config).is_ok_and(|s| s.session != session) {
            return Err("Service session changed while stopping".into());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("Stop request timed out; inspect the supervisor log".into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(json!({"service":config.service,"stopped":true,"session":session}))
}
