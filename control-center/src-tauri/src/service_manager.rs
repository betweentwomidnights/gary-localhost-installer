use crate::manifest::{HealthCheck, MigrationDef, NativeDef, NativePackage, ServiceDef, ServiceRuntime};
use crate::native_runtime::{self, NativeInstall, NativeLaunch};
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct ServiceInfo {
    pub id: String,
    pub display_name: String,
    pub port: u16,
    pub status: String,
    pub pid: Option<u32>,
    pub error: Option<String>,
    pub env_exists: bool,
    pub health_endpoint: Option<String>,
    pub build_status: Option<BuildStatus>,
    /// "python" or "native".
    pub runtime: String,
    /// For a native service, the backend its installed runtime launches on.
    pub native_backend: Option<String>,
    /// The native candidate can be installed before models are selected.
    pub native_runtime_installed: bool,
    /// Why this build has no installable native runtime for this platform.
    pub native_runtime_unavailable: Option<String>,
    /// The installed native runtime is older than the one this build pins.
    pub native_update_available: bool,
    /// Why an automatic backend choice had to fall back, if it did.
    pub native_fallback_reason: Option<String>,
    /// Why the service cannot start yet (e.g. its models are missing), shown
    /// in place of a start that would only fail its first request.
    pub start_blocker: Option<String>,
    /// A sole ready precision that Start selects/verifies before launching.
    pub start_activation_encoding: Option<String>,
    /// The service's move to native and its reviewed Python cleanup have both
    /// finished. Always false for a service with nothing to migrate.
    pub migration_complete: bool,
    /// The service has a migration to native that this app can run.
    pub has_migration: bool,
    /// The runtime bundle this service shares with others, if any: the
    /// services with the same value install, update and pick a backend
    /// together.
    pub runtime_group: Option<String>,
    /// The service sets up on C++ only: it has no Python environment to keep
    /// (as on a fresh install) or already runs native, so its Python
    /// environment is never built.
    pub python_retired: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuildStatus {
    pub building: bool,
    pub current_step: usize,
    pub total_steps: usize,
    pub step_label: String,
    pub log: String,
    pub error: Option<String>,
}

struct RunningService {
    process: Child,
    healthy: bool,
    started_at: Instant,
    last_health_check_at: Option<Instant>,
    /// A migrated service's client adapter, stopped when this is dropped.
    _adapter: Option<Box<dyn std::any::Any + Send>>,
    _library: Option<gary4local_core::lora_library::Lease>,
    /// What a native server was launched with. Empty for Python.
    launch_args: Vec<String>,
}

impl Drop for RunningService {
    fn drop(&mut self) {
        crate::workload_job::stop_std_child(&mut self.process, Duration::ZERO);
    }
}

pub struct HealthTarget {
    pub id: String,
    pub port: u16,
    pub endpoint: String,
    pub timeout_seconds: u64,
}

pub struct ServiceManager {
    services: Vec<ServiceDef>,
    native_runtimes: HashMap<String, NativePackage>,
    repo_root: PathBuf,
    running: HashMap<String, RunningService>,
    errors: HashMap<String, String>,
    build_statuses: HashMap<String, BuildStatus>,
    /// Native tools such as training/conversion also hold bundle files open.
    /// Keep those users visible to installation and storage maintenance.
    native_workloads: HashMap<String, HashMap<String, String>>,
    pub(crate) yuey_training: Option<crate::yuey_training::Session>,
    library_workloads: HashMap<(String, String), gary4local_core::lora_library::Lease>,
    /// Model preparation may replace weights. Keep launches and native tools
    /// from opening them between the preflight check and the final hash check.
    native_model_mutations: HashMap<String, String>,
    /// Weak leases expire even if an installer future is cancelled.
    shared_runtime_mutations: HashMap<String, Weak<String>>,
    /// Every service with a `migration` block, keyed by id: whether it has
    /// switched to native in this profile, and how far cleanup got.
    migrations: HashMap<String, crate::migration::State>,
    storage_change_pending: bool,
}

fn health_check_interval(
    health: &HealthCheck,
    healthy: bool,
    elapsed_since_start: Duration,
) -> Duration {
    let normal_interval = Duration::from_secs(health.interval_seconds.max(1));
    let startup_grace = Duration::from_secs(health.startup_grace_seconds);

    if healthy {
        normal_interval
    } else if elapsed_since_start < startup_grace {
        Duration::from_secs(1)
    } else {
        normal_interval.min(Duration::from_secs(5))
    }
}

fn is_successful_health_access_log(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    if !lower.contains("/health") {
        return false;
    }

    let is_health_request = [
        "\"get /health",
        "\"head /health",
        " get /health",
        " head /health",
    ]
    .iter()
    .any(|marker| lower.contains(marker));
    if !is_health_request {
        return false;
    }

    ["\" 200", "\" 204", "\" 304", " 200 ", " 204 ", " 304 "]
        .iter()
        .any(|marker| lower.contains(marker) || lower.ends_with(marker.trim_end()))
}

fn filter_successful_health_access_logs(raw: &str) -> String {
    let mut filtered = String::with_capacity(raw.len());
    for line in raw.lines() {
        if is_successful_health_access_log(line) {
            continue;
        }
        if !filtered.is_empty() {
            filtered.push('\n');
        }
        filtered.push_str(line);
    }
    if raw.ends_with('\n') && !filtered.is_empty() {
        filtered.push('\n');
    }
    filtered
}

impl ServiceManager {
    pub fn new(mut services: Vec<ServiceDef>, repo_root: PathBuf) -> Self {
        // The manifest keeps a migrating service on Python; this profile's
        // selection is what moves it.
        let mut migrations = HashMap::new();
        for service in &mut services {
            let Some(migration) = service.migration.clone() else { continue };
            let state = crate::migration::State::load(&repo_root, service, &migration);
            if state.switched() {
                service.runtime = ServiceRuntime::Native;
            }
            migrations.insert(service.id.clone(), state);
        }
        Self {
            services,
            native_runtimes: HashMap::new(),
            repo_root,
            running: HashMap::new(),
            errors: HashMap::new(),
            build_statuses: HashMap::new(),
            native_workloads: HashMap::new(),
            yuey_training: None,
            library_workloads: HashMap::new(),
            native_model_mutations: HashMap::new(),
            shared_runtime_mutations: HashMap::new(),
            migrations,
            storage_change_pending: false,
        }
    }

    /// Shared runtimes (e.g. the CUDA redistributables) native backends need.
    pub fn set_native_runtimes(&mut self, runtimes: HashMap<String, NativePackage>) {
        self.native_runtimes = runtimes;
    }

    fn service_dir(&self, svc: &ServiceDef) -> PathBuf {
        self.repo_root.join(&svc.working_dir)
    }

    /// A Python service's venv, or a native service's unpacked runtime.
    fn env_dir(&self, svc: &ServiceDef) -> PathBuf {
        match svc.runtime {
            ServiceRuntime::Python => self.service_dir(svc).join("env"),
            ServiceRuntime::Native => self.native_dir(svc),
        }
    }

    fn native_dir(&self, svc: &ServiceDef) -> PathBuf {
        match svc
            .native
            .as_ref()
            .and_then(|native| native.bundle.as_deref())
        {
            Some(bundle) => self
                .services_dir()
                .join(bundle)
                .join(native_runtime::NATIVE_DIR),
            None => self.service_dir(svc).join(native_runtime::NATIVE_DIR),
        }
    }

    pub fn native_dir_for(&self, service_id: &str) -> Option<PathBuf> {
        let svc = self.find_service(service_id)?;
        svc.native.as_ref()?;
        Some(self.native_dir(svc))
    }

    /// The services sharing `service_id`'s native runtime, itself included,
    /// in manifest order; just `service_id` when it has no shared runtime.
    pub fn runtime_members(&self, service_id: &str) -> Vec<String> {
        match self.find_service(service_id) {
            Some(svc) if svc.native.is_some() => {
                self.bundle_consumers(svc).iter().map(|member| member.id.clone()).collect()
            }
            _ => vec![service_id.to_string()],
        }
    }

    fn bundle_consumers(&self, svc: &ServiceDef) -> Vec<&ServiceDef> {
        let dir = self.native_dir(svc);
        self.services
            .iter()
            .filter(|candidate| candidate.native.is_some() && self.native_dir(candidate) == dir)
            .collect()
    }

    fn uses_shared_runtime(&self, svc: &ServiceDef, name: &str) -> bool {
        if let Some(install) = self.native_install(svc) {
            if install.version.is_some() {
                return install.runtimes.iter().any(|runtime| runtime == name);
            }
        }
        // A development override or a not-yet-installed bundle has no stamp.
        // Conservatively include every dependency offered on this platform.
        svc.native
            .as_ref()
            .and_then(|native| native.platforms.get(native_runtime::current_platform()))
            .is_some_and(|platform| {
                platform
                    .backends
                    .values()
                    .any(|package| package.requires.iter().any(|runtime| runtime == name))
            })
    }

    fn shared_runtime_blocker(&self, svc: &ServiceDef) -> Option<String> {
        self.shared_runtime_mutations
            .iter()
            .find_map(|(name, lease)| {
                let label = lease.upgrade()?;
                self.uses_shared_runtime(svc, name)
                    .then(|| format!("wait for {label} to finish"))
            })
    }

    /// Reserve only a shared runtime that actually needs replacement. Matching
    /// packages are reused without a lease, so other services can keep running.
    /// The caller owns the lease through its final filesystem mutation.
    pub fn begin_shared_runtime_replacement(&mut self, name: &str) -> Result<Arc<String>, String> {
        if self
            .shared_runtime_mutations
            .get(name)
            .and_then(Weak::upgrade)
            .is_some()
        {
            return Err(format!(
                "Cannot replace {name}: another replacement is in progress."
            ));
        }
        for svc in &self.services {
            if !self.uses_shared_runtime(svc, name) {
                continue;
            }
            if svc.runtime == ServiceRuntime::Native && self.is_running(&svc.id) {
                return Err(format!(
                    "Cannot replace {name}: stop {} first.",
                    svc.display_name
                ));
            }
            if let Some(label) = self.native_model_mutations.get(&svc.id) {
                return Err(format!(
                    "Cannot replace {name}: wait for {label} to finish."
                ));
            }
            if let Some(label) = self
                .native_workloads
                .get(&self.native_dir(svc).to_string_lossy().to_string())
                .and_then(|jobs| jobs.values().next())
            {
                return Err(format!(
                    "Cannot replace {name}: wait for {label} to finish."
                ));
            }
        }
        let lease = Arc::new(format!("{name} replacement"));
        self.shared_runtime_mutations
            .insert(name.into(), Arc::downgrade(&lease));
        Ok(lease)
    }

    /// Called under the manager lock before reserving an install/removal.
    pub fn native_mutation_blocker(&self, service_id: &str) -> Option<String> {
        self.mutation_blocker(service_id, true)
    }

    /// What keeps a native service's own models from changing: as
    /// `native_mutation_blocker`, except that the services sharing its runtime
    /// may keep running, since these models are only its own.
    pub fn native_model_blocker(&self, service_id: &str) -> Option<String> {
        self.mutation_blocker(service_id, false)
    }

    /// Stop `service_id` when it runs native, making way for a change to what
    /// it loads (its models or its runtime). Returns whether it was stopped.
    pub fn stop_if_native(&mut self, service_id: &str) -> bool {
        self.is_native(service_id) && self.is_running(service_id) && self.stop(service_id).is_ok()
    }

    /// `whole_bundle`: whether a running service sharing the runtime blocks
    /// too, as it does for changes to the runtime itself.
    fn mutation_blocker(&self, service_id: &str, whole_bundle: bool) -> Option<String> {
        if let Some(reason) = self.storage_change_blocker() { return Some(reason); }
        let svc = self.find_service(service_id)?;
        if let Some(blocker) = self.shared_runtime_blocker(svc) {
            return Some(blocker);
        }
        for consumer in self.bundle_consumers(svc) {
            if let Some(label) = self.native_model_mutations.get(&consumer.id) {
                return Some(format!("wait for {label} to finish"));
            }
            if consumer.runtime == ServiceRuntime::Native
                && self.is_running(&consumer.id)
                && (whole_bundle || consumer.id == service_id)
            {
                return Some(format!("stop {} first", consumer.display_name));
            }
            if self.is_building(&consumer.id) {
                return Some(format!(
                    "wait for {}'s install to finish",
                    consumer.display_name
                ));
            }
        }
        if let Some(workloads) = self
            .native_workloads
            .get(&self.native_dir(svc).to_string_lossy().to_string())
        {
            if let Some(label) = workloads.values().next() {
                return Some(format!("wait for {label} to finish"));
            }
        }
        None
    }

    /// Reserve a bundle for a trainer/converter before spawning it, and release
    /// on process exit (including failure/cancellation). Concurrent readers are
    /// fine, but installers must see every reservation.
    pub fn begin_native_workload(
        &mut self,
        service_id: &str,
        job: &str,
        label: &str,
    ) -> Result<(), String> {
        if let Some(reason) = self.storage_change_blocker() { return Err(reason); }
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {service_id}"))?;
        if svc.native.is_none() {
            return Err(format!("{service_id} has no native runtime"));
        }
        if let Some(blocker) = self.shared_runtime_blocker(svc) {
            return Err(format!("Cannot start native tool: {blocker}."));
        }
        if let Some(label) = self.native_model_mutations.get(service_id) {
            return Err(format!("Wait for {label} to finish"));
        }
        for consumer in self.bundle_consumers(svc) {
            if self.is_building(&consumer.id) {
                return Err(format!(
                    "Wait for {}'s install to finish",
                    consumer.display_name
                ));
            }
        }
        let key = self.native_dir(svc).to_string_lossy().to_string();
        if let Ok(service) = gary4local_core::service::Service::parse(service_id) {
            if let Some(lease) = gary4local_core::lora_library::lease(&self.repo_root, service)? {
                self.library_workloads.insert((service_id.into(), job.into()), lease);
            }
        }
        self.native_workloads
            .entry(key)
            .or_default()
            .insert(job.to_string(), label.to_string());
        Ok(())
    }

    pub fn end_native_workload(&mut self, service_id: &str, job: &str) {
        self.library_workloads.remove(&(service_id.into(), job.into()));
        let Some(dir) = self.native_dir_for(service_id) else {
            return;
        };
        let key = dir.to_string_lossy().to_string();
        if let Some(workloads) = self.native_workloads.get_mut(&key) {
            workloads.remove(job);
            if workloads.is_empty() {
                self.native_workloads.remove(&key);
            }
        }
    }

    pub(crate) fn has_native_workload(&self, service_id: &str, job: &str) -> bool {
        self.native_dir_for(service_id)
            .and_then(|dir| self.native_workloads.get(dir.to_string_lossy().as_ref()))
            .is_some_and(|jobs| jobs.contains_key(job))
    }

    pub fn begin_native_model_mutation(
        &mut self,
        service_id: &str,
        label: &str,
    ) -> Result<(), String> {
        if self.native_service(service_id).is_none() {
            return Err(format!("{service_id} has no native model runtime"));
        }
        if let Some(blocker) = self.native_model_blocker(service_id) {
            return Err(format!("Cannot prepare models: {blocker}."));
        }
        self.native_model_mutations
            .insert(service_id.into(), label.into());
        Ok(())
    }

    pub fn end_native_model_mutation(&mut self, service_id: &str) {
        self.native_model_mutations.remove(service_id);
    }

    fn native_install(&self, svc: &ServiceDef) -> Option<NativeInstall> {
        let native = svc.native.as_ref()?;
        native_runtime::installed(&svc.id, &self.native_dir(svc), &native.executable)
    }

    /// The service's native runtime is installed at the version the manifest
    /// pins, whichever service sharing its bundle installed it.
    pub fn native_runtime_current(&self, service_id: &str) -> bool {
        self.find_service(service_id).is_some_and(|svc| {
            match (self.native_install(svc), svc.native.as_ref()) {
                (Some(install), Some(native)) => install.version.as_deref() == Some(native.version.as_str())
                    && native_runtime::installed_packages_match(&self.native_dir(svc), native),
                _ => false,
            }
        })
    }

    /// A native service's definition and install folder, for the UI.
    pub fn native_service(&self, service_id: &str) -> Option<(NativeDef, PathBuf)> {
        let svc = self.find_service(service_id)?;
        Some((svc.native.clone()?, self.native_dir(svc)))
    }

    /// ACE Music's arguments for working from a recording, as it would get them
    /// if it started now, and whether a running one was started without them.
    pub fn acemusic_audio(&self) -> (Vec<String>, bool) {
        let args = self
            .find_service("yuey")
            .and_then(|yuey| self.native_install(yuey))
            .map(|yuey| {
                gary4local_core::runtime::acemusic_audio_args(
                    &crate::native_models::acemusic_catalog().models_dir(&self.repo_root),
                    &yuey,
                    &crate::model_manager::yuey_models_dir_in(&self.models_dir()),
                )
            })
            .unwrap_or_default();
        let stale = self.running.get("acemusic").is_some_and(|running| {
            args.iter().any(|arg| !running.launch_args.contains(arg))
        });
        (args, stale)
    }

    /// yuey's runtime is installed and has the tools ACE Music borrows.
    pub fn yuey_has_audio_tools(&self) -> bool {
        self.find_service("yuey").and_then(|yuey| self.native_install(yuey)).is_some_and(|install| {
            ["yue2-transcribe.exe", "yue2-vae-encode.exe"].iter().all(|tool| install.executable(tool).is_file())
        })
    }

    /// What migration verifies: the installed runtime, launched exactly as the
    /// service would be, but with the tier being verified.
    pub fn migration_launch(
        &self,
        service_id: &str,
        encoding: &str,
    ) -> Result<(NativeDef, NativeInstall, NativeLaunch), String> {
        let service = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {service_id}"))?;
        let native = service
            .native
            .clone()
            .ok_or_else(|| format!("{} has no native runtime definition", service.display_name))?;
        let installed = self
            .native_install(service)
            .ok_or_else(|| format!("Prepare {}'s C++ runtime first", service.display_name))?;
        let launch = self.native_launch(service, &installed, Some(encoding))?;
        Ok((native, installed, launch))
    }

    /// The one place a native service's process is described. `encoding`
    /// overrides a migrated service's selected tier, for verifying a tier
    /// before selecting it.
    fn native_launch(
        &self,
        svc: &ServiceDef,
        install: &NativeInstall,
        encoding: Option<&str>,
    ) -> Result<NativeLaunch, String> {
        let native = svc
            .native
            .as_ref()
            .ok_or_else(|| format!("{} has no native definition", svc.id))?;
        let mut yuey_runtimes = Vec::new();
        let args = match crate::migration::service(&svc.id) {
            Some(service) => {
                let selected = self.selection(&svc.id).map(|selection| selection.encoding.as_str());
                service.launch_args(&native.args, encoding.or(selected))?
            }
            None if svc.id == "acemusic" => {
                let models = crate::native_models::acemusic_catalog().models_dir(&self.repo_root);
                let mut args = gary4local_core::runtime::acemusic_launch_args(&models, svc.port);
                if let Some(yuey) = self.find_service("yuey").and_then(|service| self.native_install(service)) {
                    let yuey_models = crate::model_manager::yuey_models_dir_in(&self.models_dir());
                    let audio_args = gary4local_core::runtime::acemusic_audio_args(&models, &yuey, &yuey_models);
                    if !audio_args.is_empty() {
                        yuey_runtimes = yuey.runtimes;
                        args.extend(audio_args);
                    }
                }
                args
            }
            None => native.args.clone(),
        };
        let mut launch = NativeLaunch::new(
            &self.repo_root,
            &native.executable,
            install,
            args,
            crate::storage::runtime_env_vars(&self.repo_root),
            &self.native_env_template(svc),
        );
        if svc.id == "acemusic" {
            launch.env.push(("ACEMUSIC_DEVICE".into(), install.backend.clone().into()));
            let replay = gary4local_core::runtime::ACEMUSIC_REPLAY_ENV;
            if gary4local_core::runtime::acemusic_uses_replay(&install.backend, std::env::var_os(replay).as_deref()) {
                launch.env.push((replay.into(), "1".into()));
            }
            launch.env.push(("ACEMUSIC_NATURAL_MAX_SECONDS".into(), crate::acemusic_natural_max_seconds().into()));
            if !yuey_runtimes.is_empty() {
                let mut runtimes = install.runtimes.clone();
                for runtime in yuey_runtimes {
                    if !runtimes.contains(&runtime) {
                        runtimes.push(runtime);
                    }
                }
                if let Some(path) = gary4local_core::runtime::path_with_runtimes(&self.repo_root, &runtimes) {
                    launch.env.push(("PATH".into(), path));
                }
            }
        }
        if svc.id == "yuey" {
            if let Some(encoding) = crate::yuey_launch_encoding(&self.models_dir(), &install.dir) {
                launch.env.push(("YUE2_ENCODING".into(), encoding.into()));
            }
            let yuey_models = crate::model_manager::yuey_models_dir_in(&self.models_dir());
            for (key, value) in crate::yuey_generation_env(&yuey_models) {
                launch.env.push((key.into(), value.into()));
            }
        }
        if svc.id == "darius" {
            if let Some(model) = crate::native_models::darius_transformer(&self.repo_root) {
                launch.env.push(("MRT_MODEL".into(), model.into_os_string()));
            }
            // Set even before yuey's tools are there, so adding them needs no restart.
            if let Some((yuey, dir)) = self.native_service("yuey") {
                let yuey_models = crate::model_manager::yuey_models_dir_in(&self.models_dir());
                for (key, value) in gary4local_core::runtime::darius_transcriber_env(&dir, &yuey_models) {
                    launch.env.push((key.into(), value.into()));
                }
                // The transcriber inherits this PATH, whichever backend yuey ends up with.
                let mut runtimes = install.runtimes.clone();
                for runtime in yuey.required_runtimes(crate::native_runtime::current_platform()) {
                    if !runtimes.contains(&runtime) {
                        runtimes.push(runtime);
                    }
                }
                if let Some(path) = gary4local_core::runtime::path_with_runtimes(&self.repo_root, &runtimes) {
                    launch.env.push(("PATH".into(), path));
                }
            }
            for (key, value) in crate::darius_generation_env() {
                launch.env.push((key.into(), value.into()));
            }
        }
        Ok(launch)
    }

    fn yuey_training_configuration(&self, install: &NativeInstall) -> Result<serde_json::Value, String> {
        let models = self.models_dir();
        let encoding = crate::yuey_launch_encoding(&models, &install.dir);
        crate::yuey_training::configuration(
            &self.repo_root, &install.dir, &crate::model_manager::yuey_models_dir_in(&models),
            &install.backend, encoding.as_deref(),
        )
    }

    pub(crate) fn yuey_training_context(&self) -> Result<(NativeLaunch, serde_json::Value), String> {
        let service = self.find_service("yuey").ok_or("Yuey is unavailable in this build")?;
        let install = self.native_install(service).ok_or("Install Yuey's native runtime first.")?;
        let config = self.yuey_training_configuration(&install)?;
        let launch = self.native_launch(service, &install, None)?;
        Ok((launch, config))
    }

    /// The service's env with every template resolved except
    /// `${NATIVE_BACKEND}`, which depends on the runtime installed.
    fn native_env_template(&self, svc: &ServiceDef) -> Vec<(String, String)> {
        let mut env = svc.env.clone();
        if let Some(native) = &svc.native {
            env.extend(native.env.clone());
        }
        env.iter()
            .map(|(key, value)| (key.clone(), self.resolve_env_var(value)))
            .collect()
    }

    fn services_dir(&self) -> PathBuf {
        self.repo_root.join("services")
    }

    /// Where a service's environment lives (a Python venv, or a native
    /// service's downloaded runtime), for callers that manage storage rather
    /// than processes.
    pub fn env_dir_for(&self, service_id: &str) -> Option<PathBuf> {
        self.find_service(service_id).map(|svc| self.env_dir(svc))
    }

    /// The root every service directory sits under. Storage cleanup uses this
    /// to prove a path it is about to delete is one of ours.
    pub fn managed_services_root(&self) -> PathBuf {
        self.services_dir()
    }

    /// A migrating service's native selection, once it has switched.
    pub fn selection(&self, service_id: &str) -> Option<&crate::migration::Selection> {
        self.migrations.get(service_id)?.selection.as_ref()
    }

    fn migration_def(&self, service_id: &str) -> Result<(ServiceDef, MigrationDef), String> {
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {service_id}"))?;
        let migration = svc
            .migration
            .clone()
            .ok_or_else(|| format!("{} cannot migrate to a native runtime", svc.display_name))?;
        Ok((svc.clone(), migration))
    }

    /// Refresh cleanup journal fields after a transaction without changing the runtime.
    pub fn refresh_migration(&mut self, service_id: &str) -> Result<(), String> {
        let (svc, migration) = self.migration_def(service_id)?;
        let selection = crate::migration::read(&self.repo_root, &migration, |selection| {
            crate::migration::check_for(&svc, selection)
        })?;
        self.migrations.entry(service_id.to_string()).or_default().selection = selection;
        Ok(())
    }

    /// Whether a service runs a downloaded native runtime rather than Python.
    pub fn is_native(&self, service_id: &str) -> bool {
        self.find_service(service_id)
            .is_some_and(|svc| svc.runtime == ServiceRuntime::Native)
    }

    /// Fresh installs use native tools before a generation model is selected.
    pub fn uses_native_tools(&self, service_id: &str) -> bool {
        self.find_service(service_id)
            .is_some_and(|svc| svc.runtime == ServiceRuntime::Native || self.python_retired(svc))
    }

    /// Called after migration has verified the installed native server. Persist
    /// the profile choice before cleanup, then update this session's launch path.
    pub fn activate_native(
        &mut self,
        service_id: &str,
        mut selection: crate::migration::Selection,
    ) -> Result<crate::migration::Selection, String> {
        let (svc, migration) = self.migration_def(service_id)?;
        if self.is_running(service_id) {
            return Err(format!("Stop {} before switching its runtime", svc.display_name));
        }
        if svc.native.is_none() {
            return Err(format!("{} has no native runtime definition", svc.display_name));
        }
        if let Some(previous) = self.selection(service_id) {
            selection.cleanup_complete = previous.cleanup_complete;
            selection.cleanup_errors = previous.cleanup_errors.clone();
        }
        crate::migration::save(&self.repo_root, &migration, &selection, |selection| {
            crate::migration::check_for(&svc, selection)
        })?;
        if let Some(service) = self.services.iter_mut().find(|service| service.id == service_id) {
            service.runtime = ServiceRuntime::Native;
        }
        self.migrations.insert(
            service_id.to_string(),
            crate::migration::State { selection: Some(selection.clone()), error: None },
        );
        self.errors.remove(service_id);
        Ok(selection)
    }

    /// Choose downloaded generation weights without repeating migration or cleanup.
    /// Switch a migrated service to another generation tier it has the models for.
    pub fn select_native_model(&mut self, service_id: &str, encoding: &str) -> Result<crate::migration::Selection, String> {
        let service = crate::migration::service(service_id).ok_or("This service has no native migration")?;
        let label = service.target().label();
        let ids = service.tier_components(encoding)?;
        if let Some(blocker) = self.native_mutation_blocker(service_id) {
            return Err(format!("Cannot change the {label} model: {blocker}."));
        }
        let mut selection = self.selection(service_id).cloned()
            .ok_or_else(|| format!("Migrate {label} to C++ before selecting a generation tier."))?;
        let catalog = service.models();
        let dir = catalog.models_dir(&self.repo_root);
        for id in ids {
            let component = catalog.component(&id).ok_or_else(|| format!("Unknown {label} model"))?;
            if !crate::native_models::Catalog::present(component, &dir) {
                return Err(format!("Download {} before using this generation tier.", component.label));
            }
        }
        selection.encoding = encoding.to_string();
        self.activate_native(service_id, selection)
    }

    /// Where the shared runtimes native services need are installed.
    pub fn native_runtimes_root(&self) -> PathBuf {
        native_runtime::runtimes_root(&self.repo_root)
    }

    fn models_dir(&self) -> PathBuf {
        crate::storage::models_dir(&self.repo_root)
    }

    fn cache_dir(&self) -> PathBuf {
        crate::storage::cache_dir(&self.repo_root)
    }

    fn hf_home_dir(&self) -> PathBuf {
        crate::storage::effective_hf_home_dir(&self.repo_root)
    }

    fn hf_hub_cache_dir(&self) -> PathBuf {
        crate::storage::effective_hf_hub_cache_dir(&self.repo_root)
    }

    fn python_exe(&self, svc: &ServiceDef) -> PathBuf {
        self.env_dir(svc).join("Scripts").join("python.exe")
    }

    fn find_service(&self, id: &str) -> Option<&ServiceDef> {
        self.services.iter().find(|s| s.id == id)
    }

    /// Resolve template variables like ${GARY_RUNTIME}, ${HF_TOKEN}, ${MODELS_DIR}
    fn resolve_env_var(&self, value: &str) -> String {
        let mut result = value.to_string();

        result = result.replace(
            "${GARY_RUNTIME}",
            &self.repo_root.to_string_lossy().to_string(),
        );
        result = result.replace(
            "${GARY4LOCAL_RUNTIME}",
            &self.repo_root.to_string_lossy().to_string(),
        );
        result = result.replace(
            "${SERVICES_DIR}",
            &self.services_dir().to_string_lossy().to_string(),
        );
        result = result.replace(
            "${MODELS_DIR}",
            &self.models_dir().to_string_lossy().to_string(),
        );
        result = result.replace(
            "${CACHE_DIR}",
            &self.cache_dir().to_string_lossy().to_string(),
        );
        result = result.replace(
            "${HF_HOME}",
            &self.hf_home_dir().to_string_lossy().to_string(),
        );
        result = result.replace(
            "${HF_HUB_CACHE}",
            &self.hf_hub_cache_dir().to_string_lossy().to_string(),
        );

        // Resolve ${APPDATA}
        if let Ok(appdata) = std::env::var("APPDATA") {
            result = result.replace("${APPDATA}", &appdata);
        }

        // Resolve ${HF_TOKEN} — check stored file first, then system env
        if result.contains("${HF_TOKEN}") {
            let hf_token = crate::read_hf_token().unwrap_or_default();
            result = result.replace("${HF_TOKEN}", &hf_token);
        }

        result
    }

    fn apply_runtime_env(&self, cmd: &mut Command) {
        for (key, value) in crate::storage::runtime_env_vars(&self.repo_root) {
            cmd.env(key, value);
        }
    }

    /// Check if a running process has exited (crash detection)
    pub fn check_processes(&mut self) {
        let mut exited = Vec::new();

        for (id, running) in &mut self.running {
            match running.process.try_wait() {
                Ok(Some(status)) => {
                    let msg = if status.success() {
                        format!("Process exited cleanly (code 0)")
                    } else if let Some(reason) =
                        crate::native_runtime::loader_failure(status.code())
                    {
                        format!("Could not start: {reason}")
                    } else {
                        format!(
                            "Process crashed (exit code: {})",
                            status
                                .code()
                                .map(|c| c.to_string())
                                .unwrap_or("signal".into())
                        )
                    };
                    log::warn!("{}: {}", id, msg);
                    exited.push((id.clone(), msg));
                }
                Ok(None) => {} // still running
                Err(e) => {
                    log::error!("{}: error checking process: {}", id, e);
                }
            }
        }

        for (id, msg) in exited {
            self.running.remove(&id);
            self.errors.insert(id, msg);
        }
    }

    /// Update health status for a running service
    pub fn set_health(&mut self, service_id: &str, healthy: bool) {
        if let Some(running) = self.running.get_mut(service_id) {
            running.healthy = healthy;
        }
    }

    /// Get running services that are due for a health check now.
    pub fn take_due_health_targets(&mut self, now: Instant) -> Vec<HealthTarget> {
        let services = self.services.clone();
        let mut targets = Vec::new();

        for svc in services {
            let Some(health) = svc.health_check.as_ref() else {
                continue;
            };
            let Some(running) = self.running.get_mut(&svc.id) else {
                continue;
            };

            // Probe quickly while a service is still starting so the UI can
            // turn green as soon as the service reports ready. The manifest's
            // normal interval applies after the first successful health check.
            let interval = health_check_interval(
                health,
                running.healthy,
                now.duration_since(running.started_at),
            );
            if let Some(last_health_check_at) = running.last_health_check_at {
                if now.duration_since(last_health_check_at) < interval {
                    continue;
                }
            }

            running.last_health_check_at = Some(now);
            targets.push(HealthTarget {
                id: svc.id,
                port: svc.port,
                endpoint: health.endpoint.clone(),
                timeout_seconds: health.timeout_seconds.max(1),
            });
        }

        targets
    }

    pub fn get_service_info(&self) -> Vec<ServiceInfo> {
        self.services
            .iter()
            .map(|svc| {
                let running = self.running.get(&svc.id);
                let is_running = running.is_some();
                let pid = running.and_then(|r| r.process.id().into());
                let healthy = running.map(|r| r.healthy).unwrap_or(false);
                let error = self.errors.get(&svc.id).cloned();
                let native_install = (svc.runtime == ServiceRuntime::Native || self.python_retired(svc))
                    .then(|| self.native_install(svc))
                    .flatten();
                // A developer build named by GARY4LOCAL_NATIVE_DIR_<ID> (no version)
                // runs whether or not this platform has a package yet.
                let dev_build = native_install.as_ref().is_some_and(|install| install.version.is_none());
                let native_runtime_unavailable = svc.native.as_ref()
                    .filter(|native| !dev_build && !native.platforms.contains_key(native_runtime::current_platform()))
                    .map(|_| {
                        let platform = native_runtime::current_platform();
                        let platform = if platform == "macos-arm64" { "Apple Silicon" } else { platform };
                        format!("Runtime package pending for {platform}.")
                    });
                let env_exists = match svc.runtime {
                    ServiceRuntime::Python => self
                        .env_dir(svc)
                        .join("Scripts")
                        .join("python.exe")
                        .exists(),
                    ServiceRuntime::Native => native_install.is_some(),
                };
                let native_update_available = native_runtime_unavailable.is_none() && match (&native_install, &svc.native) {
                    (Some(install), Some(native)) => install
                        .version
                        .as_ref()
                        .is_some_and(|version| version != &native.version
                            || !native_runtime::installed_packages_match(&self.native_dir(svc), native)),
                    _ => false,
                };

                let health_endpoint = svc
                    .health_check
                    .as_ref()
                    .map(|h| format!("http://localhost:{}{}", svc.port, h.endpoint));

                let status = if is_running && healthy {
                    "running".to_string()
                } else if is_running {
                    "starting".to_string()
                } else if error.is_some() {
                    "failed".to_string()
                } else {
                    "stopped".to_string()
                };

                let build_status = self.build_statuses.get(&svc.id).cloned();
                let start_blocker = self.start_blocker(svc);
                let start_activation_encoding = start_blocker.is_none()
                    .then(|| self.automatic_native_encoding(svc).ok().flatten()).flatten();

                ServiceInfo {
                    id: svc.id.clone(),
                    display_name: svc.display_name.clone(),
                    port: svc.port,
                    status,
                    pid,
                    error,
                    env_exists,
                    health_endpoint,
                    build_status,
                    runtime: match svc.runtime {
                        ServiceRuntime::Python => "python".to_string(),
                        ServiceRuntime::Native => "native".to_string(),
                    },
                    native_backend: native_install
                        .as_ref()
                        .map(|install| install.backend.clone()),
                    native_runtime_installed: native_install.is_some(),
                    native_runtime_unavailable,
                    native_update_available,
                    native_fallback_reason: native_install
                        .and_then(|install| install.fallback_reason),
                    start_blocker,
                    start_activation_encoding,
                    migration_complete: svc.runtime == ServiceRuntime::Native
                        && self.selection(&svc.id).is_some_and(|selection| selection.retired())
                        && !self.legacy_runtime_present(svc),
                    has_migration: svc.migration.is_some()
                        && crate::migration::service(&svc.id).is_some(),
                    runtime_group: svc
                        .native
                        .as_ref()
                        .and_then(|native| native.bundle.clone())
                        .filter(|_| self.bundle_consumers(svc).len() > 1),
                    python_retired: self.python_retired(svc),
                }
            })
            .collect()
    }

    pub fn start(&mut self, service_id: &str) -> Result<(), String> {
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {}", service_id))?
            .clone();

        if self.running.contains_key(service_id) {
            return Err(format!("{} is already running", service_id));
        }
        if let Some(blocker) = self.start_blocker(&svc) {
            return Err(format!("{} {blocker}.",svc.display_name));
        }
        if self.automatic_native_encoding(&svc)?.is_some() {
            return Err("Complete native model activation through Start before launching.".into());
        }

        if svc.runtime == ServiceRuntime::Native {
            return self.start_native(&svc);
        }

        let python = self.python_exe(&svc);
        if !python.exists() {
            return Err(format!(
                "Python venv not found at {}. Build the environment first.",
                python.display()
            ));
        }

        let work_dir = self.service_dir(&svc);
        let log_path = work_dir.join(format!("{}.log", svc.id));

        self.errors.remove(service_id);

        let log_file = std::fs::File::create(&log_path)
            .map_err(|e| format!("Cannot create log file: {}", e))?;
        let log_file_err = log_file
            .try_clone()
            .map_err(|e| format!("Cannot clone log handle: {}", e))?;

        let mut python_paths = vec![work_dir.clone()];
        if let Some(shared_services_dir) = work_dir.parent() {
            python_paths.push(shared_services_dir.to_path_buf());
        }
        let python_path = std::env::join_paths(&python_paths)
            .map_err(|e| format!("Failed to construct PYTHONPATH: {}", e))?;

        let mut cmd = Command::new(&python);
        cmd.arg(&svc.entry_point)
            .current_dir(&work_dir)
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_file_err))
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            // Include both the service directory and the shared services root
            // on Python's import path so packaged builds can resolve helpers
            // like local_session_store.py alongside per-service packages.
            .env("PYTHONPATH", python_path);
        self.apply_runtime_env(&mut cmd);

        // Set service-specific env vars (with template resolution)
        for (k, v) in &svc.env {
            let resolved = self.resolve_env_var(v);
            if !resolved.is_empty() && !resolved.contains("${") {
                cmd.env(k, &resolved);
            }
        }

        if svc.id == "sa3" {
            for (key, value) in crate::sa3_loudness_env() {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    cmd.env(key, trimmed);
                }
            }
            let use_decoder_lora = crate::sa3_use_decoder_lora_enabled();
            cmd.env(
                "SA3_USE_DECODER_LORA",
                if use_decoder_lora { "1" } else { "0" },
            );
        }

        if svc.id == "gary" {
            let use_fp16 = crate::gary_use_fp16_enabled();
            cmd.env("GARY_USE_FP16", if use_fp16 { "1" } else { "0" });
        }

        if svc.id == "melodyflow" {
            let use_flash_attn = crate::melodyflow_use_flash_attn_enabled();
            cmd.env(
                "MELODYFLOW_USE_FLASH_ATTN",
                if use_flash_attn { "1" } else { "0" },
            );
        }

        if svc.id == "carey" {
            let use_xl_models = crate::carey_use_xl_models_enabled();
            let base_config = if use_xl_models {
                "acestep-v15-xl-base"
            } else {
                "acestep-v15-base"
            };
            let sft_config = if use_xl_models {
                "acestep-v15-xl-sft"
            } else {
                "acestep-v15-sft"
            };
            let turbo_config = if use_xl_models {
                "acestep-v15-xl-turbo"
            } else {
                "acestep-v15-turbo"
            };

            cmd.env("ACESTEP_CONFIG_PATH", base_config)
                .env("ACESTEP_BASE_CONFIG_PATH", base_config)
                .env("ACESTEP_SFT_CONFIG_PATH", sft_config)
                .env("ACESTEP_TURBO_CONFIG_PATH", turbo_config)
                .env("ACESTEP_LEGO_CONFIG_PATH", base_config)
                .env("ACESTEP_REGULAR_CONFIG_PATH", base_config)
                .env("ACESTEP_NO_INIT", "true");

            if crate::carey_use_scrag_vae_enabled() {
                cmd.env("ACESTEP_VAE_PATH", "scrag-vae");
            } else {
                cmd.env_remove("ACESTEP_VAE_PATH");
            }
        }

        crate::workload_job::configure_std_command(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start {}: {}", service_id, e))?;
        if let Err(error) = crate::workload_job::enroll_std_child(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "Failed to enroll {} in the managed workload group: {}",
                service_id, error
            ));
        }

        log::info!(
            "Started {} (PID {}) from {}",
            service_id,
            child.id(),
            work_dir.display()
        );

        self.running.insert(
            service_id.to_string(),
            RunningService {
                process: child,
                healthy: false,
                started_at: Instant::now(),
                last_health_check_at: None,
                _adapter: None,
                _library: None,
                launch_args: Vec::new(),
            },
        );

        Ok(())
    }

    /// Whether `svc` sets up on C++ only. A service with a native migration
    /// keeps its Python environment while it has one, so an existing install
    /// migrates in its own time; without one, as on a fresh install, there is
    /// nothing to keep and Python is never built for it.
    fn python_retired(&self, svc: &ServiceDef) -> bool {
        let Some(target) = crate::migration::Target::of(svc) else {
            return false;
        };
        let Some(service) = crate::migration::service(&svc.id) else {
            return false;
        };
        if service.python_only_features().is_some() {
            return false;
        }
        svc.runtime == ServiceRuntime::Native
            || !target.def.legacy.env_dirs.iter().any(|dir| {
                self.service_dir(svc).join(dir).join("Scripts").join("python.exe").exists()
            })
    }

    /// Whether a migrated service's Python files are back, as a downgrade can
    /// bring them. Bounded for status polling; the full inventory is separate.
    fn legacy_runtime_present(&self, svc: &ServiceDef) -> bool {
        crate::migration::Target::of(svc).is_some_and(|target| {
            crate::migration_inventory::legacy_present(
                target,
                &self.repo_root,
                &crate::storage::effective_hf_hub_cache_dir(&self.repo_root),
            )
        })
    }

    fn automatic_native_encoding(&self, svc: &ServiceDef) -> Result<Option<String>, String> {
        if svc.runtime != ServiceRuntime::Native && !self.python_retired(svc) {
            return Ok(None);
        }
        let Some(service) = crate::migration::service(&svc.id) else { return Ok(None); };
        let ready = service.downloaded_tiers(&self.repo_root);
        let selected = self.selection(&svc.id).map(|selection| selection.encoding.as_str());
        if ready.len() == 1 {
            return Ok((selected != Some(ready[0].as_str())).then(|| ready[0].clone()));
        }
        if selected.is_some_and(|encoding| ready.iter().any(|tier| tier == encoding)) {
            return Ok(None);
        }
        Err(if ready.is_empty() {
            "needs downloaded native models: download the required shared components and one generation precision in Models"
        } else {
            "choose a precision and click Use in Models: multiple generation precisions are downloaded"
        }.into())
    }

    /// The command layer performs any required asynchronous verification before
    /// calling `start`. This is also rechecked at click time, not just by the UI.
    pub fn start_activation(&self, service_id: &str) -> Result<Option<String>, String> {
        let svc = self.find_service(service_id).ok_or("Unknown service")?;
        if self.is_running(service_id) { return Err(format!("{service_id} is already running")); }
        if let Some(blocker) = self.start_blocker(svc) { return Err(blocker); }
        self.automatic_native_encoding(svc)
    }

    fn start_blocker(&self, svc: &ServiceDef) -> Option<String> {
        if let Some(reason) = self.storage_change_blocker() { return Some(reason); }
        if svc.id == "yuey" {
            if self.has_native_workload("yuey", crate::yuey_training::TRAINING) {
                return Some("is waiting for Yuey training to finish".into());
            }
            if self.has_native_workload("yuey", crate::yuey_training::CAPTION) {
                return Some("is waiting for Yuey auto-labeling to finish".into());
            }
        }
        if let Some(error) = self.migrations.get(&svc.id).and_then(|state| state.error.as_ref()) {
            return Some(format!("cannot use this profile's native selection: {error}"));
        }
        let service = crate::migration::service(&svc.id);
        if let Some(service) = service {
            let key = self.native_dir(svc).to_string_lossy().to_string();
            if let Some(label) = self.native_workloads.get(&key).and_then(|jobs| {
                service.blocking_jobs().iter().find_map(|job| jobs.get(*job))
            }) {
                return Some(format!("is waiting for {label} to finish"));
            }
        }
        if svc.runtime == ServiceRuntime::Native || self.python_retired(svc) {
            if let Some(blocker) = (svc.runtime == ServiceRuntime::Native || self.native_install(svc).is_some())
                .then(|| self.shared_runtime_blocker(svc)).flatten() {
                return Some(blocker);
            }
            if let Some(label) = self.native_model_mutations.get(&svc.id) {
                return Some(format!("is waiting for {label} to finish"));
            }
            for consumer in self.bundle_consumers(svc) {
                if self.is_building(&consumer.id) {
                    return Some(format!(
                        "is waiting for {}'s install to finish",
                        consumer.display_name
                    ));
                }
            }
            if svc.runtime != ServiceRuntime::Native && self.native_install(svc).is_none() {
                return Some("install the runtime first".into());
            }
            let automatic = match self.automatic_native_encoding(svc) {
                Ok(encoding) => encoding,
                Err(blocker) => return Some(blocker),
            };
            if automatic.is_some() {
                if let Some(blocker) = self.native_mutation_blocker(&svc.id) { return Some(blocker); }
            }
            if let Some(blocker) = service.and_then(|service| match automatic.as_deref() {
                Some(encoding) => service.native_start_blocker_for_encoding(&self.repo_root, Some(encoding)),
                None => service.native_start_blocker(&self.repo_root, self.selection(&svc.id)),
            }) {
                return Some(blocker);
            }
        }
        if svc.id == "acemusic" {
            let catalog = crate::native_models::acemusic_catalog();
            let dir = catalog.models_dir(&self.repo_root);
            if !catalog.component("acemusic-native::flash::MIXED")
                .is_some_and(|component| crate::native_models::Catalog::present(component, &dir)) {
                return Some("download ACE Music V1 Flash in Models".into());
            }
        }
        if svc.id == "yuey" {
            return crate::yuey_missing_models(&self.models_dir());
        }
        if svc.id == "darius" {
            let catalog = crate::native_models::darius_catalog();
            let dir = catalog.models_dir(&self.repo_root);
            let shared = catalog.component("darius-native::shared").is_some_and(|component| {
                crate::native_models::Catalog::present(component, &dir)
            });
            // MRT3 and MRT2 each work without the other.
            if !shared || crate::native_models::darius_transformer(&self.repo_root).is_none()
                && !crate::native_models::darius_has_mrt2(&self.repo_root)
            {
                return Some("download the shared assets and an MRT3 or MRT2 model in Models".into());
            }
        }
        None
    }

    /// Launch a native service's executable from its installed runtime, with
    /// the backend it was installed for and any shared runtime on PATH.
    /// Only `start` calls this, after `start_blocker` has passed.
    fn start_native(&mut self, svc: &ServiceDef) -> Result<(), String> {
        let install = self.native_install(svc).ok_or_else(|| {
            format!(
                "{}'s runtime is not installed. Install it first.",
                svc.display_name
            )
        })?;
        let library = match gary4local_core::service::Service::parse(&svc.id) {
            Ok(service) => gary4local_core::lora_library::lease(&self.repo_root, service)?,
            Err(_) => None,
        };
        if let Some(service) = crate::migration::service(&svc.id) {
            service.prepare_launch(&self.repo_root)?;
        }
        // A migrated service keeps its Python-era client contract on the public
        // port while the native server listens privately.
        let adapter = match crate::migration::service(&svc.id) {
            Some(service) => {
                service.client_adapter(svc.port, &self.native_env_template(svc), &self.repo_root)?
            }
            None => None,
        };

        let work_dir = self.service_dir(svc);
        std::fs::create_dir_all(&work_dir)
            .map_err(|e| format!("Cannot create {}: {}", work_dir.display(), e))?;
        let log_path = work_dir.join(format!("{}.log", svc.id));

        self.errors.remove(&svc.id);

        let log_file = std::fs::File::create(&log_path)
            .map_err(|e| format!("Cannot create log file: {}", e))?;
        let log_file_err = log_file
            .try_clone()
            .map_err(|e| format!("Cannot clone log handle: {}", e))?;

        let launch = self.native_launch(svc, &install, None)?;
        let launch_args = launch.args.clone();
        let mut cmd = launch.std_command();
        cmd.stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_file_err));
        crate::workload_job::configure_std_command(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| native_runtime::spawn_error_message(&svc.display_name, &e))?;
        if let Err(error) = crate::workload_job::enroll_std_child(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "Failed to enroll {} in the managed workload group: {}",
                svc.id, error
            ));
        }

        log::info!(
            "Started {} (PID {}) from {} on {}",
            svc.id,
            child.id(),
            install.dir.display(),
            install.backend
        );

        self.running.insert(
            svc.id.clone(),
            RunningService {
                process: child,
                healthy: false,
                started_at: Instant::now(),
                last_health_check_at: None,
                _adapter: adapter.map(|adapter| adapter.start()),
                _library: library,
                launch_args,
            },
        );

        Ok(())
    }

    pub fn stop(&mut self, service_id: &str) -> Result<(), String> {
        if let Some(mut running) = self.running.remove(service_id) {
            log::info!("Stopping {}", service_id);
            crate::workload_job::stop_std_child(&mut running.process, Duration::from_secs(3));
            self.errors.remove(service_id);
            Ok(())
        } else {
            Err(format!("{} is not running", service_id))
        }
    }

    pub fn is_running(&self, service_id: &str) -> bool {
        self.running.contains_key(service_id)
    }

    pub fn is_building(&self, service_id: &str) -> bool {
        self.build_statuses
            .get(service_id)
            .is_some_and(|status| status.building)
    }

    pub fn any_building(&self) -> bool {
        self.build_statuses.values().any(|status| status.building)
    }

    fn storage_change_blocker(&self) -> Option<String> {
        if crate::storage_transfer::in_progress() { Some("wait for the storage transfer to finish".into()) }
        else if self.storage_change_pending { Some("restart to use the selected storage".into()) }
        else { None }
    }

    pub fn set_storage_change_pending(&mut self, pending: bool) { self.storage_change_pending = pending; }

    pub fn storage_transfer_blocker(&self) -> Option<String> {
        if self.any_building() { return Some("Wait for runtime installs to finish before changing storage.".into()); }
        if !self.native_workloads.is_empty() || !self.native_model_mutations.is_empty() || self.shared_runtime_mutations.values().any(|lease| lease.upgrade().is_some()) {
            return Some("Wait for training, native tools and model preparation to finish before changing storage.".into());
        }
        None
    }

    pub fn stop_all(&mut self) {
        let ids: Vec<String> = self.running.keys().cloned().collect();
        for id in ids {
            let _ = self.stop(&id);
        }
    }

    /// Reject Python plans queued before a profile switched to native.
    pub fn validate_build_runtime(&self, info: &BuildInfo) -> Result<(), String> {
        if info.runtime == ServiceRuntime::Python && self.is_native(&info.service_id) {
            return Err(format!("{} uses C++. Its Python environment cannot be rebuilt.", info.service_id));
        }
        if info.runtime == ServiceRuntime::Python
            && self.find_service(&info.service_id).is_some_and(|svc| self.python_retired(svc))
        {
            return Err(format!("{} sets up on C++ now: use set up runtime.", info.service_id));
        }
        Ok(())
    }

    /// Get build info needed to launch an async build
    pub fn get_build_info(&self, service_id: &str) -> Result<BuildInfo, String> {
        if let Some(reason) = self.storage_change_blocker() { return Err(reason); }
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {}", service_id))?;

        if svc.runtime == ServiceRuntime::Python && self.python_retired(svc) {
            return Err(format!(
                "{} sets up on C++ now: use set up runtime.",
                svc.display_name
            ));
        }
        if svc.runtime == ServiceRuntime::Native {
            if let Some(reason) = self.native_mutation_blocker(service_id) {
                return Err(format!(
                    "Cannot install {}'s runtime: {reason}.",
                    svc.display_name
                ));
            }
            return Ok(self.build_info_for(svc));
        }

        if svc.build_steps.is_empty() {
            return Err(format!("No build steps defined for {}", service_id));
        }

        if self
            .build_statuses
            .get(service_id)
            .map_or(false, |b| b.building)
        {
            return Err(format!("{} is already building", service_id));
        }

        Ok(self.build_info_for(svc))
    }

    /// Install the native candidate alongside a legacy Python environment,
    /// without switching the service or deleting any Python files.
    pub fn get_native_build_info(&self, service_id: &str) -> Result<BuildInfo, String> {
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {service_id}"))?;
        if svc.native.is_none() {
            return Err(format!("{service_id} has no native definition"));
        }
        if let Some(reason) = self.native_mutation_blocker(service_id) {
            return Err(format!(
                "Cannot install {}'s runtime: {reason}.",
                svc.display_name
            ));
        }
        let mut info = self.build_info_for(svc);
        info.runtime = ServiceRuntime::Native;
        info.env_dir = self.native_dir(svc);
        info.native_runtimes = self.native_runtimes.clone();
        info.service_env = self.native_env_template(svc);
        Ok(info)
    }

    fn build_info_for(&self, svc: &ServiceDef) -> BuildInfo {
        let native = svc.runtime == ServiceRuntime::Native;
        BuildInfo {
            service_id: svc.id.clone(),
            runtime_root: self.repo_root.clone(),
            work_dir: self.service_dir(svc),
            env_dir: self.env_dir(svc),
            build_steps: svc.build_steps.clone(),
            runtime: svc.runtime,
            native: svc.native.clone(),
            native_runtimes: if native {
                self.native_runtimes.clone()
            } else {
                HashMap::new()
            },
            service_env: if native {
                self.native_env_template(svc)
            } else {
                Vec::new()
            },
        }
    }

    /// Mark a build as started
    pub fn set_build_started(&mut self, service_id: &str, total_steps: usize) {
        self.build_statuses.insert(
            service_id.to_string(),
            BuildStatus {
                building: true,
                current_step: 0,
                total_steps,
                step_label: "Preparing...".to_string(),
                log: String::new(),
                error: None,
            },
        );
    }

    /// Update build progress
    pub fn set_build_step(&mut self, service_id: &str, step: usize, label: &str) {
        if let Some(status) = self.build_statuses.get_mut(service_id) {
            status.current_step = step;
            status.step_label = label.to_string();
        }
    }

    /// Append to build log
    pub fn append_build_log(&mut self, service_id: &str, line: &str) {
        if let Some(status) = self.build_statuses.get_mut(service_id) {
            status.log.push_str(line);
            status.log.push('\n');
            // Keep only last 100KB
            if status.log.len() > 100_000 {
                let start = status.log.len() - 80_000;
                let trimmed = status.log[start..].to_string();
                status.log = trimmed;
            }
        }
    }

    /// Mark build as completed
    pub fn set_build_done(&mut self, service_id: &str, error: Option<String>) {
        if let Some(status) = self.build_statuses.get_mut(service_id) {
            status.building = false;
            status.error = error;
            if status.error.is_none() {
                status.step_label = "Build complete".to_string();
                status.current_step = status.total_steps;
            }
        }
    }

    /// The C++ services whose runtime is missing or behind the manifest, one
    /// per runtime, since services sharing one install it together. A
    /// development build has no version and is left alone.
    pub fn outdated_native_runtimes(&self) -> Vec<String> {
        let mut seen = Vec::new();
        let mut outdated = Vec::new();
        for svc in &self.services {
            let Some(native) = svc.native.as_ref() else { continue };
            if !native.platforms.contains_key(native_runtime::current_platform()) { continue; }
            if svc.runtime != ServiceRuntime::Native && !self.python_retired(svc) { continue; }
            let dir = self.native_dir(svc);
            if seen.contains(&dir) { continue; }
            seen.push(dir);
            let behind = match self.native_install(svc) {
                None => true,
                Some(install) => install.version.as_ref().is_some_and(|version| version != &native.version
                            || !native_runtime::installed_packages_match(&self.native_dir(svc), native)),
            };
            if behind { outdated.push(svc.id.clone()); }
        }
        outdated
    }

    pub fn get_log(&self, service_id: &str) -> Result<String, String> {
        let svc = self
            .find_service(service_id)
            .ok_or_else(|| format!("Unknown service: {}", service_id))?;

        let is_running = self.running.contains_key(service_id);
        let is_building = self
            .build_statuses
            .get(service_id)
            .map_or(false, |b| b.building);
        let has_failed = self.errors.contains_key(service_id);

        // Priority:
        // 1. If actively building -> show build log
        // 2. If running or failed -> show runtime log (crash output is critical)
        // 3. If stopped with build log -> show build log
        // 4. Otherwise -> show runtime log file if it exists

        if is_building {
            let log = self
                .build_statuses
                .get(service_id)
                .map(|b| b.log.clone())
                .unwrap_or_default();
            return Ok(log);
        }

        let log_path = self.service_dir(svc).join(format!("{}.log", svc.id));

        // If running or just crashed, the runtime log is what the user needs
        if (is_running || has_failed) && log_path.exists() {
            let runtime_log = self.read_log_file(&log_path)?;
            if !runtime_log.is_empty() {
                return Ok(runtime_log);
            }
        }

        // Service is stopped (not failed) — prefer build log over stale runtime log
        if let Some(build_status) = self.build_statuses.get(service_id) {
            if !build_status.log.is_empty() {
                return Ok(build_status.log.clone());
            }
        }

        // Last resort: show runtime log even if stopped (e.g. no build has happened this session)
        if log_path.exists() {
            return self.read_log_file(&log_path);
        }

        Ok(String::new())
    }

    fn read_log_file(&self, log_path: &std::path::Path) -> Result<String, String> {
        let metadata =
            std::fs::metadata(log_path).map_err(|e| format!("Cannot read log: {}", e))?;
        let file_size = metadata.len();
        let max_read: u64 = 256 * 1024;

        if file_size > max_read {
            use std::io::{Read, Seek, SeekFrom};
            let mut file =
                std::fs::File::open(log_path).map_err(|e| format!("Cannot open log: {}", e))?;
            file.seek(SeekFrom::End(-(max_read as i64)))
                .map_err(|e| format!("Seek error: {}", e))?;
            let mut buf = String::new();
            file.read_to_string(&mut buf)
                .map_err(|e| format!("Read error: {}", e))?;
            let trimmed = if let Some(pos) = buf.find('\n') {
                buf[pos + 1..].to_string()
            } else {
                buf
            };
            Ok(filter_successful_health_access_logs(&trimmed))
        } else {
            let raw =
                std::fs::read_to_string(log_path).map_err(|e| format!("Cannot read log: {}", e))?;
            Ok(filter_successful_health_access_logs(&raw))
        }
    }
}

pub struct BuildInfo {
    pub service_id: String,
    pub runtime_root: PathBuf,
    pub work_dir: PathBuf,
    pub env_dir: PathBuf,
    pub build_steps: Vec<String>,
    pub runtime: ServiceRuntime,
    pub native: Option<NativeDef>,
    pub native_runtimes: HashMap<String, NativePackage>,
    /// A native service's env, resolved except for `${NATIVE_BACKEND}`, so
    /// the install check runs the executable exactly as the service will.
    pub service_env: Vec<(String, String)>,
}

impl BuildInfo {
    /// Python builds add uv bootstrap and venv creation to the manifest steps.
    pub fn total_steps(&self) -> usize {
        match self.runtime {
            ServiceRuntime::Python => self.build_steps.len() + 2,
            ServiceRuntime::Native => native_runtime::INSTALL_STEPS,
        }
    }
}

pub fn install_xformers_shim(env_dir: &PathBuf) -> Result<(), String> {
    let site_packages = env_dir.join("Lib").join("site-packages");
    let xformers_dir = site_packages.join("xformers");
    let ops_dir = xformers_dir.join("ops");

    std::fs::create_dir_all(&ops_dir)
        .map_err(|e| format!("Cannot create xformers shim dir: {}", e))?;

    std::fs::write(
        xformers_dir.join("__init__.py"),
        "__version__ = \"0.0.0+sdpa_shim\"\n",
    )
    .map_err(|e| format!("Cannot write xformers __init__.py: {}", e))?;

    std::fs::write(
        ops_dir.join("__init__.py"),
        r#"import torch
from torch.nn.functional import scaled_dot_product_attention as _sdpa

__all__ = ["memory_efficient_attention", "LowerTriangularMask", "unbind"]

class LowerTriangularMask:
    def __init__(self, *args, **kwargs): pass

def unbind(x, dim=0):
    return torch.unbind(x, dim=dim)

def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None):
    if scale is None:
        scale = 1.0 / (q.size(-1) ** 0.5)
    causal = isinstance(attn_bias, LowerTriangularMask)
    dropout_p = p if (q.requires_grad and q.is_cuda and q.dtype.is_floating_point) else 0.0
    return _sdpa(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=causal, scale=scale)
"#,
    )
    .map_err(|e| format!("Cannot write xformers ops/__init__.py: {}", e))?;

    log::info!("Installed xformers SDPA shim");
    Ok(())
}

#[cfg(test)]
mod native_start_tests {
    use super::*;

    struct Fixture { manager: ServiceManager, root: PathBuf }
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!("gary-auto-start-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
            let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
            manifest.resolve_native_bundles().unwrap();
            let fixture = Self { manager: ServiceManager::new(manifest.services, root.clone()), root };
            // Supply an inventory-only decoder record so a developer's enabled
            // decoder preference doesn't make generation readiness tests depend
            // on their actual downloaded adapter. Verification is never called.
            let source = fixture.root.join("models/sa3/squeakfix_v3.safetensors");
            let adapter = crate::sa3_loras::adapters_dir(&fixture.root).join("decoder.gguf");
            for path in [&source, &adapter] {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"inventory fixture").unwrap();
            }
            let record = fixture.root.join("sa3/native-decoder/adapter.json");
            std::fs::create_dir_all(record.parent().unwrap()).unwrap();
            std::fs::write(record, serde_json::to_vec(&serde_json::json!({
                "name":"squeakfix-v3", "sourcePath":source, "nativePath":adapter, "strength":1.0,
            })).unwrap()).unwrap();
            fixture
        }
        fn install(&self, id: &str) {
            let svc = self.manager.find_service(id).unwrap();
            let dir = self.manager.native_dir(svc);
            std::fs::create_dir_all(&dir).unwrap();
            let native = svc.native.as_ref().unwrap();
            let name = if cfg!(windows) { native.executable.as_str() } else { native.executable.strip_suffix(".exe").unwrap() };
            std::fs::write(dir.join(name), b"runtime fixture; never executed").unwrap();
            std::fs::write(dir.join("gary-native.json"), serde_json::to_vec(&serde_json::json!({
                "version": native.version, "platform": native_runtime::current_platform(),
                "backend": "vulkan", "requestedBackend": "vulkan", "fallbackReason": null, "runtimes": [],
            })).unwrap()).unwrap();
        }
        fn component(&self, id: &str, component_id: &str) {
            let (_, catalog) = crate::native_models::service_catalog(id).unwrap();
            let dir = catalog.models_dir(&self.root);
            for file in &catalog.component(component_id).unwrap().files {
                let path = dir.join(&file.filename);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let output = std::fs::File::create(&path).unwrap();
                // Presence checks need lengths only, never fake model hashes.
                // Keep these inventory-only fixtures sparse on Windows too.
                #[cfg(windows)] {
                    use std::os::windows::process::CommandExt;
                    let _ = Command::new("fsutil").creation_flags(0x0800_0000).args(["sparse", "setflag"]).arg(&path).output();
                }
                output.set_len(file.bytes).unwrap();
            }
        }
        fn tier(&self, id: &str, tier: &str) {
            for component in crate::migration::service(id).unwrap().tier_components(tier).unwrap() {
                self.component(id, &component);
            }
        }
        fn info(&self, id: &str) -> ServiceInfo {
            self.manager.get_service_info().into_iter().find(|info| info.id == id).unwrap()
        }
        fn save_selection(&mut self, id: &str, encoding: &str) {
            self.manager.activate_native(id, crate::migration::Selection {
                schema_version: 1, encoding: encoding.into(), verified_release: "fixture".into(),
                backend: "vulkan".into(), activated_at: 1, cleanup_complete: false, cleanup_errors: vec![], runtime_fingerprint: None,
            }).unwrap();
        }
    }
    impl Drop for Fixture { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.root); } }

    #[test]
    fn incomplete_darius_q4_does_not_hide_a_complete_q8_model() {
        let mut fixture = Fixture::new();
        let service = gary4local_core::service::Service::Darius.definition().clone();
        fixture.manager.services.push(service);
        fixture.component("darius", "darius-native::shared");
        assert!(fixture.info("darius").start_blocker.is_some());
        fixture.component("darius", "darius-native::base::Q8_0");
        let dir = crate::native_models::darius_catalog().models_dir(&fixture.root);
        let q4 = dir.join("magenta-realtime-3-base-Q4_K_M.gguf");
        let q8 = dir.join("magenta-realtime-3-base-Q8_0.gguf");
        std::fs::write(&q4, b"partial Q4").unwrap();
        assert_eq!(crate::native_models::darius_transformer(&fixture.root), Some(q8));
        assert!(fixture.info("darius").start_blocker.is_none());
        fixture.component("darius", "darius-native::base::Q4_K_M");
        assert_eq!(crate::native_models::darius_transformer(&fixture.root), Some(q4));
    }

    #[test]
    fn darius_starts_with_only_an_mrt2_model() {
        for id in ["darius-native::mrt2-base::Q4_K_M", "darius-native::mrt2-base::Q8_0", "darius-native::mrt2-small::Q8_0"] {
            let mut fixture = Fixture::new();
            fixture.manager.services.push(gary4local_core::service::Service::Darius.definition().clone());
            fixture.component("darius", id);
            assert!(fixture.info("darius").start_blocker.is_some(), "{id} needs the shared assets");
            fixture.component("darius", "darius-native::shared");
            assert!(fixture.info("darius").start_blocker.is_none(), "{id}");
            assert_eq!(crate::native_models::darius_transformer(&fixture.root), None);
        }
    }

    #[test]
    fn single_complete_precision_is_ready_without_persisting_or_launching() {
        for id in ["sa3", "stable-audio", "foundation", "carey", "gary", "melodyflow"] {
            let mut fixture = Fixture::new();
            fixture.install(id);
            assert!(fixture.info(id).start_blocker.is_some());
            let service = crate::migration::service(id).unwrap();
            let tier = service.tiers().last().unwrap();
            fixture.tier(id, tier);
            let info = fixture.info(id);
            assert!(info.start_blocker.is_none(), "{id}: {:?}", info.start_blocker);
            assert_eq!(info.start_activation_encoding.as_deref(), Some(*tier), "{id}");
            assert_eq!(fixture.manager.start_activation(id).unwrap().as_deref(), Some(*tier));
            assert!(fixture.manager.selection(id).is_none(), "inventory must not activate {id}");
            assert!(fixture.manager.start(id).unwrap_err().contains("activation"), "cannot bypass verification");
            assert!(!fixture.manager.is_running(id));
        }
    }

    #[test]
    fn multiple_precisions_need_a_choice_and_a_saved_choice_survives_more_downloads() {
        let mut fixture = Fixture::new();
        fixture.install("sa3");
        fixture.tier("sa3", "F16");
        fixture.tier("sa3", "Q8_0");
        assert!(fixture.manager.start_activation("sa3").unwrap_err().contains("multiple"));
        fixture.save_selection("sa3", "Q8_0");
        assert_eq!(fixture.manager.start_activation("sa3").unwrap(), None);
        assert_eq!(fixture.manager.selection("sa3").unwrap().encoding, "Q8_0");
        fixture.tier("sa3", "Q4_K_M");
        assert_eq!(fixture.manager.start_activation("sa3").unwrap(), None);
        assert_eq!(fixture.manager.selection("sa3").unwrap().encoding, "Q8_0");
    }

    #[test]
    fn remaining_single_precision_replaces_a_missing_saved_copy_only_on_start() {
        let mut fixture = Fixture::new(); fixture.install("sa3");
        fixture.save_selection("sa3", "F16"); fixture.tier("sa3", "Q4_K_M");
        assert_eq!(fixture.manager.start_activation("sa3").unwrap().as_deref(), Some("Q4_K_M"));
        assert_eq!(fixture.manager.selection("sa3").unwrap().encoding, "F16");
    }

    #[test]
    fn shared_weights_training_bases_partial_files_and_busy_jobs_cannot_enable_start() {
        let mut fixture = Fixture::new(); fixture.install("sa3");
        fixture.component("sa3", "sa3-native::medium-Q4_K_M");
        fixture.component("sa3", "sa3-native::medium-base-F16");
        assert!(fixture.manager.start_activation("sa3").is_err(), "shared components required");
        fixture.tier("sa3", "Q4_K_M");
        assert_eq!(fixture.manager.start_activation("sa3").unwrap().as_deref(), Some("Q4_K_M"), "training bases are not generation choices");
        fixture.manager.begin_native_model_mutation("sa3", "model download").unwrap();
        assert!(fixture.manager.start_activation("sa3").unwrap_err().contains("model download"));
        fixture.manager.end_native_model_mutation("sa3");
        fixture.manager.begin_native_workload("stable-audio", "fixture-tool", "shared runtime tool").unwrap();
        assert!(fixture.manager.start_activation("sa3").unwrap_err().contains("shared runtime tool"));
        fixture.manager.end_native_workload("stable-audio", "fixture-tool");
        let file = &crate::sa3_models::component("sa3-native::medium-Q4_K_M").unwrap().files[0];
        std::fs::OpenOptions::new().write(true).open(crate::sa3_models::models_dir(&fixture.root).join(&file.filename)).unwrap().set_len(file.bytes - 1).unwrap();
        assert!(fixture.manager.start_activation("sa3").is_err(), "partial file is not ready");
    }

    #[test]
    fn legacy_python_installation_is_not_automatically_migrated() {
        let fixture = Fixture::new(); fixture.install("sa3"); fixture.tier("sa3", "F16");
        let python = fixture.root.join("services/sa3/env/Scripts/python.exe");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(python, b"existing environment").unwrap();
        assert!(!fixture.info("sa3").python_retired);
        assert_eq!(fixture.manager.start_activation("sa3").unwrap(), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;

    fn exited_process() -> Child {
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("cmd.exe");
            command.args(["/c", "exit /b 0"]).creation_flags(0x08000000);
            command
        };
        #[cfg(not(windows))]
        let mut command = {
            let mut command = Command::new("sh");
            command.args(["-c", "exit 0"]);
            command
        };
        let mut child = command.spawn().unwrap();
        child.wait().unwrap();
        child
    }

    #[test]
    fn recreated_python_files_reopen_migration_without_resetting_native_selection() {
        let root = std::env::temp_dir().join(format!("gary-sa3-downgrade-{}-{}",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        crate::sa3_runtime::save(&root, &crate::sa3_runtime::Selection {
            schema_version: 1, encoding: "F16".into(), verified_release: "v0.1.3".into(),
            backend: "cuda".into(), activated_at: 123, cleanup_complete: true, cleanup_errors: vec![], runtime_fingerprint: None,
        }).unwrap();
        let selection_path = crate::sa3_runtime::selection_path(&root);
        let original = std::fs::read(&selection_path).unwrap();
        let hub = crate::storage::effective_hf_hub_cache_dir(&root);
        let complete = |manager: &ServiceManager| manager.get_service_info().into_iter().find(|s| s.id == "sa3").unwrap().migration_complete;
        let manager = ServiceManager::new(manifest.services.clone(), root.clone());
        assert!(complete(&manager));
        for legacy in [root.join("services/sa3/env"), root.join("services/sa3/.venv"),
            hub.join("models--stabilityai--stable-audio-3-medium"),
            hub.join("models--stabilityai--stable-audio-3-medium-base")] {
            std::fs::create_dir_all(&legacy).unwrap();
            assert!(!complete(&manager), "recreated {} must reopen migration", legacy.display());
            let restarted = ServiceManager::new(manifest.services.clone(), root.clone());
            assert!(!complete(&restarted));
            assert!(restarted.is_native("sa3"));
            assert!(crate::sa3_migration::preview(&root, &hub).legacy_runtime_present);
            assert_eq!(std::fs::read(&selection_path).unwrap(), original);
            std::fs::remove_dir(&legacy).unwrap();
            assert!(complete(&manager));
        }
        // Another profile and other Python services cannot reopen this migration.
        let staged = root.join(crate::sa3_migration::STAGED_TRAINING_BASE).join("model.safetensors");
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::write(&staged, b"recreated training model").unwrap();
        assert!(!complete(&manager));
        std::fs::remove_file(&staged).unwrap();
        assert!(complete(&manager), "empty cache folders must not reopen migration");
        std::fs::create_dir_all(root.join("other-profile/services/sa3/env")).unwrap();
        std::fs::create_dir_all(root.join("services/stable-audio/env")).unwrap();
        std::fs::write(root.join("services/sa3/api.py"), b"bundled source").unwrap();
        assert!(complete(&manager));
        assert_eq!(std::fs::read(&selection_path).unwrap(), original);
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    #[test]
    fn migrated_profiles_cannot_rebuild_python_even_from_queued_legacy_plans() {
        let root = std::env::temp_dir().join(format!("gary-sa3-runtime-lock-{}-{}",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let defs = manifest.services;
        let python = root.join("services/sa3/env/Scripts/python.exe");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, b"leftover legacy environment").unwrap();
        let mut manager = ServiceManager::new(defs.clone(), root.clone());
        let queued = manager.get_build_info("sa3").unwrap();
        assert_eq!(queued.runtime, ServiceRuntime::Python);
        assert!(manager.validate_build_runtime(&queued).is_ok());
        let candidate = manager.get_native_build_info("sa3").unwrap();
        assert!(manager.validate_build_runtime(&candidate).is_ok());
        manager.activate_native("sa3", crate::sa3_runtime::Selection {
            schema_version: 1, encoding: "F16".into(), verified_release: "v0.1.1".into(),
            backend: "vulkan".into(), activated_at: 1, cleanup_complete: true, cleanup_errors: vec![], runtime_fingerprint: None,
        }).unwrap();
        for selected in [&manager, &ServiceManager::new(defs.clone(), root.clone())] {
            assert!(selected.validate_build_runtime(&queued).unwrap_err().contains("Python environment cannot be rebuilt"));
            assert_eq!(selected.get_build_info("sa3").unwrap().runtime, ServiceRuntime::Native);
        }
        // A profile with no Python environment sets up on C++ only.
        let fresh = ServiceManager::new(defs.clone(), root.join("other-storage-profile"));
        assert!(fresh.get_build_info("sa3").err().unwrap().contains("C++"));
        assert!(!fresh.outdated_native_runtimes().contains(&"sa3".to_string()));
        assert!(fresh.validate_build_runtime(&queued).unwrap_err().contains("C++"));
        std::fs::write(crate::sa3_runtime::selection_path(&root), "{}").unwrap();
        let corrupted = ServiceManager::new(defs, root.clone());
        assert!(corrupted.validate_build_runtime(&queued).is_err());
        assert_eq!(std::fs::read(&python).unwrap(), b"leftover legacy environment");
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    #[test]
    fn any_service_with_a_migration_block_switches_from_its_own_selection() {
        let root = std::env::temp_dir().join(format!("gary-generic-migration-{}-{}",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let mut defs = manifest.services;
        // A service with a manifest block and no implementation yet, whose
        // selection's encoding nothing checks.
        let mut newcomer = defs.iter().find(|service| service.id == "melodyflow").unwrap().clone();
        newcomer.id = "newcomer".into();
        newcomer.native.as_mut().unwrap().models_dir = Some("newcomer".into());
        newcomer.migration = Some(serde_json::from_value::<MigrationDef>(serde_json::json!({"dataDir": "newcomer"})).unwrap());
        defs.push(newcomer);
        let info = |manager: &ServiceManager, id: &str| {
            manager.get_service_info().into_iter().find(|service| service.id == id).unwrap()
        };

        let untouched = ServiceManager::new(defs.clone(), root.clone());
        assert!(!untouched.is_native("newcomer") && !info(&untouched, "newcomer").migration_complete);

        let selection = crate::migration::Selection {
            schema_version: 1, encoding: "anything".into(), verified_release: "v0.1.0".into(),
            backend: "cuda".into(), activated_at: 1, cleanup_complete: true, cleanup_errors: vec![], runtime_fingerprint: None,
        };
        let def = serde_json::from_value::<MigrationDef>(serde_json::json!({"dataDir": "newcomer"})).unwrap();
        crate::migration::save(&root, &def, &selection, |_| Ok(())).unwrap();
        let switched = ServiceManager::new(defs.clone(), root.clone());
        assert!(switched.is_native("newcomer"));
        assert_eq!(switched.selection("newcomer").unwrap().verified_release, "v0.1.0");
        assert!(info(&switched, "newcomer").migration_complete);
        assert!(!switched.is_native("sa3"), "SA3 has its own selection, and none exists");

        std::fs::write(crate::migration::selection_path(&root, &def), "{}").unwrap();
        let unreadable = ServiceManager::new(defs, root.clone());
        assert!(unreadable.is_native("newcomer"), "an unreadable selection still means it moved");
        assert!(info(&unreadable, "newcomer").start_blocker.unwrap().contains("native selection"));
        assert!(!info(&unreadable, "sa3").start_blocker.is_some_and(|blocker| blocker.contains("native selection")));
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    #[test]
    fn sa3_model_choice_rejects_missing_weights_and_busy_runtime_without_changing_profile() {
        let root = std::env::temp_dir().join(format!("gary-sa3-tier-{}", std::process::id()));
        let selection = crate::sa3_runtime::Selection {
            schema_version: 1, encoding: "F16".into(), verified_release: "v0.1.1".into(),
            backend: "cuda".into(), activated_at: 1, cleanup_complete: true, cleanup_errors: vec![], runtime_fingerprint: None,
        };
        crate::sa3_runtime::save(&root, &selection).unwrap();
        let before = std::fs::read(crate::sa3_runtime::selection_path(&root)).unwrap();
        let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let mut manager = ServiceManager::new(manifest.services, root.clone());
        assert!(manager.select_native_model("sa3", "Q8_0").unwrap_err().contains("Download"));
        assert!(manager.select_native_model("sa3", "../../bad").is_err());
        manager.begin_native_workload("sa3", "trainer", "SA3 training").unwrap();
        assert!(manager.select_native_model("sa3", "F16").unwrap_err().contains("SA3 training"));
        assert_eq!(std::fs::read(crate::sa3_runtime::selection_path(&root)).unwrap(), before);
        assert!(manager.get_service_info().iter().find(|service| service.id == "sa3").unwrap().migration_complete);
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    #[test]
    #[ignore = "uses real downloaded GGUFs in an isolated profile; set GARY4LOCAL_SA3_TIER_SMOKE_MODELS"]
    fn real_sa3_generation_tier_choice_preserves_completed_cleanup() {
        let source = PathBuf::from(std::env::var("GARY4LOCAL_SA3_TIER_SMOKE_MODELS").unwrap());
        let root = std::env::temp_dir().join(format!("gary-sa3-real-tier-{}", std::process::id()));
        assert!(!root.exists());
        let dir = crate::sa3_models::checked_models_dir(&root).unwrap();
        for id in crate::sa3_models::preparation_ids("F16", None).unwrap() {
            for file in &crate::sa3_models::component(&id).unwrap().files {
                std::fs::hard_link(source.join(&file.filename), dir.join(&file.filename)).unwrap();
            }
        }
        crate::sa3_runtime::save(&root, &crate::sa3_runtime::Selection {
            schema_version: 1, encoding: "Q8_0".into(), verified_release: "v0.1.1".into(),
            backend: "cuda".into(), activated_at: 123, cleanup_complete: true, cleanup_errors: vec![], runtime_fingerprint: None,
        }).unwrap();
        let mut manifest: crate::manifest::Manifest = serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let defs = manifest.services;
        let mut manager = ServiceManager::new(defs.clone(), root.clone());
        let selection = manager.select_native_model("sa3", "F16").unwrap();
        assert_eq!(selection.encoding, "F16");
        assert!(selection.cleanup_complete && selection.cleanup_errors.is_empty());
        assert_eq!(selection.activated_at, 123);
        let restarted = ServiceManager::new(defs, root.clone());
        assert_eq!(restarted.selection("sa3").unwrap().encoding, "F16");
        assert!(restarted.get_service_info().iter().find(|service| service.id == "sa3").unwrap().migration_complete);
        assert!(crate::sa3_runtime::missing_models(&root, "F16").is_none());
        assert!(manager.select_native_model("sa3", "Q8_0").is_err());
        assert_eq!(crate::sa3_runtime::read(&root).unwrap().unwrap().encoding, "F16");
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
        println!("PASS real F16 model selection, restart persistence, cleanup preservation and rejection of missing Q8 weights; production profile unchanged");
    }

    #[test]
    fn native_profile_selection_survives_restart_and_corruption_never_falls_back_to_python() {
        let root = std::env::temp_dir().join(format!(
            "gary-sa3-manager-selection-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let defs = manifest.services;
        let original = root.join("services/sa3/env/Scripts/python.exe");
        std::fs::create_dir_all(original.parent().unwrap()).unwrap();
        std::fs::write(&original, b"preserved").unwrap();
        let mut manager = ServiceManager::new(defs.clone(), root.clone());
        assert!(!manager.is_native("sa3"));
        manager
            .activate_native("sa3", crate::sa3_runtime::Selection {
                schema_version: 1,
                encoding: "Q4_K_M".into(),
                verified_release: "0.1.2".into(),
                backend: "cuda".into(),
                activated_at: 1,
                cleanup_complete: false,
                cleanup_errors: vec!["locked old environment".into()],
                runtime_fingerprint: None,
            })
            .unwrap();
        assert!(manager.is_native("sa3"));
        assert!(!manager.is_native("stable-audio"));
        let restarted = ServiceManager::new(defs.clone(), root.clone());
        assert!(restarted.is_native("sa3"));
        assert!(restarted
            .get_service_info()
            .iter()
            .find(|service| service.id == "sa3")
            .unwrap()
            .start_blocker
            .as_deref()
            .unwrap()
            .contains("native models"));
        let fresh = ServiceManager::new(defs.clone(), root.join("other-profile"));
        assert!(!fresh.is_native("sa3"));
        std::fs::write(crate::sa3_runtime::selection_path(&root), "{}").unwrap();
        let mut corrupted = ServiceManager::new(defs, root.clone());
        assert!(corrupted.is_native("sa3"));
        assert!(corrupted
            .start("sa3")
            .unwrap_err()
            .contains("native selection"));
        assert_eq!(std::fs::read(&original).unwrap(), b"preserved");
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    fn shared_native_manager() -> ServiceManager {
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json"))
                .unwrap();
        manifest.resolve_native_bundles().unwrap();
        let native = manifest
            .services
            .iter()
            .find(|svc| svc.id == "sa3")
            .unwrap()
            .native
            .clone()
            .unwrap();
        for svc in &mut manifest.services {
            if ["sa3", "stable-audio", "foundation"].contains(&svc.id.as_str()) {
                svc.native = Some(native.clone());
                svc.runtime = ServiceRuntime::Native;
            }
            // These tests exercise reservation semantics, without downloading
            // or running binaries. Supply the fixture package metadata for the
            // test host too, so the fixture is independent of host packages.
            if let Some(native) = svc.native.as_mut() {
                let packages = native.platforms["windows-x64"].clone();
                native.platforms.insert(native_runtime::current_platform().into(), packages);
            }
        }
        let mut manager = ServiceManager::new(manifest.services, std::env::temp_dir().join("gary-test-runtime"));
        manager.set_native_runtimes(manifest.native_runtimes);
        manager
    }

    #[test]
    fn stable_audio_services_share_a_bundle_but_yuey_keeps_its_own_ggml() {
        let manager = shared_native_manager();
        assert_eq!(
            manager.native_dir_for("sa3"),
            manager.native_dir_for("foundation")
        );
        assert_eq!(
            manager.native_dir_for("sa3"),
            manager.native_dir_for("stable-audio")
        );
        assert_ne!(
            manager.native_dir_for("sa3"),
            manager.native_dir_for("yuey")
        );
        assert_eq!(manager.env_dir_for("sa3"), manager.native_dir_for("sa3"));
    }

    #[test]
    fn installing_one_consumer_blocks_other_installers_launches_and_tools() {
        let mut manager = shared_native_manager();
        manager.set_build_started("foundation", 5);
        assert!(manager.get_native_build_info("sa3").is_err());
        assert!(manager.get_build_info("stable-audio").is_err());
        assert!(manager.start("sa3").unwrap_err().contains("install"));
        assert!(manager
            .begin_native_workload("sa3", "trainer", "SA3 training")
            .is_err());
        assert!(manager.get_native_build_info("yuey").is_ok());
        manager.set_build_done("foundation", None);
        assert!(manager.get_native_build_info("sa3").is_ok());
    }

    #[test]
    fn native_tools_keep_the_bundle_reserved_until_their_last_job_exits() {
        let mut manager = shared_native_manager();
        manager
            .begin_native_workload("sa3", "trainer", "SA3 training")
            .unwrap();
        manager
            .begin_native_workload("foundation", "converter", "adapter conversion")
            .unwrap();
        assert!(manager.get_native_build_info("stable-audio").is_err());
        manager.end_native_workload("sa3", "trainer");
        assert!(manager.native_mutation_blocker("foundation").is_some());
        manager.end_native_workload("foundation", "converter");
        assert!(manager.native_mutation_blocker("sa3").is_none());
    }

    #[test]
    fn shared_cuda_replacement_waits_for_tools_in_another_bundle() {
        let mut manager = shared_native_manager();
        manager
            .begin_native_workload("sa3", "trainer", "SA3 training")
            .unwrap();
        // Independent bundle installation remains possible when CUDA is reused.
        assert!(manager.get_native_build_info("yuey").is_ok());
        let error = manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .unwrap_err();
        assert!(error.contains("SA3 training"), "{error}");
        manager.end_native_workload("sa3", "trainer");
        assert!(manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .is_ok());
    }

    #[test]
    fn shared_runtime_lease_blocks_new_users_and_expires_on_drop() {
        let mut manager = shared_native_manager();
        let lease = manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .unwrap();
        for service in ["sa3", "foundation", "yuey"] {
            assert!(manager.start(service).unwrap_err().contains("cudart-12.8"));
            assert!(manager
                .begin_native_workload(service, "tool", "native tool")
                .is_err());
            assert!(manager.get_native_build_info(service).is_err());
        }
        assert!(manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .is_err());
        // A native CUDA update doesn't reserve a legacy Python process.
        manager
            .services
            .iter_mut()
            .find(|svc| svc.id == "sa3")
            .unwrap()
            .runtime = ServiceRuntime::Python;
        assert!(!manager.start("sa3").unwrap_err().contains("cudart-12.8"));
        drop(lease);
        assert!(manager.get_native_build_info("yuey").is_ok());
        assert!(manager
            .begin_native_workload("sa3", "tool", "native tool")
            .is_ok());
        manager.end_native_workload("sa3", "tool");
        assert!(manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .is_ok());
    }

    #[test]
    fn a_fresh_install_sets_up_migrating_services_on_cpp_and_keeps_existing_python() {
        let root = std::env::temp_dir().join(format!("gary-fresh-native-{}-{}",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let retired = |manager: &ServiceManager| -> std::collections::HashMap<String, bool> {
            manager.get_service_info().into_iter().map(|info| (info.id, info.python_retired)).collect()
        };
        let fresh = ServiceManager::new(manifest.services.clone(), root.clone());
        let flags = retired(&fresh);
        for id in ["sa3", "stable-audio", "foundation", "carey", "gary", "melodyflow"] {
            assert!(flags[id], "{id} should set up on C++ on a fresh install");
            assert!(fresh.uses_native_tools(id), "{id} should use native training and tools before model activation");
        }
        // An existing Python environment stays usable until it migrates.
        let python = root.join("services/stable-audio/env/Scripts/python.exe");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, b"existing environment").unwrap();
        let existing = ServiceManager::new(manifest.services, root.clone());
        let flags = retired(&existing);
        assert!(!flags["stable-audio"] && flags["foundation"]);
        assert!(!existing.uses_native_tools("stable-audio"));
        assert!(!existing.outdated_native_runtimes().contains(&"stable-audio".to_string()), "bulk setup must preserve existing Python services");
        assert_eq!(existing.get_build_info("stable-audio").ok().map(|info| info.runtime), Some(ServiceRuntime::Python));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn services_sharing_a_runtime_report_one_group_and_the_rest_none() {
        let manager = shared_native_manager();
        let groups: std::collections::HashMap<_, _> = manager
            .get_service_info()
            .into_iter()
            .map(|info| (info.id, info.runtime_group))
            .collect();
        for id in ["sa3", "stable-audio", "foundation"] {
            assert_eq!(groups[id].as_deref(), Some("sa3"), "{id}");
        }
        for id in ["gary", "melodyflow"] {
            assert_eq!(groups[id].as_deref(), Some("audiocraft"), "{id}");
        }
        assert_eq!(groups["yuey"], None);
        assert_eq!(groups["carey"], None);
        assert_eq!(manager.runtime_members("foundation"), ["stable-audio", "sa3", "foundation"]);
        assert_eq!(manager.runtime_members("gary"), ["gary", "melodyflow"]);
        assert_eq!(manager.runtime_members("yuey"), ["yuey"]);
    }

    #[test]
    fn a_service_sharing_the_runtime_keeps_running_while_another_changes_its_models() {
        let mut manager = shared_native_manager();
        let running = |manager: &mut ServiceManager, id: &str| {
            let process = exited_process();
            manager.running.insert(
                id.into(),
                RunningService {
                    process,
                    healthy: false,
                    started_at: Instant::now(),
                    last_health_check_at: None,
                    _adapter: None,
                    _library: None,
                    launch_args: Vec::new(),
                },
            );
        };
        running(&mut manager, "foundation");
        // The runtime itself is in use, but jerry's models are only jerry's.
        assert!(manager.native_mutation_blocker("stable-audio").is_some());
        assert!(manager.native_model_blocker("stable-audio").is_none());
        running(&mut manager, "stable-audio");
        assert!(manager.native_model_blocker("stable-audio").unwrap().contains("stop"));
        manager.running.clear();
    }

    #[test]
    fn shared_cuda_replacement_waits_for_running_native_consumers() {
        let mut manager = shared_native_manager();
        let process = exited_process();
        // Keep a process entry until the regular health poll reaps it.
        manager.running.insert(
            "yuey".into(),
            RunningService {
                process,
                healthy: false,
                started_at: Instant::now(),
                last_health_check_at: None,
                _adapter: None,
                _library: None,
                launch_args: Vec::new(),
            },
        );
        let error = manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .unwrap_err();
        assert!(error.contains("stop"), "{error}");
        // Python processes don't load the shared native CUDA directory.
        manager
            .services
            .iter_mut()
            .find(|svc| svc.id == "yuey")
            .unwrap()
            .runtime = ServiceRuntime::Python;
        assert!(manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .is_ok());
        manager.running.clear();
    }

    #[test]
    fn yuey_launches_from_its_manifest_with_no_migration_hooks() {
        // yuey was never a Python service: no migration block, no selection,
        // no adapter. Pin the process it gets so the shared launch path for
        // migrating services cannot quietly change it.
        let root = std::env::temp_dir().join(format!(
            "gary-yuey-launch-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let manager = ServiceManager::new(manifest.services, root.clone());
        let svc = manager.find_service("yuey").unwrap();
        let native = svc.native.as_ref().unwrap();
        let native_dir = manager.native_dir(svc);
        std::fs::create_dir_all(&native_dir).unwrap();
        std::fs::write(native_dir.join(gary4local_core::runtime::executable_name(&native.executable)), b"fixture").unwrap();
        let stamp = native_runtime::NativeStamp {
            core_sha256: None,
            backend_sha256: None,
            version: "fixture".into(),
            platform: native_runtime::current_platform().into(),
            backend: "cuda".into(),
            requested_backend: "auto".into(),
            fallback_reason: None,
            runtimes: vec!["cudart-12.8".into()],
        };
        std::fs::write(native_dir.join("gary-native.json"), serde_json::to_vec(&stamp).unwrap()).unwrap();
        let install = manager.native_install(svc).unwrap();

        let launch = manager.native_launch(svc, &install, None).unwrap();
        assert_eq!(launch.program, native_dir.join(gary4local_core::runtime::executable_name("yue2-server.exe")));
        assert_eq!(launch.dir, native_dir);
        assert_eq!(launch.args, native.args, "the manifest's arguments, untouched");
        let command = launch.std_command();
        let env: HashMap<String, String> = command
            .get_envs()
            .filter_map(|(key, value)| {
                Some((key.to_string_lossy().into_owned(), value?.to_string_lossy().into_owned()))
            })
            .collect();
        assert_eq!(env["GARY_RUNTIME"], root.to_string_lossy());
        assert_eq!(env["YUE2_PORT"], "8007");
        assert_eq!(env["YUE2_DEVICE"], "cuda");
        // Several services share one GPU, so no client may keep yuey loaded.
        assert_eq!(env["YUE2_FORCE_UNLOAD"], "1");
        assert_eq!(
            PathBuf::from(&env["YUE2_MODELS_DIR"]),
            crate::storage::models_dir(&root).join("yuey")
        );
        assert!(env["PATH"].starts_with(
            &native_runtime::runtimes_root(&root).join("cudart-12.8").to_string_lossy().to_string()
        ));
        for (key, _) in crate::yuey_generation_env(Path::new("no-models")) {
            assert!(env.contains_key(key), "{key} is still passed");
        }

        assert!(crate::migration::service("yuey").is_none());
        assert!(manager.selection("yuey").is_none());
        let info = manager.get_service_info().into_iter().find(|info| info.id == "yuey").unwrap();
        assert!(!info.migration_complete);
        assert_eq!(info.start_blocker, crate::yuey_missing_models(&manager.models_dir()));
        assert!(manager.yuey_training_context().is_err(), "inference can launch without trainers");
        #[cfg(any(windows, target_os = "linux"))]
        {
            for tool in ["yue2-train-run", "yue2-ar-train", "yue2-train", "yue2-score",
                "yue2-transcribe", "yue2-semantic-tokenize", "yue2-vae-encode"] {
                std::fs::write(native_dir.join(format!("{tool}{}", std::env::consts::EXE_SUFFIX)), b"fixture").unwrap();
            }
            let models = manager.models_dir().join("yuey");
            std::fs::create_dir_all(&models).unwrap();
            for model in crate::model_manager::yuey_files("yuey::shared").unwrap()
                .into_iter().chain(crate::model_manager::yuey_files("yuey::Q4_K_M").unwrap()) {
                std::fs::write(models.join(model), b"fixture").unwrap();
            }
            let (trainer, config) = manager.yuey_training_context().unwrap();
            assert_eq!(trainer.program, install.executable("yue2-server.exe"));
            assert_eq!(config["device"], "cuda");
            assert_eq!(config["models"]["base"], models.join("yue2-3.6B-v1.0-Q4_K_M.gguf").to_str().unwrap());
            assert_eq!(config["models"]["transcriber"], models.join("sheetsage2-mert2-0.7B-v1.0-F16.gguf").to_str().unwrap());
            let saved = crate::yuey_training::write_configuration(&root, &config).unwrap();
            let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(saved).unwrap()).unwrap();
            assert_eq!(saved, config);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn acemusic_launch_adds_audio_features_when_their_assets_are_installed() {
        let root = std::env::temp_dir().join(format!(
            "gary-acemusic-audio-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let mut manager = ServiceManager::new(manifest.services, root.clone());
        let svc = manager.find_service("acemusic").unwrap();
        let ace = NativeInstall {
            dir: manager.native_dir(svc),
            backend: "cuda".into(),
            runtimes: vec![],
            version: Some("v0.1.2".into()),
            fallback_reason: None,
        };
        let models = crate::native_models::acemusic_catalog().models_dir(&root);
        let yuey_models = crate::model_manager::yuey_models_dir_in(&manager.models_dir());
        let yuey_dir = manager.native_dir_for("yuey").unwrap();
        for dir in [&models, &yuey_models, &yuey_dir] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let fixture = |path| std::fs::write(path, b"fixture").unwrap();
        let base_args = gary4local_core::runtime::acemusic_launch_args(&models, 8009);
        assert_eq!(manager.native_launch(svc, &ace, None).unwrap().args, base_args);
        let replays = |install: &NativeInstall| {
            let launch = manager.native_launch(svc, install, None).unwrap();
            launch.env.iter().any(|(key, value)| key == "ACEMUSIC_LM_CUDA_REPLAY" && value == "1")
        };
        assert!(replays(&ace));
        assert!(!replays(&NativeInstall { backend: "vulkan".into(), ..ace.clone() }));

        let tool = |name| yuey_dir.join(gary4local_core::runtime::executable_name(name));
        fixture(tool("yue2-server.exe"));
        fixture(tool("yue2-transcribe.exe"));
        let stamp = native_runtime::NativeStamp {
            core_sha256: None,
            backend_sha256: None,
            version: "fixture".into(),
            platform: native_runtime::current_platform().into(),
            backend: "cuda".into(),
            requested_backend: "cuda".into(),
            fallback_reason: None,
            runtimes: vec!["cudart-12.8".into()],
        };
        std::fs::write(yuey_dir.join("gary-native.json"), serde_json::to_vec(&stamp).unwrap()).unwrap();
        fixture(yuey_models.join("sheetsage2-mert2-0.7B-v1.0-F16.gguf"));
        let score = manager.native_launch(svc, &ace, None).unwrap();
        assert_eq!(score.args.len(), base_args.len() + 4);
        assert!(score.args.windows(2).any(|args| args[0] == "--transcriber"
            && Path::new(&args[1]) == tool("yue2-transcribe.exe")));
        assert!(!score.args.iter().any(|arg| arg == "--semantic-model"));

        fixture(tool("yue2-vae-encode.exe"));
        fixture(yuey_models.join("yue2-vae-v1.0-F16.gguf"));
        fixture(models.join("flash-tokenizer.gguf"));
        assert_eq!(manager.native_launch(svc, &ace, None).unwrap().args, score.args);
        fixture(models.join("flash-translator.gguf"));
        let both = manager.native_launch(svc, &ace, None).unwrap();
        assert!(both.args.windows(2).any(|args| args[0] == "--semantic-model"
            && Path::new(&args[1]) == models.join("flash-tokenizer.gguf")));
        assert!(both.args.windows(2).any(|args| args == ["--vae-device", "cuda"]));
        assert!(both.args.iter().any(|arg| arg == "--transcription-model"));
        let path = both.env.iter().rev().find(|(key, _)| key == "PATH").unwrap();
        assert_eq!(std::env::split_paths(&path.1).next().unwrap(), root.join("native-runtimes/cudart-12.8"));

        // A server started before the tools arrived needs a restart to use them.
        assert!(manager.yuey_has_audio_tools());
        assert!(!manager.acemusic_audio().1, "nothing is running");
        for (launch_args, stale) in [(score.args.clone(), true), (both.args.clone(), false)] {
            manager.running.insert("acemusic".into(), RunningService {
                process: exited_process(),
                healthy: false,
                started_at: Instant::now(),
                last_health_check_at: None,
                _adapter: None,
                _library: None,
                launch_args,
            });
            assert_eq!(manager.acemusic_audio().1, stale);
        }
        manager.running.clear();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn darius_is_told_where_yueys_transcriber_will_be_before_it_is_there() {
        let root = std::env::temp_dir().join(format!("gary-darius-transcriber-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut services = crate::manifest::bundled().services.clone();
        services.retain(|service| service.id == "yuey");
        services.push(gary4local_core::service::Service::Darius.definition().clone());
        let manager = ServiceManager::new(services, root.clone());
        let install = NativeInstall {
            dir: root.join("darius"),
            backend: "vulkan".into(),
            runtimes: Vec::new(),
            version: None,
            fallback_reason: None,
        };
        let launch = manager.native_launch(manager.find_service("darius").unwrap(), &install, None).unwrap();
        let env = |name: &str| launch.env.iter().rev().find(|(key, _)| key == name).map(|(_, value)| PathBuf::from(value));
        let tool = gary4local_core::runtime::executable_name("yue2-transcribe.exe");
        assert_eq!(env("MRT_TRANSCRIBER").unwrap(), manager.native_dir_for("yuey").unwrap().join(tool));
        assert_eq!(
            env("MRT_TRANSCRIPTION_MODEL").unwrap(),
            crate::model_manager::yuey_models_dir_in(&manager.models_dir()).join("sheetsage2-mert2-0.7B-v1.0-F16.gguf")
        );
        // yuey may run on CUDA while darius doesn't.
        let yuey = manager.native_service("yuey").unwrap().0;
        let path = env("PATH").map(|path| std::env::split_paths(&path).collect::<Vec<_>>()).unwrap_or_default();
        for runtime in yuey.required_runtimes(native_runtime::current_platform()) {
            assert!(path.contains(&root.join("native-runtimes").join(runtime)));
        }
    }

    #[test]
    fn each_missing_or_outdated_runtime_is_updated_once() {
        let root = std::env::temp_dir().join(format!(
            "gary-outdated-runtimes-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut manifest: crate::manifest::Manifest =
            serde_json::from_str(include_str!("../../../services/manifests/services.json")).unwrap();
        manifest.resolve_native_bundles().unwrap();
        let mut manager = ServiceManager::new(manifest.services, root.clone());
        let has_acemusic = manager.find_service("acemusic").and_then(|svc| svc.native.as_ref())
            .is_some_and(|native| native.platforms.contains_key(native_runtime::current_platform()));
        let expected = |ids: &[&str]| {
            let mut ids: Vec<String> = ids.iter().map(|id| (*id).to_owned()).collect();
            if has_acemusic { ids.push("acemusic".into()); }
            ids
        };
        // gary and terry share one runtime; fresh, unselected services also
        // install their candidate, without downloading models or activating.
        for service in manager.services.iter_mut().filter(|service| ["gary", "melodyflow"].contains(&service.id.as_str())) {
            service.runtime = ServiceRuntime::Native;
        }
        assert_eq!(manager.outdated_native_runtimes(), expected(&["gary", "stable-audio", "carey", "yuey", "darius"]));

        let svc = manager.find_service("gary").unwrap();
        let native = svc.native.clone().unwrap();
        let native_dir = manager.native_dir(svc);
        std::fs::create_dir_all(&native_dir).unwrap();
        std::fs::write(native_dir.join(gary4local_core::runtime::executable_name(&native.executable)), b"fixture").unwrap();
        let stamp = |version: &str| native_runtime::NativeStamp {
            core_sha256: None,
            backend_sha256: None,
            version: version.into(),
            platform: native_runtime::current_platform().into(),
            backend: "cuda".into(),
            requested_backend: "auto".into(),
            fallback_reason: None,
            runtimes: vec![],
        };
        std::fs::write(native_dir.join("gary-native.json"), serde_json::to_vec(&stamp(&native.version)).unwrap()).unwrap();
        assert_eq!(manager.outdated_native_runtimes(), expected(&["stable-audio", "carey", "yuey", "darius"]));
        std::fs::write(native_dir.join("gary-native.json"), serde_json::to_vec(&stamp("v0.0.1")).unwrap()).unwrap();
        assert_eq!(manager.outdated_native_runtimes(), expected(&["gary", "stable-audio", "carey", "yuey", "darius"]));
        let svc = manager.find_service("stable-audio").unwrap();
        let native = svc.native.as_ref().unwrap();
        let dir = manager.native_dir(svc);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(gary4local_core::runtime::executable_name(&native.executable)), b"fixture").unwrap();
        std::fs::write(dir.join("gary-native.json"), serde_json::to_vec(&stamp(&native.version)).unwrap()).unwrap();
        for id in ["stable-audio", "sa3", "foundation"] {
            let executable = &manager.find_service(id).unwrap().native.as_ref().unwrap().executable;
            std::fs::write(dir.join(gary4local_core::runtime::executable_name(executable)), b"fixture").unwrap();
            let info = manager.get_service_info().into_iter().find(|info| info.id == id).unwrap();
            assert!(info.native_runtime_installed, "{id} shares the installed runtime");
            assert!(!info.migration_complete && manager.selection(id).is_none());
            assert!(!manager.is_native(id), "model activation is still a separate choice");
        }
        assert_eq!(manager.outdated_native_runtimes(), expected(&["gary", "carey", "yuey", "darius"]));
        let carey = manager.services.iter_mut().find(|service| service.id == "carey").unwrap();
        carey.native.as_mut().unwrap().platforms.remove(native_runtime::current_platform());
        assert_eq!(manager.outdated_native_runtimes(), expected(&["gary", "yuey", "darius"]));
        let carey = manager.get_service_info().into_iter().find(|info| info.id == "carey").unwrap();
        assert!(carey.native_runtime_unavailable.is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn installed_vulkan_consumer_does_not_reserve_cuda() {
        let mut manager = shared_native_manager();
        let root = std::env::temp_dir().join(format!(
            "gary-shared-vulkan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        manager.repo_root = root.clone();
        let svc = manager.find_service("yuey").unwrap();
        let native_dir = manager.native_dir(svc);
        std::fs::create_dir_all(&native_dir).unwrap();
        std::fs::write(
            native_dir.join(gary4local_core::runtime::executable_name(&svc.native.as_ref().unwrap().executable)),
            b"fixture",
        )
        .unwrap();
        let stamp = native_runtime::NativeStamp {
            core_sha256: None,
            backend_sha256: None,
            version: "fixture".into(),
            platform: native_runtime::current_platform().into(),
            backend: "vulkan".into(),
            requested_backend: "vulkan".into(),
            fallback_reason: None,
            runtimes: vec![],
        };
        std::fs::write(
            native_dir.join("gary-native.json"),
            serde_json::to_vec(&stamp).unwrap(),
        )
        .unwrap();
        let _lease = manager
            .begin_shared_runtime_replacement("cudart-12.8")
            .unwrap();
        assert!(manager.get_native_build_info("yuey").is_ok());
        assert!(manager
            .begin_native_workload("yuey", "tool", "Vulkan tool")
            .is_ok());
        assert!(manager.get_native_build_info("sa3").is_err());
        crate::remove_managed_path(&root, &std::env::temp_dir().canonicalize().unwrap()).unwrap();
    }

    #[test]
    fn same_engine_version_with_new_package_hash_is_an_update() {
        let mut manager = shared_native_manager();
        let root = std::env::temp_dir().join(format!(
            "gary-preview-hash-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        manager.repo_root = root.clone();
        let svc = manager.find_service("yuey").unwrap();
        let native = svc.native.as_ref().unwrap().clone();
        let directory = manager.native_dir(svc);
        let packages = &native.platforms[native_runtime::current_platform()];
        let backend = &packages.prefer[0];
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join(gary4local_core::runtime::executable_name(
                &native.executable,
            )),
            b"fixture",
        )
        .unwrap();
        let mut stamp = native_runtime::NativeStamp {
            version: native.version.clone(),
            platform: native_runtime::current_platform().into(),
            backend: backend.clone(),
            requested_backend: backend.clone(),
            fallback_reason: None,
            runtimes: vec![],
            core_sha256: Some(packages.core.sha256.clone()),
            backend_sha256: Some(packages.backends[backend].sha256.clone()),
        };
        let write = |stamp: &native_runtime::NativeStamp| {
            std::fs::write(
                directory.join("gary-native.json"),
                serde_json::to_vec(stamp).unwrap(),
            )
            .unwrap()
        };
        write(&stamp);
        assert!(manager.native_runtime_current("yuey"));
        manager
            .services
            .iter_mut()
            .find(|s| s.id == "yuey")
            .unwrap()
            .native
            .as_mut()
            .unwrap()
            .platforms
            .get_mut(native_runtime::current_platform())
            .unwrap()
            .core
            .sha256 = "0".repeat(64);
        assert!(!manager.native_runtime_current("yuey"));
        assert!(
            manager
                .get_service_info()
                .iter()
                .find(|s| s.id == "yuey")
                .unwrap()
                .native_update_available
        );
        assert!(manager
            .outdated_native_runtimes()
            .contains(&"yuey".to_string()));
        stamp.backend_sha256 = None;
        write(&stamp);
        assert!(
            !manager.native_runtime_current("yuey"),
            "Partial provenance is not a legacy stamp"
        );
        stamp.core_sha256 = None;
        write(&stamp);
        assert!(
            manager.native_runtime_current("yuey"),
            "Preserve existing legacy installations"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unrelated_shared_runtime_does_not_block_cuda_consumers() {
        let mut manager = shared_native_manager();
        let _lease = manager
            .begin_shared_runtime_replacement("other-runtime")
            .unwrap();
        assert!(manager.get_native_build_info("yuey").is_ok());
        assert!(manager
            .begin_native_workload("sa3", "tool", "native tool")
            .is_ok());
    }

    #[test]
    fn adapter_registry_workloads_block_start_until_their_files_are_committed() {
        let mut manager = shared_native_manager();
        for job in [
            "legacy-lora-edit",
            "lora-import",
            "lora-edit",
            "checkpoint-selection",
            "lora-preparation",
            "decoder-preparation",
        ] {
            manager
                .begin_native_workload("sa3", job, "SA3 adapter update")
                .unwrap();
            for runtime in [ServiceRuntime::Native, ServiceRuntime::Python] {
                manager
                    .services
                    .iter_mut()
                    .find(|svc| svc.id == "sa3")
                    .unwrap()
                    .runtime = runtime;
                assert!(manager.start("sa3").unwrap_err().contains("adapter update"));
            }
            manager.end_native_workload("sa3", job);
            assert!(!manager.start("sa3").unwrap_err().contains("adapter update"));
        }
    }

    #[test]
    fn native_training_blocks_python_and_native_sa3_launches() {
        let mut manager = shared_native_manager();
        manager.begin_native_workload("sa3","native-training","SA3 native training").unwrap();
        assert!(manager.start("sa3").unwrap_err().contains("native training"));
        manager.services.iter_mut().find(|svc| svc.id == "sa3").unwrap().runtime=ServiceRuntime::Python;
        assert!(manager.start("sa3").unwrap_err().contains("native training"));
        manager.end_native_workload("sa3","native-training");
        assert!(!manager.start("sa3").unwrap_err().contains("native training"));
    }

    #[test]
    fn model_preparation_blocks_launches_tools_and_removal_until_released() {
        let mut manager = shared_native_manager();
        manager
            .begin_native_model_mutation("sa3", "SA3 model preparation")
            .unwrap();
        assert!(manager
            .start("sa3")
            .unwrap_err()
            .contains("model preparation"));
        assert!(manager
            .begin_native_workload("sa3", "trainer", "training")
            .is_err());
        assert!(manager
            .begin_native_model_mutation("sa3", "second download")
            .is_err());
        assert!(manager
            .native_mutation_blocker("sa3")
            .unwrap()
            .contains("model preparation"));
        assert!(manager.native_mutation_blocker("yuey").is_none());
        manager.end_native_model_mutation("sa3");
        assert!(manager.native_mutation_blocker("sa3").is_none());
        manager
            .begin_native_workload("sa3", "trainer", "training")
            .unwrap();
        assert!(manager
            .begin_native_model_mutation("sa3", "SA3 models")
            .is_err());
    }

    #[test]
    fn preparing_native_models_leaves_the_python_start_available() {
        let mut manager = shared_native_manager();
        let root = std::env::temp_dir().join(format!("gary-legacy-python-models-{}", std::process::id()));
        manager.repo_root = root.clone();
        let python = root.join("services/sa3/env/Scripts/python.exe");
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, b"existing Python install").unwrap();
        manager
            .services
            .iter_mut()
            .find(|svc| svc.id == "sa3")
            .unwrap()
            .runtime = ServiceRuntime::Python;
        manager
            .begin_native_model_mutation("sa3", "SA3 model preparation")
            .unwrap();
        assert!(manager
            .get_service_info()
            .iter()
            .find(|svc| svc.id == "sa3")
            .unwrap()
            .start_blocker
            .is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn preparing_native_does_not_replace_the_python_environment_path() {
        let mut manager = shared_native_manager();
        manager
            .services
            .iter_mut()
            .find(|svc| svc.id == "sa3")
            .unwrap()
            .runtime = ServiceRuntime::Python;
        let python = manager.env_dir_for("sa3").unwrap();
        let candidate = manager.get_native_build_info("sa3").unwrap();
        assert_eq!(python, manager.repo_root.join("services/sa3/env"));
        assert_eq!(
            candidate.env_dir,
            manager.repo_root.join("services/sa3/native")
        );
        assert_eq!(candidate.runtime, ServiceRuntime::Native);
        assert_eq!(manager.env_dir_for("sa3").unwrap(), python);
        assert!(candidate
            .service_env
            .iter()
            .any(|(key, value)| key == "SA3_PORT" && value == "18006"));
    }

    fn health(interval_seconds: u64, startup_grace_seconds: u64) -> HealthCheck {
        HealthCheck {
            endpoint: "/health".to_string(),
            interval_seconds,
            timeout_seconds: 5,
            startup_grace_seconds,
        }
    }

    #[test]
    fn unhealthy_services_poll_quickly_during_startup_grace() {
        let health = health(15, 120);

        assert_eq!(
            health_check_interval(&health, false, Duration::from_secs(20)),
            Duration::from_secs(1)
        );
    }

    #[test]
    fn healthy_services_use_manifest_interval() {
        let health = health(15, 120);

        assert_eq!(
            health_check_interval(&health, true, Duration::from_secs(20)),
            Duration::from_secs(15)
        );
    }

    #[test]
    fn unhealthy_services_after_grace_still_retry_without_long_delays() {
        let health = health(15, 120);

        assert_eq!(
            health_check_interval(&health, false, Duration::from_secs(121)),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn successful_health_access_logs_are_filtered() {
        let raw = concat!(
            "loading model\n",
            "127.0.0.1 - - [01/Jul/2026 12:00:00] \"GET /health HTTP/1.1\" 200 -\n",
            "INFO:     127.0.0.1:54000 - \"GET /health HTTP/1.1\" 200 OK\n",
            "model ready\n",
        );

        assert_eq!(
            filter_successful_health_access_logs(raw),
            "loading model\nmodel ready\n"
        );
    }

    #[test]
    fn failed_health_access_logs_are_kept() {
        let raw = "127.0.0.1 - - [01/Jul/2026] \"GET /health HTTP/1.1\" 503 -\n";

        assert_eq!(filter_successful_health_access_logs(raw), raw);
    }
}
