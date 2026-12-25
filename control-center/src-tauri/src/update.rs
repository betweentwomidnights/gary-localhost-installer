use semver::Version;
use serde::{Deserialize, Serialize};
#[cfg(any(target_os = "macos", test))]
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri_plugin_updater::UpdaterExt;

const UPDATE_FEEDS_BASE: &str = "https://betweentwomidnights.github.io/gary-localhost-installer/updates/gary4local";

/// The feed channel this build follows: `stable` unless the build sets
/// GARY4LOCAL_UPDATE_CHANNEL=preview. Preview is a channel of the same app,
/// never a separate one.
const UPDATE_CHANNEL: &str = match option_env!("GARY4LOCAL_UPDATE_CHANNEL") {
    Some(channel) => channel,
    None => "stable",
};

/// The feed folder for this platform. Windows uses the product folder itself;
/// each Linux architecture has its own beside it, since a feed carries one version
/// and the phase-1 feed one download.
const PLATFORM_FEED_DIR: &str = if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    "/linux-aarch64"
} else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    "/macos-aarch64"
} else if cfg!(target_os = "macos") {
    "/macos-x86_64"
} else if cfg!(target_os = "linux") {
    "/linux-x86_64"
} else {
    ""
};

fn default_feed_url(file_stem: &str) -> String {
    let channel = if UPDATE_CHANNEL == "preview" { "preview" } else { "stable" };
    format!("{UPDATE_FEEDS_BASE}{PLATFORM_FEED_DIR}/{file_stem}{channel}.json")
}

pub const DEFAULT_NATIVE_UPDATER_PUBKEY: &str =
    "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IEQwQzIzMzA0NTlCQTQ1RkYKUldUL1JicFpCRFBDMEdLaDlQdkJYMmpLZ09FMHNwMjVVZlYrYVNCL0Z5Rmg5Y2JqOXp4am5xWlMK";

pub fn app_updater_enabled() -> bool {
    option_env!("VITE_ENABLE_APP_UPDATER").unwrap_or("1") != "0"
}

#[derive(Default)]
pub struct PendingNativeUpdate(pub std::sync::Mutex<Option<tauri_plugin_updater::Update>>);

struct NativeUpdaterConfig {
    endpoint: String,
    pubkey: String,
}

fn default_channel() -> String {
    "stable".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpdateManifest {
    #[serde(default = "default_channel")]
    pub channel: String,
    pub latest_version: String,
    #[serde(default)]
    pub download_url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppUpdateCheck {
    pub current_version: String,
    pub manifest_url: String,
    pub checked_at_epoch_ms: u64,
    pub channel: String,
    pub latest_version: String,
    pub update_available: bool,
    pub should_prompt: bool,
    pub in_app_install_available: bool,
    pub download_url: Option<String>,
    pub sha256: Option<String>,
    pub published_at: Option<String>,
    pub notes: Vec<String>,
}

fn configured_runtime_value(runtime_env: &str, default_value: &str) -> Option<String> {
    std::env::var(runtime_env)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .or_else(|| {
            let trimmed = default_value.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        })
}

fn native_updater_config() -> Option<NativeUpdaterConfig> {
    let endpoint = configured_runtime_value(
        "GARY4LOCAL_NATIVE_UPDATER_ENDPOINT",
        &default_feed_url("native-"),
    )?;
    let pubkey = configured_runtime_value(
        "GARY4LOCAL_NATIVE_UPDATER_PUBKEY",
        DEFAULT_NATIVE_UPDATER_PUBKEY,
    )?;

    Some(NativeUpdaterConfig { endpoint, pubkey })
}

fn manifest_url() -> String {
    let default_url = default_feed_url("");
    configured_runtime_value("GARY4LOCAL_UPDATE_MANIFEST_URL", &default_url).unwrap_or(default_url)
}

fn parse_version(value: &str) -> Result<Version, String> {
    let normalized = value.trim().trim_start_matches('v');
    Version::parse(normalized).map_err(|error| format!("Invalid version '{}': {}", value, error))
}

fn versions_match(a: &str, b: &str) -> bool {
    match (parse_version(a), parse_version(b)) {
        (Ok(left), Ok(right)) => left == right,
        _ => a.trim().trim_start_matches('v') == b.trim().trim_start_matches('v'),
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn clear_pending_native_update(pending_update: &PendingNativeUpdate) {
    *pending_update.0.lock().unwrap() = None;
}

pub async fn check_native_update<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    pending_update: &PendingNativeUpdate,
    target_version: &str,
) -> Result<bool, String> {
    let Some(config) = native_updater_config() else {
        clear_pending_native_update(pending_update);
        return Ok(false);
    };

    let endpoint = reqwest::Url::parse(&config.endpoint)
        .map_err(|error| format!("Invalid native updater endpoint: {}", error))?;

    let update = app
        .updater_builder()
        .endpoints(vec![endpoint])
        .map_err(|error| format!("Invalid native updater endpoint config: {}", error))?
        .pubkey(config.pubkey)
        .timeout(Duration::from_secs(6))
        .build()
        .map_err(|error| format!("Failed to build native updater: {}", error))?
        .check()
        .await
        .map_err(|error| format!("Native updater check failed: {}", error))?;

    let matches_target = update
        .as_ref()
        .map(|item| versions_match(&item.version, target_version))
        .unwrap_or(false);

    if matches_target {
        *pending_update.0.lock().unwrap() = update;
        Ok(true)
    } else {
        clear_pending_native_update(pending_update);
        Ok(false)
    }
}

const READ_ONLY_LOCATION_MESSAGE: &str = "gary4local can't update itself while it's running from the disk image or another read-only place. quit gary4local, drag it from the disk image into Applications, eject the disk image, and open it from Applications. then update again.";

/// Whether a Mac app at this path can't be replaced where it is. The updater
/// swaps the `.app` in place, which a mounted disk image or an App Translocation
/// copy never allows. External drives also mount under /Volumes, so a path there
/// only counts when its mount is read-only.
#[cfg(any(target_os = "macos", test))]
fn runs_from_read_only_location(executable: &Path, mount_is_read_only: bool) -> bool {
    let translocated = executable
        .components()
        .any(|part| part.as_os_str() == "AppTranslocation");
    translocated || (mount_is_read_only && executable.starts_with("/Volumes"))
}

#[cfg(target_os = "macos")]
fn mount_is_read_only(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;

    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated, and `stats` is only read once statvfs has
    // reported success and so filled it in.
    unsafe {
        libc::statvfs(path.as_ptr(), stats.as_mut_ptr()) == 0
            && stats.assume_init().f_flag & libc::ST_RDONLY != 0
    }
}

/// Fails with the explanation if this Mac app can't be replaced where it runs. An
/// unknown location passes, so the updater still gets to try.
#[cfg(target_os = "macos")]
fn ensure_updatable_location() -> Result<(), String> {
    match std::env::current_exe() {
        Ok(path) if runs_from_read_only_location(&path, mount_is_read_only(&path)) => {
            log::warn!("In-app update refused: {} is read-only", path.display());
            Err(READ_ONLY_LOCATION_MESSAGE.to_string())
        }
        _ => Ok(()),
    }
}

fn is_read_only_filesystem_error(error: &tauri_plugin_updater::Error) -> bool {
    matches!(
        error,
        tauri_plugin_updater::Error::Io(error)
            if error.kind() == std::io::ErrorKind::ReadOnlyFilesystem
    )
}

pub async fn install_native_update<R: tauri::Runtime>(
    _app: &tauri::AppHandle<R>,
    pending_update: &PendingNativeUpdate,
) -> Result<(), String> {
    // Before the pending update is taken, so the user can still retry it.
    #[cfg(target_os = "macos")]
    ensure_updatable_location()?;

    let update = pending_update
        .0
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| "No pending in-app update is available".to_string())?;

    if let Err(error) = update.download_and_install(|_, _| {}, || {}).await {
        if cfg!(target_os = "macos") && is_read_only_filesystem_error(&error) {
            log::warn!("In-app update failed: {}", error);
            *pending_update.0.lock().unwrap() = Some(update);
            return Err(READ_ONLY_LOCATION_MESSAGE.to_string());
        }
        return Err(format!("Failed to install update: {}", error));
    }

    #[cfg(not(target_os = "windows"))]
    _app.restart();

    Ok(())
}

pub async fn check_for_update(
    current_version: &str,
    skipped_version: Option<&str>,
    include_skipped: bool,
) -> Result<AppUpdateCheck, String> {
    let manifest_url = manifest_url();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()
        .map_err(|error| format!("Failed to build update client: {}", error))?;

    let response = client
        .get(&manifest_url)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(
            reqwest::header::USER_AGENT,
            format!("gary4local/{}", current_version),
        )
        .send()
        .await
        .map_err(|error| format!("Update check failed: {}", error))?;

    if !response.status().is_success() {
        return Err(format!(
            "Update manifest returned HTTP {}",
            response.status()
        ));
    }

    let manifest: UpdateManifest = response
        .json()
        .await
        .map_err(|error| format!("Invalid update manifest JSON: {}", error))?;

    let current = parse_version(current_version)?;
    let latest = parse_version(&manifest.latest_version)?;
    let update_available = latest > current;

    if update_available
        && manifest
            .download_url
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        return Err("Update manifest is missing download_url for a newer release".to_string());
    }

    let should_prompt = update_available
        && (include_skipped
            || skipped_version
                .map(str::trim)
                .filter(|value| !value.is_empty())
                != Some(manifest.latest_version.trim()));

    Ok(AppUpdateCheck {
        current_version: current_version.to_string(),
        manifest_url,
        checked_at_epoch_ms: now_epoch_ms(),
        channel: manifest.channel,
        latest_version: manifest.latest_version,
        update_available,
        should_prompt,
        in_app_install_available: false,
        download_url: manifest.download_url,
        sha256: manifest.sha256,
        published_at: manifest.published_at,
        notes: manifest.notes,
    })
}

#[cfg(test)]
mod tests {
    use super::{is_read_only_filesystem_error, runs_from_read_only_location};
    use std::io::{Error, ErrorKind};
    use std::path::Path;

    const TRANSLOCATED: &str = "/private/var/folders/ab/cd/T/AppTranslocation/0A1B2C3D/d/gary4local.app/Contents/MacOS/gary4local";

    #[test]
    fn disk_images_and_translocated_copies_cannot_update() {
        let disk_image = Path::new("/Volumes/gary4local/gary4local.app/Contents/MacOS/gary4local");
        assert!(runs_from_read_only_location(disk_image, true));
        // The translocated path is enough, even if the mount couldn't be checked.
        assert!(runs_from_read_only_location(Path::new(TRANSLOCATED), true));
        assert!(runs_from_read_only_location(Path::new(TRANSLOCATED), false));
    }

    #[test]
    fn writable_locations_can_update() {
        for path in [
            "/Applications/gary4local.app/Contents/MacOS/gary4local",
            "/Users/me/Applications/gary4local.app/Contents/MacOS/gary4local",
            "/Volumes/External SSD/gary4local.app/Contents/MacOS/gary4local",
            "/Users/me/AppTranslocation notes/gary4local.app/Contents/MacOS/gary4local",
        ] {
            assert!(!runs_from_read_only_location(Path::new(path), false), "{path}");
        }
        // Only a whole /Volumes component counts.
        let lookalike = Path::new("/VolumesBackup/gary4local.app/Contents/MacOS/gary4local");
        assert!(!runs_from_read_only_location(lookalike, true));
    }

    #[test]
    fn only_a_read_only_filesystem_error_gets_the_explanation() {
        let updater_error = |kind| tauri_plugin_updater::Error::Io(Error::from(kind));
        assert!(is_read_only_filesystem_error(&updater_error(ErrorKind::ReadOnlyFilesystem)));
        assert!(!is_read_only_filesystem_error(&updater_error(ErrorKind::PermissionDenied)));
        assert!(!is_read_only_filesystem_error(&tauri_plugin_updater::Error::ReleaseNotFound));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mount_check_reads_the_real_mount() {
        // The sealed system volume is read-only; the temp folder is on the data volume.
        assert!(super::mount_is_read_only(Path::new("/System/Library/CoreServices")));
        assert!(!super::mount_is_read_only(&std::env::temp_dir()));
        assert!(!super::mount_is_read_only(Path::new("/no/such/path")));
    }

    #[test]
    fn default_feeds_follow_this_platform_and_channel() {
        let base = "https://betweentwomidnights.github.io/gary-localhost-installer/updates/gary4local";
        let channel = if super::UPDATE_CHANNEL == "preview" { "preview" } else { "stable" };
        let folder = if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            "/linux-aarch64"
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            "/macos-aarch64"
        } else if cfg!(target_os = "macos") {
            "/macos-x86_64"
        } else if cfg!(target_os = "linux") {
            "/linux-x86_64"
        } else {
            ""
        };
        assert_eq!(super::default_feed_url(""), format!("{base}{folder}/{channel}.json"));
        assert_eq!(super::default_feed_url("native-"), format!("{base}{folder}/native-{channel}.json"));
        // The Linux CI build sets the preview channel; its feeds sit in its arch folder.
        if option_env!("GARY4LOCAL_UPDATE_CHANNEL") == Some("preview") {
            assert!(super::default_feed_url("native-").ends_with("/native-preview.json"));
        }
        if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            assert!(super::default_feed_url("").contains("/gary4local/linux-aarch64/"));
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert!(super::default_feed_url("").contains("/gary4local/linux-x86_64/"));
        }
        // A stable Windows build keeps the URLs every released version has used.
        if cfg!(windows) && channel == "stable" {
            assert_eq!(super::default_feed_url("native-"), format!("{base}/native-stable.json"));
            assert_eq!(super::default_feed_url(""), format!("{base}/stable.json"));
        }
    }
}
