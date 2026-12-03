//! The LoRA registry: a signed, static index of adapters anyone can install
//! (published by betweentwomidnights/gary-lora-registry).
//!
//! Nothing here trusts the host. The index is used only once its minisign
//! signature checks out against the key built into the app, and its
//! `sequence` may never go backwards, so an old index cannot be replayed to
//! undo a takedown. Each adapter is downloaded with a byte cap and kept only
//! if its SHA-256 matches the signed entry. Installing then goes through the
//! same native import as a file the user picked.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

const DEFAULT_URL: &str = "https://loras.thecollabagepatch.com/v1/";
/// The registry's minisign public key (the base64 line of `registry.pub`),
/// key id C423989770B39182. Its secret half signs every index.
const PUBLIC_KEY: Option<&str> = Some("RWSCkbNwl5gjxFevpQ4pI9ULtbZ1pKl9GbGUOeDfNpwbBDdt5vx8xaGL");
pub const FAMILY: &str = "sa3-medium";
const SCHEMA: u64 = 1;
const MAX_INDEX_BYTES: u64 = 4 << 20;
const MAX_SIGNATURE_BYTES: u64 = 4 << 10;
const MAX_ADAPTER_BYTES: u64 = 512 << 20;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct FileRef {
    pub path: String,
    pub sha256: String,
    pub size: u64,
}

/// A credit shown on an entry, such as an artist the LoRA learned from.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Link {
    pub label: String,
    pub url: String,
}

/// Adapter formats the registry serves: safetensors (converted on install)
/// and sa3.cpp's own GGUF (installed as is).
const FORMATS: [&str; 2] = ["safetensors", "gguf"];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct Entry {
    pub id: String,
    pub model_family: String,
    pub source: String,
    pub version: u64,
    pub display_name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub trigger_word: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub dice: BTreeMap<String, Vec<String>>,
    pub recommended_strength: f64,
    #[serde(default)]
    pub links: Vec<Link>,
    pub file: FileRef,
    pub updated_at: String,
}

impl Entry {
    /// The adapter's format, from its blob path `blobs/<sha256>.<format>`.
    /// `parse` drops entries whose path has any other shape.
    fn format(&self) -> Option<&'static str> {
        let name = self.file.path.strip_prefix("blobs/")?.strip_prefix(self.file.sha256.as_str())?;
        FORMATS.into_iter().find(|format| name.strip_prefix('.') == Some(format))
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct Removed {
    pub id: String,
    pub model_family: String,
    pub sha256: String,
    pub removed_at: String,
    pub reason: String,
}

#[derive(Debug, Default, Deserialize)]
struct Contact {
    takedown: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Index {
    schema: u64,
    sequence: u64,
    generated_at: String,
    #[serde(default)]
    contact: Contact,
    entries: Vec<Entry>,
    #[serde(default)]
    removed: Vec<Removed>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Catalog {
    pub entries: Vec<Entry>,
    pub removed: Vec<Removed>,
    /// Where takedown requests go: an https URL or a mailto: address.
    pub takedown: Option<String>,
    pub sequence: u64,
    pub generated_at: String,
}

/// Where an installed LoRA came from. Written beside its download as
/// `<sha256>.json`, so it can never disagree with the file it describes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Provenance {
    pub id: String,
    pub model_family: String,
    pub version: u64,
    pub sha256: String,
    pub display_name: String,
}

/// A LoRA in the user's list that was installed from the registry.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Installed {
    pub name: String,
    #[serde(flatten)]
    pub provenance: Provenance,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SeenState {
    key_id: String,
    sequence: u64,
}

pub struct Source {
    pub base: String,
    key: minisign_verify::PublicKey,
    key_id: String,
}

fn is_local_host(url: &reqwest::Url) -> bool {
    matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
}

/// The registry to use: the built-in one, or, for testing, one named by
/// `GARY_LORA_REGISTRY_URL`. A different signing key is accepted only in
/// debug builds, so a release only ever trusts the published registry.
pub fn source() -> Result<Source, String> {
    let override_key = cfg!(debug_assertions)
        .then(|| std::env::var("GARY_LORA_REGISTRY_PUBKEY").ok())
        .flatten();
    let key_text = override_key
        .as_deref()
        .or(PUBLIC_KEY)
        .ok_or("The LoRA registry isn't open yet.")?;
    let key = minisign_verify::PublicKey::from_base64(key_text.trim())
        .map_err(|error| format!("The registry key is invalid: {error}"))?;
    let key_id = key_id(key_text.trim())?;
    let base = std::env::var("GARY_LORA_REGISTRY_URL").unwrap_or_else(|_| DEFAULT_URL.into());
    let base = if base.ends_with('/') { base } else { format!("{base}/") };
    let url = reqwest::Url::parse(&base).map_err(|error| format!("Invalid registry URL: {error}"))?;
    if url.scheme() != "https" && !(url.scheme() == "http" && is_local_host(&url)) {
        return Err("The registry must be served over HTTPS.".into());
    }
    Ok(Source { base, key, key_id })
}

/// The key id, as minisign prints it: bytes 2..10 of the public key, reversed.
fn key_id(base64_key: &str) -> Result<String, String> {
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(base64_key)
        .map_err(|error| format!("The registry key is invalid: {error}"))?;
    if bytes.len() != 42 {
        return Err("The registry key is invalid.".into());
    }
    Ok(bytes[2..10].iter().rev().map(|byte| format!("{byte:02X}")).collect())
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(concat!("gary4local/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|error| format!("Cannot create an HTTP client: {error}"))
}

fn friendly(error: reqwest::Error) -> String {
    if error.is_connect() || error.is_timeout() {
        "Can't reach the LoRA registry. Check your connection and try again.".into()
    } else {
        format!("The LoRA registry request failed: {error}")
    }
}

async fn fetch_bytes(client: &reqwest::Client, url: &str, max: u64) -> Result<Vec<u8>, String> {
    let mut response = client
        .get(url)
        .header(reqwest::header::CACHE_CONTROL, "no-cache")
        .send()
        .await
        .map_err(friendly)?;
    if !response.status().is_success() {
        return Err(format!("The LoRA registry answered HTTP {}.", response.status()));
    }
    if response.content_length().is_some_and(|length| length > max) {
        return Err("The LoRA registry sent more data than expected.".into());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(friendly)? {
        if body.len() as u64 + chunk.len() as u64 > max {
            return Err("The LoRA registry sent more data than expected.".into());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// The publisher's rule for links: https (or mailto, where allowed) with a
/// dotted host, and none of the characters an OS opener could read specially.
pub fn safe_link(url: &str, allow_mailto: bool) -> bool {
    let plain = |text: &str| {
        !text.is_empty()
            && text.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || b"._~/@:+=?#-".contains(&byte)
            })
    };
    let dotted = |host: &str| {
        host.split('.').count() >= 2
            && host.split('.').all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
    };
    if url.len() > 300 {
        return false;
    }
    if let Some(rest) = url.strip_prefix("https://") {
        let host = rest.split('/').next().unwrap_or_default();
        return dotted(host) && plain(rest);
    }
    match url.strip_prefix("mailto:").and_then(|address| address.split_once('@')) {
        Some((user, host)) if allow_mailto => {
            plain(user) && !user.contains(['/', '?', '#', ':', '=']) && dotted(host)
        }
        _ => false,
    }
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Parse a verified index body, keep this app's model family, and drop any
/// entry the app could not install safely. The publisher already enforces
/// all of this; checking again keeps a publisher bug from reaching disk.
fn parse(body: &[u8]) -> Result<(u64, String, Vec<Entry>, Vec<Removed>, Option<String>), String> {
    let index: Index = serde_json::from_slice(body)
        .map_err(|error| format!("The registry index is not valid: {error}"))?;
    if index.schema != SCHEMA {
        return Err("This registry needs a newer gary4local. Update the app to browse it.".into());
    }
    let entries = index
        .entries
        .into_iter()
        .filter(|entry| entry.model_family == FAMILY)
        .map(|mut entry| {
            entry.links.retain(|link| safe_link(&link.url, false) && !link.label.trim().is_empty());
            entry.links.truncate(4);
            entry
        })
        .filter(|entry| {
            crate::sanitize_lora_name(&entry.id).as_deref() == Some(entry.id.as_str())
                && !["none", "default", "defaults"].contains(&entry.id.as_str())
                && entry.id.len() <= 48
                && is_sha256(&entry.file.sha256)
                && entry.format().is_some()
                && (1..=MAX_ADAPTER_BYTES).contains(&entry.file.size)
                && entry.recommended_strength.is_finite()
                && (-4.0..=4.0).contains(&entry.recommended_strength)
        })
        .collect();
    let removed = index
        .removed
        .into_iter()
        .filter(|removed| removed.model_family == FAMILY)
        .collect();
    let takedown = index.contact.takedown.filter(|url| safe_link(url, true));
    Ok((index.sequence, index.generated_at, entries, removed, takedown))
}

fn registry_dir(root: &Path) -> Result<PathBuf, String> {
    crate::sa3_training::checked_folder(root, &["sa3", "registry"])
}

/// Refuse an index older than one this app has already accepted from the
/// same key, then remember the newest.
fn check_sequence(root: &Path, key_id: &str, sequence: u64) -> Result<(), String> {
    let path = registry_dir(root)?.join("seen.json");
    let seen: SeenState = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    if seen.key_id == key_id && sequence < seen.sequence {
        return Err(format!(
            "The registry sent an older index (#{sequence}) than this app has already seen (#{}). Try again later.",
            seen.sequence
        ));
    }
    if seen.key_id != key_id || sequence > seen.sequence {
        let state = SeenState { key_id: key_id.into(), sequence };
        gary4local_core::sa3_prompts::save_with_policy(&path, &state, true)?;
    }
    Ok(())
}

/// Verify an index body and its signature, then apply the rollback check.
pub fn verify(root: &Path, source: &Source, body: &[u8], signature: &[u8]) -> Result<Catalog, String> {
    let signature = std::str::from_utf8(signature)
        .ok()
        .and_then(|text| minisign_verify::Signature::decode(text).ok())
        .ok_or("The registry index signature is unreadable.")?;
    source
        .key
        .verify(body, &signature, false)
        .map_err(|_| "The registry index failed its signature check, so it was ignored.")?;
    let (sequence, generated_at, entries, removed, takedown) = parse(body)?;
    check_sequence(root, &source.key_id, sequence)?;
    Ok(Catalog { entries, removed, takedown, sequence, generated_at })
}

pub async fn fetch(root: &Path) -> Result<Catalog, String> {
    let source = source()?;
    let client = client()?;
    let body = fetch_bytes(&client, &format!("{}index.json", source.base), MAX_INDEX_BYTES).await?;
    let signature = fetch_bytes(
        &client,
        &format!("{}index.json.minisig", source.base),
        MAX_SIGNATURE_BYTES,
    )
    .await?;
    let root = root.to_path_buf();
    tokio::task::spawn_blocking(move || verify(&root, &source, &body, &signature))
        .await
        .map_err(|error| error.to_string())?
}

/// Download one entry's adapter into the registry folder and return its
/// path. Nothing is kept unless it is exactly the signed size and hash.
pub async fn download(
    root: &Path,
    entry: &Entry,
    on_progress: &mut (dyn FnMut(u64, u64) + Send),
) -> Result<PathBuf, String> {
    let source = source()?;
    let dir = registry_dir(root)?;
    let format = entry.format().ok_or("This registry entry has an unknown file type.")?;
    let dest = dir.join(format!("{}.{format}", entry.file.sha256));
    let expected = entry.file.size;
    if dest.is_file() && crate::native_runtime::sha256_file(&dest).await? == entry.file.sha256 {
        on_progress(expected, expected);
        return Ok(dest);
    }
    let stage = dir.join(format!(
        ".{}-{}.partial",
        entry.file.sha256,
        std::process::id()
    ));
    let result = async {
        let client = client()?;
        let mut response = client
            .get(format!("{}{}", source.base, entry.file.path))
            .send()
            .await
            .map_err(friendly)?;
        if !response.status().is_success() {
            return Err(format!("Downloading {} failed: HTTP {}", entry.display_name, response.status()));
        }
        let mut file = tokio::io::BufWriter::new(
            tokio::fs::File::create(&stage)
                .await
                .map_err(|error| format!("Cannot save the download: {error}"))?,
        );
        let mut hasher = Sha256::new();
        let mut received = 0u64;
        on_progress(0, expected);
        while let Some(chunk) = response.chunk().await.map_err(friendly)? {
            received += chunk.len() as u64;
            if received > expected {
                return Err(format!("{} is larger than the registry says; the download was discarded.", entry.display_name));
            }
            hasher.update(&chunk);
            file.write_all(&chunk)
                .await
                .map_err(|error| format!("Cannot save the download: {error}"))?;
            on_progress(received, expected);
        }
        file.flush().await.map_err(|error| format!("Cannot save the download: {error}"))?;
        drop(file);
        if received != expected || format!("{:x}", hasher.finalize()) != entry.file.sha256 {
            return Err(format!(
                "{} didn't match the registry's checksum; the download was discarded.",
                entry.display_name
            ));
        }
        tokio::fs::rename(&stage, &dest)
            .await
            .map_err(|error| format!("Cannot save the download: {error}"))
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&stage).await;
    }
    result.map(|()| dest)
}

/// Open a registry link (a credit, or the takedown contact) in the user's
/// browser or mail app. The OS URL handler gets it directly, never a shell.
pub fn open_link(url: &str) -> Result<(), String> {
    let base = url.split_once('?').map_or(url, |(base, _)| base);
    let query_ok = url.split_once('?').is_none_or(|(_, query)| {
        url.starts_with("mailto:")
            && query.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"%=&._-".contains(&byte))
    });
    if !(safe_link(base, true) && query_ok) {
        return Err("That link can't be opened.".into());
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide = |text: &str| -> Vec<u16> {
            std::ffi::OsStr::new(text).encode_wide().chain(Some(0)).collect()
        };
        let (verb, target) = (wide("open"), wide(url));
        // SW_SHOWNORMAL. ShellExecute returns a value above 32 on success.
        let result = unsafe {
            windows_sys::Win32::UI::Shell::ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1,
            )
        };
        if result as isize <= 32 {
            return Err("Couldn't open the link.".into());
        }
    }
    #[cfg(target_os = "macos")]
    std::process::Command::new("open")
        .arg(url)
        .spawn()
        .map_err(|error| format!("Couldn't open the link: {error}"))?;
    #[cfg(target_os = "linux")]
    std::process::Command::new("xdg-open")
        .arg(url)
        .spawn()
        .map_err(|error| format!("Couldn't open the link: {error}"))?;
    Ok(())
}

/// Record where a download came from and give the LoRA its dice prompts.
/// Runs after the import succeeded, so a failed install leaves no prompts.
pub fn finish_install(root: &Path, name: &str, entry: &Entry, adapter: &Path) -> Result<(), String> {
    let dir = registry_dir(root)?;
    if adapter.parent().map(Path::to_path_buf) != Some(dir.clone()) {
        return Err("Registry downloads must stay in managed storage.".into());
    }
    let provenance = Provenance {
        id: entry.id.clone(),
        model_family: entry.model_family.clone(),
        version: entry.version,
        sha256: entry.file.sha256.clone(),
        display_name: entry.display_name.clone(),
    };
    gary4local_core::sa3_prompts::save_with_policy(
        &dir.join(format!("{}.json", entry.file.sha256)),
        &provenance,
        true,
    )?;
    let prompts = crate::sa3_training::checked_folder(root, &["sa3", "prompts"])?;
    let total: usize = entry.dice.values().map(Vec::len).sum();
    gary4local_core::sa3_prompts::save_with_policy(
        &prompts.join(format!("{name}.json")),
        &serde_json::json!({
            "version": 1,
            "source": {
                "registry": entry.id,
                "registry_version": entry.version,
                "unique_prompts": total,
            },
            "dice": entry.dice,
        }),
        true,
    )
}

/// Registry LoRAs in the user's list: catalog entries whose adapter is a
/// download with a provenance record beside it.
pub fn installed(root: &Path) -> Result<Vec<Installed>, String> {
    let dir = root.join("sa3/registry");
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let dir = dir.canonicalize().map_err(|error| error.to_string())?;
    let mut found = Vec::new();
    for entry in crate::sa3_loras::read_catalog(root)?.into_values() {
        let source = Path::new(&entry.source_path);
        if source.parent() != Some(dir.as_path()) {
            continue;
        }
        let Some(sha) = source
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| FORMATS.iter().find_map(|format| name.strip_suffix(&format!(".{format}")[..])))
            .filter(|sha| is_sha256(sha))
        else {
            continue;
        };
        let Ok(bytes) = std::fs::read(dir.join(format!("{sha}.json"))) else { continue };
        let Ok(provenance) = serde_json::from_slice::<Provenance>(&bytes) else { continue };
        if provenance.sha256 == sha {
            found.push(Installed { name: entry.name, provenance });
        }
    }
    Ok(found)
}

/// Delete downloads no LoRA in the list uses any more, such as the previous
/// version after an update. They can always be downloaded again.
pub fn prune(root: &Path) -> Result<(), String> {
    let dir = registry_dir(root)?;
    let used: std::collections::BTreeSet<String> = crate::sa3_loras::read_catalog(root)?
        .into_values()
        .filter_map(|entry| {
            let path = PathBuf::from(entry.source_path);
            (path.parent() == Some(dir.as_path()))
                .then(|| path.file_stem()?.to_str().map(str::to_string))
                .flatten()
        })
        .collect();
    for file in std::fs::read_dir(&dir).map_err(|error| error.to_string())? {
        let file = file.map_err(|error| error.to_string())?;
        let path = file.path();
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else { continue };
        let kind = path.extension().and_then(|ext| ext.to_str());
        if is_sha256(stem) && matches!(kind, Some("safetensors" | "gguf" | "json")) && !used.contains(stem) {
            let _ = crate::remove_managed_path(&path, &dir);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Signed by the Python publisher (gary-lora-registry) with a throwaway
    // key, so this checks the two implementations agree on the format.
    const TEST_KEY: &str = include_str!("sa3_registry_fixtures/test.pub");
    const TEST_INDEX: &[u8] = include_bytes!("sa3_registry_fixtures/index.json");
    const TEST_SIGNATURE: &[u8] = include_bytes!("sa3_registry_fixtures/index.json.minisig");

    fn test_source() -> Source {
        let line = TEST_KEY.lines().nth(1).unwrap().trim();
        Source {
            base: "http://127.0.0.1/v1/".into(),
            key: minisign_verify::PublicKey::from_base64(line).unwrap(),
            key_id: key_id(line).unwrap(),
        }
    }

    fn temp_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("sa3-registry-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn publisher_signatures_verify_and_tampering_is_refused() {
        let root = temp_root("verify");
        let catalog = verify(&root, &test_source(), TEST_INDEX, TEST_SIGNATURE).unwrap();
        assert_eq!(catalog.entries.len(), 1);
        assert_eq!(catalog.entries[0].id, "koan");
        assert!(!catalog.entries[0].dice.is_empty());
        let tampered = String::from_utf8(TEST_INDEX.to_vec()).unwrap().replace("\"koan\"", "\"k0an\"");
        assert!(verify(&root, &test_source(), tampered.as_bytes(), TEST_SIGNATURE)
            .unwrap_err()
            .contains("signature"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_older_index_is_refused_after_a_newer_one() {
        let root = temp_root("rollback");
        let source = test_source();
        let catalog = verify(&root, &source, TEST_INDEX, TEST_SIGNATURE).unwrap();
        check_sequence(&root, &source.key_id, catalog.sequence + 5).unwrap();
        assert!(verify(&root, &source, TEST_INDEX, TEST_SIGNATURE)
            .unwrap_err()
            .contains("older index"));
        // A new key starts its own sequence.
        check_sequence(&root, "0000000000000000", 1).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn unsafe_entries_are_dropped() {
        let entry = |id: &str, path: &str| {
            serde_json::json!({
                "id": id, "model_family": FAMILY, "source": "official", "version": 1,
                "display_name": id, "dice": {}, "recommended_strength": 1.0,
                "file": {"path": path, "sha256": "a".repeat(64), "size": 10},
                "updated_at": "2026-12-02T00:00:00Z"
            })
        };
        let good = format!("blobs/{}.safetensors", "a".repeat(64));
        let index = serde_json::json!({
            "schema": 1, "sequence": 1, "generated_at": "x", "removed": [],
            "entries": [
                entry("koan", &good),
                entry("eye", &format!("blobs/{}.gguf", "a".repeat(64))),
                entry("ckpt", &format!("blobs/{}.ckpt", "a".repeat(64))),
                entry("wrong-sha", &format!("blobs/{}.gguf", "b".repeat(64))),
                entry("no-dot", &format!("blobs/{}gguf", "a".repeat(64))),
                entry("../evil", &good),
                entry("Koan", &good),
                entry("none", &good),
                entry("other", "../../etc/passwd"),
                {"id": "carey", "model_family": "carey", "source": "official", "version": 1,
                 "display_name": "c", "recommended_strength": 1.0, "updated_at": "x",
                 "file": {"path": good, "sha256": "a".repeat(64), "size": 10}},
            ]
        });
        let (_, _, entries, _, _) = parse(&serde_json::to_vec(&index).unwrap()).unwrap();
        assert_eq!(entries.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["koan", "eye"]);
        assert_eq!(entries[1].format(), Some("gguf"));
        let newer = serde_json::json!({"schema": 2, "sequence": 1, "generated_at": "x", "entries": []});
        assert!(parse(&serde_json::to_vec(&newer).unwrap()).unwrap_err().contains("newer"));
    }

    #[test]
    fn links_are_https_without_shell_characters() {
        for good in ["https://www.youtube.com/channel/UCPOeoWonGJfK6wM3S8hZ0Tw", "https://lukhash.bandcamp.com/"] {
            assert!(safe_link(good, false), "{good}");
        }
        for bad in [
            "http://example.com", "https://example.com/a b", "https://x.com/?a=1&calc", "https://x.com/%41",
            "https://x.com/\"", "javascript:alert(1)", "https://localhost/x", "file:///c:/windows",
            "mailto:takedowns@example.com",
        ] {
            assert!(!safe_link(bad, false), "{bad}");
        }
        assert!(safe_link("mailto:takedowns@example.com", true));
        assert!(!safe_link("mailto:a@b.com?cc=evil@c.com", true));
        assert!(open_link("https://x.com/a b").is_err());
        assert!(open_link("https://x.com/?a=1&b").is_err());
        assert!(open_link("mailto:a@b.com?subject=x%20y&body=z\"").is_err());
    }

    #[test]
    fn key_ids_match_minisign() {
        // The Python publisher printed this id for the fixture key.
        let line = TEST_KEY.lines().nth(1).unwrap().trim();
        assert_eq!(key_id(line).unwrap(), "2742DEDB06A59BEC");
        let production = PUBLIC_KEY.unwrap();
        minisign_verify::PublicKey::from_base64(production).unwrap();
        assert_eq!(key_id(production).unwrap(), "C423989770B39182");
    }

    #[tokio::test]
    #[ignore = "needs a served registry (GARY_LORA_REGISTRY_URL and _PUBKEY) and the native converter"]
    async fn real_registry_install_smoke() {
        let env = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
        let root = env("GARY4LOCAL_REGISTRY_SMOKE_ROOT");
        assert!(!root.exists(), "use a new, empty root");
        let converter = env("GARY4LOCAL_SA3_LORA_CONVERTER");
        let id = std::env::var("GARY4LOCAL_REGISTRY_SMOKE_ID").expect("entry id");

        let catalog = fetch(&root).await.unwrap();
        let entry = catalog.entries.iter().find(|entry| entry.id == id).unwrap().clone();
        let mut last = 0;
        let adapter = download(&root, &entry, &mut |received, _| last = received).await.unwrap();
        assert_eq!(last, entry.file.size);
        let import = |replace| crate::sa3_loras::RegistryImport { replace, strength: entry.recommended_strength };
        let state = crate::sa3_loras::import_adapter_with(
            &root, &id, &adapter, None, None, Some(&converter), None, Some(import(false)),
        )
        .await
        .unwrap();
        let native = state.entries.iter().find(|item| item.name == id).unwrap();
        assert!(native.error.is_none() && native.native_path.is_some(), "{native:?}");
        finish_install(&root, &id, &entry, &adapter).unwrap();
        let found = installed(&root).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].name.as_str(), found[0].provenance.sha256.as_str()), (id.as_str(), entry.file.sha256.as_str()));
        let pool: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join(format!("sa3/prompts/{id}.json"))).unwrap()).unwrap();
        assert_eq!(pool["dice"], serde_json::to_value(&entry.dice).unwrap());

        // A runtime update re-converts what an older converter prepared.
        let catalog_file = crate::sa3_loras::catalog_path(&root);
        let mut native_catalog: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog_file).unwrap()).unwrap();
        native_catalog[&id]["converterSha256"] = "an older converter".into();
        std::fs::write(&catalog_file, serde_json::to_vec_pretty(&native_catalog).unwrap()).unwrap();
        let refreshed = crate::sa3_loras::refresh_outdated(&root, &converter, None, |_| {}).await.unwrap();
        assert_eq!(refreshed, 1);
        let entry_now = crate::sa3_loras::state(&root).unwrap().entries.into_iter().find(|item| item.name == id).unwrap();
        assert_eq!(entry_now.converter_sha256, Some(crate::native_runtime::sha256_file(&converter).await.unwrap()));
        assert!(entry_now.error.is_none() && Path::new(entry_now.native_path.as_ref().unwrap()).is_file());
        assert_eq!(crate::sa3_loras::refresh_outdated(&root, &converter, None, |_| {}).await.unwrap(), 0);

        // An update replaces the entry in place and keeps the user's strength.
        crate::sa3_loras::set_strength(&root, &id, 0.6).await.unwrap();
        assert!(crate::sa3_loras::import_adapter_with(
            &root, &id, &adapter, None, None, Some(&converter), None, Some(import(false)),
        )
        .await
        .unwrap_err()
        .contains("already exists"));
        let state = crate::sa3_loras::import_adapter_with(
            &root, &id, &adapter, None, None, Some(&converter), None, Some(import(true)),
        )
        .await
        .unwrap();
        assert_eq!(state.entries.iter().find(|item| item.name == id).unwrap().strength, 0.6);

        // Downloads stay while a LoRA uses them and go once none does.
        prune(&root).unwrap();
        assert!(adapter.is_file());
        crate::sa3_loras::remove_entry(&root, &id).await.unwrap();
        prune(&root).unwrap();
        assert!(!adapter.exists());

        // The same index again is fine; one older than the newest seen is not.
        fetch(&root).await.unwrap();
        check_sequence(&root, &source().unwrap().key_id, catalog.sequence + 1).unwrap();
        assert!(fetch(&root).await.unwrap_err().contains("older index"));
        crate::remove_managed_path(&root, root.parent().unwrap()).unwrap();
    }
}
