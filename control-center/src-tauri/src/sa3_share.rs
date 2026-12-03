//! Sharing a LoRA with the registry. The adapter goes to the intake
//! (gary-lora-registry/intake), a quarantine nothing is served from; a person
//! reviews it before it is listed. This side uploads the native GGUF in parts,
//! remembers each submission's secret token in `sa3/registry/shared.json`, and
//! asks the intake for the outcome: pending, approved or declined, with the
//! reviewer's reason.
//!
//! The intake and the publisher check everything again; the checks here only
//! save people an upload that would be refused.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::sa3_registry::{safe_link, Link, FAMILY};

const DEFAULT_INTAKE: &str = "https://lora-intake.thecollabagepatch.com/v1/";
/// The registry's download cap, which the intake enforces too.
pub const MAX_SHARE_BYTES: u64 = 512 << 20;
const MAX_BUCKETS: usize = 8;
const MAX_PROMPTS: usize = 200;
const MAX_PROMPT_CHARS: usize = 300;
const PIECE: usize = 1 << 20;
const PART_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const ATTEMPTS: u32 = 3;

/// What the uploader fills in. The id is what the LoRA is listed (and
/// installed) as; the reviewer may list it under another if it is taken.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShareForm {
    pub id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub trigger_word: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub links: Vec<Link>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Published {
    pub id: String,
    pub version: u64,
}

/// One submission, as kept on disk. The token is the only way to ask about
/// or withdraw it, so it never leaves this file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Record {
    submission: String,
    token: String,
    name: String,
    entry_id: String,
    display_name: String,
    sha256: String,
    /// Seconds since 1970.
    shared_at: u64,
    state: String,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    published: Option<Published>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct SharedFile {
    version: u32,
    submissions: Vec<Record>,
}

/// A submission as the app shows it.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Shared {
    pub submission: String,
    pub name: String,
    pub entry_id: String,
    pub display_name: String,
    pub shared_at: u64,
    /// uploading, pending, approved, declined or withdrawn.
    pub state: String,
    pub reason: Option<String>,
    pub published: Option<Published>,
}

impl From<&Record> for Shared {
    fn from(record: &Record) -> Self {
        Shared {
            submission: record.submission.clone(),
            name: record.name.clone(),
            entry_id: record.entry_id.clone(),
            display_name: record.display_name.clone(),
            shared_at: record.shared_at,
            state: record.state.clone(),
            reason: record.reason.clone(),
            published: record.published.clone(),
        }
    }
}

/// What the intake says about a submission.
#[derive(Debug, Deserialize)]
struct Status {
    state: String,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    published: Option<Published>,
}

#[derive(Debug, Deserialize)]
struct Created {
    id: String,
    token: String,
    part_size: u64,
    parts: u64,
}

#[derive(Debug, Deserialize, Serialize)]
struct PartDone {
    part: u64,
    etag: String,
}

const FINAL: [&str; 3] = ["approved", "declined", "withdrawn"];

fn intake() -> Result<String, String> {
    let base = std::env::var("GARY_LORA_INTAKE_URL").unwrap_or_else(|_| DEFAULT_INTAKE.into());
    let base = if base.ends_with('/') { base } else { format!("{base}/") };
    let url = reqwest::Url::parse(&base).map_err(|error| format!("Invalid intake URL: {error}"))?;
    let local = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if url.scheme() != "https" && !(url.scheme() == "http" && local) {
        return Err("The registry intake must be served over HTTPS.".into());
    }
    Ok(base)
}

fn client() -> Result<reqwest::Client, String> {
    // No read timeout: a part takes as long as the uplink needs. Each request
    // has its own overall limit instead.
    reqwest::Client::builder()
        .user_agent(concat!("gary4local/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(|error| format!("Cannot create an HTTP client: {error}"))
}

fn friendly(error: reqwest::Error) -> String {
    if error.is_connect() || error.is_timeout() {
        "Can't reach the LoRA registry. Check your connection and try again.".into()
    } else {
        format!("The upload failed: {error}")
    }
}

/// The intake's own message for a refusal, or the status if it sent none.
async fn refusal(response: reqwest::Response) -> String {
    let status = response.status();
    #[derive(Deserialize)]
    struct Error {
        error: String,
    }
    match response.json::<Error>().await {
        Ok(Error { error }) => format!("The registry refused it: {error}"),
        Err(_) => format!("The registry answered HTTP {status}."),
    }
}

fn shared_path(root: &Path) -> Result<PathBuf, String> {
    Ok(crate::sa3_training::checked_folder(root, &["sa3", "registry"])?.join("shared.json"))
}

fn read_records(root: &Path) -> Result<SharedFile, String> {
    let path = shared_path(root)?;
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|error| format!("Invalid {}: {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(SharedFile { version: 1, submissions: Vec::new() }),
        Err(error) => Err(error.to_string()),
    }
}

fn save_records(root: &Path, file: &SharedFile) -> Result<(), String> {
    gary4local_core::sa3_prompts::save_with_policy(&shared_path(root)?, file, true)
}

fn update_record(root: &Path, submission: &str, change: impl FnOnce(&mut Record)) -> Result<(), String> {
    let mut file = read_records(root)?;
    if let Some(record) = file.submissions.iter_mut().find(|record| record.submission == submission) {
        change(record);
    }
    save_records(root, &file)
}

/// A LoRA's dice prompts, cut to what the registry takes: one line each, no
/// repeats (ignoring case), at most 300 characters, 200 per list (spread
/// over the whole list), 8 lists.
pub fn share_dice(root: &Path, name: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let path = crate::sa3_training::checked_folder(root, &["sa3", "prompts"])?.join(format!("{name}.json"));
    let pool: serde_json::Value = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or("Build this LoRA's dice prompts first: the registry lists each LoRA with them.")?;
    let mut dice = BTreeMap::new();
    for (bucket, prompts) in pool["dice"].as_object().into_iter().flatten() {
        let valid_bucket = bucket.len() <= 32
            && bucket.starts_with(|c: char| c.is_ascii_lowercase())
            && bucket.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        if !valid_bucket || dice.len() == MAX_BUCKETS {
            continue;
        }
        let mut seen = std::collections::HashSet::new();
        let kept: Vec<String> = prompts
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|prompt| prompt.as_str())
            .map(|prompt| prompt.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|prompt| {
                !prompt.is_empty()
                    && prompt.chars().count() <= MAX_PROMPT_CHARS
                    && !prompt.chars().any(|c| c.is_control() || is_format_char(c))
                    && seen.insert(prompt.to_lowercase())
            })
            .collect();
        if kept.is_empty() {
            continue;
        }
        let picked = if kept.len() <= MAX_PROMPTS {
            kept
        } else {
            (0..MAX_PROMPTS).map(|i| kept[i * kept.len() / MAX_PROMPTS].clone()).collect()
        };
        dice.insert(bucket.clone(), picked);
    }
    if dice.is_empty() {
        return Err("This LoRA has no dice prompts the registry can use. Build its prompts from a dataset first.".into());
    }
    Ok(dice)
}

/// Unicode format, private-use and separator characters the publisher refuses.
fn is_format_char(c: char) -> bool {
    matches!(c as u32,
        0x00AD | 0x0600..=0x0605 | 0x061C | 0x06DD | 0x070F | 0x200B..=0x200F | 0x2028..=0x202E
        | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB | 0xE000..=0xF8FF
        | 0xF0000..=0x10FFFF)
}

/// The adapter that would be shared: the LoRA's prepared native GGUF.
fn shareable(root: &Path, name: &str) -> Result<PathBuf, String> {
    if crate::sa3_registry::installed(root)?.iter().any(|item| item.name == name) {
        return Err(format!("'{name}' came from the registry already."));
    }
    let entry = crate::sa3_loras::read_catalog(root)?
        .remove(name)
        .ok_or_else(|| format!("'{name}' isn't in your LoRA list."))?;
    let native = entry
        .native_path
        .filter(|_| entry.error.is_none())
        .ok_or("Prepare this LoRA before sharing it.")?;
    let native = PathBuf::from(native);
    crate::sa3_loras::checked_native_path(root, &native)?;
    crate::sa3_gguf::creative_adapter(&native)?;
    let size = std::fs::metadata(&native).map_err(|error| error.to_string())?.len();
    if size > MAX_SHARE_BYTES {
        return Err(format!(
            "'{name}' is {} MB; the registry takes LoRAs up to {} MB.",
            size >> 20,
            MAX_SHARE_BYTES >> 20
        ));
    }
    Ok(native)
}

fn check_form(form: &ShareForm) -> Result<(), String> {
    if crate::sanitize_lora_name(&form.id).as_deref() != Some(form.id.as_str())
        || form.id.len() > 48
        || ["none", "default", "defaults"].contains(&form.id.as_str())
    {
        return Err("The registry name takes up to 48 lowercase letters, numbers, - and _.".into());
    }
    if form.links.len() > 4 {
        return Err("Add at most 4 links.".into());
    }
    for link in &form.links {
        if link.label.trim().is_empty() {
            return Err("Give each link a label.".into());
        }
        if !safe_link(&link.url, false) {
            return Err(format!(
                "{} must be an https:// address without spaces, quotes, % or &.",
                link.label.trim()
            ));
        }
    }
    Ok(())
}

/// Upload one part, retrying network failures and server errors, and report
/// bytes as they go out.
async fn put_part(
    client: &reqwest::Client,
    url: &str,
    token: &str,
    data: Vec<u8>,
    sent_before: u64,
    total: u64,
    on_progress: &mut (dyn FnMut(u64, u64) + Send),
) -> Result<String, String> {
    let length = data.len() as u64;
    let data = Arc::new(data);
    let mut last_error = String::new();
    for attempt in 1..=ATTEMPTS {
        let sent = Arc::new(AtomicU64::new(0));
        let pieces = {
            let (data, sent) = (data.clone(), sent.clone());
            futures_util::stream::iter((0..data.len()).step_by(PIECE).map(move |start| {
                let piece = data[start..(start + PIECE).min(data.len())].to_vec();
                sent.fetch_add(piece.len() as u64, Ordering::Relaxed);
                Ok::<_, std::io::Error>(piece)
            }))
        };
        let request = client
            .put(url)
            .bearer_auth(token)
            .header(reqwest::header::CONTENT_LENGTH, length)
            .body(reqwest::Body::wrap_stream(pieces))
            .send();
        let mut request = std::pin::pin!(tokio::time::timeout(PART_TIMEOUT, request));
        let result = loop {
            match tokio::time::timeout(Duration::from_millis(150), &mut request).await {
                Ok(result) => break result,
                Err(_) => on_progress(sent_before + sent.load(Ordering::Relaxed).min(length), total),
            }
        };
        match result {
            Ok(Ok(response)) if response.status().is_success() => {
                let done: PartDone = response.json().await.map_err(friendly)?;
                on_progress(sent_before + length, total);
                return Ok(done.etag);
            }
            Ok(Ok(response)) if response.status().is_server_error() => last_error = refusal(response).await,
            Ok(Ok(response)) => return Err(refusal(response).await),
            Ok(Err(error)) => last_error = friendly(error),
            Err(_) => last_error = "The upload stalled.".into(),
        }
        on_progress(sent_before, total);
        if attempt < ATTEMPTS {
            tokio::time::sleep(Duration::from_secs(2 * attempt as u64)).await;
        }
    }
    Err(last_error)
}

fn read_part(path: &Path, offset: u64, length: u64) -> Result<Vec<u8>, String> {
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    file.seek(SeekFrom::Start(offset)).map_err(|error| error.to_string())?;
    let mut data = vec![0; length as usize];
    file.read_exact(&mut data)
        .map_err(|_| "The LoRA changed while it was being shared. Try again.")?;
    Ok(data)
}

/// Share the LoRA `name`: start a submission, upload its GGUF in parts, and
/// finish it so it waits for review.
pub async fn share(
    root: &Path,
    name: &str,
    form: ShareForm,
    on_progress: &mut (dyn FnMut(u64, u64) + Send),
) -> Result<Shared, String> {
    check_form(&form)?;
    let adapter = shareable(root, name)?;
    let dice = share_dice(root, name)?;
    let size = std::fs::metadata(&adapter).map_err(|error| error.to_string())?.len();
    let sha256 = crate::native_runtime::sha256_file(&adapter).await?;
    let base = intake()?;
    let client = client()?;
    let blank = |text: &Option<String>| text.as_deref().map(str::trim).filter(|text| !text.is_empty()).map(str::to_string);

    let response = client
        .post(format!("{base}submissions"))
        .timeout(Duration::from_secs(60))
        .json(&serde_json::json!({
            "family": FAMILY,
            "format": "gguf",
            "size": size,
            "sha256": sha256,
            "id": form.id,
            "display_name": blank(&form.display_name),
            "description": blank(&form.description),
            "trigger_word": blank(&form.trigger_word),
            "author": blank(&form.author),
            "links": form.links.iter().map(|link| Link { label: link.label.trim().into(), url: link.url.clone() }).collect::<Vec<_>>(),
            "dice": dice,
            "app_version": env!("CARGO_PKG_VERSION"),
        }))
        .send()
        .await
        .map_err(friendly)?;
    if !response.status().is_success() {
        return Err(refusal(response).await);
    }
    let created: Created = response.json().await.map_err(friendly)?;
    if created.part_size == 0 || created.parts != size.div_ceil(created.part_size) {
        return Err("The registry intake answered with a part plan that doesn't fit the file.".into());
    }

    let record = Record {
        submission: created.id.clone(),
        token: created.token.clone(),
        name: name.into(),
        entry_id: form.id.clone(),
        display_name: blank(&form.display_name).unwrap_or_else(|| form.id.clone()),
        sha256: sha256.clone(),
        shared_at: unix_now(),
        state: "uploading".into(),
        reason: None,
        published: None,
    };
    let mut file = read_records(root)?;
    file.version = 1;
    file.submissions.push(record.clone());
    save_records(root, &file)?;

    let upload = async {
        let mut etags = Vec::new();
        on_progress(0, size);
        for part in 1..=created.parts {
            let offset = (part - 1) * created.part_size;
            let length = created.part_size.min(size - offset);
            let path = adapter.clone();
            let data = tokio::task::spawn_blocking(move || read_part(&path, offset, length))
                .await
                .map_err(|error| error.to_string())??;
            let url = format!("{base}submissions/{}/parts/{part}", created.id);
            let etag = put_part(&client, &url, &created.token, data, offset, size, on_progress).await?;
            etags.push(PartDone { part, etag });
        }
        if crate::native_runtime::sha256_file(&adapter).await? != sha256 {
            return Err("The LoRA changed while it was being shared. Try again.".to_string());
        }
        let response = client
            .post(format!("{base}submissions/{}/complete", created.id))
            .bearer_auth(&created.token)
            .timeout(Duration::from_secs(120))
            .json(&serde_json::json!({ "parts": etags }))
            .send()
            .await
            .map_err(friendly)?;
        if !response.status().is_success() {
            return Err(refusal(response).await);
        }
        response.json::<Status>().await.map_err(friendly)
    }
    .await;

    match upload {
        Ok(status) => {
            update_record(root, &created.id, |record| apply(record, status))?;
            let file = read_records(root)?;
            let record = file.submissions.iter().find(|record| record.submission == created.id).unwrap_or(&record);
            Ok(Shared::from(record))
        }
        Err(error) => {
            // Leave nothing half-uploaded in the queue or in the list.
            let _ = client
                .delete(format!("{base}submissions/{}", created.id))
                .bearer_auth(&created.token)
                .timeout(Duration::from_secs(30))
                .send()
                .await;
            let mut file = read_records(root)?;
            file.submissions.retain(|record| record.submission != created.id);
            save_records(root, &file)?;
            Err(error)
        }
    }
}

fn apply(record: &mut Record, status: Status) {
    record.state = status.state;
    record.reason = status.reason;
    record.published = status.published;
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Every submission this app made, without going online.
pub fn list(root: &Path) -> Result<Vec<Shared>, String> {
    Ok(read_records(root)?.submissions.iter().map(Shared::from).collect())
}

/// Ask the intake about every submission that isn't decided yet. A submission
/// the intake no longer knows (it keeps them 30 days) keeps its last state.
pub async fn refresh(root: &Path) -> Result<Vec<Shared>, String> {
    let open: Vec<Record> = read_records(root)?
        .submissions
        .into_iter()
        .filter(|record| !FINAL.contains(&record.state.as_str()))
        .collect();
    if !open.is_empty() {
        let base = intake()?;
        let client = client()?;
        for record in open {
            let response = client
                .get(format!("{base}submissions/{}", record.submission))
                .bearer_auth(&record.token)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .map_err(friendly)?;
            if response.status().is_success() {
                let status: Status = response.json().await.map_err(friendly)?;
                update_record(root, &record.submission, |record| apply(record, status))?;
            }
        }
    }
    list(root)
}

/// Withdraw a submission that hasn't been approved, deleting its upload.
pub async fn withdraw(root: &Path, submission: &str) -> Result<Vec<Shared>, String> {
    let record = read_records(root)?
        .submissions
        .into_iter()
        .find(|record| record.submission == submission)
        .ok_or("That submission isn't in this app's list.")?;
    let response = client()?
        .delete(format!("{}submissions/{submission}", intake()?))
        .bearer_auth(&record.token)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(friendly)?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        // The intake no longer has it; it can only be forgotten here.
        let mut file = read_records(root)?;
        file.submissions.retain(|record| record.submission != submission);
        save_records(root, &file)?;
        return list(root);
    }
    if !response.status().is_success() {
        return Err(refusal(response).await);
    }
    let status: Status = response.json().await.map_err(friendly)?;
    update_record(root, submission, |record| apply(record, status))?;
    list(root)
}

/// Forget a decided submission (approved, declined or withdrawn).
pub fn dismiss(root: &Path, submission: &str) -> Result<Vec<Shared>, String> {
    let mut file = read_records(root)?;
    let before = file.submissions.len();
    file.submissions
        .retain(|record| !(record.submission == submission && FINAL.contains(&record.state.as_str())));
    if file.submissions.len() == before {
        return Err("Only a decided submission can be dismissed.".into());
    }
    save_records(root, &file)?;
    list(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("sa3-share-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("sa3/prompts")).unwrap();
        root
    }

    #[test]
    fn dice_are_cut_to_what_the_registry_takes() {
        let root = temp_root("dice");
        let many: Vec<String> = (0..450).map(|i| format!("prompt {i}")).collect();
        let pool = serde_json::json!({
            "version": 1,
            "dice": {
                "instrumental": ["  breakcore,\n glitch ", "Breakcore, Glitch", "", "x".repeat(301), "bidi \u{202e} text", "ambient"],
                "many": many,
                "Bad Name": ["kept out"],
                "empty": [""],
            }
        });
        std::fs::write(root.join("sa3/prompts/koan.json"), serde_json::to_vec(&pool).unwrap()).unwrap();
        let dice = share_dice(&root, "koan").unwrap();
        assert_eq!(dice.keys().collect::<Vec<_>>(), ["instrumental", "many"]);
        assert_eq!(dice["instrumental"], ["breakcore, glitch", "ambient"]);
        assert_eq!(dice["many"].len(), 200);
        assert_eq!((dice["many"][0].as_str(), dice["many"][199].as_str()), ("prompt 0", "prompt 447"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn no_prompts_means_no_share() {
        let root = temp_root("noprompts");
        assert!(share_dice(&root, "koan").unwrap_err().contains("dice prompts"));
        std::fs::write(root.join("sa3/prompts/koan.json"), br#"{"dice":{"instrumental":[""]}}"#).unwrap();
        assert!(share_dice(&root, "koan").unwrap_err().contains("no dice prompts"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_form_is_checked_like_the_intake_does() {
        let form = |id: &str, links: Vec<(&str, &str)>| ShareForm {
            id: id.into(),
            display_name: None,
            description: None,
            trigger_word: None,
            author: None,
            links: links.into_iter().map(|(label, url)| Link { label: label.into(), url: url.into() }).collect(),
        };
        assert!(check_form(&form("my_lora", vec![("me", "https://www.youtube.com/@me")])).is_ok());
        for bad in ["My_Lora", "none", "", &"a".repeat(49)] {
            assert!(check_form(&form(bad, vec![])).is_err(), "{bad}");
        }
        assert!(check_form(&form("x", vec![("me", "http://example.com")])).is_err());
        assert!(check_form(&form("x", vec![(" ", "https://example.com")])).is_err());
        assert!(check_form(&form("x", vec![("a", "https://example.com"); 5])).is_err());
    }

    #[tokio::test]
    #[ignore = "needs a running intake (GARY_LORA_INTAKE_URL, e.g. `npx wrangler dev` in gary-lora-registry/intake) and a real SA3 adapter"]
    async fn real_intake_share_smoke() {
        let adapter = PathBuf::from(std::env::var_os("GARY4LOCAL_SHARE_SMOKE_ADAPTER").expect("an SA3 GGUF adapter"));
        let root = temp_root("smoke");
        crate::sa3_loras::register_trained(&root, "smoke", &adapter).await.unwrap();
        std::fs::write(
            root.join("sa3/prompts/smoke.json"),
            br#"{"version":1,"dice":{"instrumental":["breakcore, glitch","ambient techno"]}}"#,
        )
        .unwrap();
        let form = ShareForm {
            id: "smoke".into(),
            display_name: Some("Smoke test".into()),
            description: Some("two\nlines".into()),
            trigger_word: None,
            author: Some("  ".into()),
            links: vec![Link { label: "me".into(), url: "https://www.youtube.com/@me".into() }],
        };
        let mut seen = Vec::new();
        let shared = share(&root, "smoke", form, &mut |sent, total| seen.push((sent, total))).await.unwrap();
        assert_eq!(shared.state, "pending");
        let size = std::fs::metadata(&adapter).unwrap().len();
        assert_eq!(seen.last(), Some(&(size, size)));
        assert!(seen.windows(2).all(|pair| pair[0].0 <= pair[1].0 || pair[1].0 % (64 << 20) == 0));
        println!("submission {} ({} progress reports)", shared.submission, seen.len());

        let listed = refresh(&root).await.unwrap();
        assert_eq!((listed.len(), listed[0].state.as_str()), (1, "pending"));
        if std::env::var_os("GARY4LOCAL_SHARE_SMOKE_KEEP").is_none() {
            let after = withdraw(&root, &shared.submission).await.unwrap();
            assert_eq!(after[0].state, "withdrawn");
            assert!(dismiss(&root, &shared.submission).unwrap().is_empty());
        }
        crate::remove_managed_path(&root, root.parent().unwrap()).unwrap();
    }

    #[test]
    fn records_keep_the_token_out_of_the_view() {
        let root = temp_root("records");
        let record = Record {
            submission: "a".repeat(32),
            token: "secret".into(),
            name: "koan".into(),
            entry_id: "koan".into(),
            display_name: "koan".into(),
            sha256: "b".repeat(64),
            shared_at: 1_796_256_000,
            state: "pending".into(),
            reason: None,
            published: None,
        };
        save_records(&root, &SharedFile { version: 1, submissions: vec![record] }).unwrap();
        let shown = list(&root).unwrap();
        assert!(!serde_json::to_string(&shown).unwrap().contains("secret"));
        assert!(dismiss(&root, &"a".repeat(32)).is_err());
        update_record(&root, &"a".repeat(32), |record| {
            apply(record, Status { state: "declined".into(), reason: Some("too close to koan".into()), published: None })
        })
        .unwrap();
        assert_eq!(list(&root).unwrap()[0].reason.as_deref(), Some("too close to koan"));
        assert!(dismiss(&root, &"a".repeat(32)).unwrap().is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
