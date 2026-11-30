<script lang="ts">
  import { tick } from "svelte";
  import { invoke } from "@tauri-apps/api/core";
  import { open as openDialog } from "@tauri-apps/plugin-dialog";
  import { rememberDialogSelection, rememberedDialogDirectory } from "./dialogMemory";
  import Sa3DatasetSidecarModal from "./Sa3DatasetSidecarModal.svelte";
  import { yueyCaptionUsable } from "./yueyCaptions";

  type Track = { name: string; caption: string | null; lyrics: boolean };
  type DatasetRow = { path: string; split: string; caption: string; seconds: number };
  type Metric = { step: number; heldout_group_mean: number };
  type Evaluation = { selected?: Metric; best_so_far?: Metric; evaluations?: Metric[] };
  type StorageEstimate = { disk_gib: number; model_vram_gib?: number };
  type Progress = {
    step?: number; current?: number; total?: number; target_steps?: number; track?: string;
    activity?: string; phase_current?: number; phase_total?: number; phase_unit?: string;
    evaluation_history?: Evaluation; teacher_current?: number; teacher_total?: number;
  };
  type Run = {
    id: string; active: boolean;
    request: { name: string; dataset: string; trigger: string; teacher_storage?: string; conditioning_storage?: string; companion?: string };
    state: {
      status?: string; stage?: string; error?: string; progress?: Progress; dataset?: DatasetRow[];
      examples?: number; train_examples?: number; validation_examples?: number; excluded?: number;
      estimated_peak_disk_gib?: number; free_disk_gib?: number; estimated_ar_host_ram_gib?: number;
      estimated_teacher_disk_gib?: number; estimated_conditioning_gib?: number;
      storage_options?: { teacher_storage: Record<string, StorageEstimate>; conditioning_storage: Record<string, StorageEstimate> };
      ar_selection?: Evaluation; nar_selection?: Evaluation; log?: string;
      settings?: Record<string, unknown>; export?: { name: string; adapter: string };
      caches_released?: { gib: number };
      ar_positions?: number; estimated_ar_vram_gib?: number;
      skipped?: { path: string; seconds: number; reason: string }[];
    };
  };
  type Status = {
    configured: boolean; running: boolean; supervising: boolean; captioning: boolean;
    supervisingId?: string | null; stopping?: boolean;
    runs: Run[]; message?: string; base?: string; device?: string; companion?: boolean;
  };
  type Mode = { supported: boolean | null; trade_off: string };
  type Capabilities = {
    base: string; request_settings?: string[];
    lyrics?: { ar_vram?: { points: { positions: number; peak_gib: number }[] } };
    storage: { teacher_storage: Record<string, Mode>; conditioning_storage: Record<string, Mode> };
  };
  type Action = "start" | "stop" | "resume";

  let { open, onClose, onShowModels }: {
    open: boolean;
    onClose: () => void;
    onShowModels: (service: "yuey" | "carey") => void;
  } = $props();

  let status = $state<Status>();
  let capabilities = $state<Capabilities>();
  let capabilityError = $state("");
  let connectionError = $state("");
  let error = $state("");
  let busy = $state(false);
  let startingTraining = $state(false);
  let selectedId = $state("");
  let runs = $derived([...(status?.runs ?? [])].sort((a, b) => a.request.name.localeCompare(b.request.name)));
  let run = $derived(runs.find((item) => item.id === selectedId));
  let progress = $derived(run?.state.progress);
  let active = $derived(runs.some((item) => item.active) || !!status?.supervising);
  let canTrain = $derived(!!status?.configured && !status.running && !connectionError);

  let folder = $state("");
  let name = $state("");
  let trigger = $state("");
  let tracks = $state<Track[]>([]);
  let tracksFolder = $state("");
  // SA3's prompt editor, pointed at yuey's sidecars; it owns auto-labeling.
  let promptsOpen = $state(false);
  let loadingTracks = $state(false);
  let pendingTracks = $derived(tracks.filter((track) => !yueyCaptionUsable(track.caption ?? "")).length);
  // Recordings with lyrics train as vocal music when the runtime can.
  let lyricsTracks = $derived(tracks.filter((track) => track.lyrics).length);
  let lyricsOffered = $derived(!!capabilities?.request_settings?.includes("lyrics"));
  let captionBusy = $derived(!!status?.captioning);

  let windowSeconds = $state(30);
  let family = $state("dora");
  let rank = $state(32);
  let arSteps = $state(800);
  let narSteps = $state(400);
  // Written as SA3 and Carey write them, 2e-5, with the decimal shown below.
  let arLrText = $state("2e-5");
  let narLrText = $state("3e-5");
  let arLr = $derived(Number(arLrText.trim()));
  let narLr = $derived(Number(narLrText.trim()));
  let kl = $state(0.2);
  let seed = $state(831001);
  let evalEvery = $state(100);
  let evalScope = $state("heldout");
  let teacher = $state("cache");
  let conditioning = $state("cache");
  let keepCaches = $state(false);
  // Every style trains on the base model; the plugin applies the instrumental
  // adapter at inference when asked. Yuey before v0.3.5 can't skip the
  // companion, so the choice is sent only to a runtime that lists it.
  let companionChoice = $derived(!!capabilities?.request_settings?.includes("companion"));

  // Full tracks: the planner (AR) trains on each recording from its start, up
  // to this many seconds, instead of on each window. The audio expert keeps
  // its windows. Off by default: each update takes several times longer.
  let fullTracks = $state(false);
  let arSeconds = $state(240);
  let fullTracksOffered = $derived(!!capabilities?.request_settings?.includes("ar_seconds"));
  let arSecondsValid = $derived(Number.isFinite(arSeconds) && arSeconds >= windowSeconds && arSeconds <= 600);
  // About how many positions a whole-song AR example holds: 25 frames a
  // second plus its lyrics and score, fitted to yuey's measured 1,899 at 30 s
  // and 9,999 at 240 s.
  const positionsFor = (seconds: number) => 700 + 39 * seconds;
  function peakGib(positions: number): number | null {
    const points = capabilities?.lyrics?.ar_vram?.points ?? [];
    if (!points.length) return null;
    if (positions <= points[0].positions) return points[0].peak_gib;
    for (let i = 1; i < points.length; ++i) {
      const [a, b] = [points[i - 1], points[i]];
      if (positions <= b.positions) return a.peak_gib + (b.peak_gib - a.peak_gib) * (positions - a.positions) / (b.positions - a.positions);
    }
    return points[points.length - 1].peak_gib;
  }
  let fullTrackGib = $derived(arSecondsValid ? peakGib(positionsFor(arSeconds)) : null);
  let runSection: HTMLElement | undefined = $state();
  let logOutput: HTMLPreElement | undefined = $state();
  let latestLog = $state("");
  let displayedLog = $state("");
  let followLog = $state(true);
  let logMessage = $state("");
  let revealFirstLog = false;

  const lrValid = (value: number) => Number.isFinite(value) && value >= 1e-7 && value <= 1e-3;
  function formatLearningRate(value: number): string {
    if (!lrValid(value)) return "use a rate from 1e-7 to 1e-3";
    return `decimal: ${value.toFixed(12).replace(/0+$/, "").replace(/\.$/, "")}`;
  }
  const basename = (path: string) => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? "";
  const describe = (value: unknown) => value instanceof Error ? value.message : String(value);
  const gib = (value: number) => `${value.toFixed(1)} GiB`;
  const metric = (value: number) => value.toPrecision(4);
  const phase = (stage?: string) => {
    if (stage === "dataset-review") return "Dataset ready";
    if (stage === "listening-and-publication") return "Fit complete";
    if (stage === "published") return "Registered";
    if (stage === "vae-targets-native") return "Encoding audio targets";
    if (stage === "semantic") return "Encoding semantic tokens";
    if (stage === "scores") return "Transcribing scores";
    return stage?.replaceAll("-", " ").replace(/^(ar|nar)\b/, (expert) => expert.toUpperCase()) ?? "Starting";
  };
  const outcome = (item: Run) => {
    const state = item.state.status;
    if (state === "running" && !item.active) return "Interrupted";
    if (state === "published") return "Registered";
    if (state === "review") return "Fit complete";
    return state ?? "Starting";
  };
  function runStatus(item: Run) {
    const supervised = status?.supervisingId === item.id;
    if (supervised && item.state.status === "review") return "Registering the selected pair";
    if (supervised && status?.stopping) return "Stopping after the current update or preparation item";
    if (supervised && item.state.status === "ready") return "Starting AR training";
    if (!item.active && item.state.status === "running") return `Interrupted during ${phase(item.state.stage)}`;
    if (item.state.status === "stopped") return `Stopped during ${phase(item.state.stage)}`;
    if (item.state.status === "failed") return `Failed during ${phase(item.state.stage)}`;
    return phase(item.state.stage);
  }

  function report(item: Run, expert: "ar" | "nar") {
    const state = item.state;
    if (state.stage?.startsWith(expert + "-") && state.progress?.evaluation_history) {
      return state.progress.evaluation_history;
    }
    return expert === "ar" ? state.ar_selection : state.nar_selection;
  }

  let refreshing = false;
  let selectActive = false;
  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      const next = await invoke<Status>("yuey_training_status");
      status = next;
      connectionError = "";
      if (selectActive && next.configured) {
        selectedId ||= next.supervisingId ?? next.runs.find((item) => item.active)?.id ?? "";
        selectActive = false;
      }
      if (!next.configured && !captionBusy) capabilities = undefined;
      if (next.configured && !capabilities && !capabilityError) {
        try {
          capabilities = await invoke<Capabilities>("yuey_training_capabilities");
        } catch (e) {
          capabilityError = describe(e);
        }
      }
    } catch (e) {
      connectionError = describe(e);
    } finally {
      refreshing = false;
    }
  }

  $effect(() => {
    if (!open) return;
    selectActive = true;
    capabilityError = "";
    void refresh();
    const timer = setInterval(() => void refresh(), 1800);
    return () => clearInterval(timer);
  });

  $effect(() => {
    if (!open || !selectedId) return;
    const id = selectedId;
    let disposed = false;
    let reading = false;
    followLog = true;
    latestLog = "";
    displayedLog = "";
    logMessage = "";
    async function refreshLog() {
      if (reading) return;
      reading = true;
      try {
        const text = await invoke<string>("yuey_training_log", { id });
        if (!disposed) {
          latestLog = text;
          if (followLog && displayedLog !== text) await scrollToLatest();
          if (!disposed && revealFirstLog && text && followLog) {
            revealFirstLog = false;
            runSection?.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        }
      } catch (cause) {
        if (!disposed) logMessage = describe(cause);
      } finally {
        reading = false;
      }
    }
    void refreshLog();
    const timer = setInterval(() => void refreshLog(), 1800);
    return () => { disposed = true; clearInterval(timer); };
  });

  async function scrollToLatest() {
    followLog = true;
    displayedLog = latestLog;
    await tick();
    if (logOutput && followLog) logOutput.scrollTop = logOutput.scrollHeight;
  }

  function selectLog() {
    if (!logOutput || !displayedLog) return;
    followLog = false;
    logOutput.focus({ preventScroll: true });
    const range = document.createRange();
    range.selectNodeContents(logOutput);
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
  }

  async function copyLog() {
    try {
      await navigator.clipboard.writeText(displayedLog);
      logMessage = "Log copied";
    } catch {
      selectLog();
      logMessage = "Log selected. Press Ctrl+C or ⌘C to copy.";
    }
  }

  function handleLogScroll() {
    if (logOutput && logOutput.scrollHeight - logOutput.scrollTop - logOutput.clientHeight > 50) {
      followLog = false;
    }
  }

  async function stopGeneration() {
    busy = true;
    error = "";
    try {
      await invoke("stop_service", { serviceId: "yuey" });
      await refresh();
    } catch (e) {
      error = describe(e);
    } finally {
      busy = false;
    }
  }

  async function loadTracks() {
    const dataset = folder.trim();
    if (!dataset) return;
    loadingTracks = true;
    error = "";
    try {
      const result = await invoke<Track[]>("yuey_dataset_tracks", { dataset });
      if (dataset !== folder.trim()) return;
      tracks = result;
      tracksFolder = dataset;
    } catch (e) {
      if (dataset === folder.trim()) {
        tracks = [];
        tracksFolder = "";
        error = describe(e);
      }
    } finally {
      loadingTracks = false;
    }
  }

  function suggestName() {
    if (!name.trim()) name = basename(folder);
    if (!trigger.trim()) trigger = name.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 80);
  }

  async function browse() {
    try {
      const picked = await openDialog({ directory: true, defaultPath: rememberedDialogDirectory("yuey-training-dataset") });
      if (typeof picked !== "string") return;
      rememberDialogSelection("yuey-training-dataset", picked, "directory");
      folder = picked;
      suggestName();
      await loadTracks();
    } catch (e) {
      error = describe(e);
    }
  }

  async function runAction(action: Action) {
    busy = true;
    error = "";
    if (action !== "stop") {
      startingTraining = true;
      revealFirstLog = true;
      if (action === "start") {
        selectedId = "";
        displayedLog = "";
      }
      await tick();
      runSection?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    try {
      const request = action === "start" ? {
        name: name.trim(), dataset: folder.trim(), trigger: trigger.trim(), window_seconds: windowSeconds,
        family, rank, ar_steps: arSteps, nar_steps: narSteps, ar_lr: arLr, nar_lr: narLr, kl_weight: kl,
        seed, eval_every: evalEvery, evaluation_scope: evalScope, keep_caches: keepCaches,
        ...(companionChoice && { companion: "none" }),
        ...(fullTracks && fullTracksOffered && { ar_seconds: arSeconds }),
        ...(lyricsOffered && lyricsTracks > 0 && { lyrics: true }),
        ...(capabilities?.storage.teacher_storage[teacher]?.supported && { teacher_storage: teacher }),
        ...(capabilities?.storage.conditioning_storage[conditioning]?.supported && { conditioning_storage: conditioning }),
      } : undefined;
      const reply = await invoke<{ id?: string }>("yuey_training_action", {
        action, id: selectedId || undefined, request,
      });
      if (reply.id) selectedId = reply.id;
      await refresh();
    } catch (e) {
      error = describe(e);
    } finally {
      busy = false;
      startingTraining = false;
    }
  }

  // A run's folder holds its prepared data, checkpoints and logs. Deleting it
  // keeps any style it published and the dataset.
  async function deleteRun(item: Run) {
    const confirmed = window.confirm(
      `Permanently delete the training run '${item.request.name}'?\n\n` +
      `This deletes its prepared data, checkpoints and logs. A style it published stays in Yuey's LoRA list, ` +
      `and your dataset is not changed.`
    );
    if (!confirmed) return;
    busy = true;
    error = "";
    try {
      await invoke("yuey_training_delete_run", { id: item.id });
      selectedId = "";
      await refresh();
    } catch (e) {
      error = describe(e);
    } finally {
      busy = false;
    }
  }

  function editRunCaptions(item: Run) {
    folder = item.request.dataset;
    selectedId = "";
    promptsOpen = true;
    void loadTracks();
  }

  function closePrompts() {
    promptsOpen = false;
    void loadTracks();
  }
</script>

<svelte:window onkeydown={(event) => { if (open && !promptsOpen && event.key === "Escape") onClose(); }} />

{#if open}
  <Sa3DatasetSidecarModal open={promptsOpen} datasetPath={folder.trim()} service="yuey" onClose={closePrompts} />
  <div class="overlay">
    <button class="backdrop" aria-label="Close Yuey LoRA trainer" onclick={onClose}></button>
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="yuey-train-title">
      <header>
        <h2 id="yuey-train-title">Train a local Yuey LoRA</h2>
        <button type="button" onclick={onClose}>Close</button>
      </header>
      <div class="experimental" role="note">
        <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
          <path d="M12 2.5 22.5 21h-21z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" />
          <path d="M12 9v5.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
          <circle cx="12" cy="17.6" r="1.2" fill="currentColor" />
        </svg>
        <span><strong>Experimental.</strong> We're still not happy with any of the LoRAs we've trained for this model. You might have more fun trying SA3 or ACE-Step first.</span>
      </div>
      <p>Train a style from your recordings. AR learns the style from scores and semantic tokens. NAR refines the audio using the selected AR checkpoint. A recording with lyrics, added in edit prompts, trains as vocal music; the rest train as instrumental.</p>

      {#if !status}
        <p role="status">Checking Yuey training availability…</p>
      {:else if !status.configured && !captionBusy}
        <div class="notice">
          <span>{status.message}</span>
          <div class="actions">
            <button type="button" onclick={() => onShowModels("yuey")}>Yuey models</button>
          </div>
        </div>
      {:else if status.configured}
        <p class="meta">Training on {capabilities?.base?.toUpperCase() ?? basename(status.base ?? "")} · {status.device?.toUpperCase()}</p>
      {/if}
      {#if status?.running}
        <div class="notice">
          <span>Stop Yuey generation before preparing or training a LoRA.</span>
          <button type="button" disabled={busy} onclick={() => void stopGeneration()}>Stop Yuey generation</button>
        </div>
      {/if}
      {#if connectionError && !captionBusy}<p class="warning" role="status">{connectionError}</p>{/if}

        <form onsubmit={(event) => { event.preventDefault(); void runAction("start"); }}>
          <fieldset disabled={busy || active || captionBusy}>
            <legend>Dataset</legend>
            <div class="grid">
              <label class="field"><span>LoRA name</span><input bind:value={name} required maxlength="80" /></label>
              <label class="field"><span>Trigger word</span><input bind:value={trigger} required maxlength="80" pattern="[A-Za-z0-9_\x2D]+" /></label>
            </div>
            <label class="field"><span>Dataset folder</span><span class="path-picker">
              <input bind:value={folder} required onchange={() => { suggestName(); void loadTracks(); }} />
              <button type="button" onclick={() => void browse()}>pick folder</button>
              <button type="button" disabled={!folder.trim()} onclick={() => promptsOpen = true}>edit prompts</button>
            </span></label>
            <p class="meta">Use at least two distinct WAV or FLAC recordings as long as the training window. A shorter one is skipped, or with train on full tracks teaches the planner only. Each needs a same-name TXT caption with genre tags, a tempo and a major or minor key. Use edit prompts to write them or auto-label them all.</p>
            {#if tracksFolder === folder.trim() && tracks.length}
              <p class="meta">{tracks.length - pendingTracks} of {tracks.length} recordings have a usable caption{lyricsTracks ? ` · ${lyricsTracks} with lyrics` : ""}</p>
              {#if lyricsTracks && capabilities && !lyricsOffered}
                <p class="warning">This Yuey runtime can't train with lyrics, so those recordings would train as instrumental. Update Yuey first.</p>
              {:else if lyricsTracks}
                <p class="meta">Recordings with lyrics train as vocal music. The planner learns each one from its start with its full lyrics; tick train on full tracks to learn whole songs.</p>
              {/if}
              {#if pendingTracks}<p class="warning">Add a tempo and a key to every caption in edit prompts before training.</p>{/if}
            {:else if tracksFolder && !tracks.length}
              <p class="warning">No WAV or FLAC recordings found in this folder.</p>
            {/if}

            {#if fullTracksOffered}
              <label class="check full-tracks">
                <input type="checkbox" bind:checked={fullTracks} />
                <span>
                  <strong>train on full tracks</strong>
                  <small>The planner learns each recording from its first second, up to the length below, the way it writes a whole song. The audio expert keeps its windows. Uses more GPU memory, and each update takes several times longer, so a run takes hours. Off, the planner learns from each window.</small>
                </span>
              </label>
              {#if fullTracks}
                <label class="field">
                  <span>Up to (seconds)</span>
                  <input type="number" min={windowSeconds} max="600" step="10" required bind:value={arSeconds} aria-label="Full track length in seconds" />
                  <small class:invalid={!arSecondsValid}>{arSecondsValid
                    ? fullTrackGib === null
                      ? "A recording longer than this trains on its first part; a shorter one trains whole."
                      : `About ${fullTrackGib.toFixed(1)} GiB of GPU memory for the planner, measured on CUDA (Vulkan uses about 1 GiB more). A recording longer than this trains on its first part; a shorter one trains whole.`
                    : `Use ${windowSeconds} to 600 seconds.`}</small>
                </label>
              {/if}
            {/if}

            <details>
              <summary>Advanced training</summary>
              <p class="meta">Default recipe from the Koan Sound run. Both experts use the same rank. NAR uses LoRA.</p>
              <div class="grid">
                <label class="field"><span>Window length (seconds)</span><input type="number" min="2" max="60" required bind:value={windowSeconds} /></label>
                <label class="field"><span>Rank</span><input type="number" min="2" max="128" required bind:value={rank} /></label>
              </div>
              <div class="grid">
                <div>
                  <h3>AR · style</h3>
                  <label class="field"><span>Adapter family</span><select bind:value={family}><option value="dora">DoRA</option><option value="lora">LoRA</option></select></label>
                  <label class="field"><span>Update ceiling</span><input type="number" min="1" max="10000" required bind:value={arSteps} /></label>
                  <label class="field"><span>Learning rate</span><input type="text" inputmode="decimal" spellcheck="false" required bind:value={arLrText} aria-label="AR learning rate" /><small class:invalid={!lrValid(arLr)}>{formatLearningRate(arLr)}</small></label>
                  <label class="field"><span>Teacher KL weight</span><input type="number" min="0" max="5" step="any" required bind:value={kl} /></label>
                </div>
                <div>
                  <h3>NAR · audio</h3>
                  <label class="field"><span>Updates</span><input type="number" min="1" max="10000" required bind:value={narSteps} /></label>
                  <label class="field"><span>Learning rate</span><input type="text" inputmode="decimal" spellcheck="false" required bind:value={narLrText} aria-label="NAR learning rate" /><small class:invalid={!lrValid(narLr)}>{formatLearningRate(narLr)}</small></label>
                </div>
              </div>
              <div class="grid">
                <label class="field"><span>Save and validate every (updates)</span><input type="number" min="1" max="1000" required bind:value={evalEvery} /></label>
                <label class="field"><span>Seed</span><input type="number" min="0" max="4294967295" required bind:value={seed} /></label>
                <label class="field"><span>Validation scope</span><select bind:value={evalScope}><option value="heldout">Heldout recordings</option><option value="full">Training and heldout recordings</option></select></label>
              </div>
            </details>

            <details>
              <summary>Training storage</summary>
              <div class="grid">
                <label class="field"><span>AR teacher distributions</span>
                  <select bind:value={teacher}>
                    <option value="cache">Disk cache · fastest updates</option>
                    <option value="online" disabled={!capabilities?.storage.teacher_storage.online?.supported}>Compute per update · save disk</option>
                  </select>
                  <small>{capabilities?.storage.teacher_storage[teacher]?.trade_off ?? "Native defaults use a disk cache."}</small>
                </label>
                <label class="field"><span>NAR conditioning</span>
                  <select bind:value={conditioning}>
                    <option value="cache">Disk cache · fastest fit</option>
                    <option value="rolling" disabled={!capabilities?.storage.conditioning_storage.rolling?.supported}>Rolling cache · save disk</option>
                    <option value="resident" disabled={!capabilities?.storage.conditioning_storage.resident?.supported}>Resident AR · use more VRAM</option>
                  </select>
                  <small>{conditioning === "resident" && capabilities?.base?.toLowerCase() === "q4_k_m"
                    ? "Keeps both experts in VRAM. With the Q4_K_M base and 30-second windows, resident conditioning measured 4.36 GiB peak VRAM on the 8 GB test GPU."
                    : capabilities?.storage.conditioning_storage[conditioning]?.trade_off ?? "Native defaults use a disk cache."}</small>
                </label>
              </div>
              {#if conditioning === "rolling" && evalScope === "full"}
                <p class="warning">Evaluating the full dataset requires all conditioning windows at each evaluation.</p>
              {/if}
              {#if capabilityError}<p class="warning">{capabilityError}</p>{/if}
              <label class="check"><input type="checkbox" bind:checked={keepCaches} /> Keep caches and optimizer checkpoints after registration</label>
              <p class="meta">Preparation estimates peak disk use. By default registration releases temporary caches and keeps the selected adapters, metrics and logs.</p>
            </details>
            <div class="actions">
              <button type="submit" class="primary" disabled={!canTrain || (fullTracks && fullTracksOffered && !arSecondsValid) || !lrValid(arLr) || !lrValid(narLr) || tracksFolder !== folder.trim() || tracks.length < 2 || pendingTracks > 0}>{startingTraining ? "Starting…" : "Train LoRA"}</button>
            </div>
          </fieldset>
        </form>
      {#if captionBusy && !promptsOpen}
        <div class="notice" role="status">
          <span>Yuey is auto-labeling this dataset.</span>
          <button type="button" onclick={() => promptsOpen = true}>edit prompts</button>
        </div>
      {/if}
      {#if error}<p class="warning" role="alert">{error}</p>{/if}
      <section class="run-output" aria-label="Current job" bind:this={runSection}>
      <div class="history">
        <label class="field">
          <span>Run history</span>
          <select bind:value={selectedId} onchange={() => error = ""} disabled={busy || captionBusy}>
            <option value="">Select a run</option>
            {#each runs as item (item.id)}
              <option value={item.id}>{item.request.name} · {outcome(item)}</option>
            {/each}
          </select>
        </label>
      </div>

      {#if run}
        {@const state = run.state}
        <div class="job-card">
          <h3>{run.request.name}</h3>
          <p class="meta">{run.request.dataset}</p>
          <p role="status">{runStatus(run)}</p>
          {#if progress}
            {@const current = progress.phase_current ?? progress.step ?? progress.current ?? 0}
            {@const total = progress.phase_total ?? progress.target_steps ?? progress.total}
            {#if total && total > 0}
              <progress value={current} max={total} aria-label="Training stage progress"></progress>
              <p class="meta">{current} / {total} {progress.phase_unit ?? ""} {progress.track ?? ""}</p>
            {/if}
            {#if progress.activity}<p class="meta">{progress.activity}{#if progress.teacher_total} · {progress.teacher_current ?? 0} / {progress.teacher_total}{/if}</p>{/if}
          {/if}
          {#if state.error}<pre class="warning" role="alert">{state.error}</pre>{/if}

          {#if state.estimated_peak_disk_gib !== undefined && state.free_disk_gib !== undefined}
            <p class="meta">Estimated peak disk {gib(state.estimated_peak_disk_gib)} · {gib(state.free_disk_gib)} free at dataset review</p>
            <p class="meta">AR teacher cache {gib(state.estimated_teacher_disk_gib ?? 0)} · NAR conditioning {gib(state.estimated_conditioning_gib ?? 0)} · estimated AR system RAM {gib(state.estimated_ar_host_ram_gib ?? 0)}</p>
            {#if state.estimated_ar_vram_gib !== undefined}
              <p class="meta">Estimated planner GPU memory {gib(state.estimated_ar_vram_gib)}{#if state.ar_positions} for its longest example ({state.ar_positions.toLocaleString()} positions){/if}</p>
            {/if}
            {#if state.estimated_peak_disk_gib > state.free_disk_gib}
              <p class="warning">The run may need more space. Free disk space before training or start a new run with a smaller storage mode.</p>
            {/if}
          {/if}
          {#if state.skipped?.length}
            <details>
              <summary>Skipped {state.skipped.length} recording{state.skipped.length === 1 ? "" : "s"}</summary>
              <ul class="skipped">
                {#each state.skipped as entry (entry.path)}
                  <li>{basename(entry.path)} · {Math.round(entry.seconds)} s · {entry.reason}</li>
                {/each}
              </ul>
              <p class="meta">Train on full tracks to use them, or choose a shorter training window.</p>
            </details>
          {/if}
          {#if state.storage_options}
            <details>
              <summary>Compare storage estimates for this dataset</summary>
              <p class="meta">AR teacher disk · cached {gib(state.storage_options.teacher_storage.cache.disk_gib)} · online {gib(state.storage_options.teacher_storage.online.disk_gib)}</p>
              <div class="table">
                <table>
                  <thead><tr><th>NAR conditioning</th><th>Cache disk</th><th>Model weights in VRAM</th></tr></thead>
                  <tbody>
                    {#each Object.entries(state.storage_options.conditioning_storage) as [mode, estimate] (mode)}
                      <tr><td>{mode}</td><td>{gib(estimate.disk_gib)}</td><td>{estimate.model_vram_gib === undefined ? "—" : gib(estimate.model_vram_gib)}</td></tr>
                    {/each}
                  </tbody>
                </table>
              </div>
              <p class="meta">Changing storage modes requires a new run. VRAM estimates here cover weights only.</p>
            </details>
          {/if}
          {#if state.dataset?.length}
            <details>
              <summary>Dataset review{#if state.examples !== undefined}{" · "}{state.train_examples} training windows · {state.validation_examples} heldout · {state.excluded} excluded{/if}</summary>
              <div class="table">
                <table>
                  <thead><tr><th>Recording</th><th>Split</th><th>Caption</th></tr></thead>
                  <tbody>
                    {#each state.dataset as entry (entry.path)}
                      <tr><td>{basename(entry.path)}</td><td>{entry.split === "validation" ? "Heldout" : "Train"}</td><td>{entry.caption}</td></tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            </details>
          {/if}

          {#if report(run, "ar") || report(run, "nar")}
            <div class="grid metrics">
              {#each ["ar", "nar"] as const as expert}
                {@const evaluation = report(run, expert)}
                {@const best = evaluation?.selected ?? evaluation?.best_so_far}
                <div>
                  <strong>{expert === "ar" ? "AR heldout cross-entropy" : "NAR heldout flow MSE"}</strong>
                  {#if best}
                    <p class="meta">{evaluation?.selected ? "Selected" : "Best so far"} step {best.step} · {metric(best.heldout_group_mean)} · {evaluation?.evaluations?.length ?? 0} evaluations</p>
                  {:else}
                    <p class="meta">Waiting for evaluation</p>
                  {/if}
                </div>
              {/each}
            </div>
          {/if}
          {#if state.settings || state.log}
            <details><summary>Resolved settings and log path</summary><pre>{JSON.stringify(state.settings, null, 2)}{state.log ? "\n\n" + state.log : ""}</pre></details>
          {/if}
          {#if state.export}
            <p class="success" role="status">{state.export.name} is available in Yuey’s LoRA list.{#if state.caches_released?.gib} Released {gib(state.caches_released.gib)} of run data.{/if}</p>
          {/if}
          <div class="actions">
            {#if (run.active || status?.supervisingId === run.id) && state.status !== "review" && state.status !== "published"}
              <button type="button" disabled={busy || !!status?.stopping} onclick={() => void runAction("stop")}>Stop and checkpoint</button>
            {:else if !active && state.status !== "published"}
              <button type="button" class="primary" disabled={busy || !canTrain} onclick={() => void runAction("resume")}>Continue run</button>
              {#if !state.dataset?.length}<button type="button" disabled={active || busy} onclick={() => editRunCaptions(run)}>Review source captions</button>{/if}
            {/if}
            {#if !run.active && status?.supervisingId !== run.id}
              <button type="button" class="danger" disabled={busy || active} onclick={() => void deleteRun(run)}>Delete run data</button>
            {/if}
          </div>
        </div>
        {:else if startingTraining || selectedId}
          <p role="status">Starting Yuey training…</p>
        {/if}
        {#if run || startingTraining || selectedId}
          <div class="log-section">
            <div class="log-header">
              <h3 id="yuey-log-title">Log output</h3>
              <div class="log-actions">
                <button type="button" disabled={!displayedLog} onclick={selectLog}>Select all</button>
                <button type="button" disabled={!displayedLog} onclick={() => void copyLog()}>Copy log</button>
                {#if !followLog}<button type="button" onclick={() => void scrollToLatest()}>Scroll to bottom</button>{/if}
              </div>
            </div>
            {#if logMessage}<p class="meta" role="status">{logMessage}</p>{/if}
            <pre class="log-output" aria-labelledby="yuey-log-title" tabindex="-1" bind:this={logOutput}
              onpointerdown={() => { if (displayedLog) followLog = false; }}
              onscroll={handleLogScroll}>{displayedLog || "No output yet."}</pre>
          </div>
        {/if}
      </section>
    </div>
  </div>
{/if}

<style>
  .overlay { position: fixed; inset: 0; z-index: 25; display: grid; place-items: center; padding: 20px; }
  .backdrop { position: absolute; inset: 0; background: #000a; border: 0; }
  .modal { position: relative; width: min(780px, 100%); max-height: 88vh; box-sizing: border-box; overflow: auto; border: 1px solid var(--border); padding: 20px; background: linear-gradient(180deg, #222, #121212); box-shadow: 0 22px 64px #0008; color: var(--text-primary); font-size: 13px; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  h2 { font-size: 20px; margin: 0; }
  h3 { font-size: 14px; margin: 0; }
  p { line-height: 1.5; margin: 8px 0; }
  .meta, small { color: var(--text-secondary); overflow-wrap: anywhere; }
  .warning { color: #ffcb8f; }
  small.invalid { color: #ff8f8f; }
  .full-tracks { align-items: flex-start; margin-top: 12px; }
  .full-tracks span { display: grid; gap: 4px; }
  .full-tracks input { margin: 2px 0 0; padding: 0; flex-shrink: 0; }
  .skipped { margin: 8px 0; padding-left: 18px; color: var(--text-secondary); }
  .experimental { display: flex; align-items: flex-start; gap: 10px; margin-top: 12px; padding: 10px 12px; border: 1px solid #f2c94c66; border-radius: 4px; background: #f2c94c14; color: #f2c94c; line-height: 1.5; }
  .experimental svg { flex-shrink: 0; margin-top: 1px; }
  .experimental span { color: var(--text-primary); }
  .experimental strong { color: #f2c94c; }
  .success { color: #9bd8aa; }
  .notice { display: grid; gap: 8px; padding: 10px; border: 1px solid var(--border); margin-top: 12px; justify-items: start; }
  .history { margin: 14px 0; }
  fieldset, .job-card { min-inline-size: 0; border: 1px solid var(--border); padding: 12px; margin: 0; }
  legend { padding: 0 5px; color: var(--text-secondary); }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 12px; }
  .field { display: flex; flex-direction: column; gap: 5px; margin: 8px 0; min-width: 0; }
  .path-picker, .actions, .check { display: flex; align-items: center; gap: 8px; }
  .check { margin-top: 10px; }
  .path-picker input { flex: 1; min-width: 0; }
  .actions { flex-wrap: wrap; margin-top: 8px; }
  input, select, button { color: inherit; font: inherit; border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px; background: var(--bg-secondary); }
  button { cursor: pointer; }
  button:disabled { cursor: default; opacity: .55; }
  button.primary { background: var(--accent, #af2424); color: white; }
  button.danger { border-color: #b24a4a; color: #ffb1b1; }
  details { padding: 10px 0; margin-top: 8px; border-top: 1px solid var(--border); }
  summary { cursor: pointer; font-weight: 600; }
  .table, pre { max-height: 220px; overflow: auto; }
  table { border-collapse: collapse; width: 100%; text-align: left; }
  th, td { padding: 5px 8px; border-bottom: 1px solid var(--border); overflow-wrap: anywhere; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; }
  .run-output { margin-top: 16px; }
  .log-section { margin-top: 12px; }
  .log-header, .log-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .log-header { justify-content: space-between; margin-bottom: 8px; }
  .log-output { min-height: 112px; max-height: 230px; margin: 0; padding: 10px; border: 1px solid var(--border); background: #101010; user-select: text; }
  .metrics { margin: 10px 0; }
  progress { width: 100%; accent-color: var(--accent); }
  @media (max-width: 620px) { .grid { grid-template-columns: minmax(0, 1fr); } }
</style>
