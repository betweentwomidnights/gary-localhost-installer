<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";

  const wannabe = "yuey::wannabe-v3";
  const authorPage = "https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer";

  interface Model { id: string; status: "available" | "downloading" | "downloaded" | "failed"; }
  interface Progress { model_id: string; progress: number; message: string; error: string | null; }

  export interface YueyGenerationSettings {
    instrumentalMethod: "transfer" | "rest";
    instrumentalAdapter: boolean;
    naturalMaxSeconds: number;
    semanticTokenizer: "mothersuperior-v9" | "wannabe-v3";
    spliceSource: boolean;
  }

  let {
    settings,
    serviceStatus,
    onUpdated,
  }: {
    settings: YueyGenerationSettings;
    serviceStatus: "stopped" | "starting" | "running" | "unhealthy" | "failed";
    onUpdated: (settings: YueyGenerationSettings) => void;
  } = $props();

  // gary4local's defaults. Natural length matches the remote backend, not the
  // server's own 180.
  const defaults: YueyGenerationSettings = {
    instrumentalMethod: "transfer",
    instrumentalAdapter: true,
    naturalMaxSeconds: 96,
    semanticTokenizer: "mothersuperior-v9",
    spliceSource: false,
  };
  const minSeconds = 30;
  const maxSeconds = 600;

  let method: "transfer" | "rest" = $state(defaults.instrumentalMethod);
  let adapter = $state(defaults.instrumentalAdapter);
  let seconds = $state(String(defaults.naturalMaxSeconds));
  let tokenizer: YueyGenerationSettings["semanticTokenizer"] = $state(defaults.semanticTokenizer);
  let splice = $state(defaults.spliceSource);
  let wannabeStatus = $state<Model["status"] | null>(null);
  let progress = $state<Progress | null>(null);
  let downloadError = $state<string | null>(null);
  // Set once a download finishes here: saving restarts yuey with it.
  let justDownloaded = $state(false);
  const downloading = $derived(wannabeStatus === "downloading");
  // Yuey starts with the other one while this isn't downloaded.
  const needsDownload = $derived(tokenizer === "wannabe-v3" && wannabeStatus !== null && wannabeStatus !== "downloaded");
  let saving = $state(false);
  let message: string | null = $state(null);

  $effect(() => {
    method = settings.instrumentalMethod;
    adapter = settings.instrumentalAdapter;
    seconds = String(settings.naturalMaxSeconds);
    tokenizer = settings.semanticTokenizer;
    splice = settings.spliceSource;
  });

  onMount(() => {
    let disposed = false;
    const show = (models: Model[]) => {
      if (disposed) return;
      const next = models.find((model) => model.id === wannabe)?.status ?? null;
      if (wannabeStatus === "downloading" && next === "downloaded") justDownloaded = true;
      wannabeStatus = next;
    };
    const watch = (downloads: Progress[]) => {
      if (!disposed) progress = downloads.find((download) => download.model_id === wannabe) ?? null;
    };
    const listeners = [
      listen<Model[]>("models-updated", ({ payload }) => show(payload)),
      listen<Progress[]>("download-progress", ({ payload }) => watch(payload)),
    ];
    void invoke<Model[]>("get_models").then(show).catch(() => {});
    void invoke<Progress[]>("get_download_progress").then(watch).catch(() => {});
    return () => { disposed = true; for (const listener of listeners) void listener.then((stop) => stop()); };
  });

  async function downloadWannabe() {
    downloadError = null;
    try {
      await invoke("download_model", { modelId: wannabe, serviceId: "yuey" });
    } catch (e: any) {
      downloadError = typeof e === "string" ? e : e?.message || "unknown error";
    }
  }

  function resetDefaults() {
    method = defaults.instrumentalMethod;
    adapter = defaults.instrumentalAdapter;
    seconds = String(defaults.naturalMaxSeconds);
    tokenizer = defaults.semanticTokenizer;
    splice = defaults.spliceSource;
    message = null;
  }

  async function saveSettings() {
    const naturalMaxSeconds = Number(seconds.trim());
    if (!Number.isInteger(naturalMaxSeconds) || naturalMaxSeconds < minSeconds || naturalMaxSeconds > maxSeconds) {
      message = `natural length must be a whole number of seconds from ${minSeconds} to ${maxSeconds}.`;
      return;
    }
    saving = true;
    message = null;
    try {
      const updated = await invoke<{ yueyGeneration: YueyGenerationSettings }>("save_app_settings", {
        settings: {
          yueyGeneration: { instrumentalMethod: method, instrumentalAdapter: adapter, naturalMaxSeconds, semanticTokenizer: tokenizer, spliceSource: splice },
        },
      });
      onUpdated(updated.yueyGeneration);
      if (!needsDownload) justDownloaded = false;
      // The server reads these at launch.
      if (serviceStatus === "running" || serviceStatus === "starting" || serviceStatus === "unhealthy") {
        await invoke("restart_service", { serviceId: "yuey" });
        message = "saved. yuey is restarting.";
      } else {
        message = "saved for the next yuey start.";
      }
    } catch (e: any) {
      message = "Failed: " + (typeof e === "string" ? e : e?.message || "unknown");
    } finally {
      saving = false;
    }
  }
</script>

<div class="generation-panel">
  <div class="panel-title">yuey generation</div>
  <div class="panel-subtitle">defaults for every client; a request that sets one itself still wins</div>

  <div class="field-grid">
    <label
      class="field"
      title="official YuE: the melody moves to the instrument lane, so an instrument plays it. our original: the melody is taken out and only the backing part is left, which is usually sparser. both only apply with instrumental on."
    >
      <span>instrumental method</span>
      <select bind:value={method}>
        <option value="transfer">official YuE</option>
        <option value="rest">our original</option>
      </select>
      <small>
        official YuE moves the sung or planned melody onto an instrument. our
        original takes it out and keeps only the backing part.
      </small>
    </label>
    <label class="field">
      <span>natural length, seconds</span>
      <input bind:value={seconds} inputmode="numeric" placeholder="96" />
      <small>
        The longest song yuey picks for itself when no bar count is set,
        {minSeconds} to {maxSeconds}. A continuation counts its source toward
        this, leaving at least 10 seconds for new music, and a remix source
        can't be longer than this.
      </small>
    </label>
    <div class="field wide">
      <label class="field">
        <span>audio tokenizer</span>
        <select bind:value={tokenizer}>
          <option value="mothersuperior-v9">mothersuperior v9</option>
          <option value="wannabe-v3">wannabe v3</option>
        </select>
      </label>
      <small>
        How yuey hears a recording when it continues the audio itself. In our
        tests wannabe v3 stayed closer to the recording. They write different
        music from the same clip, so it's worth trying both.
      </small>
      {#if downloading}
        <small role="status">{progress?.message ?? "Starting download..."}</small>
        <div class="progress-bar"><div class="progress-fill" style="width: {Math.round((progress?.progress ?? 0) * 100)}%"></div></div>
      {:else if needsDownload}
        <div class="actions tokenizer-download">
          <button class="accent" onclick={downloadWannabe}>{wannabeStatus === "failed" ? "try again" : "download wannabe v3"}</button>
          <small>
            1.7 GB, from <button type="button" class="link" onclick={() => void invoke("open_url", { url: authorPage })}>its author, ManyOtherFunctions</button>.
            Yuey uses mothersuperior v9 until it's here.
          </small>
        </div>
      {:else if justDownloaded && tokenizer === "wannabe-v3"}
        <small role="status">wannabe v3 is ready. save to start using it.</small>
      {/if}
      {#if downloadError ?? progress?.error}
        <small class="error" role="alert">{downloadError ?? progress?.error}</small>
      {/if}
    </div>
    <label class="check-field wide">
      <input type="checkbox" bind:checked={splice} />
      <span>
        <strong>keep my recording</strong>
        <small>
          Puts your own audio back over the start of an audio continuation, and
          renders the new music from it. When this is off, you hear yuey's
          version of your recording there instead.
        </small>
      </span>
    </label>
    <label class="check-field wide">
      <input type="checkbox" bind:checked={adapter} />
      <span>
        <strong>instrumental adapter</strong>
        <small>
          Adds the instrumental LoRA, trained for instrumental renders, to
          instrumental jobs when it is downloaded. Turn it off to compare.
        </small>
      </span>
    </label>
  </div>

  <div class="actions">
    <button class="accent" onclick={saveSettings} disabled={saving}>save</button>
    <button onclick={resetDefaults} disabled={saving}>defaults</button>
    {#if message}
      <span class="message">{message}</span>
    {/if}
  </div>
</div>

<style>
  .generation-panel {
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    background: #1b2024;
  }

  .panel-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .panel-subtitle {
    margin-top: 3px;
    font-size: 11px;
    color: var(--text-secondary);
  }

  .field-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-top: 10px;
  }

  .field {
    display: flex;
    flex-direction: column;
    gap: 5px;
    min-width: 0;
  }

  .wide {
    grid-column: 1 / -1;
  }

  .field span {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
  }

  .field input,
  .field select {
    width: 100%;
    min-width: 0;
    padding: 5px 7px;
    border: 1px solid var(--border);
    background: var(--bg-panel);
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-size: 11px;
    outline: none;
  }

  .field input:focus,
  .field select:focus {
    border-color: var(--accent);
  }

  .field input::placeholder {
    color: var(--text-muted);
  }

  .field small {
    color: var(--text-muted);
    font-size: 10px;
    line-height: 1.35;
  }

  .tokenizer-download {
    margin-top: 2px;
  }

  .actions .link {
    padding: 0;
    border: 0;
    background: none;
    color: var(--accent);
    font: inherit;
    text-decoration: underline;
    cursor: pointer;
  }

  .progress-bar {
    height: 4px;
    border-radius: 2px;
    background: var(--border);
    overflow: hidden;
  }

  .progress-fill {
    height: 100%;
    background: var(--accent);
  }

  .field small.error {
    color: var(--red);
    overflow-wrap: anywhere;
  }

  .check-field {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    min-width: 0;
    color: var(--text-secondary);
    font-size: 10px;
  }

  .check-field input {
    margin-top: 2px;
    accent-color: var(--accent);
  }

  .check-field span {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .check-field strong {
    color: var(--text-secondary);
    font-size: 10px;
    text-transform: uppercase;
  }

  .check-field small {
    color: var(--text-muted);
    font-size: 10px;
    line-height: 1.35;
  }

  .actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
  }

  .actions button {
    padding: 4px 10px;
    font-size: 10px;
  }

  .message {
    min-width: 0;
    color: var(--text-secondary);
    font-size: 10px;
  }
</style>
