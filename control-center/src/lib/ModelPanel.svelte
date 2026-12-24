<script lang="ts">
  import PrecisionPicker from "./PrecisionPicker.svelte";
  import { shownPrecision } from "./modelPrecision";
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";
  import TokenPermissionHelp from "./TokenPermissionHelp.svelte";
  import Sa3NativeModels from "./Sa3NativeModels.svelte";
  import NativeTierModels from "./NativeTierModels.svelte";
  import NativeVariantModels from "./NativeVariantModels.svelte";
  import { variantLayouts } from "./nativeVariants";
  import { chooseYueyTier, loadYueyTiers } from "./yueyTiers";

  interface ModelEntry {
    id: string;
    display_name: string;
    service: string;
    size_category: string | null;
    group: string | null;
    epoch: number | null;
    status: "available" | "downloading" | "downloaded" | "failed";
    downloaded_bytes: number | null;
  }

  interface DownloadProgress {
    model_id: string;
    progress: number;
    status: string;
    message: string;
    error: string | null;
  }

  interface ModelRemovalResult {
    modelId: string;
    removedBytes: number;
  }

  interface NativeRuntimeInfo {
    installed: boolean;
    backend: string | null;
    recommendedEncoding: string | null;
  }

  let { serviceId, serviceRuntime = "python", hasMigration = false, pythonRetired = false, onBack }: {
    serviceId: string;
    serviceRuntime?: "python" | "native";
    hasMigration?: boolean;
    /** Sets up on C++ only, so it has no Python models to offer. */
    pythonRetired?: boolean;
    onBack: () => void;
  } = $props();

  let models: ModelEntry[] = $state([]);
  let progress: Map<string, DownloadProgress> = $state(new Map());
  let filterSize: string = $state("all");
  let removingModelId: string | null = $state(null);
  let modelActionError: string | null = $state(null);
  let modelActionMessage: string | null = $state(null);
  // A download refused because another one was running: the refusal stops
  // applying once nothing is downloading, so it goes away then.
  let errorClearsWhenIdle = $state(false);
  const anyDownloading = () => models.some((model) => model.status === "downloading");
  $effect(() => {
    if (errorClearsWhenIdle && !anyDownloading()) {
      modelActionError = null;
      errorClearsWhenIdle = false;
    }
  });

  // Jerry finetune state
  let finetuneRepo: string = $state("thepatch/jerry_grunge");
  let fetchingCheckpoints: boolean = $state(false);
  let fetchError: string | null = $state(null);

  const isJerry = $derived(serviceId === "stable-audio");
  const isSa3 = $derived(serviceId === "sa3");
  const isCarey = $derived(serviceId === "carey");
  const isYuey = $derived(serviceId === "yuey");

  // yuey: which tier the runtime check recommends, and which one it launches with.
  let yueyRuntime: NativeRuntimeInfo | null = $state(null);
  let yueyPicked = $state<string | null>(null);
  let yueyActiveEncoding: string | null = $state(null);
  let yueyBusy = $state(false);

  async function loadYueyState() {
    if (!isYuey) return;
    try {
      yueyRuntime = await invoke<NativeRuntimeInfo>("get_native_runtime_info", { serviceId: "yuey" });
      yueyActiveEncoding = (await loadYueyTiers()).active;
    } catch (e) {
      console.error("Failed to load yuey runtime state:", e);
    }
  }

  async function useYueyTier(encoding: string) {
    yueyBusy = true;
    modelActionError = null;
    modelActionMessage = null;
    try {
      modelActionMessage = await chooseYueyTier(encoding);
      await loadYueyState();
    } catch (e) {
      modelActionError = e instanceof Error ? e.message : String(e);
    } finally {
      yueyBusy = false;
    }
  }

  function yueyEncodingOf(model: ModelEntry): string {
    return model.id.replace("yuey::", "");
  }

  async function loadModels() {
    try {
      models = await invoke<ModelEntry[]>("get_models");
    } catch (e) {
      console.error("Failed to load models:", e);
    }
  }

  async function startDownload(modelId: string) {
    modelActionError = null;
    modelActionMessage = null;
    errorClearsWhenIdle = false;
    try {
      await invoke("download_model", { modelId, serviceId });
      await loadModels();
      await loadProgress();
    } catch (e) {
      console.error("Download failed:", e);
      modelActionError = e instanceof Error ? e.message : String(e);
      errorClearsWhenIdle = anyDownloading();
    }
  }

  async function loadProgress() {
    const downloads = await invoke<DownloadProgress[]>("get_download_progress");
    progress = new Map(downloads.map((download) => [download.model_id, download]));
  }

  function formatBytes(bytes: number): string {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
  }

  const serviceOwnerLabel: Record<string, string> = {
    carey: "carey",
    melodyflow: "terry",
    gary: "gary",
    "stable-audio": "jerry",
    sa3: "sa3",
    foundation: "Foundation-1",
    yuey: "yuey",
    darius: "darius",
    acemusic: "acemusic",
  };

  function canRemoveModel(model: ModelEntry): boolean {
    if (!(serviceId in serviceOwnerLabel)) return false;
    if (serviceId === "carey") return model.id.startsWith("carey::");
    // Jerry's finetunes are "repo::filename" and are removed file by file, so
    // a composite id is fine here too.
    return true;
  }

  async function removeManagedModel(model: ModelEntry) {
    const owner = serviceOwnerLabel[serviceId] ?? serviceId;
    const confirmed = window.confirm(
      `Remove ${model.display_name} from this runtime storage?\n\n` +
      `${owner} must be stopped. You can download this model again later.`
    );
    if (!confirmed) return;

    removingModelId = model.id;
    modelActionError = null;
    modelActionMessage = null;
    try {
      const result = await invoke<ModelRemovalResult>("remove_model", {
        modelId: model.id,
        serviceId,
      });
      modelActionMessage = result.removedBytes > 0
        ? `removed ${model.display_name} (${formatBytes(result.removedBytes)})`
        : `${model.display_name} was already removed`;
      await loadModels();
    } catch (e) {
      modelActionError = e instanceof Error ? e.message : String(e);
    } finally {
      removingModelId = null;
    }
  }

  async function fetchCheckpoints() {
    const repo = finetuneRepo.trim();
    if (!repo) return;

    fetchingCheckpoints = true;
    fetchError = null;
    try {
      await invoke<string[]>("fetch_jerry_checkpoints", { repo });
      await loadModels();
    } catch (e: any) {
      fetchError = typeof e === "string" ? e : e?.message || "Failed to fetch checkpoints";
      console.error("Fetch checkpoints failed:", e);
    } finally {
      fetchingCheckpoints = false;
    }
  }

  onMount(() => {
    loadModels();
    loadYueyState();
    void loadProgress().catch((error) => console.error("Failed to load download progress:", error));

    const unlistenModels = listen<ModelEntry[]>("models-updated", (event) => {
      models = event.payload;
    });

    const unlistenProgress = listen<DownloadProgress[]>("download-progress", (event) => {
      const newMap = new Map<string, DownloadProgress>();
      for (const p of event.payload) {
        newMap.set(p.model_id, p);
      }
      progress = newMap;
    });

    let polling = false;
    const pollTimer = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        await loadProgress();
        await loadModels();
        // A finished tier download can change which tier yuey launches with.
        await loadYueyState();
      } catch (_) {}
      finally { polling = false; }
    }, 3000);

    return () => {
      clearInterval(pollTimer);
      unlistenModels.then((fn) => fn());
      unlistenProgress.then((fn) => fn());
    };
  });

  // A migrating service other than SA3 shows its native components in their
  // own section; its Python models go once it runs native.
  const hasTierModels = $derived(hasMigration && !isSa3);
  // Python models only matter while the service can still run Python.
  const pythonModels = $derived(serviceRuntime !== "native" && !pythonRetired);
  let nativeModels = $derived(models.filter((m) => m.service === serviceId && m.size_category === "native"));

  // Filter models belonging to this service
  let serviceModels = $derived(
    models.filter((m) => m.service === serviceId
      && (!isSa3 || pythonModels || m.id.startsWith("sa3-native::"))
      && (!hasTierModels || (m.size_category !== "native" && pythonModels)))
  );

  // For Jerry: separate base models from finetune checkpoints
  let baseModels = $derived(
    serviceModels.filter((m) => m.size_category === "base")
  );
  let finetuneModels = $derived(
    serviceModels.filter((m) => m.size_category === "finetune")
  );
  let careySharedModels = $derived(
    serviceModels.filter((m) => m.size_category === "shared")
  );
  let careyLmModels = $derived(
    serviceModels.filter((m) => m.size_category === "lm")
  );
  let careyDitModels = $derived(
    serviceModels.filter((m) => m.size_category === "dit")
  );
  let yueyShared = $derived(
    serviceModels.filter((m) => m.size_category === "shared")
  );
  let yueyTiers = $derived(
    serviceModels.filter((m) => m.size_category === "tier")
  );
  let yueyTokenizers = $derived(
    serviceModels.filter((m) => m.size_category === "tokenizer")
  );
  const yueyPrecisionOptions = $derived(yueyTiers.map((model) => ({ value: yueyEncodingOf(model), status: model.status })));
  const yueyShown = $derived.by(() => shownPrecision(yueyPrecisionOptions, yueyPicked, yueyActiveEncoding, yueyRuntime?.recommendedEncoding));
  const yueyVisible = $derived(yueyTiers.filter((model) => yueyEncodingOf(model) === yueyShown));
  let sa3Models = $derived(
    serviceModels.filter((m) =>
      m.size_category === "model" ||
      m.size_category === "text" ||
      m.size_category === "decoder"
    )
  );

  let filteredModels = $derived(
    filterSize === "all"
      ? serviceModels
      : serviceModels.filter((m) => m.size_category === filterSize)
  );

  let downloadedCount = $derived(serviceModels.filter((m) => m.status === "downloaded").length);
  let downloadedBytes = $derived(
    serviceModels.reduce((total, model) => total + (model.downloaded_bytes ?? 0), 0)
  );
  let activeDownloads = $derived(serviceModels.filter((m) => m.status === "downloading").length);

  function getProgress(modelId: string): DownloadProgress | undefined {
    return progress.get(modelId);
  }

  // Derive service display name
  let serviceLabel = $derived(
    serviceId === "gary" ? "gary (musicgen)" :
    serviceId === "melodyflow" ? "terry (melodyflow)" :
    serviceId === "stable-audio" ? "jerry (stable audio)" :
    serviceId === "sa3" ? "sa3 (stable audio 3)" :
    serviceId === "carey" ? "carey (ace-step)" :
    serviceId === "foundation" ? "foundation-1" :
    serviceId === "yuey" ? "yuey (yue2)" :
    serviceId === "darius" ? "darius (magenta realtime 3)" :
    serviceId
  );

  const statusLabels: Record<string, string> = {
    available: "Download",
    downloading: "Downloading...",
    downloaded: "Downloaded",
    failed: "Retry",
  };

  const sizeOrder = ["small", "medium", "large"];

  // Check which sizes exist for this service
  let availableSizes = $derived(
    [...new Set(serviceModels.map(m => m.size_category).filter(Boolean))] as string[]
  );
</script>

<div class="model-panel">
  <div class="panel-header">
    <div class="header-top">
      <button class="back-btn" onclick={onBack}>&larr; Back to logs</button>
    </div>
    <div class="header-info">
      <h2>{serviceLabel} models</h2>
      <span class="count">{downloadedCount}/{serviceModels.length} downloaded</span>
      {#if downloadedBytes > 0}
        <span class="count">{formatBytes(downloadedBytes)} on disk</span>
      {/if}
      {#if activeDownloads > 0}
        <span class="active-badge">{activeDownloads} downloading</span>
      {/if}
    </div>
    {#if !isJerry && !isSa3 && !isCarey && !isYuey && availableSizes.length > 1}
      <div class="filters">
        <button class:active={filterSize === "all"} onclick={() => filterSize = "all"}>All</button>
        {#each sizeOrder as size}
          {#if availableSizes.includes(size)}
            <button class:active={filterSize === size} onclick={() => filterSize = size}>{size}</button>
          {/if}
        {/each}
      </div>
    {/if}
  </div>

  <div class="model-list">
    {#if modelActionMessage}
      <div class="model-action-message" role="status">{modelActionMessage}</div>
    {/if}
    {#if modelActionError}
      <div class="model-action-error" role="alert">{modelActionError}</div>
    {/if}
    {#if isJerry}
      {#if hasTierModels}
        <NativeTierModels {serviceId} models={nativeModels} {progress} nativeSelected={serviceRuntime === "native" || pythonRetired} onDownload={startDownload} onRemove={(id) => { const model = models.find((entry) => entry.id === id); if (model) void removeManagedModel(model); }} removingId={removingModelId} />
      {/if}
      <!-- Jerry's Python models go once it runs native. -->
      {#if pythonModels}
      {#if hasTierModels}<div class="size-label">Python models</div>{/if}
      <!-- Jerry: Base model section -->
      <div class="size-group">
        <div class="size-label">base model</div>
        {#each baseModels as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.id}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded" && canRemoveModel(model)}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:downloaded={model.status === "downloaded"}
                class:failed={model.status === "failed"}
                disabled={model.status === "downloading" || model.status === "downloaded"}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      <!-- Jerry: Finetune section -->
      <div class="size-group">
        <div class="size-label">finetune checkpoints</div>
        <div class="finetune-input">
          <input
            type="text"
            bind:value={finetuneRepo}
            placeholder="hugging face repo (e.g. thepatch/jerry_grunge)"
            onkeydown={(e) => e.key === "Enter" && fetchCheckpoints()}
          />
          <button
            class="fetch-btn"
            onclick={fetchCheckpoints}
            disabled={fetchingCheckpoints || !finetuneRepo.trim()}
          >
            {fetchingCheckpoints ? "Fetching..." : "Fetch Checkpoints"}
          </button>
        </div>
        {#if fetchError}
          <div class="fetch-error">{fetchError}</div>
        {/if}
        {#if finetuneModels.length > 0}
          {#each finetuneModels as model}
            {@const prog = getProgress(model.id)}
            <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
              <div class="model-info">
                <span class="model-name">{model.display_name}</span>
                <span class="model-path">{model.group || ""}</span>
                {#if model.status === "downloaded" && model.downloaded_bytes}
                  <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
                {/if}
                {#if prog?.error}
                  <span class="download-error">{prog.error}</span>
                {/if}
              </div>
              {#if model.status === "downloading" && prog}
                <div class="download-progress">
                  <div class="progress-bar">
                    <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                  </div>
                  <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
                </div>
              {:else if model.status === "downloaded" && canRemoveModel(model)}
                <button
                  class="remove-btn"
                  disabled={removingModelId !== null}
                  onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
                >
                  {removingModelId === model.id ? "removing..." : "remove"}
                </button>
              {:else}
                <button
                  class="dl-btn accent"
                  class:downloaded={model.status === "downloaded"}
                  class:failed={model.status === "failed"}
                  disabled={model.status === "downloading" || model.status === "downloaded"}
                  onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
                >
                  {statusLabels[model.status] || "Download"}
                </button>
              {/if}
            </div>
          {/each}
        {:else if !fetchingCheckpoints}
          <div class="finetune-hint">
            Enter a HuggingFace repo ID and click "Fetch Checkpoints" to see available .ckpt files.
            jerry must be running to fetch checkpoints.
          </div>
        {/if}
      </div>
      {/if}

    {:else if isSa3}
      <Sa3NativeModels models={serviceModels} {progress} nativeSelected={serviceRuntime === "native" || pythonRetired} onDownload={startDownload} onRemove={(id) => { const model = models.find((entry) => entry.id === id); if (model) void removeManagedModel(model); }} removingId={removingModelId} />
      {#if pythonModels}
      <div class="size-group">
        <div class="size-label">Python models and optional components</div>
        <div class="carey-hint">
          Download the inference model first. The base model is only needed for LoRA training,
          and the decoder squeak fix is optional. Downloads reuse the saved Hugging Face token.
          Accept gated model terms and give fine-grained tokens public gated-repository read access
          <TokenPermissionHelp />.
        </div>
        {#each sa3Models as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.id}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded" && canRemoveModel(model)}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:downloaded={model.status === "downloaded"}
                class:failed={model.status === "failed"}
                disabled={model.status === "downloading" || model.status === "downloaded"}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      {/if}
    {:else if isCarey}
      {#if hasTierModels}
        <NativeVariantModels {serviceId} layout={variantLayouts.carey} models={nativeModels} {progress} nativeSelected={serviceRuntime === "native" || pythonRetired} onDownload={startDownload} onRemove={(id) => { const model = models.find((entry) => entry.id === id); if (model) void removeManagedModel(model); }} removingId={removingModelId} />
      {/if}
      <!-- Carey's Python models go once it runs native. -->
      {#if pythonModels}
      {#if hasTierModels}<div class="size-label">Python models</div>{/if}
      <!-- Carey: shared components -->
      <div class="size-group">
        <div class="size-label">shared components</div>
        <div class="carey-hint">
          download these once for every carey setup.
          models are stored in services/carey/checkpoints/.
        </div>
        {#each careySharedModels as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.id.replace("carey::", "")}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={model.status === "downloading" || removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      <div class="size-group">
        <div class="size-label">captioner LMs</div>
        <div class="carey-hint">
          used by understand_music to draft captions, genres, BPM, and key. 1.7B is the sweet spot when it fits; 4B is for larger GPUs.
        </div>
        {#each careyLmModels as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.id.replace("carey::", "")}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={model.status === "downloading" || removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      <div class="size-group">
        <div class="size-label">dit models</div>
        <div class="carey-hint">
          base, sft, and turbo cover the regular carey flow.
          lego uses the active base family and hides turbo/sft choices.
          only turbo is fixed to 8 steps and cfg 1.0. sft behaves like base.
          xl-base, xl-sft, and xl-turbo are optional. we recommend 16 GB of GPU VRAM before enabling xl mode.
        </div>
        {#each careyDitModels as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.id.replace("carey::", "")}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={model.status === "downloading" || removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>
      {/if}

    {:else if isYuey}
      <div class="size-group">
        <div class="size-label">shared components</div>
        <div class="carey-hint">
          every tier needs these: the VAE and tokenizer to render audio, SheetSage2 to
          transcribe for cover and continue, and the adapters for instrumental and audio
          continuation. the weights are CC BY-NC 4.0.
        </div>
        {#each yueyShared as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.group || ""}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if model.status === "downloading" && prog?.message}
                <span class="model-size">{prog.message}</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      <div class="size-group">
        <div class="size-label">generation tier</div>
        <div class="carey-hint">
          choose a precision to view or download it. A single downloaded precision is used automatically. Use chooses between multiple downloaded precisions and restarts yuey if it is running.
          {#if yueyRuntime?.recommendedEncoding}
            the runtime check recommends {yueyRuntime.recommendedEncoding} for this GPU.
          {:else}
            install the runtime to get a recommendation for this GPU; Q4_K_M suits 8 GB cards.
          {/if}
          {#if yueyActiveEncoding}
            yuey launches with {yueyActiveEncoding}.
          {/if}
        </div>
        {#each yueyVisible as model (model.id)}
          {@const prog = getProgress(model.id)}
          {@const encoding = yueyEncodingOf(model)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">
                YuE
                <PrecisionPicker label="YuE" value={yueyShown} options={yueyPrecisionOptions} active={yueyActiveEncoding}
                  recommended={yueyRuntime?.recommendedEncoding} disabled={yueyBusy || removingModelId !== null || yueyTiers.some((item) => item.status === "downloading")}
                  onChange={(value) => yueyPicked = value} />
                {#if yueyRuntime?.recommendedEncoding === encoding}
                  <span class="tier-badge">recommended</span>
                {/if}
                {#if yueyActiveEncoding === encoding}
                  <span class="tier-badge active">active</span>
                {/if}
              </span>
              <span class="model-path">{model.group || ""}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if model.status === "downloading" && prog?.message}
                <span class="model-size">{prog.message}</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <div class="tier-actions">
                {#if yueyTiers.filter((item) => item.status === "downloaded").length > 1 && yueyActiveEncoding !== encoding}
                  <button
                    class="dl-btn accent"
                    disabled={yueyBusy || removingModelId !== null || yueyShared.some((item) => item.status !== "downloaded")} title="Select this precision; restarts yuey if it is running"
                    onclick={(e) => { e.stopPropagation(); useYueyTier(encoding); }}
                  >
                    use
                  </button>
                {/if}
                <button
                  class="remove-btn"
                  disabled={removingModelId !== null}
                  onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
                >
                  {removingModelId === model.id ? "removing..." : "remove"}
                </button>
              </div>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>

      <div class="size-group">
        <div class="size-label">optional audio tokenizer</div>
        <div class="carey-hint">
          another way for yuey to hear a recording it continues. it downloads from its author's
          Hugging Face page and is converted here. choose it under yuey generation.
        </div>
        {#each yueyTokenizers as model}
          {@const prog = getProgress(model.id)}
          <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
            <div class="model-info">
              <span class="model-name">{model.display_name}</span>
              <span class="model-path">{model.group || ""}</span>
              {#if model.status === "downloaded" && model.downloaded_bytes}
                <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
              {/if}
              {#if model.status === "downloading" && prog?.message}
                <span class="model-size">{prog.message}</span>
              {/if}
              {#if prog?.error}
                <span class="download-error">{prog.error}</span>
              {/if}
            </div>
            {#if model.status === "downloading" && prog}
              <div class="download-progress">
                <div class="progress-bar">
                  <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                </div>
                <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
              </div>
            {:else if model.status === "downloaded"}
              <button
                class="remove-btn"
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
              >
                {removingModelId === model.id ? "removing..." : "remove"}
              </button>
            {:else}
              <button
                class="dl-btn accent"
                class:failed={model.status === "failed"}
                disabled={removingModelId !== null}
                onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
              >
                {statusLabels[model.status] || "Download"}
              </button>
            {/if}
          </div>
        {/each}
      </div>
    {:else}
      {#if hasTierModels && variantLayouts[serviceId]}
        <NativeVariantModels {serviceId} layout={variantLayouts[serviceId]} models={nativeModels} {progress} nativeSelected={serviceRuntime === "native" || pythonRetired} onDownload={startDownload} onRemove={(id) => { const model = models.find((entry) => entry.id === id); if (model) void removeManagedModel(model); }} removingId={removingModelId} />
        {#if serviceModels.length}<div class="size-label">Python models</div>{/if}
      {:else if hasTierModels}
        <NativeTierModels {serviceId} models={nativeModels} {progress} nativeSelected={serviceRuntime === "native" || pythonRetired} onDownload={startDownload} onRemove={(id) => { const model = models.find((entry) => entry.id === id); if (model) void removeManagedModel(model); }} removingId={removingModelId} />
        {#if serviceModels.length}<div class="size-label">Python models</div>{/if}
      {/if}
      <!-- Gary / other services: grouped by size -->
      {#if serviceModels.length === 0 && !hasTierModels}
        <div class="empty">
          <p>No models configured for this service yet.</p>
        </div>
      {:else}
        {#each sizeOrder as size}
          {@const sizeModels = filteredModels.filter(m => m.size_category === size)}
          {#if sizeModels.length > 0}
            <div class="size-group">
              <div class="size-label">{size}</div>
              {#each sizeModels as model}
                {@const prog = getProgress(model.id)}
                <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
                  <div class="model-info">
                    <span class="model-name">{model.display_name}</span>
                    <span class="model-path">{model.id}</span>
                    {#if model.status === "downloaded" && model.downloaded_bytes}
                      <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
                    {/if}
                    {#if prog?.error}
                      <span class="download-error">{prog.error}</span>
                    {/if}
                  </div>

                  {#if model.status === "downloading" && prog}
                    <div class="download-progress">
                      <div class="progress-bar">
                        <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                      </div>
                      <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
                    </div>
                  {:else if model.status === "downloaded" && canRemoveModel(model)}
                    <button
                      class="remove-btn"
                      disabled={removingModelId !== null}
                      onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
                    >
                      {removingModelId === model.id ? "removing..." : "remove"}
                    </button>
                  {:else}
                    <button
                      class="dl-btn accent"
                      class:downloaded={model.status === "downloaded"}
                      class:failed={model.status === "failed"}
                      disabled={model.status === "downloading" || model.status === "downloaded"}
                      onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
                    >
                      {statusLabels[model.status] || "Download"}
                    </button>
                  {/if}
                </div>
              {/each}
            </div>
          {/if}
        {/each}
        <!-- Models without size category -->
        {@const uncategorized = filteredModels.filter(m => !m.size_category || !sizeOrder.includes(m.size_category))}
        {#if uncategorized.length > 0}
          <div class="size-group">
            <div class="size-label">models</div>
            {#each uncategorized as model}
              {@const prog = getProgress(model.id)}
              <div class="model-row" class:downloaded={model.status === "downloaded"} class:downloading={model.status === "downloading"}>
                <div class="model-info">
                  <span class="model-name">{model.display_name}</span>
                  <span class="model-path">{serviceId === "darius" ? model.group : model.id}</span>
                  {#if model.status === "downloaded" && model.downloaded_bytes}
                    <span class="model-size">{formatBytes(model.downloaded_bytes)} on disk</span>
                  {/if}
                  {#if prog?.error}
                    <span class="download-error">{prog.error}</span>
                  {/if}
                </div>
                {#if model.status === "downloading" && prog}
                  <div class="download-progress">
                    <div class="progress-bar">
                      <div class="progress-fill" style="width: {Math.round(prog.progress * 100)}%"></div>
                    </div>
                    <span class="progress-pct">{Math.round(prog.progress * 100)}%</span>
                  </div>
                {:else if model.status === "downloaded" && canRemoveModel(model)}
                  <button
                    class="remove-btn"
                    disabled={removingModelId !== null}
                    onclick={(e) => { e.stopPropagation(); removeManagedModel(model); }}
                  >
                    {removingModelId === model.id ? "removing..." : "remove"}
                  </button>
                {:else}
                  <button
                    class="dl-btn accent"
                    class:downloaded={model.status === "downloaded"}
                    class:failed={model.status === "failed"}
                    disabled={model.status === "downloading" || model.status === "downloaded"}
                    onclick={(e) => { e.stopPropagation(); startDownload(model.id); }}
                  >
                    {statusLabels[model.status] || "Download"}
                  </button>
                {/if}
              </div>
            {/each}
          </div>
        {/if}
      {/if}
    {/if}
  </div>
</div>

<style>
  .model-panel {
    display: flex;
    flex-direction: column;
    height: 100%;
  }

  .panel-header {
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--bg-secondary);
  }

  .header-top {
    margin-bottom: 6px;
  }

  .back-btn {
    font-size: 11px;
    padding: 2px 8px;
    border: none;
    background: transparent;
    color: var(--text-secondary);
    cursor: pointer;
  }

  .back-btn:hover {
    color: var(--text-primary);
  }

  .header-info {
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 6px;
  }

  .header-info h2 {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .count {
    font-size: 11px;
    color: var(--text-secondary);
    font-family: var(--font-mono);
  }

  .active-badge {
    font-size: 10px;
    padding: 1px 6px;
    background: var(--accent);
    color: white;
    border-radius: 3px;
    font-family: var(--font-mono);
  }

  .tier-badge {
    margin-left: 6px;
    font-size: 9px;
    padding: 1px 5px;
    border: 1px solid var(--text-secondary);
    border-radius: 3px;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    vertical-align: middle;
  }

  .tier-badge.active {
    border-color: var(--accent);
    color: var(--accent);
  }

  .tier-actions {
    display: flex;
    gap: 6px;
    flex-shrink: 0;
  }

  .filters {
    display: flex;
    gap: 4px;
  }

  .filters button {
    font-size: 10px;
    padding: 2px 8px;
    border-radius: 3px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--text-secondary);
    cursor: pointer;
  }

  .filters button.active {
    background: var(--accent);
    border-color: var(--accent);
    color: white;
  }

  .model-list {
    flex: 1;
    overflow-y: auto;
    padding: 8px 0;
  }

  .model-action-message,
  .model-action-error {
    padding: 6px 16px;
    font-size: 11px;
    line-height: 1.4;
    user-select: text;
  }

  .model-action-message {
    color: var(--green);
  }

  .model-action-error {
    color: var(--red);
  }

  .empty {
    padding: 40px 20px;
    text-align: center;
    color: var(--text-muted);
    font-size: 12px;
  }

  .size-group {
    margin-bottom: 4px;
  }

  .size-label {
    padding: 4px 16px;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--text-muted);
  }

  .model-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 16px;
    gap: 8px;
    transition: background 0.1s;
  }

  .model-row:hover {
    background: var(--bg-hover);
  }


  .model-info {
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 0;
    flex: 1;
  }

  .model-name {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .model-path {
    font-size: 10px;
    color: var(--text-muted);
    font-family: var(--font-mono);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .model-size {
    font-size: 10px;
    color: var(--text-secondary);
    font-family: var(--font-mono);
  }

  .dl-btn {
    flex-shrink: 0;
    font-size: 10px;
    padding: 3px 10px;
    border: 1px solid var(--border);
    border-radius: 3px;
    background: var(--accent);
    border-color: var(--accent);
    color: white;
    cursor: pointer;
  }

  .dl-btn:hover:not(:disabled) {
    background: var(--accent);
    border-color: var(--accent);
    color: white;
  }

  .dl-btn.downloaded {
    background: var(--bg-panel);
    color: var(--green);
    border-color: var(--green);
    opacity: 0.6;
    cursor: default;
  }

  .dl-btn.failed {
    color: white;
    border-color: var(--red);
  }

  .dl-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .remove-btn {
    flex-shrink: 0;
    font-size: 10px;
    padding: 3px 10px;
    border: 1px solid var(--red);
    border-radius: 3px;
    background: transparent;
    color: var(--red);
    cursor: pointer;
  }

  .remove-btn:hover:not(:disabled) {
    background: var(--red);
    color: white;
  }

  .remove-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .download-progress {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
    width: 140px;
  }

  .progress-bar {
    flex: 1;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    overflow: hidden;
  }

  .progress-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 2px;
    transition: width 0.3s ease;
  }

  .progress-pct {
    font-size: 10px;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    width: 28px;
    text-align: right;
  }

  /* Jerry finetune input styles */
  .finetune-input {
    display: flex;
    gap: 6px;
    padding: 6px 16px;
    align-items: center;
  }

  .finetune-input input {
    flex: 1;
    font-size: 11px;
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 3px;
    background: var(--bg-panel);
    color: var(--text-primary);
    font-family: var(--font-mono);
    outline: none;
  }

  .finetune-input input:focus {
    border-color: var(--accent);
  }

  .finetune-input input::placeholder {
    color: var(--text-muted);
  }

  .fetch-btn {
    flex-shrink: 0;
    font-size: 10px;
    padding: 5px 12px;
    border: 1px solid var(--accent);
    border-radius: 3px;
    background: transparent;
    color: var(--accent);
    cursor: pointer;
    white-space: nowrap;
  }

  .fetch-btn:hover:not(:disabled) {
    background: var(--accent);
    color: white;
  }

  .fetch-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .fetch-error {
    padding: 4px 16px;
    font-size: 11px;
    color: var(--red);
  }

  .download-error {
    color: var(--red);
    font-size: 10px;
    line-height: 1.35;
    overflow-wrap: anywhere;
    user-select: text;
  }

  .finetune-hint {
    padding: 12px 16px;
    font-size: 11px;
    color: var(--text-muted);
    line-height: 1.5;
  }

  .carey-hint {
    padding: 4px 16px 8px;
    font-size: 11px;
    color: var(--text-muted);
    line-height: 1.4;
  }

</style>
