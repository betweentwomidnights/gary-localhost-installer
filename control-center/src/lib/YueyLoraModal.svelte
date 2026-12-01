<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { open as openDialog } from "@tauri-apps/plugin-dialog";
  import { rememberedDialogDirectory, rememberDialogSelection } from "./dialogMemory";
  import { yueyCaptionStyle } from "./yueyCaptions";

  // Yuey's LoRAs: styles trained in gary4local and YuE2 adapters imported
  // from elsewhere. An import is converted by the runtime's yue2-lora-convert
  // straight into Yuey's model folder, so the plugin's LoRA menu lists it
  // without a restart. Each part's strength is baked in at import; the
  // plugin's one strength slider then scales the whole style.

  type Expert = "ar" | "nar" | "any" | "gguf";
  type Mode = "pair" | "single" | "gguf";
  interface Source { expert: Expert; path: string; config: string | null; strength: number }
  interface Import {
    id: string; name: string; sources: Source[]; prompts: string[]; instrumental: boolean;
    converterSha256: string | null; error: string | null; copied: boolean;
  }
  interface Style {
    id: string; name: string; kind: "imported" | "trained"; adapter: string | null; prompts: number; promptList: string[];
    instrumental: boolean; requiresCompanion: boolean; import: Import | null;
  }
  interface LoraState { styles: Style[]; adaptersDir: string; converterSha256: string | null }

  let {
    open,
    serviceStatus,
    pendingRestart = false,
    onClose,
  }: {
    open: boolean;
    serviceStatus: "stopped" | "starting" | "running" | "unhealthy" | "failed";
    pendingRestart?: boolean;
    onClose: () => void;
  } = $props();

  // A community YuE2 LoRA pair to try the import with. Its model card gives
  // the strengths; its style prompt is descriptive, with no trigger word.
  const EXAMPLE_LORA_URL = "https://huggingface.co/monsterovich/yue2-keygen-music-lora";
  const EXPERTS: Record<Expert, string> ={ ar: "semantic (AR)", nar: "acoustic (NAR)", any: "adapter", gguf: "GGUF" };
  const MODE_EXPERTS: Record<Mode, Expert[]> = { pair: ["ar", "nar"], single: ["any"], gguf: ["gguf"] };
  const ADDING = "+add";
  const PREPARING = "+prepare";

  let loraState = $state<LoraState | null>(null);
  let loading = $state(false);
  let busy = $state(false);
  let busyName = $state<string | null>(null);
  let message: string | null = $state(null);
  let error: string | null = $state(null);

  let formName = $state("");
  // A pair or one file of PEFT safetensors is converted; a Yuey GGUF (a style
  // already trained or converted, perhaps shared by someone) is installed as it is.
  let mode = $state<Mode>("pair");
  let pair = $derived(mode === "pair");
  let gguf = $derived(mode === "gguf");
  const emptyPaths = (): Record<Expert, string> => ({ ar: "", nar: "", any: "", gguf: "" });
  let paths = $state<Record<Expert, string>>(emptyPaths());
  let configs = $state<Record<Expert, string>>(emptyPaths());
  let formStrengths = $state<Record<Expert, number>>({ ar: 1, nar: 1, any: 1, gguf: 1 });
  let promptText = $state("");

  // Edits to an imported style before they're saved, by id.
  let strengthEdits = $state<Record<string, Record<string, number>>>({});
  let promptEdits = $state<Record<string, string>>({});

  function describeError(cause: unknown): string {
    return cause instanceof Error ? cause.message : String(cause);
  }

  function suggestName(path: string): string {
    const parts = path.replace(/\\/g, "/").replace(/\/+$/, "").split("/");
    // keygen-F32-LoRA.gguf and mix-v1.0-F16-LoRA.gguf are named as Yuey lists them.
    const file = (parts[parts.length - 1] || "").replace(/\.safetensors$/i, "")
      .replace(/(-v[^-]*)?-[A-Z0-9_]+-LoRA\.gguf$/, "").replace(/\.gguf$/i, "");
    // A PEFT folder usually holds adapter_model.safetensors: name it after the folder.
    const base = /^adapter(_model)?$/i.test(file) ? parts[parts.length - 2] || file : file;
    return base.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64);
  }

  function applyState(state: LoraState) {
    loraState = state;
    strengthEdits = Object.fromEntries(state.styles.filter((s) => s.import).map((s) => [
      s.id, Object.fromEntries(s.import!.sources.map((source) => [source.expert, source.strength])),
    ]));
    promptEdits = Object.fromEntries(state.styles.map((s) => [s.id, s.promptList.join("\n")]));
  }

  async function loadState(keepNotes = false) {
    loading = true;
    if (!keepNotes) error = null;
    try {
      applyState(await invoke<LoraState>("yuey_lora_state"));
    } catch (cause) {
      error = describeError(cause);
    } finally {
      loading = false;
    }
  }

  async function run(name: string | null, action: () => Promise<string | void>) {
    busy = true;
    busyName = name;
    error = null;
    message = null;
    try {
      const done = await action();
      if (done) message = done;
    } catch (cause) {
      error = describeError(cause);
    } finally {
      busy = false;
      busyName = null;
      await loadState(true);
    }
  }

  async function pick(expert: Expert) {
    const key = `yuey-lora-${expert}`;
    const selected = await openDialog({
      directory: false,
      multiple: false,
      defaultPath: rememberedDialogDirectory(key),
      filters: expert === "gguf"
        ? [{ name: "Yuey LoRA GGUF", extensions: ["gguf"] }]
        : [{ name: "YuE2 LoRA", extensions: ["safetensors"] }],
    });
    if (typeof selected !== "string") return;
    rememberDialogSelection(key, selected, "file");
    paths[expert] = selected;
    if (!formName.trim()) formName = suggestName(selected);
  }

  async function pickConfig(expert: Expert) {
    const selected = await openDialog({
      directory: false,
      multiple: false,
      defaultPath: rememberedDialogDirectory("yuey-lora-config"),
      filters: [{ name: "LoRA configuration", extensions: ["json"] }],
    });
    if (typeof selected !== "string") return;
    rememberDialogSelection("yuey-lora-config", selected, "file");
    configs[expert] = selected;
  }

  // The style part of each caption in a Yuey dataset folder, once each.
  async function fillPrompts() {
    const selected = await openDialog({ directory: true, multiple: false, defaultPath: rememberedDialogDirectory("yuey-lora-prompts") });
    if (typeof selected !== "string") return;
    rememberDialogSelection("yuey-lora-prompts", selected, "directory");
    try {
      const entries = await invoke<{ content: string }[]>("yuey_dataset_sidecars", { datasetPath: selected });
      const found = [...new Set(entries.map((entry) => yueyCaptionStyle(entry.content)).filter(Boolean))];
      const existing = promptText.split("\n").map((line) => line.trim()).filter(Boolean);
      promptText = [...new Set([...existing, ...found])].join("\n");
      message = found.length ? `added ${found.length} prompts from that folder's captions` : "no captions found in that folder";
    } catch (cause) {
      error = describeError(cause);
    }
  }

  let formExperts = $derived<Expert[]>(MODE_EXPERTS[mode].filter((expert) => paths[expert].trim()));

  function resetForm() {
    formName = "";
    paths = emptyPaths();
    configs = emptyPaths();
    formStrengths = { ar: 1, nar: 1, any: 1, gguf: 1 };
    promptText = "";
  }

  function addLora() {
    const name = formName.trim();
    if (gguf) {
      void run(ADDING, async () => {
        await invoke<LoraState>("yuey_install_gguf", {
          request: { name, path: paths.gguf.trim(), prompts: promptText.split("\n") },
        });
        resetForm();
        return `installed ${name.toLowerCase()}. refresh the plugin's LoRA menu to use it. the original file is preserved.`;
      });
      return;
    }
    void run(ADDING, async () => {
      await invoke<LoraState>("yuey_import_lora", {
        request: {
          name,
          sources: formExperts.map((expert) => ({
            expert, path: paths[expert].trim(), config: configs[expert].trim() || null, strength: formStrengths[expert],
          })),
          prompts: promptText.split("\n"),
        },
      });
      resetForm();
      return `added ${name.toLowerCase()}. refresh the plugin's LoRA menu to use it. the source files are preserved.`;
    });
  }

  function saveStrengths(style: Style) {
    void run(style.id, async () => {
      await invoke("yuey_update_lora", { id: style.id, change: { action: "strengths", values: strengthEdits[style.id] } });
      return `converted ${style.id} again with the new strengths`;
    });
  }

  function savePrompts(style: Style) {
    void run(style.id, async () => {
      await invoke("yuey_update_lora", { id: style.id, change: { action: "prompts", prompts: promptEdits[style.id].split("\n") } });
      return `saved ${style.id}'s prompts`;
    });
  }

  function remove(style: Style) {
    void run(style.id, async () => {
      await invoke("yuey_update_lora", { id: style.id, change: { action: "remove" } });
      return `removed ${style.id}. its source files are preserved.`;
    });
  }

  // A trained style has no source to keep: deleting it deletes its training
  // run too, as SA3's "delete files" does.
  function deleteTrained(style: Style) {
    const confirmed = window.confirm(
      `Permanently delete '${style.name}' and its Yuey training run?\n\n` +
      `This deletes the style, and the run's checkpoints, caches and logs. ` +
      `Your dataset's audio, captions and lyrics are not changed.`
    );
    if (!confirmed) return;
    void run(style.id, async () => {
      await invoke("yuey_update_lora", { id: style.id, change: { action: "remove" } });
      return `deleted ${style.name} and its training run`;
    });
  }

  function prepare() {
    void run(PREPARING, async () => {
      await invoke("yuey_prepare_loras");
      return "imports converted for the installed runtime. source files are preserved.";
    });
  }

  async function reveal(path: string) {
    try {
      await invoke("reveal_path", { path });
    } catch (cause) {
      error = describeError(cause);
    }
  }

  function outdated(style: Style): boolean {
    const made = style.import?.converterSha256;
    return !!made && !!loraState?.converterSha256 && made !== loraState.converterSha256;
  }

  function readiness(style: Style): { label: string; tone: "ok" | "pending" | "bad"; title?: string } {
    if (style.import?.error) return { label: "failed to convert", tone: "bad" };
    if (!style.adapter) return { label: "files missing", tone: "bad", title: "convert it again, or remove it" };
    if (outdated(style)) return {
      label: "needs preparing", tone: "pending",
      title: "an earlier yuey runtime converted this one. prepare it again to pick up the new converter",
    };
    return { label: "ready", tone: "ok" };
  }

  function strengthsChanged(style: Style): boolean {
    return style.import!.sources.some((source) => strengthEdits[style.id]?.[source.expert] !== source.strength);
  }

  function strengthsValid(style: Style): boolean {
    return Object.values(strengthEdits[style.id] ?? {}).every((value) => Number.isFinite(value) && value > 0 && value <= 4);
  }

  let styles = $derived(loraState?.styles ?? []);
  let unprepared = $derived(styles.filter((style) => style.import && (style.import.error || !style.adapter || outdated(style))).length);
  let yueyActive = $derived(["starting", "running", "unhealthy"].includes(serviceStatus));
  let noConverter = $derived(!!loraState && !loraState.converterSha256);
  // Installing a GGUF, editing prompts and removing need no converter.
  let blocked = $derived(loading || busy || pendingRestart || yueyActive);
  let formReady = $derived(!!formName.trim() && formExperts.length > 0 && (gguf || (!noConverter
    && formExperts.every((expert) => formStrengths[expert] > 0 && formStrengths[expert] <= 4))));

  $effect(() => {
    if (open) void loadState();
  });

  $effect(() => {
    if (!open) return;
    const stop = listen<LoraState>("yuey-loras-updated", (event) => applyState(event.payload));
    return () => void stop.then((unlisten) => unlisten());
  });
</script>

{#if open}
  <div class="overlay">
    <button type="button" class="backdrop" aria-label="close yuey lora manager" onclick={onClose}></button>
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="yuey-lora-title" tabindex="-1">
      <div class="eyebrow">yuey lora manager</div>
      <div class="title" id="yuey-lora-title">Yuey LoRAs</div>
      <div class="body">
        import a YuE2 LoRA trained somewhere else: PEFT-style safetensors, either a pair (one adapter for the semantic
        expert, one for the acoustic) or one file covering both, or a Yuey GGUF someone trained or converted already.
        the plugin's dice use its prompts. styles you train in gary4local show here too. Yuey must be stopped while you
        change LoRAs; refresh the plugin's LoRA menu afterwards.
      </div>
      <div class="note example">
        for example, the <button type="button" class="inline-link" onclick={() => void invoke("open_url", { url: EXAMPLE_LORA_URL })}>keygen LoRA</button>
        on Hugging Face is a pair: download <code>adapter-ar/lora.safetensors</code> as the semantic (AR) adapter and
        <code>adapter-nar/lora.safetensors</code> as the acoustic (NAR) one. its card suggests 0.8 and 0.5.
      </div>

      {#if pendingRestart}<div class="warning">restart gary4local to use the selected storage before changing LoRAs.</div>{/if}
      {#if yueyActive}<div class="warning">stop Yuey to add or change LoRAs.</div>{/if}
      {#if noConverter}<div class="warning">update Yuey's runtime to convert safetensors LoRAs: this one has no yue2-lora-convert. GGUFs still install.</div>{/if}

      <div class="section-label">add a LoRA</div>
      <div class="form-grid">
        <label class="field">
          <span>name</span>
          <input type="text" bind:value={formName} placeholder="keygen" disabled={blocked} />
          <small class="note">letters, digits, - and _. the plugin's LoRA menu lists it by this name.</small>
        </label>
        <div class="mode" role="radiogroup" aria-label="adapter files">
          <label><input type="radio" name="yuey-lora-mode" checked={mode === "pair"} onchange={() => mode = "pair"} disabled={blocked} /> a pair: semantic and acoustic adapters</label>
          <label><input type="radio" name="yuey-lora-mode" checked={mode === "single"} onchange={() => mode = "single"} disabled={blocked} /> one file covering both</label>
          <label><input type="radio" name="yuey-lora-mode" checked={gguf} onchange={() => mode = "gguf"} disabled={blocked} /> a Yuey GGUF</label>
        </div>
        {#each MODE_EXPERTS[mode] as expert (expert)}
          <div class="source-row">
            <label class="field">
              <span>{gguf ? "GGUF file" : `${EXPERTS[expert]} adapter`}{pair ? " (optional if you have only the other)" : ""}</span>
              <div class="path-row">
                <input type="text" bind:value={paths[expert]} placeholder={gguf ? ".gguf" : ".safetensors"} disabled={blocked} aria-label={`${EXPERTS[expert]} adapter file`} />
                <button type="button" onclick={() => void pick(expert)} disabled={blocked}>pick file</button>
              </div>
            </label>
            {#if !gguf}
              <label class="inline-field strength">
                <span>strength</span>
                <input type="number" min="0.05" max="4" step="0.05" bind:value={formStrengths[expert]} disabled={blocked} aria-label={`${EXPERTS[expert]} strength`} />
              </label>
            {/if}
          </div>
        {/each}
        {#if gguf}
          <div class="note">
            a style Yuey already trained or converted, such as one someone shared. it's copied as it is, with the
            .training.json beside it when there is one. its strengths are baked in; the plugin's strength slider scales
            the whole style. dice prompts below replace the ones it came with.
          </div>
        {:else}
        <div class="note">
          each part's strength is baked into the converted LoRA, so use the ones its author recommends. the plugin's
          strength slider then scales the whole style.
        </div>
        <details>
          <summary>advanced: separate configuration files</summary>
          <div class="note">
            gary reads the adapter_config.json beside each adapter. choose one only when yours sits somewhere else.
          </div>
          {#each MODE_EXPERTS[mode] as expert (expert)}
            <div class="path-row config-row">
              <input type="text" bind:value={configs[expert]} disabled={blocked} placeholder={`${EXPERTS[expert]}: the adapter_config.json beside it`} />
              <button type="button" onclick={() => void pickConfig(expert)} disabled={blocked}>pick JSON</button>
            </div>
          {/each}
        </details>
        {/if}
        <label class="field">
          <span>dice prompts, one per line (optional)</span>
          <textarea rows="3" bind:value={promptText} disabled={blocked} placeholder="keygen chiptune, 8-bit demoscene tracker music"></textarea>
        </label>
        <div class="actions tight">
          <button type="button" onclick={() => void fillPrompts()} disabled={blocked}
            title="add the style part of each caption in a Yuey dataset folder">fill from a dataset folder</button>
        </div>
      </div>
      <div class="actions">
        <button class="accent" onclick={addLora} disabled={blocked || !formReady}>
          {busyName === ADDING ? (gguf ? "installing..." : "converting...") : "add LoRA"}
        </button>
      </div>

      {#if message}<div class="success-note" role="status">{message}</div>{/if}
      {#if error}<div class="error-note" role="alert">{error}</div>{/if}

      <div class="list-header">
        <div class="section-label">your LoRAs{styles.length ? ` (${styles.length})` : ""}</div>
        <div class="actions">
          {#if unprepared > 0}
            <button class="accent" onclick={prepare} disabled={blocked || noConverter}
              title="convert imports again with the installed runtime. source files are preserved">
              {busyName === PREPARING ? "preparing..." : `prepare ${unprepared}`}
            </button>
          {/if}
          <button onclick={() => void loadState()} disabled={loading || busy}>refresh</button>
          <button onclick={onClose}>close</button>
        </div>
      </div>

      {#if loading && !loraState}
        <div class="empty">loading...</div>
      {:else if styles.length === 0}
        <div class="empty">no LoRAs yet.</div>
      {:else}
        <div class="entry-list">
          {#each styles as style (style.id)}
            {@const status = readiness(style)}
            <div class="entry-card">
              <div class="entry-top">
                <div class="entry-heading">
                  <span class="entry-name">{style.name}</span>
                  {#if style.name !== style.id}<span class="entry-meta id">{style.id}</span>{/if}
                  <span class="chip {status.tone}" title={status.title}>{status.label}</span>
                  <span class="chip">{style.kind === "trained" ? "gary-trained" : "imported"}</span>
                  {#if style.import?.copied}<span class="chip" title="a GGUF installed as it is">installed</span>{/if}
                  {#if style.requiresCompanion}
                    <span class="chip" title="an early style trained on the instrumental adapter, so it renders only instrumental requests">instrumental only</span>
                  {/if}
                </div>
                <div class="entry-actions">
                  {#if !style.import && style.kind === "trained"}
                    <button class="danger delete-files" onclick={() => deleteTrained(style)} disabled={blocked}>delete files</button>
                  {/if}
                  {#if style.import}
                    <button class="danger" onclick={() => remove(style)} disabled={blocked}
                      title={style.import.copied ? "delete the installed copy. the original file is preserved" : "delete the converted LoRA. its source files are preserved"}>remove</button>
                  {/if}
                </div>
              </div>

              <div class="controls">
                {#if style.import && !style.import.copied}
                  {#each style.import.sources as source (source.expert)}
                    <label class="inline-field strength">
                      <span>{EXPERTS[source.expert]} strength</span>
                      <input type="number" min="0.05" max="4" step="0.05" bind:value={strengthEdits[style.id][source.expert]} disabled={blocked} />
                    </label>
                  {/each}
                  <button onclick={() => saveStrengths(style)}
                    disabled={blocked || noConverter || !strengthsChanged(style) || !strengthsValid(style)}>{busyName === style.id ? "converting..." : "save"}</button>
                {/if}
                <span class="entry-meta prompts">{style.prompts ? `${style.prompts} prompt${style.prompts === 1 ? "" : "s"}` : "no prompts: the plugin's dice use defaults"}</span>
              </div>

              {#if style.import?.error}<div class="error-note">{style.import.error}</div>{/if}

              {#if style.adapter || style.import}
                <details class="paths">
                  <summary>dice prompts</summary>
                  <textarea rows="3" bind:value={promptEdits[style.id]} disabled={blocked} aria-label={`${style.id} dice prompts`}></textarea>
                  <div class="actions tight">
                    <button onclick={() => savePrompts(style)}
                      disabled={blocked || promptEdits[style.id] === style.promptList.join("\n")}>save prompts</button>
                  </div>
                </details>
              {/if}

              <details class="paths">
                <summary>files</summary>
                {#if style.adapter}
                  <button type="button" class="path-link" onclick={() => void reveal(style.adapter!)}>LoRA: {style.adapter}</button>
                {/if}
                {#each style.import?.sources ?? [] as source (source.expert)}
                  <button type="button" class="path-link" onclick={() => void reveal(source.path)}>{EXPERTS[source.expert] ?? source.expert} source: {source.path}</button>
                {/each}
              </details>
            </div>
          {/each}
        </div>
      {/if}
    </div>
  </div>
{/if}

<style>
  .overlay { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px; z-index: 70; }
  .backdrop { position: absolute; inset: 0; border: none; background: rgba(0, 0, 0, 0.72); padding: 0; }
  .modal {
    position: relative; z-index: 1; width: min(760px, 100%); max-height: min(88vh, 980px); overflow: auto;
    border: 1px solid var(--border); background: linear-gradient(180deg, rgba(34, 34, 34, 0.98), rgba(18, 18, 18, 0.98));
    box-shadow: 0 22px 64px rgba(0, 0, 0, 0.5); padding: 20px;
  }
  .eyebrow { font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px; color: var(--text-secondary); }
  .title { margin-top: 8px; font-size: 20px; font-weight: 600; color: var(--text-primary); }
  .body { margin-top: 12px; font-size: 13px; color: var(--text-primary); line-height: 1.55; }
  .note, .warning, .success-note, .error-note, .entry-meta { margin-top: 8px; font-size: 11px; line-height: 1.45; word-break: break-word; }
  .note, .entry-meta { color: var(--text-secondary); }
  .example code { font-size: 10.5px; color: var(--text-primary); }
  .inline-link {
    padding: 0; border: none; background: none; font: inherit; color: var(--accent);
    text-decoration: underline; cursor: pointer;
  }
  .inline-link:hover { color: var(--text-primary); }
  .warning { color: #ffcb8f; }
  .success-note { color: #9bd8aa; }
  .error-note { color: #ff8f8f; white-space: pre-wrap; }
  .section-label { margin-top: 18px; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: var(--text-secondary); font-weight: 600; }
  .form-grid { display: grid; gap: 12px; margin-top: 12px; }
  .field { display: grid; gap: 6px; }
  .field > span, .inline-field span { font-size: 11px; color: var(--text-secondary); }
  .field small.note { margin-top: 0; }
  .mode { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--text-primary); }
  .mode label { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-primary); }
  .source-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: end; }
  .path-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
  .config-row { margin-top: 8px; }
  textarea {
    width: 100%; box-sizing: border-box; resize: vertical; border: 1px solid var(--border); background: var(--bg-primary);
    color: var(--text-primary); font: 12px/1.5 var(--font-mono); padding: 8px;
  }
  details summary { cursor: pointer; font-size: 11px; color: var(--text-secondary); }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  .actions.tight { margin-top: 0; }
  .paths .actions.tight { margin-top: 6px; }
  .accent { background: var(--accent); border-color: var(--accent); color: white; }
  .accent:hover:not(:disabled) { background: var(--accent); border-color: var(--accent-hover); }
  .list-header {
    display: flex; justify-content: space-between; align-items: flex-end; gap: 12px; flex-wrap: wrap;
    margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border);
  }
  .list-header .actions { margin-top: 0; }
  .entry-list { display: grid; gap: 10px; margin-top: 12px; }
  .entry-card { border: 1px solid var(--border); background: rgba(255, 255, 255, 0.02); padding: 10px 12px; }
  .entry-top { display: flex; justify-content: space-between; gap: 12px; align-items: center; }
  .entry-heading { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; }
  .entry-name { font-size: 14px; font-weight: 600; color: var(--text-primary); }
  .entry-meta.id { margin-top: 0; font-family: var(--font-mono); }
  .chip { font-size: 10px; padding: 2px 6px; border: 1px solid var(--border); color: var(--text-secondary); white-space: nowrap; }
  .chip.ok { border-color: #3d6b48; color: #9bd8aa; }
  .chip.pending { border-color: #7a5a2e; color: #ffcb8f; }
  .chip.bad { border-color: #b24a4a; color: #ff8f8f; }
  .entry-actions { display: flex; gap: 8px; flex-shrink: 0; }
  .controls { display: flex; align-items: flex-end; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
  .inline-field { display: grid; gap: 4px; }
  .strength input { width: 80px; }
  .prompts { margin: 0 0 6px 8px; }
  .paths { margin-top: 8px; }
  .paths textarea { margin-top: 6px; }
  .path-link {
    display: block; width: 100%; margin-top: 4px; border: none; background: transparent; padding: 0; text-align: left;
    font: inherit; font-size: 11px; color: var(--text-secondary); cursor: pointer; word-break: break-word;
  }
  .path-link:hover, .path-link:focus-visible { text-decoration: underline; }
  .danger { border-color: #b24a4a; color: #ffb1b1; }
  .danger:hover:not(:disabled) { background: #7a2626; color: white; }
  .delete-files { background: #6f2020; }
  .empty { margin-top: 12px; font-size: 12px; color: var(--text-secondary); }
  @media (max-width: 700px) {
    .overlay { padding: 12px; }
    .modal { padding: 16px; max-height: 94vh; }
    .path-row, .source-row { grid-template-columns: 1fr; }
  }
</style>
