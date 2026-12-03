<script lang="ts" module>
  export interface RegistryEntry {
    id: string;
    modelFamily: string;
    source: string;
    version: number;
    displayName: string;
    description: string | null;
    triggerWord: string | null;
    author: string | null;
    dice: Record<string, string[]>;
    recommendedStrength: number;
    links: { label: string; url: string }[];
    file: { path: string; sha256: string; size: number };
    updatedAt: string;
  }

  export interface RegistryRemoved {
    id: string;
    sha256: string;
    removedAt: string;
    reason: string;
  }

  export interface RegistryInstalled {
    name: string;
    id: string;
    version: number;
    sha256: string;
    displayName: string;
  }

  export interface Catalog {
    entries: RegistryEntry[];
    removed: RegistryRemoved[];
    takedown: string | null;
    sequence: number;
    generatedAt: string;
  }

  export interface Progress {
    id: string;
    phase: "downloading" | "installing";
    received: number;
    total: number;
  }

  // The last copy fetched, shown at once when the registry opens again while
  // a fresh copy loads, so reopening never starts from an empty page.
  let cached: Catalog | null = null;
</script>

<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";

  // The registry's LoRAs, one card each, installable in one click. The index
  // arrives verified (signature and rollback checks happen in Rust), and an
  // install downloads, checks the file's hash, and runs the same native
  // import as "from a file".

  let {
    nativeRuntime,
    blocked,
    blockedReason = null,
    busyName,
    existingNames,
    installed,
    run,
    onBack,
  }: {
    nativeRuntime: boolean;
    blocked: boolean;
    blockedReason?: string | null;
    busyName: string | null;
    existingNames: string[];
    installed: RegistryInstalled[];
    run: (name: string, action: () => Promise<string | void>) => void;
    onBack: () => void;
  } = $props();

  let catalog: Catalog | null = $state(cached);
  let loading = $state(false);
  let loadError: string | null = $state(null);
  let query = $state("");
  let progress: Progress | null = $state(null);
  // An install whose name is taken: the card asks for another.
  let renaming: string | null = $state(null);
  let newName = $state("");

  function describeError(cause: unknown): string {
    return cause instanceof Error ? cause.message : String(cause);
  }

  async function load() {
    loading = true;
    loadError = null;
    try {
      catalog = await invoke<Catalog>("browse_sa3_lora_registry");
      cached = catalog;
    } catch (cause) {
      loadError = describeError(cause);
    } finally {
      loading = false;
    }
  }

  function installKey(id: string) {
    return `+install:${id}`;
  }

  type Status =
    | { kind: "installed"; as: string }
    | { kind: "update"; as: string; from: number }
    | { kind: "conflict" }
    | { kind: "new" };

  function status(entry: RegistryEntry): Status {
    const mine = installed.filter((item) => item.id === entry.id);
    const current = mine.find((item) => item.sha256 === entry.file.sha256);
    if (current) return { kind: "installed", as: current.name };
    if (mine.length) return { kind: "update", as: mine[0].name, from: mine[0].version };
    if (existingNames.includes(entry.id)) return { kind: "conflict" };
    return { kind: "new" };
  }

  function freeName(base: string): string {
    for (let n = 2; ; n++) {
      const candidate = `${base}-${n}`;
      if (!existingNames.includes(candidate)) return candidate;
    }
  }

  function install(entry: RegistryEntry, name: string, update: boolean) {
    renaming = null;
    run(installKey(entry.id), async () => {
      progress = { id: entry.id, phase: "downloading", received: 0, total: entry.file.size };
      try {
        await invoke("install_sa3_registry_lora", { id: entry.id, name, update });
      } finally {
        progress = null;
      }
      return update
        ? `updated ${name} to v${entry.version}. its strength is unchanged.`
        : `installed ${name}. refresh the plugin's LoRA menu to use it.`;
    });
  }

  function startRename(entry: RegistryEntry) {
    renaming = entry.id;
    newName = freeName(entry.id);
  }

  function validName(name: string): boolean {
    return /^[a-z0-9_-]{1,64}$/.test(name) && !["none", "default", "defaults"].includes(name);
  }

  async function openLink(url: string) {
    try {
      await invoke("open_registry_link", { url });
    } catch (cause) {
      loadError = describeError(cause);
    }
  }

  // A web form opens as is. An email contact is spelled out on the card to
  // copy, because a mailto link only works with a mail app set up: without
  // one, Windows opens a blank browser tab.
  let takedownFor: string | null = $state(null);
  let copied: string | null = $state(null);

  function takedownMail(entry: RegistryEntry): { address: string; subject: string } | null {
    const contact = catalog?.takedown;
    if (!contact?.startsWith("mailto:")) return null;
    return { address: contact.slice("mailto:".length).split("?")[0], subject: `takedown request: ${entry.modelFamily}/${entry.id}` };
  }

  function requestTakedown(entry: RegistryEntry) {
    const contact = catalog?.takedown;
    if (!contact) return;
    if (!takedownMail(entry)) {
      void openLink(contact);
      return;
    }
    takedownFor = takedownFor === entry.id ? null : entry.id;
    copied = null;
  }

  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      copied = text;
    } catch (cause) {
      loadError = `couldn't copy: ${describeError(cause)}`;
    }
  }

  function samplePrompts(entry: RegistryEntry): { shown: string[]; more: number } {
    const all = Object.values(entry.dice).flat();
    return { shown: all.slice(0, 3), more: Math.max(0, all.length - 3) };
  }

  function promptCount(entry: RegistryEntry): number {
    return Object.values(entry.dice).reduce((sum, prompts) => sum + prompts.length, 0);
  }

  function size(bytes: number): string {
    return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(bytes >= 10485760 ? 0 : 1)} MB` : `${Math.ceil(bytes / 1024)} KB`;
  }

  let visible = $derived.by(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const entries = catalog?.entries ?? [];
    if (!words.length) return entries;
    return entries.filter((entry) => {
      const text = [entry.id, entry.displayName, entry.description, entry.triggerWord, entry.author, ...Object.values(entry.dice).flat()]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return words.every((word) => text.includes(word));
    });
  });

  // Installed LoRAs the registry has since taken down. Matched by file, so
  // a later re-upload under the same id doesn't hide the notice.
  let takenDown = $derived(
    installed.flatMap((item) => {
      const record = catalog?.removed.find((removed) => removed.sha256 === item.sha256);
      return record ? [{ ...item, reason: record.reason }] : [];
    }),
  );

  let installDisabledReason = $derived(
    !nativeRuntime ? "registry LoRAs install for SA3's C++ runtime" : blocked ? (blockedReason ?? "busy") : null,
  );

  // Every time the registry opens, so LoRAs published since the last look show
  // up without restarting the app.
  onMount(() => void load());

  $effect(() => {
    const stop = listen<Progress>("sa3-registry-progress", (event) => {
      if (progress?.id === event.payload.id) progress = event.payload;
    });
    return () => void stop.then((unlisten) => unlisten());
  });
</script>


<div class="browse">
  <!-- Stays put with the modal's title; only .scroll below it scrolls. -->
  <div class="toolbar">
    <button type="button" class="back" onclick={onBack}>← your LoRAs</button>
    <input class="search" type="search" bind:value={query} placeholder="search names, styles and prompts"
      aria-label="search the LoRA registry" disabled={!catalog} />
    <button type="button" onclick={() => void load()} disabled={loading} title="check the registry for new LoRAs">
      {loading ? "checking..." : "refresh"}
    </button>
  </div>

  <div class="scroll">
  {#if !nativeRuntime}
    <div class="note">registry LoRAs install for SA3's C++ runtime. switch SA3 to it in the service settings to install them.</div>
  {/if}

  {#each takenDown as item (item.name)}
    <div class="warning" role="status">
      <strong>{item.name}</strong> was taken down from the registry ({item.reason}). your copy still works; remove it from your LoRAs if
      you'd rather not keep it.
    </div>
  {/each}

  <!-- A failed refresh keeps the last copy's cards below the error. -->
  {#if loadError}
    <div class="state">
      <div class="error-note" role="alert">{loadError}</div>
      <button type="button" onclick={() => void load()} disabled={loading}>try again</button>
    </div>
  {/if}
  {#if !catalog}
    {#if !loadError}
      <div class="grid" aria-busy="true">
        {#each [0, 1, 2, 3] as index (index)}<div class="card skeleton"></div>{/each}
      </div>
    {/if}
  {:else if catalog.entries.length === 0}
    <div class="state empty">the registry has no LoRAs yet.</div>
  {:else if visible.length === 0}
    <div class="state empty">nothing matches "{query}".</div>
  {:else}
    <div class="grid">
      {#each visible as entry (entry.id)}
        {@const standing = status(entry)}
        {@const samples = samplePrompts(entry)}
        {@const working = busyName === installKey(entry.id)}
        <article class="card" class:installed={standing.kind === "installed"}>
          <header>
            <div class="name" title={entry.id}>{entry.displayName}</div>
            <!-- Ours say "gary4local" in the details line; only uploads get a chip. -->
            {#if entry.source !== "official"}<span class="chip">{entry.source}</span>{/if}
          </header>

          {#if entry.description}<p class="description">{entry.description}</p>{/if}

          {#if samples.shown.length}
            <div class="dice" title="the plugin's dice button picks from these">
              {#each samples.shown as prompt}<span class="prompt">{prompt}</span>{/each}
              {#if samples.more}<span class="more">+{samples.more} more</span>{/if}
            </div>
          {/if}

          <div class="meta">
            {#if entry.triggerWord}<span>trigger <code>{entry.triggerWord}</code></span>{/if}
            <span>{entry.author ? `by ${entry.author}` : entry.source === "community" ? "anonymous" : "gary4local"}</span>
            <span>{promptCount(entry)} prompts</span>
            <span>v{entry.version}</span>
            <span>{size(entry.file.size)}</span>
          </div>

          {#if entry.links.length}
            <div class="links">
              {#each entry.links as link (link.url)}
                <button type="button" class="link" title={link.url} onclick={() => void openLink(link.url)}>{link.label} ↗</button>
              {/each}
            </div>
          {/if}

          {#if takedownFor === entry.id}
            {@const mail = takedownMail(entry)}
            {#if mail}
              <div class="takedown" role="group" aria-label="request takedown of {entry.displayName}">
                <p>
                  email <strong>{mail.address}</strong> with the subject <strong>{mail.subject}</strong>, and say why
                  it should come down. installed copies are never deleted.
                </p>
                <div class="takedown-actions">
                  <button type="button" onclick={() => void copy(mail.address)}>
                    {copied === mail.address ? "✓ copied" : "copy address"}
                  </button>
                  <button type="button" onclick={() => void copy(mail.subject)}>
                    {copied === mail.subject ? "✓ copied" : "copy subject"}
                  </button>
                  <button type="button" class="link" title="needs a mail app set up"
                    onclick={() => void openLink(`mailto:${mail.address}?subject=${encodeURIComponent(mail.subject)}`)}>
                    open mail app ↗
                  </button>
                </div>
              </div>
            {/if}
          {/if}

          <footer>
            {#if catalog.takedown && !(working && progress) && renaming !== entry.id}
              <button type="button" class="link quiet" onclick={() => requestTakedown(entry)}
                aria-expanded={takedownMail(entry) ? takedownFor === entry.id : undefined}
                title="ask for this LoRA to be removed from the registry">request takedown</button>
            {/if}
            {#if working && progress}
              <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax={progress.total}
                aria-valuenow={progress.received} aria-label="installing {entry.displayName}">
                <div class="bar" class:indeterminate={progress.phase === "installing"}
                  style:width="{progress.phase === 'installing' ? 100 : (100 * progress.received) / Math.max(1, progress.total)}%"></div>
              </div>
              <span class="phase">
                {progress.phase === "installing" ? "preparing for C++..." : `downloading ${Math.floor((100 * progress.received) / Math.max(1, progress.total))}%`}
              </span>
            {:else if renaming === entry.id}
              <form class="rename" onsubmit={(event) => { event.preventDefault(); if (validName(newName)) install(entry, newName, false); }}>
                <label>
                  <span>you already have a LoRA named {entry.id}. install as</span>
                  <!-- svelte-ignore a11y_autofocus -->
                  <input type="text" bind:value={newName} autofocus aria-invalid={!validName(newName) || existingNames.includes(newName)} />
                </label>
                <button type="submit" class="accent"
                  disabled={!validName(newName) || existingNames.includes(newName) || !!installDisabledReason}>install</button>
                <button type="button" onclick={() => (renaming = null)}>cancel</button>
              </form>
            {:else if standing.kind === "installed"}
              <span class="done">✓ installed{standing.as === entry.id ? "" : ` as ${standing.as}`}</span>
            {:else if standing.kind === "update"}
              <span class="phase">you have v{standing.from}</span>
              <button type="button" class="accent" onclick={() => install(entry, standing.as, true)}
                disabled={!!installDisabledReason} title={installDisabledReason ?? `replace ${standing.as} with v${entry.version}`}>
                update
              </button>
            {:else}
              <button type="button" class="accent"
                onclick={() => (standing.kind === "conflict" ? startRename(entry) : install(entry, entry.id, false))}
                disabled={!!installDisabledReason} title={installDisabledReason ?? `download and add ${entry.displayName}`}>
                install
              </button>
            {/if}
          </footer>
        </article>
      {/each}
    </div>
  {/if}
  </div>
</div>

<style>
  /* Fills what the modal has left under its title, so the cards scroll in
     .scroll while the title and toolbar stay put. */
  .browse {
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
    min-height: 0;
    margin-top: 12px;
  }

  .scroll {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    /* Out to the modal's edges, so the scrollbar sits on its border. */
    margin: 0 -20px -20px;
    padding: 0 20px 20px;
  }

  .toolbar {
    flex: none;
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    gap: 8px;
    margin: 0 -20px;
    padding: 10px 20px;
    background: #1f1f1f;
    border-bottom: 1px solid var(--border);
  }

  .note,
  .warning,
  .error-note {
    margin-top: 8px;
    font-size: 11px;
    line-height: 1.45;
  }

  .note {
    color: var(--text-secondary);
  }

  .warning {
    color: #ffcb8f;
  }

  .error-note {
    color: #ff8f8f;
  }

  .state {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 12px;
  }

  .state .error-note {
    margin-top: 0;
  }

  .empty {
    font-size: 12px;
    color: var(--text-secondary);
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }

  .card {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-height: 150px;
    padding: 12px;
    border: 1px solid var(--border);
    background: rgba(255, 255, 255, 0.02);
    transition: border-color 120ms ease, background 120ms ease;
  }

  .card:hover {
    border-color: var(--text-muted);
    background: rgba(255, 255, 255, 0.035);
  }

  .card.installed {
    border-color: #2f4f37;
  }

  .skeleton {
    background: linear-gradient(90deg, rgba(255, 255, 255, 0.02), rgba(255, 255, 255, 0.06), rgba(255, 255, 255, 0.02));
    background-size: 200% 100%;
    animation: shimmer 1.2s linear infinite;
  }

  @keyframes shimmer {
    from { background-position: 200% 0; }
    to { background-position: -200% 0; }
  }

  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .name {
    font-size: 15px;
    font-weight: 600;
    color: var(--text-primary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .chip {
    flex-shrink: 0;
    font-size: 10px;
    padding: 2px 6px;
    border: 1px solid var(--border);
    color: var(--text-secondary);
  }

  .description {
    margin: 0;
    font-size: 12px;
    line-height: 1.45;
    color: var(--text-primary);
    display: -webkit-box;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    white-space: pre-line;
  }

  .dice {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }

  .prompt {
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 11px;
    font-style: italic;
    padding: 2px 6px;
    background: rgba(255, 255, 255, 0.05);
    color: #c8c8c8;
  }

  .more {
    font-size: 11px;
    padding: 2px 0;
    color: var(--text-secondary);
  }

  .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 10px;
    font-size: 11px;
    color: var(--text-secondary);
  }

  code {
    font-size: 11px;
    color: var(--text-primary);
  }

  footer {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 10px;
    margin-top: auto;
    min-height: 30px;
  }

  .links {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
  }

  .takedown {
    display: grid;
    gap: 8px;
    padding: 8px 10px;
    border: 1px solid var(--border);
    background: rgba(0, 0, 0, 0.2);
  }

  .takedown p {
    margin: 0;
    font-size: 11px;
    line-height: 1.5;
    color: var(--text-secondary);
    overflow-wrap: anywhere;
  }

  .takedown strong {
    color: var(--text-primary);
    font-weight: 600;
  }

  .takedown-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 10px;
  }

  .takedown-actions button:not(.link) {
    padding: 4px 8px;
    font-size: 11px;
  }

  .link {
    border: none;
    background: transparent;
    padding: 0;
    font: inherit;
    font-size: 11px;
    color: #ff9c9c;
    cursor: pointer;
  }

  .link:hover:not(:disabled),
  .link:focus-visible {
    background: transparent;
    text-decoration: underline;
  }

  .link.quiet {
    margin-right: auto;
    color: var(--text-muted);
  }

  .link.quiet:hover {
    color: var(--text-secondary);
  }

  .done {
    font-size: 12px;
    color: #9bd8aa;
  }

  .phase {
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
  }

  .progress {
    flex: 1;
    height: 4px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
  }

  .bar {
    height: 100%;
    background: var(--accent);
    transition: width 120ms linear;
  }

  .bar.indeterminate {
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    background-size: 50% 100%;
    background-repeat: no-repeat;
    animation: sweep 1s ease-in-out infinite;
  }

  @keyframes sweep {
    from { background-position: -50% 0; }
    to { background-position: 150% 0; }
  }

  .rename {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 8px;
    width: 100%;
  }

  .rename label {
    display: grid;
    gap: 4px;
    flex: 1;
    min-width: 160px;
  }

  .rename span {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .rename input[aria-invalid="true"] {
    border-color: #b24a4a;
  }

  @media (max-width: 700px) {
    .toolbar {
      margin: 0 -16px;
      padding: 10px 16px;
    }

    .scroll {
      margin: 0 -16px -16px;
      padding: 0 16px 16px;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .skeleton,
    .bar.indeterminate {
      animation: none;
    }
  }
</style>
