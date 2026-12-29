<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";

  // The Models entry the tools are downloaded under.
  const audioTools = "darius-native::audio::F16";

  interface Status { ready: boolean; runtimeInstalled: boolean; downloadBytes: number; }
  interface Progress { model_id: string; progress: number; status: string; message: string; error: string | null; }

  /** What yuey's runtime install is doing, while it runs. */
  let { yueyStep = null }: { yueyStep?: string | null } = $props();

  let status = $state<Status | null>(null);
  let progress = $state<Progress | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  const downloading = $derived(progress?.status === "downloading");
  const size = $derived([
    status?.downloadBytes ? `${(status.downloadBytes / 1e9).toFixed(1)} GB` : "",
    status && !status.runtimeInstalled ? "yuey's runtime" : "",
  ].filter(Boolean).join(" plus "));

  async function load() {
    try { status = await invoke<Status>("get_darius_audio_status"); }
    catch (cause) { error = String(cause); }
  }

  onMount(() => {
    let disposed = false;
    const seen: Record<string, string> = {};
    // Downloads report several times a second; look again only when yuey's
    // runtime or one of the entries holding the model changes.
    const changed = (key: string, value: string) => {
      if (seen[key] === value) return;
      seen[key] = value;
      if (!disposed) void load();
    };
    const listeners = [
      listen<{ id: string; status: string }[]>("models-updated", ({ payload }) => changed("models",
        payload.filter((model) => model.id.includes("-native::audio::") || model.id.startsWith("yuey::")).map((model) => `${model.id}=${model.status}`).join())),
      listen<{ id: string; env_exists: boolean }[]>("services-updated", ({ payload }) => changed("services",
        `${payload.find((service) => service.id === "yuey")?.env_exists}`)),
      listen<Progress[]>("download-progress", ({ payload }) => {
        if (!disposed) progress = payload.find((download) => download.model_id === audioTools) ?? null;
      }),
    ];
    void load();
    void invoke<Progress[]>("get_download_progress").then((downloads) => {
      if (!disposed) progress ??= downloads.find((download) => download.model_id === audioTools) ?? null;
    }).catch(() => {});
    return () => { disposed = true; for (const listener of listeners) void listener.then((stop) => stop()); };
  });

  async function add() {
    busy = true;
    error = null;
    try {
      await invoke("install_darius_audio_tools");
      await load();
    } catch (cause) {
      error = String(cause);
    } finally {
      busy = false;
    }
  }
</script>

{#if status}
<section class="audio-panel" aria-label="MRT2 from a recording">
  <div class="panel-title">MRT2 from a recording</div>
  {#if downloading}
    <p role="status">{yueyStep ? `yuey's runtime: ${yueyStep}` : progress?.message}</p>
    <div class="progress-bar"><div class="progress-fill" style="width: {Math.round((progress?.progress ?? 0) * 100)}%"></div></div>
  {:else if status.ready}
    <p>ready. darius can turn a recording into the notes MRT2 plays.</p>
  {:else}
    <p>
      to play from a recording, MRT2 needs its melody and chords as notes. darius borrows yuey's transcriber for that.
      you don't have to set up or run yuey, and playing from midi works without it.
    </p>
    <div class="actions">
      <button class="accent" disabled={busy} onclick={add}>{progress?.status === "failed" ? "try again" : "add audio tools"}</button>
      {#if size}<span>{size}</span>{/if}
    </div>
  {/if}
  {#if error ?? progress?.error}<div class="error" role="alert">{error ?? progress?.error}</div>{/if}
</section>
{/if}

<style>
  .audio-panel { padding: 10px 16px; border-bottom: 1px solid var(--border); background: #1b2024; }
  .panel-title { font-size: 12px; font-weight: 600; color: var(--text-primary); }
  p { margin: 6px 0 0; font-size: 11px; line-height: 1.4; color: var(--text-secondary); overflow-wrap: anywhere; }
  .actions { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 10px; color: var(--text-secondary); }
  .actions button { padding: 4px 10px; font-size: 10px; }
  .progress-bar { height: 4px; margin-top: 8px; border-radius: 2px; background: var(--border); overflow: hidden; }
  .progress-fill { height: 100%; background: var(--accent); }
  .error { margin-top: 6px; font-size: 11px; color: var(--red); overflow-wrap: anywhere; }
</style>
