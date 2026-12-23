<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { onMount } from "svelte";

  // Everything the audio tools need is downloaded under this Models entry.
  const audioTools = "acemusic-native::audio::F32";

  interface Status { scoreReady: boolean; audioReady: boolean; runtimeInstalled: boolean; downloadBytes: number; restartNeeded: boolean; }
  interface Progress { model_id: string; progress: number; status: string; message: string; error: string | null; }

  let { serviceStatus, yueyStep = null }: {
    serviceStatus: "stopped" | "starting" | "running" | "unhealthy" | "failed";
    /** What yuey's runtime install is doing, while it runs. */
    yueyStep?: string | null;
  } = $props();

  let status = $state<Status | null>(null);
  let progress = $state<Progress | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  const downloading = $derived(progress?.status === "downloading");
  const ready = $derived(!!status?.scoreReady && !!status.audioReady);
  const size = $derived.by(() => {
    if (!status) return "";
    const parts = [];
    if (status.downloadBytes) parts.push(`${(status.downloadBytes / 1e9).toFixed(1)} GB`);
    if (!status.runtimeInstalled) parts.push("yuey's runtime");
    return parts.join(" plus ");
  });

  async function load() {
    try { status = await invoke<Status>("get_acemusic_audio_status"); }
    catch (cause) { error = String(cause); }
  }

  onMount(() => {
    let disposed = false;
    const seen: Record<string, string> = {};
    // Downloads report several times a second; look again only when one of the
    // models involved starts, finishes or is removed.
    const changed = (key: string, value: string) => {
      if (seen[key] === value) return;
      seen[key] = value;
      if (!disposed) void load();
    };
    const listeners = [
      listen<{ id: string; status: string }[]>("models-updated", ({ payload }) => changed("models",
        payload.filter((model) => model.id === audioTools || model.id.startsWith("yuey::")).map((model) => `${model.id}=${model.status}`).join())),
      listen<{ id: string; status: string; env_exists: boolean }[]>("services-updated", ({ payload }) => changed("services",
        payload.filter((service) => ["acemusic", "yuey"].includes(service.id)).map((service) => `${service.id}=${service.status}${service.env_exists}`).join())),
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

  async function run(command: string, args?: Record<string, string>) {
    busy = true;
    error = null;
    try {
      await invoke(command, args);
      await load();
    } catch (cause) {
      error = String(cause);
    } finally {
      busy = false;
    }
  }
</script>

{#if status}
<section class="audio-panel" aria-label="Remix and continue from audio">
  <div class="panel-title">remix and continue from audio</div>
  {#if downloading}
    <p role="status">{yueyStep ? `yuey's runtime: ${yueyStep}` : progress?.message}</p>
    <div class="progress-bar"><div class="progress-fill" style="width: {Math.round((progress?.progress ?? 0) * 100)}%"></div></div>
  {:else if status.restartNeeded && serviceStatus !== "stopped" && serviceStatus !== "failed"}
    <p>{ready ? "installed." : "partly installed."} restart ace music to use {ready ? "it" : "what's there"}. a generation in progress will stop.</p>
    <div class="actions"><button class="accent" disabled={busy} onclick={() => run("restart_service", { serviceId: "acemusic" })}>restart ace music</button></div>
  {:else if ready}
    <p>ready.</p>
  {/if}
  {#if !downloading && !ready}
    <p>
      {#if status.scoreReady}
        remix and score continuation are ready. audio continuation needs one more download.
      {:else}
        working from a recording needs a few extra tools, some of them borrowed from yuey. you don't have to set up or run yuey.
        generating from a prompt, midi or a score works without them.
      {/if}
    </p>
    <div class="actions">
      <button class="accent" disabled={busy} onclick={() => run("install_acemusic_audio_tools")}>{progress?.status === "failed" ? "try again" : "add audio tools"}</button>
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
