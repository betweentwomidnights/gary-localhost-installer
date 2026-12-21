<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";

  export interface AceMusicGenerationSettings {
    naturalMaxSeconds: number;
  }

  let { settings, serviceStatus, onUpdated }: {
    settings: AceMusicGenerationSettings;
    serviceStatus: "stopped" | "starting" | "running" | "unhealthy" | "failed";
    onUpdated: (settings: AceMusicGenerationSettings) => void;
  } = $props();

  const defaultSeconds = 120;
  const maxSeconds = 600;
  let seconds = $state(String(defaultSeconds));
  let saving = $state(false);
  let message = $state("");

  $effect(() => {
    seconds = String(settings?.naturalMaxSeconds ?? defaultSeconds);
  });

  async function saveSettings() {
    const naturalMaxSeconds = Number(seconds.trim());
    if (!Number.isInteger(naturalMaxSeconds) || naturalMaxSeconds < defaultSeconds || naturalMaxSeconds > maxSeconds) {
      message = `enter a whole number from ${defaultSeconds} to ${maxSeconds}.`;
      return;
    }
    saving = true;
    message = "";
    try {
      const updated = await invoke<{ acemusicGeneration: AceMusicGenerationSettings }>("save_app_settings", {
        settings: { acemusicGeneration: { naturalMaxSeconds } },
      });
      onUpdated(updated.acemusicGeneration);
      if (serviceStatus === "running" || serviceStatus === "starting" || serviceStatus === "unhealthy") {
        await invoke("restart_service", { serviceId: "acemusic" });
        message = "saved. ace music is restarting.";
      } else {
        message = "saved for the next ace music start.";
      }
    } catch (error) {
      message = error instanceof Error ? error.message : String(error);
    } finally {
      saving = false;
    }
  }
</script>

<div class="generation-panel">
  <div class="panel-title">ace music generation</div>
  <label class="field">
    <span>natural length, seconds</span>
    <input bind:value={seconds} inputmode="numeric" placeholder="120" />
    <small>
      Sets the total ceiling for “let ACE Music choose” in Generate and Continue,
      including any source. Requires a runtime that supports configurable natural length.
    </small>
  </label>
  <div class="actions">
    <button class="accent" onclick={saveSettings} disabled={saving}>save</button>
    <button onclick={() => { seconds = String(defaultSeconds); message = ""; }} disabled={saving}>defaults</button>
    {#if message}<span role="status">{message}</span>{/if}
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
  .field {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-top: 10px;
  }
  .field span {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
  }
  .field input {
    padding: 5px 7px;
    border: 1px solid var(--border);
    background: var(--bg-panel);
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .field small { color: var(--text-muted); font-size: 10px; line-height: 1.35; }
  .actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
    color: var(--text-secondary);
    font-size: 10px;
  }
  .actions button { padding: 4px 10px; font-size: 10px; }
</style>
