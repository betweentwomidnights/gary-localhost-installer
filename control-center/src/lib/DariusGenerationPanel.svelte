<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";

  export interface DariusGenerationSettings {
    maxSeconds: number;
  }

  let {
    settings,
    serviceStatus,
    onUpdated,
  }: {
    settings: DariusGenerationSettings;
    serviceStatus: "stopped" | "starting" | "running" | "unhealthy" | "failed";
    onUpdated: (settings: DariusGenerationSettings) => void;
  } = $props();

  // darius-server's own ceiling, so nothing is cut short unless someone asks.
  const defaultSeconds = 600;
  const minSeconds = 10;
  const maxSeconds = 600;

  let seconds = $state(String(defaultSeconds));
  let saving = $state(false);
  let message: string | null = $state(null);

  $effect(() => {
    seconds = String(settings.maxSeconds);
  });

  async function saveSettings() {
    const maxSecondsValue = Number(seconds.trim());
    if (!Number.isInteger(maxSecondsValue) || maxSecondsValue < minSeconds || maxSecondsValue > maxSeconds) {
      message = `the limit must be a whole number of seconds from ${minSeconds} to ${maxSeconds}.`;
      return;
    }
    saving = true;
    message = null;
    try {
      const updated = await invoke<{ dariusGeneration: DariusGenerationSettings }>("save_app_settings", {
        settings: { dariusGeneration: { maxSeconds: maxSecondsValue } },
      });
      onUpdated(updated.dariusGeneration);
      // The server reads it at launch.
      if (serviceStatus === "running" || serviceStatus === "starting" || serviceStatus === "unhealthy") {
        await invoke("restart_service", { serviceId: "darius" });
        message = "saved. darius is restarting.";
      } else {
        message = "saved for the next darius start.";
      }
    } catch (e: any) {
      message = "Failed: " + (typeof e === "string" ? e : e?.message || "unknown");
    } finally {
      saving = false;
    }
  }
</script>

<div class="generation-panel">
  <div class="panel-title">darius renders</div>
  <div class="panel-subtitle">applies to every client, gary4juce included</div>

  <div class="field-grid">
    <label class="field">
      <span>longest render, seconds</span>
      <input bind:value={seconds} inputmode="numeric" placeholder="600" />
      <small>
        A longer source is accompanied up to this many seconds, {minSeconds} to
        {maxSeconds}, and gary4juce says so. Lower it if long renders tie up your
        GPU; the remote backend uses 120.
      </small>
    </label>
  </div>

  <div class="actions">
    <button class="accent" onclick={saveSettings} disabled={saving}>save</button>
    <button onclick={() => { seconds = String(defaultSeconds); message = null; }} disabled={saving}>defaults</button>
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

  .field span {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
  }

  .field input {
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

  .field input:focus {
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
