<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";

  // MRTIPlug2Demo connects to darius on port 8008, the port gary4local runs it on.
  const releaseUrl = "https://github.com/betweentwomidnights/mrt.cpp/releases/tag/mrtiplug2-v0.6.0";

  async function openRelease() {
    try {
      await invoke("open_url", { url: releaseUrl });
    } catch (e) {
      console.error("Failed to open the MRTIPlug2 release:", e);
    }
  }
</script>

<div class="jam-banner">
  <div class="copy">
    <div class="banner-title">jam live in your DAW</div>
    <div class="banner-subtitle">
      MRTIPlug2Demo, a VST3 and standalone app, plays along with your input through this darius.
      No setup: it connects to gary4local on its own.
    </div>
  </div>
  <button class="link-btn" onclick={openRelease}>get MRTIPlug2</button>
</div>

<style>
  .jam-banner {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    background: #1b2024;
  }

  .copy {
    min-width: 0;
  }

  .banner-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .banner-subtitle {
    margin-top: 3px;
    font-size: 11px;
    line-height: 1.35;
    color: var(--text-secondary);
  }

  .link-btn {
    margin-left: auto;
    padding: 4px 10px;
    border: 1px solid var(--accent);
    border-radius: 3px;
    background: transparent;
    color: var(--accent);
    font-size: 10px;
    white-space: nowrap;
    cursor: pointer;
  }
</style>
