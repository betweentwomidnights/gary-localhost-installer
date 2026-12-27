<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";

  // MRTIPlug2Demo connects to darius on port 8008, the port gary4local runs it on.
  const mrtiplug2Url = "https://github.com/betweentwomidnights/mrt.cpp/releases/tag/mrtiplug2-v0.6.0";
  // Placeholder: MRT2Keys isn't released yet, so this is its docs. Point it at the release
  // and change the button to "get MRT2Keys" once there is one.
  const mrt2KeysUrl = "https://github.com/betweentwomidnights/mrt.cpp/blob/main/docs/JAM.md#mrt2keys";

  async function openLink(url: string) {
    try {
      await invoke("open_url", { url });
    } catch (e) {
      console.error("Failed to open", url, e);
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
  <button class="link-btn" onclick={() => openLink(mrtiplug2Url)}>get MRTIPlug2</button>
</div>

<div class="jam-banner">
  <div class="copy">
    <div class="banner-title">play MRT2 from your midi keys</div>
    <div class="banner-subtitle">
      MRT2Keys, a VST3 and standalone app, runs magenta realtime 2 as an instrument, without darius.
      It isn't released yet.
    </div>
  </div>
  <button class="link-btn" onclick={() => openLink(mrt2KeysUrl)}>about MRT2Keys</button>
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
