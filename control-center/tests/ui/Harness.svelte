<script>
  import ModelPanel from '../../src/lib/ModelPanel.svelte';
  import YueyGenerationPanel from '../../src/lib/YueyGenerationPanel.svelte';
  import NativeRuntimeBanner from '../../src/lib/NativeRuntimeBanner.svelte';
  import StorageSettingsModal from '../../src/lib/StorageSettingsModal.svelte';
  import ServiceRow from '../../src/lib/ServiceRow.svelte';
  import ServiceList from '../../src/lib/ServiceList.svelte';
  import Sa3DatasetSidecarModal from '../../src/lib/Sa3DatasetSidecarModal.svelte';
  import YueyLoraTrainingModal from '../../src/lib/YueyLoraTrainingModal.svelte';
  import YueyLoraModal from '../../src/lib/YueyLoraModal.svelte';
  import Sa3LoraModal from '../../src/lib/Sa3LoraModal.svelte';
  import AceMusicAudioPanel from '../../src/lib/AceMusicAudioPanel.svelte';
  import DariusAudioPanel from '../../src/lib/DariusAudioPanel.svelte';
  import RecommendedModelDownload from '../../src/lib/RecommendedModelDownload.svelte';
  import { downloadRecommendedModels } from '../../src/lib/runtimeSetup';
  import { onMount } from 'svelte';
  import { listen } from '@tauri-apps/api/event';
  let { serviceId, controls, showRow, initialService, captioning, yueyTraining, yueyLoras, sa3Loras, showCareyFamily, showRecommendations, showRuntime, showAudio } = $props();
  let service = $state(initialService);
  onMount(() => {
    const listener = listen('services-updated', (event) => service = event.payload[0]);
    return () => { void listener.then((stop) => stop()); };
  });
  let storageOpen = $state(true);
  const noop = () => {};
  const root = '/home/kev/gary4local-packaging/desktop-gui/data';
  const info = { activeRoot: root, startupRoot: root, defaultRoot: root, legacyRoot: root,
    configuredRoot: null, configPath: `${root}/settings.json`, pendingRestart: false, usingLegacyDefault: false, defaultRootIsLegacy: false };
</script>

{#if sa3Loras}
  <Sa3LoraModal open={true} serviceStatus={sa3Loras === 'running' ? 'running' : 'stopped'} serviceEnvExists={false} onClose={noop} />
{:else if yueyLoras}
  <YueyLoraModal open={true} serviceStatus={yueyLoras === 'running' ? 'running' : 'stopped'} onClose={noop} />
{:else if yueyTraining}
  <YueyLoraTrainingModal open={true} onClose={noop} onShowModels={noop} />
{:else if captioning}
  <Sa3DatasetSidecarModal open={true} datasetPath="/test/dataset" onClose={noop} />
{:else if showRecommendations}
  <RecommendedModelDownload {serviceId} ready={true} busy={false} onDownload={() => downloadRecommendedModels(serviceId)} />
{:else if showAudio && serviceId === 'darius'}
  <DariusAudioPanel />
{:else if showAudio}
  <AceMusicAudioPanel serviceStatus={service.status} />
{:else if showRuntime}
  <NativeRuntimeBanner {serviceId} label={service.display_name} serviceStatus="stopped" nativeBackend={service.native_backend} building={false} />
{:else if showCareyFamily}
  <ServiceList services={[{ ...service, id: 'carey', display_name: 'ace step', port: 8003,
      status: 'stopped', env_exists: true, native_runtime_installed: true, start_blocker: null }, service]}
    selectedServiceId={null} selectedRuntimeGroup={null} hfTokenConfigured={false} onSelect={noop} onSelectGroup={noop}
    onShowModels={noop} onManageCareyLoras={noop} onTrainCareyAce={noop} onManageSa3Loras={noop}
    onTrainSa3Lora={noop} onManageYueyLoras={noop} onTrainYueyLora={noop} onMigrateRuntime={noop} />
{:else if controls}
  <YueyGenerationPanel settings={{ instrumentalMethod: 'transfer', instrumentalAdapter: true, naturalMaxSeconds: 96, semanticTokenizer: 'mothersuperior-v9', spliceSource: false }} serviceStatus="stopped" onUpdated={noop} />
  <NativeRuntimeBanner {serviceId} label="SA3" serviceStatus="stopped" nativeBackend="vulkan" building={false} />
  <StorageSettingsModal open={storageOpen} {info} error={null} onClose={() => storageOpen = false} onReveal={noop}
    serviceEnvs={['audiocraft shared runtime', 'stable audio shared runtime'].map((displayName, i) => ({ serviceId: String(i), displayName, kind: 'native', envPath: root, envBytes: 1234567890, present: true, blockedReason: null }))} />
{:else}
  {#if showRow}<ServiceRow {service} selected={false} onSelect={noop} hasModels={true} hasMigration={true} />{/if}
  <ModelPanel {serviceId} serviceRuntime={service.runtime} hasMigration={serviceId !== 'yuey'} pythonRetired={service.python_retired} onBack={noop} />
{/if}

<style>
  :global(#app) { height: 100%; display: flex; flex-direction: column; }
</style>
