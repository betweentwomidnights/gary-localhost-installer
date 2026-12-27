import { mount } from 'svelte';
import { mockIPC } from '@tauri-apps/api/mocks';
import { emit } from '@tauri-apps/api/event';
import '../../src/styles.css';
import Harness from './Harness.svelte';
import sa3 from '../../src-tauri/sa3-models.json';
import carey from '../../src-tauri/carey-models.json';
import gary from '../../src-tauri/gary-models.json';
import jerry from '../../src-tauri/stable-audio-models.json';
import terry from '../../src-tauri/melodyflow-models.json';
import foundation from '../../src-tauri/foundation-models.json';
import aceMusic from '../../runtime-core/acemusic-models.json';

const query = new URLSearchParams(location.search);
const serviceId = query.get('service') ?? 'sa3';
const reference = serviceId === 'carey' ? 'BF16' : 'F16';
const tiers = serviceId === 'melodyflow' ? ['F16'] : [reference, 'Q8_0', 'Q4_K_M'];
const catalogs = { sa3, carey, gary, 'stable-audio': jerry, melodyflow: terry, foundation, acemusic: aceMusic };
const catalog = catalogs[serviceId] ?? [];
const primaryId = (tier) => serviceId === 'sa3' ? `sa3-native::medium-${tier}`
  : serviceId === 'carey' ? `carey-native::base::${tier}`
  : serviceId === 'gary' ? `gary-native::vanya_ai_dnb_0.1::${tier}`
  : `${serviceId}-native::${tier}`;
const model = (id, label, category = 'native') => ({
  id, display_name: label, service: serviceId, size_category: category, group: null, epoch: null,
  status: query.has('all') || !id.includes('Q') ? 'downloaded' : 'available', downloaded_bytes: 1024,
});
let models = serviceId === 'yuey'
  ? [model('yuey::shared', 'YuE shared components', 'shared'), ...tiers.map((tier) => model(`yuey::${tier}`, `YuE ${tier}`, 'tier')),
      { ...model('yuey::wannabe-v3', 'wannabe v3', 'tokenizer'), status: query.has('tokenizer') ? 'downloaded' : 'available' }]
  : catalog.map((entry) => model(entry.id, entry.label));
if (query.has('missing-shared')) models.filter((entry) => entry.id.endsWith('::text') || entry.id.endsWith('::shared') || entry.id.endsWith('::encoder')).forEach((entry) => entry.status = 'available');
if (query.has('failed')) models.find((entry) => entry.id === primaryId('Q4_K_M')).status = 'failed';
if (serviceId === 'acemusic' && query.has('missing-model')) models.forEach((entry) => entry.status = 'available');
const fresh = query.has('fresh');
const legacy = query.has('legacy');
let selected = fresh || legacy ? null : reference;
let running = query.has('audio-tools') && query.has('running');
let audioTools = query.has('score-only')
  ? { scoreReady: true, audioReady: false, runtimeInstalled: true, downloadBytes: 1869027744, restartNeeded: false }
  : { scoreReady: false, audioReady: false, runtimeInstalled: false, downloadBytes: 3489871616, restartNeeded: false };
let dariusTools = { ready: false, runtimeInstalled: query.has('yuey-runtime'), downloadBytes: 1355653664 };
let aceMusicInstalled = false;
let runtimeBackend = 'cuda';
let runtimePreference = 'auto';
function serviceInfo() {
  if (query.has('carey-family')) return {
    id: 'acemusic', display_name: 'ace music', port: 8009, status: running ? 'running' : 'stopped',
    pid: null, error: null, runtime: 'native', env_exists: aceMusicInstalled,
    native_backend: aceMusicInstalled ? 'cuda' : null, native_runtime_installed: aceMusicInstalled,
    native_update_available: false, native_fallback_reason: null, build_status: null,
    python_retired: true, migration_complete: false, has_migration: false, runtime_group: null,
    start_blocker: aceMusicInstalled ? null : 'install runtime first',
  };
  const ready = tiers.filter((tier) => models.find((entry) => entry.id === (serviceId === 'yuey' ? `yuey::${tier}` : primaryId(tier)))?.status === 'downloaded');
  const sharedMissing = query.has('missing-shared');
  return { id: serviceId, display_name: serviceId, port: 8006, status: running ? 'running' : 'stopped', pid: null, error: null,
    runtime: selected || !fresh && !legacy ? 'native' : 'python', env_exists: !!selected || legacy,
    native_backend: query.has('runtime') ? runtimeBackend : 'vulkan', native_runtime_installed: true, native_update_available: false, native_fallback_reason: null,
    build_status: null, python_retired: !legacy, migration_complete: false,
    start_activation_encoding: !legacy && !selected && ready.length === 1 && !sharedMissing ? ready[0] : null,
    start_blocker: sharedMissing ? 'download the required shared components' : !legacy && !selected && ready.length > 1 ? 'choose a precision and click Use in Models: multiple generation precisions are downloaded' : null };
}
const downloads = [];
let yueyGenerationRunning = query.has('yuey-generation-running');
let yueyRuns = yueyGenerationRunning ? [{
  id: 'prior', active: false, request: { name: 'Prior run', dataset: '/test/dataset' },
  state: { status: 'ready', stage: 'dataset-review' },
}] : [];
const yueyMode = { supported: true, trade_off: 'Tested mode' };
const yueySidecars = ['drums.flac', 'piano.wav'].map((name) => ({
  audioPath: `/test/dataset/${name}`, relativePath: name, sidecarPath: `/test/dataset/${name.replace(/\.\w+$/, '.txt')}`,
  content: 'glitch hop, 88 bpm, D minor', exists: true, jsonSidecarExists: false,
  lyrics: query.has('yuey-lyrics') && name === 'piano.wav' ? '[Verse]\nla la' : '',
  lyricsPath: `/test/dataset/${name.replace(/\.\w+$/, '.lyrics.txt')}`,
}));
let yueyStyles = [
  { id: 'style_kev_4030', name: 'kev', kind: 'trained', adapter: '/models/yuey/style_kev_4030-F32-LoRA.gguf', prompts: 2,
    promptList: ['kev. Breakbeat.', 'kev. Acoustic.'], instrumental: true, requiresCompanion: true, import: null },
  { id: 'old-import', name: 'old-import', kind: 'imported', adapter: '/models/yuey/old-import-F32-LoRA.gguf', prompts: 1,
    promptList: ['old prompt'], instrumental: true, requiresCompanion: false,
    import: { id: 'old-import', name: 'old-import', sources: [{ expert: 'any', path: '/loras/old.safetensors', config: null, strength: 1 }],
      prompts: ['old prompt'], instrumental: true, converterSha256: 'older', error: null } },
];
const yueyLoraState = () => structuredClone({ styles: yueyStyles, adaptersDir: '/models/yuey',
  converterSha256: query.has('no-converter') ? null : 'current' });
let yueyAutolabel = { status: '', phase: '', message: '', total: 0, done: 0, currentPath: '', style: '', error: null, pid: null };

// SA3 LoRAs and the registry. The user has kev v1 (v2 is out), their own
// koan (so the registry's koan needs another name), succession (current),
// and ratatat, which the registry has since taken down.
const sha = (c) => c.repeat(64);
const nativeLora = (name, source) => ({ name, nativeOnly: true, strength: 1, sourcePath: source,
  nativePath: `/data/sa3/native-loras/lora-${name}-f32.gguf`, converterSha256: 'current', error: null, promptsPath: null, trainingCheckpoints: [] });
let sa3Natives = [
  nativeLora('kev', `/data/sa3/registry/${sha('1')}.safetensors`),
  // Converted by an earlier runtime's converter; it still loads.
  { ...nativeLora('koan', '/loras/my-koan.safetensors'), converterSha256: 'older' },
  nativeLora('ratatat', `/data/sa3/registry/${sha('4')}.safetensors`),
  nativeLora('succession', `/data/sa3/registry/${sha('3')}.safetensors`),
];
let sa3RegistryInstalled = [
  { name: 'kev', id: 'kev', version: 1, sha256: sha('1'), displayName: 'kev' },
  { name: 'ratatat', id: 'ratatat', version: 1, sha256: sha('4'), displayName: 'ratatat' },
  { name: 'succession', id: 'succession', version: 1, sha256: sha('3'), displayName: 'succession' },
];
const registryEntry = (id, version, digest, extra = {}) => ({ id, modelFamily: 'sa3-medium', source: 'official', version,
  displayName: id, description: null, triggerWord: null, author: null, recommendedStrength: 1, links: [],
  dice: { instrumental: [`${id} groove`, `${id} breaks`, `${id} pads`, `${id} bass`] },
  file: { path: `blobs/${digest}.safetensors`, sha256: digest, size: 13_000_000 }, updatedAt: '2026-12-01T00:00:00Z', ...extra });
const sa3Registry = { sequence: 7, generatedAt: '2026-12-01T00:00:00Z',
  entries: [
    registryEntry('keygen', 1, sha('5'), { description: 'Chiptune and demoscene tracker music.',
      links: [{ label: 'LukHash on YouTube', url: 'https://www.youtube.com/channel/UCPOeoWonGJfK6wM3S8hZ0Tw' }] }),
    registryEntry('kev', 2, sha('2'), { description: 'Breakbeat and acoustic textures.' }),
    registryEntry('koan', 1, sha('6'), { description: 'Breakcore, glitch and neurofunk.' }),
    registryEntry('neon', 1, sha('7'), { source: 'community', triggerWord: 'n30n', description: 'Synthwave leads.' }),
    registryEntry('succession', 1, sha('3')),
  ],
  takedown: 'mailto:takedowns@example.com',
  removed: [{ id: 'ratatat', modelFamily: 'sa3-medium', sha256: sha('4'), removedAt: '2026-11-30T00:00:00Z', reason: 'uploader asked' }] };
// A LoRA published while the app is open.
window.publishToRegistry = (id) => { sa3Registry.sequence += 1; sa3Registry.entries.push(registryEntry(id, 1, sha('8'))); };
const sa3NativeState = () => structuredClone({ entries: sa3Natives, preparing: false, adaptersDir: '/data/sa3/native-loras', converterSha256: 'current' });
// LoRAs the user shared. `sa3-shared` starts with koan in review and an
// older declined upload; `review=<state>` is what the reviewer decides.
const sharedLora = (submission, name, entryId, state, extra = {}) => ({ submission: submission.repeat(32), name, entryId,
  displayName: entryId, sharedAt: 1_796_256_000, state, reason: null, published: null, ...extra });
let sa3Shared = query.has('sa3-shared')
  ? [sharedLora('a', 'koan', 'my-koan', 'pending'), sharedLora('b', 'old', 'old', 'declined', { sharedAt: 1_796_000_000, reason: 'too quiet to hear' })]
  : [];
const reviewOutcome = () => {
  const state = query.get('review');
  if (state === 'approved') return { state, published: { id: 'my-koan', version: 1 } };
  if (state === 'declined') return { state, reason: 'sounds like the registry koan' };
  return null;
};
async function sa3RegistryCommand(command, args) {
  switch (command) {
    case 'get_sa3_lora_state': return { entries: [], pools: { kev: 4, succession: 4, ratatat: 4 }, catalogPath: '/data/sa3/lora_catalog.json', registryPath: '/data/sa3/lora_registry.json', promptsDir: '/data/sa3/prompts' };
    case 'get_sa3_native_lora_state': return sa3NativeState();
    case 'get_sa3_registry_installed': return structuredClone(sa3RegistryInstalled);
    case 'browse_sa3_lora_registry':
      if ((query.has('registry-offline') && !window.registryBack) || window.registryDown) throw "Can't reach the LoRA registry. Check your connection and try again.";
      return structuredClone(sa3Registry);
    case 'open_registry_link': return null;
    case 'get_sa3_share_dice':
      if (args.name === 'koan') return { instrumental: ['breakcore, glitch', 'neurofunk bass', 'glitch drums', 'half-time'] };
      throw 'Build this LoRA\'s dice prompts first: the registry lists each LoRA with them.';
    case 'share_sa3_lora': {
      const total = 86_311_360;
      await emit('sa3-share-progress', { name: args.name, sent: total / 2, total });
      if (query.has('hold-share')) await new Promise((resolve) => window.finishShare = resolve);
      if (window.shareRefusal) throw window.shareRefusal;
      await emit('sa3-share-progress', { name: args.name, sent: total, total });
      const item = sharedLora('c', args.name, args.form.id, 'pending', { displayName: args.form.displayName ?? args.form.id, sharedAt: 1_796_300_000 });
      sa3Shared.push(item);
      return structuredClone(item);
    }
    case 'get_sa3_shared_loras': return structuredClone(sa3Shared);
    case 'refresh_sa3_shared_loras': {
      const outcome = reviewOutcome();
      if (outcome) sa3Shared = sa3Shared.map((item) => item.state === 'pending' ? { ...item, ...outcome } : item);
      return structuredClone(sa3Shared);
    }
    case 'withdraw_sa3_shared_lora':
      sa3Shared = sa3Shared.map((item) => item.submission === args.submission ? { ...item, state: 'withdrawn' } : item);
      return structuredClone(sa3Shared);
    case 'dismiss_sa3_shared_lora':
      sa3Shared = sa3Shared.filter((item) => item.submission !== args.submission);
      return structuredClone(sa3Shared);
    case 'install_sa3_registry_lora': {
      const entry = sa3Registry.entries.find((item) => item.id === args.id);
      const total = entry.file.size;
      await emit('sa3-registry-progress', { id: args.id, phase: 'downloading', received: total / 2, total });
      if (query.has('hold-install')) await new Promise((resolve) => window.finishInstall = resolve);
      await emit('sa3-registry-progress', { id: args.id, phase: 'installing', received: total, total });
      sa3Natives = sa3Natives.filter((lora) => lora.name !== args.name);
      sa3Natives.push(nativeLora(args.name, `/data/sa3/registry/${entry.file.sha256}.safetensors`));
      sa3RegistryInstalled = sa3RegistryInstalled.filter((item) => item.name !== args.name);
      sa3RegistryInstalled.push({ name: args.name, id: entry.id, version: entry.version, sha256: entry.file.sha256, displayName: entry.displayName });
      return sa3NativeState();
    }
  }
  return undefined;
}
window.testCalls = [];
mockIPC(async (command, args) => {
  window.testCalls.push({ command, args });
  if (query.has('sa3-loras')) {
    const handled = await sa3RegistryCommand(command, args);
    if (handled !== undefined) return handled;
  }
  switch (command) {
    case 'yuey_training_status':
      return { running: yueyGenerationRunning, configured: true, supervising: yueyRuns.some((run) => run.active), supervisingId: yueyRuns.find((run) => run.active)?.id, captioning: false, runs: yueyRuns, device: 'cuda', companion: !query.has('yuey-no-companion') };
    case 'yuey_training_delete_run':
      yueyRuns = yueyRuns.filter((run) => run.id !== args.id);
      return null;
    case 'yuey_training_log':
      return 'Preparing semantic tokens\nAR fit step 28 / 800\n';
    case 'yuey_training_capabilities':
      return { base: 'q4_k_m',
        request_settings: query.has('yuey-old-runtime') ? ['name', 'family'] : ['name', 'family', 'companion', 'lyrics', 'ar_seconds'],
        lyrics: { ar_vram: { points: [{ positions: 1899, peak_gib: 3.39 }, { positions: 9999, peak_gib: 5.48 }, { positions: 14999, peak_gib: 7.18 }] } },
        storage: {
        teacher_storage: { cache: yueyMode, online: yueyMode },
        conditioning_storage: { cache: yueyMode, rolling: yueyMode, resident: yueyMode },
      } };
    case 'yuey_dataset_tracks':
      return yueySidecars.map(({ relativePath, content, lyrics }) => ({ name: relativePath, caption: content || null, lyrics: !!lyrics.trim() }));
    case 'yuey_dataset_sidecars':
      return yueySidecars;
    case 'yuey_lora_state':
      return yueyLoraState();
    case 'yuey_import_lora': {
      const { request } = args;
      if (yueyStyles.some((style) => style.id === request.name)) throw `A Yuey LoRA named ${request.name} already exists. Choose another name.`;
      yueyStyles.push({ id: request.name, name: request.name, kind: 'imported', adapter: `/models/yuey/${request.name}-F32-LoRA.gguf`,
        prompts: request.prompts.filter((p) => p.trim()).length, promptList: request.prompts.filter((p) => p.trim()),
        instrumental: request.instrumental, requiresCompanion: false,
        import: { id: request.name, name: request.name, sources: request.sources, prompts: request.prompts.filter((p) => p.trim()),
          instrumental: request.instrumental, converterSha256: 'current', error: null } });
      return yueyLoraState();
    }
    case 'yuey_install_gguf': {
      const { request } = args;
      yueyStyles.push({ id: request.name, name: request.name, kind: 'trained', adapter: `/models/yuey/${request.name}-F32-LoRA.gguf`,
        prompts: 11, promptList: [], instrumental: false, requiresCompanion: false,
        import: { id: request.name, name: request.name, sources: [{ expert: 'gguf', path: request.path, config: null, strength: 1 }],
          prompts: [], instrumental: false, converterSha256: null, error: null, copied: true } });
      return yueyLoraState();
    }
    case 'yuey_update_lora': {
      const style = yueyStyles.find((item) => item.id === args.id);
      if (args.change.action === 'remove') yueyStyles = yueyStyles.filter((item) => item !== style);
      if (args.change.action === 'prompts') {
        style.promptList = args.change.prompts.map((p) => p.trim()).filter(Boolean);
        style.prompts = style.promptList.length;
      }
      if (args.change.action === 'strengths') {
        for (const source of style.import.sources) source.strength = args.change.values[source.expert] ?? source.strength;
        style.import.converterSha256 = 'current';
      }
      return yueyLoraState();
    }
    case 'yuey_prepare_loras':
      for (const style of yueyStyles) if (style.import) style.import.converterSha256 = 'current';
      return yueyLoraState();
    case 'yuey_save_dataset_sidecars':
      for (const { audioPath, content, lyrics } of args.sidecars) {
        const entry = yueySidecars.find((item) => item.audioPath === audioPath);
        entry.content = content.trim();
        entry.exists = !!entry.content;
        if (lyrics !== undefined) entry.lyrics = lyrics.trim();
      }
      return { saved: args.sidecars.filter(({ content }) => content.trim()).length, removed: 0, entries: yueySidecars };
    case 'yuey_autolabel_availability':
      return { available: true, careyBuilt: true, captionerDownloaded: true, blocker: null };
    case 'yuey_autolabel_state':
      return yueyAutolabel;
    case 'yuey_start_autolabel':
      for (const entry of yueySidecars) entry.content = 'breakbeat, 92 bpm, E minor';
      yueyAutolabel = { status: 'completed', phase: 'done', message: 'Auto-labeled 2 recordings', total: 2, done: 2, currentPath: '', style: '', error: null, pid: null };
      return yueyAutolabel;
    case 'yuey_training_action':
      if (args.action === 'start') {
        yueyRuns = [{ id: 'test', active: true, request: args.request, state: {
          status: 'running', stage: 'ar-fit', examples: 4, train_examples: 2, validation_examples: 2, excluded: 0,
          progress: { step: 28, target_steps: 800 },
          estimated_peak_disk_gib: 2.5, free_disk_gib: 42,
          dataset: [{ path: '/test/dataset/piano.wav', split: 'validation', caption: 'glitch hop, 88 bpm, D minor' }],
          ...(args.request.ar_seconds && { ar_positions: 10060, estimated_ar_vram_gib: 5.5 }),
          skipped: [{ path: '/test/dataset/intro.wav', seconds: 12.4, reason: 'shorter than the 30-second training window' }],
        } }];
        window.finishYueyTraining = () => {
          const run = yueyRuns[0];
          run.active = false;
          run.state = { ...run.state, status: 'published', stage: 'published',
            ar_selection: { selected: { step: 500, heldout_group_mean: 1.7 }, evaluations: [] },
            nar_selection: { selected: { step: 400, heldout_group_mean: 0.23 }, evaluations: [] },
            export: { name: run.request.name, adapter: 'test.gguf' }, caches_released: { gib: 2.1 },
          };
        };
      }
      return { id: args.id ?? 'test' };
    case 'get_sa3_dataset_sidecars': return [{ audioPath: '/test/dataset/song.wav', relativePath: 'song.wav', sidecarPath: '/test/dataset/song.txt', content: '', exists: false, jsonSidecarExists: false }];
    case 'get_sa3_autolabel_state': return { status: '', phase: '', message: '', total: 0, done: 0, currentPath: '', style: 'bare', error: null, pid: null };
    case 'get_sa3_autolabel_availability':
      if (query.has('availability-error')) throw 'Inventory unavailable';
      return { available: query.has('caption-ready'), careyBuilt: true, captionerDownloaded: true,
        blocker: query.has('caption-ready') ? null : 'Auto-labeling needs a Carey audio model (DiT) and Carey\'s shared VAE. Download the missing models from Carey → Models. The audio model and VAE turn audio into codes for the captioner.' };
    case 'get_models': return models;
    case 'get_download_progress': return downloads;
    case 'get_acemusic_audio_status': return audioTools;
    case 'install_acemusic_audio_tools':
      if (query.has('fail-install')) throw 'Restart to use your chosen storage before adding the audio tools.';
      downloads.push({ model_id: 'acemusic-native::audio::F32', progress: 0, status: 'downloading', message: "Installing yuey's runtime...", error: null });
      await emit('download-progress', downloads);
      window.finishAudioTools = async (error) => {
        downloads.length = 0;
        if (error) downloads.push({ model_id: 'acemusic-native::audio::F32', progress: 0, status: 'failed', message: error, error });
        else audioTools = { scoreReady: true, audioReady: true, runtimeInstalled: true, downloadBytes: 0, restartNeeded: running };
        await emit('download-progress', downloads);
        await emit('models-updated', [{ id: 'acemusic-native::audio::F32', status: error ? 'failed' : 'downloaded' }]);
      };
      return;
    case 'get_darius_audio_status': return dariusTools;
    case 'install_darius_audio_tools':
      downloads.push({ model_id: 'darius-native::audio::F16', progress: 0.25, status: 'downloading', message: 'Downloading sheetsage2 (1/1)', error: null });
      await emit('download-progress', downloads);
      window.finishAudioTools = async (error) => {
        downloads.length = 0;
        if (error) downloads.push({ model_id: 'darius-native::audio::F16', progress: 0, status: 'failed', message: error, error });
        else dariusTools = { ready: true, runtimeInstalled: true, downloadBytes: 0 };
        await emit('download-progress', downloads);
        await emit('models-updated', [{ id: 'darius-native::audio::F16', status: error ? 'failed' : 'downloaded' }]);
      };
      return;
    case 'get_native_model_catalog': return catalog;
    case 'get_native_runtime_selection': return selected ? { encoding: selected } : null;
    case 'get_native_model_recommendations': return { tier: reference, components: [primaryId(reference)] };
    case 'get_native_runtime_info':
      if (query.has('runtime')) return { installed: true, devOverride: false, backend: runtimeBackend, preference: runtimePreference,
        offeredBackends: ['cuda', 'vulkan'], version: 'test', manifestVersion: 'test', devices: [], fallbackReason: null };
      return { installed: true, devOverride: false, backend: 'vulkan', preference: 'auto', offeredBackends: ['vulkan'], version: 'test', manifestVersion: 'test', devices: [], recommendedEncoding: reference };
    case 'get_sa3_native_decoder_state': return { enabled: false, prepared: false, sourcePresent: false, error: null };
    case 'get_migration_profile':
      if (args.serviceId === 'acemusic') throw 'acemusic has no native migration';
      return { label: serviceId, tiers,
      tierComponents: Object.fromEntries(tiers.map((tier) => [tier, [primaryId(tier), ...(serviceId === 'foundation' ? ['foundation-native::encoder'] : [])]])),
      tierOptions: {}, optionsLabel: null };
    case 'get_yuey_tiers': return { installed: tiers.filter((tier) => models.find((entry) => entry.id === `yuey::${tier}`)?.status === 'downloaded'), chosen: selected, active: selected };
    case 'prepare_native_models': return args.componentIds;
    case 'get_services': return [{ ...serviceInfo(), status: query.has('running') ? 'running' : serviceInfo().status }];
    case 'activate_native_runtime':
    case 'select_native_model':
      selected = args.encoding;
      await emit('services-updated', [serviceInfo()]);
      return { encoding: selected };
    case 'get_migration_preview': return { legacyRuntimePresent: false, warnings: [], pythonStillNeeded: null, cleanupCandidates: [], cleanupToken: 'fixture' };
    case 'cleanup_legacy_installation': return { selection: { encoding: selected }, errors: [] };
    case 'rebuild_env':
      if (!query.has('carey-family') || args.serviceId !== 'acemusic') throw new Error('Unexpected runtime install');
      aceMusicInstalled = true;
      await emit('services-updated', [serviceInfo()]);
      return;
    case 'start_service':
      if (query.has('slow-metal-start')) {
        await emit('services-updated', [{
          ...serviceInfo(),
          start_blocker: "is waiting for jerry model and runtime checks to finish",
          build_status: {
            building: true, current_step: 0, total_steps: 1, error: null, log: '',
            step_label: 'Testing native generation on Metal. Shader compilation can take several minutes. 15s elapsed.',
          },
        }]);
      }
      if (query.has('hold')) await new Promise((resolve) => window.finishStart = resolve);
      if (query.has('fail-start')) throw 'Native model verification failed';
      selected ??= reference;
      running = true;
      await emit('services-updated', [serviceInfo()]);
      return;
    case 'install_shared_runtime':
      runtimeBackend = runtimePreference;
      await emit('services-updated', [{ ...serviceInfo(), native_backend: runtimeBackend }]);
      return;
    case 'save_app_settings':
      if (args.settings.yueyGeneration) {
        window.savedYueyGeneration = args.settings.yueyGeneration;
        return { yueyGeneration: args.settings.yueyGeneration };
      }
      runtimePreference = args.settings.nativeBackends?.[serviceId] ?? runtimePreference; selected = args.settings.yueyEncoding ?? selected; return {};
    case 'restart_service': audioTools = { ...audioTools, restartNeeded: false }; return;
    case 'open_url': return;
    case 'stop_service':
      if (args.serviceId !== 'yuey') throw new Error('Only Yuey is running in this fixture');
      yueyGenerationRunning = false;
      return;
    case 'download_model': {
      if (query.has('old-runtime')) throw "Update yuey's runtime to add this tokenizer.";
      models = models.map((entry) => entry.id === args.modelId ? { ...entry, status: 'downloading' } : entry);
      downloads.push({ model_id: args.modelId, progress: 0.4, status: 'downloading', message: 'Downloading model', error: null });
      await emit('models-updated', models);
      await emit('download-progress', downloads);
      window.finishDownload = async () => {
        models = models.map((entry) => entry.id === args.modelId ? { ...entry, status: 'downloaded' } : entry);
        downloads.length = 0;
        await emit('download-progress', downloads);
        await emit('models-updated', models);
      };
      return;
    }
    default: throw new Error(`Unexpected test IPC: ${command}`);
  }
}, { shouldMockEvents: true });
mount(Harness, { target: document.getElementById('app'), props: { serviceId, controls: query.has('controls'), showCareyFamily: query.has('carey-family'), showRecommendations: query.has('recommendations'), showRuntime: query.has('runtime'), showAudio: query.has('audio-tools'), showRow: query.has('row'), initialService: serviceInfo(), captioning: query.has('captioning'), yueyTraining: query.has('yuey-training'), yueyLoras: query.get('yuey-loras'), sa3Loras: query.get('sa3-loras') } });
