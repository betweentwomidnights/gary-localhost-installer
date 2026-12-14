import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const script = fileURLToPath(new URL('./pin_native_release.mjs', import.meta.url));
function fixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'gary-pin-'));
  const manifest = path.join(root, 'services.json');
  const sums = path.join(root, 'SHA256SUMS');
  const packageDef = { version: 'v0.1.1', platforms: { 'windows-x64': {
    core: { url: 'https://github.com/owner/sa3.cpp/releases/download/v0.1.1/sa3-v0.1.1-core.zip', sha256: 'a'.repeat(64) },
    backends: { cuda: { url: 'https://github.com/owner/sa3.cpp/releases/download/v0.1.1/sa3-v0.1.1-cuda.zip', sha256: 'b'.repeat(64), requires: ['cudart-12.8'] } },
  } } };
  const source = { nativeBundles: { sa3: packageDef }, services: [
    { id: 'sa3', native: { bundle: 'sa3', executable: 'sa3-server.exe' } },
    { id: 'other', native: packageDef },
  ], nativeRuntimes: { 'cudart-12.8': { url: 'https://example.com/cudart.zip', sha256: 'c'.repeat(64) } } };
  fs.writeFileSync(manifest, JSON.stringify(source, null, 2));
  fs.writeFileSync(sums, `${'d'.repeat(64)}  sa3-v0.1.2-core.zip\n${'e'.repeat(64)}  sa3-v0.1.2-cuda.zip\n`);
  return { root, manifest, sums, source, run: (...target) => spawnSync(process.execPath, [script,
    ...target, '--repo', 'owner/sa3.cpp', '--tag', 'v0.1.2', '--manifest', manifest, '--sums', sums], { encoding: 'utf8' }) };
}

test('bundle pin changes only its packages, preserving consumers and other pins', () => {
  const f = fixture();
  try {
    const result = f.run('--bundle', 'sa3');
    assert.equal(result.status, 0, result.stderr);
    const updated = JSON.parse(fs.readFileSync(f.manifest, 'utf8'));
    assert.equal(updated.nativeBundles.sa3.version, 'v0.1.2');
    const platform = updated.nativeBundles.sa3.platforms['windows-x64'];
    assert.equal(platform.core.sha256, 'd'.repeat(64));
    assert.match(platform.core.url, /v0\.1\.2\/sa3-v0\.1\.2-core\.zip$/);
    assert.equal(platform.backends.cuda.sha256, 'e'.repeat(64));
    assert.deepEqual(platform.backends.cuda.requires, ['cudart-12.8']);
    assert.deepEqual(updated.services, f.source.services);
    assert.deepEqual(updated.nativeRuntimes, f.source.nativeRuntimes);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

function withLinux(f, previewTag) {
  const source = JSON.parse(fs.readFileSync(f.manifest, 'utf8'));
  const linux = (platform) => ({
    core: { url: `https://github.com/owner/sa3.cpp/releases/download/${previewTag}/sa3-v0.1.1-${platform}-core.zip`, sha256: 'f'.repeat(64) },
    backends: { vulkan: { url: `https://github.com/owner/sa3.cpp/releases/download/${previewTag}/sa3-v0.1.1-${platform}-vulkan.zip`, sha256: '9'.repeat(64) } },
  });
  for (const platform of ['linux-x64', 'linux-arm64']) source.nativeBundles.sa3.platforms[platform] = linux(platform);
  fs.writeFileSync(f.manifest, JSON.stringify(source, null, 2));
  return source;
}

test('Linux packages move from a preview onto the same release when it carries them', () => {
  const f = fixture();
  try {
    withLinux(f, 'linux-v0.1.1-preview.1');
    const linuxSums = path.join(f.root, 'SHA256SUMS-linux');
    fs.writeFileSync(linuxSums, ['linux-x64', 'linux-arm64'].flatMap((platform, i) => [
      `${String(i + 1).repeat(64)}  sa3-v0.1.2-${platform}-core.zip`,
      `${String(i + 3).repeat(64)}  sa3-v0.1.2-${platform}-vulkan.zip`]).join('\n'));
    const result = f.run('--bundle', 'sa3', '--linux-sums', linuxSums);
    assert.equal(result.status, 0, result.stderr);
    const platforms = JSON.parse(fs.readFileSync(f.manifest, 'utf8')).nativeBundles.sa3.platforms;
    assert.match(platforms['linux-x64'].core.url, /download\/v0\.1\.2\/sa3-v0\.1\.2-linux-x64-core\.zip$/);
    assert.equal(platforms['linux-x64'].core.sha256, '1'.repeat(64));
    assert.match(platforms['linux-arm64'].backends.vulkan.url, /download\/v0\.1\.2\/sa3-v0\.1\.2-linux-arm64-vulkan\.zip$/);
    assert.equal(platforms['linux-arm64'].backends.vulkan.sha256, '4'.repeat(64));
    assert.equal(platforms['windows-x64'].core.sha256, 'd'.repeat(64));
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

test('a release without Linux packages keeps the Linux preview pins', () => {
  const f = fixture();
  try {
    const source = withLinux(f, 'linux-v0.1.1-preview.1');
    const result = f.run('--bundle', 'sa3');
    assert.equal(result.status, 0, result.stderr);
    const platforms = JSON.parse(fs.readFileSync(f.manifest, 'utf8')).nativeBundles.sa3.platforms;
    assert.deepEqual(platforms['linux-x64'], source.nativeBundles.sa3.platforms['linux-x64']);
    assert.equal(platforms['windows-x64'].core.sha256, 'd'.repeat(64));
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

test('macOS checksums pin both references to the universal archive', () => {
  const f = fixture();
  try {
    const source = JSON.parse(fs.readFileSync(f.manifest, 'utf8'));
    const archive = {
      url: 'https://github.com/owner/sa3.cpp/releases/download/v0.1.1/sa3-v0.1.1-macos-universal.zip',
      sha256: 'f'.repeat(64),
    };
    source.nativeBundles.sa3.platforms['macos-arm64'] = {
      core: archive, backends: { metal: archive }, prefer: ['metal'],
    };
    fs.writeFileSync(f.manifest, JSON.stringify(source, null, 2));
    const macosSums = path.join(f.root, 'SHA256SUMS-macos');
    fs.writeFileSync(macosSums, `${'9'.repeat(64)}  sa3-v0.1.2-macos-universal.zip\n`);
    const result = f.run('--bundle', 'sa3', '--macos-sums', macosSums);
    assert.equal(result.status, 0, result.stderr);
    const platform = JSON.parse(fs.readFileSync(f.manifest, 'utf8')).nativeBundles.sa3.platforms['macos-arm64'];
    assert.equal(platform.core.sha256, '9'.repeat(64));
    assert.match(platform.core.url, /download\/v0\.1\.2\/sa3-v0\.1\.2-macos-universal\.zip$/);
    assert.deepEqual(platform.backends.metal, platform.core);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

test('consumer service pin directs the caller to the bundle without writing', () => {
  const f = fixture();
  try {
    const before = fs.readFileSync(f.manifest, 'utf8');
    const result = f.run('--service', 'sa3');
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /--bundle sa3/);
    assert.equal(fs.readFileSync(f.manifest, 'utf8'), before);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

test('incomplete release hashes leave the manifest intact', () => {
  const f = fixture();
  try {
    fs.writeFileSync(f.sums, `${'d'.repeat(64)}  sa3-v0.1.2-core.zip\n`);
    const before = fs.readFileSync(f.manifest, 'utf8');
    const result = f.run('--bundle', 'sa3');
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /no sa3-v0.1.2-cuda.zip/);
    assert.equal(fs.readFileSync(f.manifest, 'utf8'), before);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

function pinDarius(f, missingLinux = false) {
  const sums = path.join(f.root, 'SHA256SUMS');
  const linuxSums = path.join(f.root, 'SHA256SUMS-linux');
  fs.writeFileSync(sums, ['core', 'cuda', 'vulkan', 'standalone'].map((part, i) =>
    `${String(i + 1).repeat(64)}  darius-v0.1.0-windows-x64-${part}.zip\n`).join(''));
  const linuxFiles = ['linux-x64', 'linux-arm64'].flatMap((platform) =>
    ['core', 'vulkan'].map((part) => `darius-v0.1.0-${platform}-${part}.zip`));
  if (missingLinux) linuxFiles.pop();
  fs.writeFileSync(linuxSums, linuxFiles.map((file, i) =>
    `${String(i + 5).repeat(64)}  ${file}\n`).join(''));
  return spawnSync(process.execPath, [script, '--service', 'darius', '--repo', 'betweentwomidnights/mrt.cpp',
    '--tag', 'v0.1.0', '--manifest', f.manifest, '--sums', sums, '--linux-sums', linuxSums], { encoding: 'utf8' });
}

test('first darius release registers verified packages without changing the existing services', () => {
  const f = fixture();
  try {
    const result = pinDarius(f);
    assert.equal(result.status, 0, result.stderr);
    const { services, ...otherSections } = JSON.parse(fs.readFileSync(f.manifest, 'utf8'));
    const { services: oldServices, ...oldSections } = f.source;
    assert.deepEqual(services.slice(0, -1), oldServices);
    assert.deepEqual(otherSections, oldSections);
    const darius = services.at(-1);
    assert.equal(darius.id, 'darius');
    assert.equal(darius.native.executable, 'darius-server.exe');
    assert.equal(darius.env.MRT_MODELS_DIR, '${MODELS_DIR}/darius');
    const platforms = darius.native.platforms;
    assert.equal(platforms['windows-x64'].core.sha256, '1'.repeat(64));
    assert.deepEqual(platforms['windows-x64'].backends.cuda.requires, ['cudart-12.8']);
    assert.deepEqual(platforms['windows-x64'].prefer, ['cuda', 'vulkan']);
    assert.equal(platforms['linux-x64'].backends.vulkan.sha256, '6'.repeat(64));
    assert.equal(platforms['linux-arm64'].backends.vulkan.sha256, '8'.repeat(64));
    assert.match(platforms['linux-arm64'].core.url, /mrt\.cpp\/releases\/download\/v0\.1\.0\/darius-v0\.1\.0-linux-arm64-core\.zip$/);
    const before = fs.readFileSync(f.manifest, 'utf8');
    assert.equal(pinDarius(f).status, 0);
    assert.equal(fs.readFileSync(f.manifest, 'utf8'), before);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});

test('first darius release leaves the manifest intact if an architecture is incomplete', () => {
  const f = fixture();
  try {
    const before = fs.readFileSync(f.manifest, 'utf8');
    const result = pinDarius(f, true);
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /no darius-v0\.1\.0-linux-arm64-vulkan\.zip/);
    assert.equal(fs.readFileSync(f.manifest, 'utf8'), before);
  } finally { fs.rmSync(f.root, { recursive: true }); }
});
