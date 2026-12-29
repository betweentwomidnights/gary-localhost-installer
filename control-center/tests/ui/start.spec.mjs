import { test, expect } from '@playwright/test';

for (const service of ['sa3', 'carey', 'gary', 'stable-audio', 'foundation', 'melodyflow']) {
  test(`${service}: the only downloaded precision needs Start without a Use click`, async ({ page }) => {
    await page.goto(`/tests/ui/?service=${service}&fresh&row`);
    await expect(page.getByRole('combobox', { name: /precision/ }).first()).toHaveValue(service === 'carey' ? 'BF16' : 'F16');
    await expect(page.getByRole('button', { name: 'use', exact: true })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'start', exact: true })).toBeEnabled();
    expect(await page.evaluate(() => window.testCalls.filter(({ command }) => ['activate_native_runtime', 'start_service'].includes(command)))).toEqual([]);
    await page.getByRole('button', { name: 'start', exact: true }).click();
    await expect(page.getByRole('button', { name: 'stop', exact: true })).toBeVisible();
    expect(await page.evaluate(() => window.testCalls.filter(({ command }) => command === 'start_service'))).toHaveLength(1);
  });
}

test('multiple downloaded precisions require an explicit choice before first start', async ({ page }) => {
  await page.goto('/tests/ui/?service=sa3&fresh&row&all');
  await expect(page.getByRole('button', { name: 'start', exact: true })).toBeDisabled();
  await expect(page.locator('.service-row')).toContainText('multiple generation precisions');
  await page.getByRole('combobox', { name: 'generation tier precision', exact: true }).selectOption('Q4_K_M');
  await page.getByRole('region', { name: 'generation tier', exact: true }).getByRole('button', { name: 'use', exact: true }).click();
  await expect(page.getByRole('button', { name: 'start', exact: true })).toBeEnabled();
  expect(await page.evaluate(() => window.testCalls.find(({ command }) => command === 'activate_native_runtime').args.encoding)).toBe('Q4_K_M');
});

test('a missing shared component explains the disabled Start button', async ({ page }) => {
  await page.goto('/tests/ui/?service=sa3&fresh&row&missing-shared');
  await expect(page.getByRole('button', { name: 'start', exact: true })).toBeDisabled();
  await expect(page.locator('.service-row')).toContainText('required shared components');
});

test('pending activation prevents duplicate starts and failures remain visible', async ({ page }) => {
  await page.goto('/tests/ui/?service=sa3&fresh&row&hold&fail-start');
  await page.getByRole('button', { name: 'start', exact: true }).click();
  await expect(page.getByRole('button', { name: 'starting...', exact: true })).toBeDisabled();
  await expect.poll(() => page.evaluate(() => typeof window.finishStart)).toBe('function');
  await page.evaluate(() => window.finishStart());
  await expect(page.getByRole('alert')).toContainText('Native model verification failed');
  await expect(page.getByRole('button', { name: 'stop', exact: true })).toHaveCount(0);
});

test('Jerry shows the active Metal check instead of a generic wait message', async ({ page }) => {
  await page.goto('/tests/ui/?service=stable-audio&fresh&row&hold&slow-metal-start');
  await page.getByRole('button', { name: 'start', exact: true }).click();
  const row = page.locator('.service-row');
  await expect(row.getByRole('status')).toContainText('Shader compilation can take several minutes. 15s elapsed.');
  await expect(row).not.toContainText('is waiting for jerry model and runtime checks');
  await page.evaluate(() => window.finishStart());
  await expect(row.getByRole('button', { name: 'stop', exact: true })).toBeVisible();
});

test('an existing Python environment keeps its usual Start action', async ({ page }) => {
  await page.goto('/tests/ui/?service=sa3&legacy&row');
  await expect(page.getByRole('button', { name: 'start', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'start', exact: true }).click();
  expect(await page.evaluate(() => window.testCalls.some(({ command }) => command === 'activate_native_runtime'))).toBe(false);
});

test('ACE Music installs and starts its own runtime inside the Carey family', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&carey-family');
  const family = page.getByRole('region', { name: 'carey model family' });
  const aceMusic = family.locator('.service-row').filter({ hasText: 'ace music' });
  await expect(aceMusic.getByRole('button', { name: 'start', exact: true })).toBeDisabled();
  await aceMusic.getByRole('button', { name: 'install runtime', exact: true }).click();
  await expect(aceMusic.getByRole('button', { name: 'reinstall runtime', exact: true })).toBeVisible();
  await expect(aceMusic.getByRole('button', { name: 'start', exact: true })).toBeEnabled();
  await aceMusic.getByRole('button', { name: 'start', exact: true }).click();
  await expect(aceMusic.getByRole('button', { name: 'stop', exact: true })).toBeVisible();
  expect(await page.evaluate(() => window.testCalls.filter(({ command }) => ['rebuild_env', 'start_service'].includes(command))))
    .toEqual([{ command: 'rebuild_env', args: { serviceId: 'acemusic' } }, { command: 'start_service', args: { serviceId: 'acemusic' } }]);
});

test('ACE Music switches its runtime from CUDA to Vulkan', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&runtime');
  const backend = page.getByLabel('backend');
  await expect(backend.locator('option')).toHaveText(['auto', 'cuda', 'vulkan']);
  await backend.selectOption('vulkan');
  await expect(page.getByText('Installed on cuda, set to vulkan: reinstall to switch.')).toBeVisible();
  await page.getByRole('button', { name: 'reinstall runtime' }).click();
  await expect(page.getByText('test · vulkan')).toBeVisible();
  expect(await page.evaluate(() => window.testCalls.filter(({ command }) => ['save_app_settings', 'install_shared_runtime'].includes(command))))
    .toEqual([{ command: 'save_app_settings', args: { settings: { nativeBackends: { acemusic: 'vulkan' } } } },
      { command: 'install_shared_runtime', args: { serviceId: 'acemusic' } }]);
});

test('ACE Music queues the Flash model directly from the service panel', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&recommendations&missing-model');
  const download = page.getByRole('button', { name: 'download recommended models' });
  await expect(download).toBeEnabled();
  await expect(page.getByRole('alert')).toHaveCount(0);
  await download.click();
  await expect.poll(() => page.evaluate(() => window.testCalls.find(({ command }) => command === 'prepare_native_models')?.args)).toEqual({
    serviceId: 'acemusic', componentIds: ['acemusic-native::flash::MIXED'], waitForCompletion: false,
  });
  expect(await page.evaluate(() => window.testCalls.some(({ command }) => command === 'get_migration_profile'))).toBe(false);
});

test('ACE Music adds its audio tools and offers the restart they need', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&audio-tools&running');
  const panel = page.getByRole('region', { name: 'Remix and continue from audio' });
  await expect(panel).toContainText("3.5 GB plus yuey's runtime");
  await panel.getByRole('button', { name: 'add audio tools' }).click();
  await expect(panel.getByRole('status')).toHaveText("Installing yuey's runtime...");
  await expect(panel.getByRole('button')).toHaveCount(0);

  await page.evaluate(() => window.finishAudioTools('Download failed: no connection'));
  await expect(panel.getByRole('alert')).toContainText('no connection');
  await panel.getByRole('button', { name: 'try again' }).click();
  await page.evaluate(() => window.finishAudioTools());
  await expect(panel.getByRole('alert')).toHaveCount(0);
  await panel.getByRole('button', { name: 'restart ace music' }).click();
  await expect(panel).toContainText('ready.');
  await expect(panel.getByRole('button')).toHaveCount(0);
  expect(await page.evaluate(() => window.testCalls.filter(({ command }) => command === 'restart_service').map(({ args }) => args)))
    .toEqual([{ serviceId: 'acemusic' }]);
});

test('ACE Music only offers the audio tools that are missing', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&audio-tools&score-only&fail-install');
  const panel = page.getByRole('region', { name: 'Remix and continue from audio' });
  await expect(panel).toContainText('remix and score continuation are ready');
  await expect(panel).toContainText('1.9 GB');
  await expect(panel).not.toContainText("plus yuey's runtime");
  await panel.getByRole('button', { name: 'add audio tools' }).click();
  await expect(panel.getByRole('alert')).toContainText('chosen storage');
  await expect(panel.getByRole('button', { name: 'add audio tools' })).toBeEnabled();
});

test('darius adds its audio tools without a restart', async ({ page }) => {
  await page.goto('/tests/ui/?service=darius&audio-tools&running');
  const panel = page.getByRole('region', { name: 'MRT2 from a recording' });
  await expect(panel).toContainText("1.4 GB plus yuey's runtime");
  await panel.getByRole('button', { name: 'add audio tools' }).click();
  await expect(panel.getByRole('status')).toHaveText('Downloading sheetsage2 (1/1)');
  await expect(panel.getByRole('button')).toHaveCount(0);

  await page.evaluate(() => window.finishAudioTools('Download failed: no connection'));
  await expect(panel.getByRole('alert')).toContainText('no connection');
  await panel.getByRole('button', { name: 'try again' }).click();
  await page.evaluate(() => window.finishAudioTools());
  await expect(panel.getByRole('alert')).toHaveCount(0);
  await expect(panel).toContainText('ready.');
  await expect(panel.getByRole('button')).toHaveCount(0);

  // With yuey's runtime already there, only its model is missing.
  await page.goto('/tests/ui/?service=darius&audio-tools&yuey-runtime');
  await expect(panel).toContainText('1.4 GB');
  await expect(panel).not.toContainText("plus yuey's runtime");
});

test('ACE Music hides the recommended download when Flash is installed', async ({ page }) => {
  await page.goto('/tests/ui/?service=acemusic&recommendations');
  await expect.poll(() => page.evaluate(() => window.testCalls.some(({ command }) => command === 'get_models'))).toBe(true);
  await expect(page.getByRole('button', { name: 'download recommended models' })).toHaveCount(0);
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect(await page.evaluate(() => window.testCalls.some(({ command }) => command === 'get_migration_profile'))).toBe(false);
});
