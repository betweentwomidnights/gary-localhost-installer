import { test, expect } from '@playwright/test';

test('Yuey trains and registers from one click with live logs in the setup dialog', async ({ page }) => {
  test.setTimeout(60_000);
  await page.goto('/tests/ui/?yuey-training');
  await expect(page.getByRole('dialog')).toContainText('Q4_K_M');
  await expect(page.getByRole('note')).toContainText("We're still not happy with any of the LoRAs we've trained for this model.");
  await page.getByLabel('LoRA name').fill('Koan test');
  await page.getByLabel('Dataset folder').fill('/test/dataset');
  await page.getByLabel('Dataset folder').press('Tab');
  await expect(page.getByLabel('Trigger word')).toHaveValue('koan_test');
  await page.getByText('Training storage', { exact: true }).click();
  await page.getByLabel('AR teacher distributions').selectOption('online');
  await page.getByLabel('NAR conditioning').selectOption('rolling');
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect(page.getByRole('progressbar', { name: 'Training stage progress' })).toHaveAttribute('value', '28');
  await expect(page.getByLabel('LoRA name')).toHaveValue('Koan test');
  await expect(page.getByRole('dialog')).toHaveCount(1);
  await expect.poll(() => page.getByRole('dialog').evaluate((dialog) => dialog.scrollTop)).toBeGreaterThan(0);
  await expect(page.getByText(/Estimated peak disk 2.5 GiB/)).toBeVisible();
  await page.locator('summary').filter({ hasText: 'Dataset review' }).click();
  await expect(page.getByRole('row', { name: /piano.wav Heldout/ })).toBeVisible();
  await page.getByRole('button', { name: 'Select all' }).click();
  expect(await page.evaluate(() => window.getSelection().toString())).toContain('AR fit step 28 / 800');
  await page.evaluate(() => window.finishYueyTraining());
  await expect(page.getByText(/Koan test is available in Yuey/)).toBeVisible();
  await expect(page.getByText(/Selected step 500/)).toBeVisible();
  await expect(page.getByText(/Selected step 400/)).toBeVisible();
  const actions = await page.evaluate(() => window.testCalls.filter((call) => call.command === 'yuey_training_action').map((call) => call.args));
  expect(actions[0].request).toMatchObject({
    teacher_storage: 'online', conditioning_storage: 'rolling', family: 'dora',
    window_seconds: 30, rank: 32, ar_steps: 800, nar_steps: 400, companion: 'none',
  });
  expect(actions).toHaveLength(1);
  expect(actions[0].action).toBe('start');
  expect(await page.evaluate(() => window.testCalls.some(({ command }) => command === 'start_service'))).toBe(false);
});

test('Yuey keeps history open while generation is running and enables training after Stop', async ({ page }) => {
  test.setTimeout(60_000);
  await page.goto('/tests/ui/?yuey-training&yuey-generation-running');
  await page.getByLabel('Run history').selectOption('prior');
  await expect(page.getByRole('heading', { name: 'Prior run' })).toBeVisible();
  const train = page.getByRole('button', { name: 'Continue run' });
  await expect(train).toBeDisabled();
  await page.getByRole('button', { name: 'Stop Yuey generation' }).click();
  await expect(train).toBeEnabled();
  await expect(page.getByRole('heading', { name: 'Prior run' })).toBeVisible();
});

async function startTraining(page, query) {
  await page.goto(`/tests/ui/?yuey-training${query}`);
  await expect(page.getByRole('dialog')).toContainText('Q4_K_M');
  await page.getByLabel('LoRA name').fill('Koan test');
  await page.getByLabel('Dataset folder').fill('/test/dataset');
  await page.getByLabel('Dataset folder').press('Tab');
  await page.getByText('Advanced training', { exact: true }).click();
}

const startRequest = (page) => page.evaluate(() =>
  window.testCalls.find((call) => call.command === 'yuey_training_action')?.args.request);

test('Yuey always trains on the base model and never offers the companion', async ({ page }) => {
  await startTraining(page, '&yuey-no-companion');
  await expect(page.getByText(/instrumental companion/i)).toHaveCount(0);
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toMatchObject({ companion: 'none' });
  expect(await startRequest(page)).not.toHaveProperty('ar_seconds');
});

test('An older Yuey runtime is sent no companion choice', async ({ page }) => {
  await startTraining(page, '&yuey-old-runtime');
  await expect(page.getByText(/instrumental companion/i)).toHaveCount(0);
  await expect(page.getByText('train on full tracks', { exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toBeTruthy();
  expect(await startRequest(page)).not.toHaveProperty('companion');
});

test('Yuey edits and auto-labels captions in the SA3 prompt editor', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-training');
  await expect(page.getByRole('dialog')).toContainText('Q4_K_M');
  await page.getByLabel('LoRA name').fill('Koan test');
  await page.getByLabel('Dataset folder').fill('/test/dataset');
  await page.getByLabel('Dataset folder').press('Tab');
  await expect(page.getByText('2 of 2 recordings have a usable caption')).toBeVisible();
  await page.getByRole('button', { name: 'edit prompts' }).click();
  const editor = page.getByRole('dialog', { name: 'edit Yuey text sidecars' });
  await expect(editor).toBeVisible();
  await expect(editor.getByText('official SA3')).toHaveCount(0);
  await expect(editor.getByText('glitch hop.', { exact: true })).toBeVisible();
  await editor.getByLabel('caption', { exact: true }).fill('glitch hop, D minor');
  await expect(editor.getByText(/Yuey needs a tempo such as/)).toBeVisible();
  await expect(editor.getByText('bpm/key?')).toBeVisible();
  await editor.getByRole('button', { name: 'save sidecars' }).click();
  await expect(editor.getByText('1 of 2 recordings have a usable caption')).toBeVisible();
  const saves = await page.evaluate(() => window.testCalls.filter((call) => call.command === 'yuey_save_dataset_sidecars').map((call) => call.args));
  expect(saves).toEqual([{ datasetPath: '/test/dataset', sidecars: [{ audioPath: '/test/dataset/drums.flac', content: 'glitch hop, D minor' }] }]);
  await editor.getByRole('button', { name: 'auto-label all' }).click();
  await expect(editor.getByText('2 of 2 recordings have a usable caption')).toBeVisible();
  const starts = await page.evaluate(() => window.testCalls.filter((call) => call.command === 'yuey_start_autolabel').map((call) => call.args));
  expect(starts).toEqual([{ datasetPath: '/test/dataset', captionLmModel: 'acestep-5Hz-lm-1.7B' }]);
  await editor.getByRole('button', { name: 'close' }).click();
  await expect(page.getByText('2 of 2 recordings have a usable caption')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Train LoRA' })).toBeEnabled();
});

test('Yuey learning rates are written like 2e-5 and sent as numbers', async ({ page }) => {
  await startTraining(page, '');
  const ar = page.getByLabel('AR learning rate', { exact: true });
  await expect(ar).toHaveValue('2e-5');
  await expect(page.getByLabel('NAR learning rate')).toHaveValue('3e-5');
  await expect(page.getByText('decimal: 0.00002', { exact: true })).toBeVisible();
  await ar.fill('fast');
  await expect(page.getByText('use a rate from 1e-7 to 1e-3')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Train LoRA' })).toBeDisabled();
  await ar.fill('1e-4');
  await expect(page.getByText('decimal: 0.0001', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toMatchObject({ ar_lr: 0.0001, nar_lr: 0.00003 });
});

test('Yuey trains on full tracks and shows the planner memory and skipped recordings', async ({ page }) => {
  await startTraining(page, '');
  await page.getByText('train on full tracks', { exact: true }).click();
  const length = page.getByLabel('Full track length in seconds');
  await expect(length).toHaveValue('240');
  await expect(page.getByText(/About 5\.5 GiB of GPU memory for the planner/)).toBeVisible();
  await length.fill('10');
  await expect(page.getByText('Use 30 to 600 seconds.')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Train LoRA' })).toBeDisabled();
  await length.fill('300');
  await expect(page.getByText(/About 6\.3 GiB/)).toBeVisible();
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toMatchObject({ ar_seconds: 300, companion: 'none' });
  await expect(page.getByText(/Estimated planner GPU memory 5\.5 GiB/)).toBeVisible();
  await page.getByText('Skipped 1 recording').click();
  await expect(page.getByText('intro.wav · 12 s · shorter than the 30-second training window')).toBeVisible();
});

test('Yuey trains recordings with lyrics as vocal music', async ({ page }) => {
  await startTraining(page, '');
  await expect(page.getByText('2 of 2 recordings have a usable caption')).toBeVisible();
  await page.getByRole('button', { name: 'edit prompts' }).click();
  const editor = page.getByRole('dialog', { name: 'edit Yuey text sidecars' });
  await editor.getByLabel('lyrics (optional)').fill('[Verse]\nfirst line\n\n[Chorus]\nsecond line');
  await expect(editor.getByText('txt · lyrics')).toBeVisible();
  await editor.getByRole('button', { name: 'save sidecars' }).click();
  await expect(editor.getByText(/Sidecars updated/)).toBeVisible();
  const saves = await page.evaluate(() => window.testCalls.filter((call) => call.command === 'yuey_save_dataset_sidecars').map((call) => call.args));
  expect(saves[0].sidecars).toEqual([{ audioPath: '/test/dataset/drums.flac', content: 'glitch hop, 88 bpm, D minor',
    lyrics: '[Verse]\nfirst line\n\n[Chorus]\nsecond line' }]);
  await editor.getByRole('button', { name: 'close' }).click();
  await expect(page.getByText('2 of 2 recordings have a usable caption · 1 with lyrics')).toBeVisible();
  await expect(page.getByText(/Recordings with lyrics train as vocal music/)).toBeVisible();
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toMatchObject({ lyrics: true, companion: 'none' });
});

test('An older Yuey runtime warns that it would train lyrics as instrumental', async ({ page }) => {
  await startTraining(page, '&yuey-old-runtime&yuey-lyrics');
  await expect(page.getByText(/1 with lyrics/)).toBeVisible();
  await expect(page.getByText(/can't train with lyrics/)).toBeVisible();
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect.poll(() => startRequest(page)).toBeTruthy();
  expect(await startRequest(page)).not.toHaveProperty('lyrics');
});

test('Yuey deletes a finished run after confirming', async ({ page }) => {
  await startTraining(page, '');
  await page.getByRole('button', { name: 'Train LoRA' }).click();
  await expect(page.getByRole('button', { name: 'Delete run data' })).toHaveCount(0);
  await page.evaluate(() => window.finishYueyTraining());
  await expect(page.getByText(/Koan test is available in Yuey/)).toBeVisible();
  let message = '';
  page.once('dialog', (dialog) => { message = dialog.message(); void dialog.accept(); });
  await page.getByRole('button', { name: 'Delete run data' }).click();
  await expect.poll(() => message).toContain("Permanently delete the training run 'Koan test'");
  await expect.poll(() => page.evaluate(() => window.testCalls.filter((call) => call.command === 'yuey_training_delete_run').map((call) => call.args)))
    .toEqual([{ id: 'test' }]);
  await expect(page.getByRole('heading', { name: 'Koan test' })).toHaveCount(0);
});
