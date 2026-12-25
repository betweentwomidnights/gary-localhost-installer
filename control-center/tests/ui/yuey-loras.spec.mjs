import { test, expect } from '@playwright/test';

const calls = (page, command) => page.evaluate((name) =>
  window.testCalls.filter((call) => call.command === name).map((call) => call.args), command);

test('Yuey imports a LoRA pair with each part at its own strength', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog).toContainText('kev');
  await expect(dialog.getByText('instrumental only')).toBeVisible();
  // old-import was converted by an earlier runtime; it still loads.
  await expect(dialog.getByText('needs preparing')).toHaveCount(0);
  await dialog.getByLabel('name').fill('keygen');
  await dialog.getByLabel('semantic (AR) adapter file').fill('/loras/keygen/ar/adapter_model.safetensors');
  await dialog.getByLabel('acoustic (NAR) adapter file').fill('/loras/keygen/nar/adapter_model.safetensors');
  await dialog.getByLabel('semantic (AR) strength').fill('0.8');
  await dialog.getByLabel('acoustic (NAR) strength').fill('0.5');
  await dialog.getByLabel('dice prompts, one per line (optional)').fill('keygen chiptune\n\n8-bit demoscene tracker music');
  await dialog.getByRole('button', { name: 'add LoRA' }).click();
  await expect(dialog.getByText(/added keygen/)).toBeVisible();
  expect(await calls(page, 'yuey_import_lora')).toEqual([{ request: {
    name: 'keygen',
    sources: [
      { expert: 'ar', path: '/loras/keygen/ar/adapter_model.safetensors', config: null, strength: 0.8 },
      { expert: 'nar', path: '/loras/keygen/nar/adapter_model.safetensors', config: null, strength: 0.5 },
    ],
    prompts: ['keygen chiptune', '', '8-bit demoscene tracker music'],
  } }]);
  await expect(dialog.getByText('your LoRAs (3)')).toBeVisible();
  await expect(dialog.getByText(/trained on instrumental music|vocals/)).toHaveCount(0);
  await expect(dialog.getByLabel('name')).toHaveValue('');
});

test('Yuey changes an import strength, which converts it again', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await dialog.getByLabel('adapter strength').fill('0.7');
  await dialog.getByRole('button', { name: 'save', exact: true }).click();
  await expect(dialog.getByText(/converted old-import again/)).toBeVisible();
  expect(await calls(page, 'yuey_update_lora')).toEqual([{ id: 'old-import', change: { action: 'strengths', values: { any: 0.7 } } }]);
  await expect(dialog.getByRole('button', { name: 'prepare 1' })).toHaveCount(0);
});

test('Yuey LoRAs point to the keygen pair as an example', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog).toContainText('adapter-ar/lora.safetensors as the semantic (AR) adapter');
  await expect(dialog).toContainText('adapter-nar/lora.safetensors as the acoustic (NAR) one');
  await dialog.getByRole('button', { name: 'keygen LoRA' }).click();
  expect(await calls(page, 'open_url')).toEqual([{ url: 'https://huggingface.co/monsterovich/yue2-keygen-music-lora' }]);
});

test('Yuey LoRAs wait for Yuey to stop and for a runtime with the converter', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=running');
  let dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog.getByText('stop Yuey to add or change LoRAs.')).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'remove' })).toBeDisabled();
  await page.goto('/tests/ui/?yuey-loras=stopped&no-converter');
  dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog.getByText(/this one has no yue2-lora-convert/)).toBeVisible();
  await dialog.getByLabel('name').fill('keygen');
  await dialog.getByLabel('semantic (AR) adapter file').fill('/loras/ar.safetensors');
  await expect(dialog.getByRole('button', { name: 'add LoRA' })).toBeDisabled();
  // A GGUF needs no converter.
  await dialog.getByLabel('a Yuey GGUF').check();
  await dialog.getByLabel('GGUF adapter file').fill('/downloads/keygen-F32-LoRA.gguf');
  await expect(dialog.getByRole('button', { name: 'add LoRA' })).toBeEnabled();
  await expect(dialog.getByText('your LoRAs (2)')).toBeVisible();
});

test('Yuey installs a GGUF someone trained, as it is', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await dialog.getByLabel('a Yuey GGUF').check();
  await expect(dialog.getByLabel('GGUF strength')).toHaveCount(0);
  await expect(dialog.getByText('advanced: separate configuration files')).toHaveCount(0);
  await dialog.getByLabel('GGUF adapter file').fill('C:\\Users\\me\\Downloads\\billie-whole-v2-F32-LoRA.gguf');
  await dialog.getByLabel('name').fill('billie');
  await dialog.getByRole('button', { name: 'add LoRA' }).click();
  await expect(dialog.getByText(/installed billie/)).toBeVisible();
  expect(await calls(page, 'yuey_install_gguf')).toEqual([{ request: {
    name: 'billie', path: 'C:\\Users\\me\\Downloads\\billie-whole-v2-F32-LoRA.gguf', prompts: [''],
  } }]);
  expect(await calls(page, 'yuey_import_lora')).toEqual([]);
  const card = dialog.locator('.entry-card').filter({ hasText: 'billie' });
  await expect(card.getByText('installed', { exact: true })).toBeVisible();
  await expect(card.getByRole('spinbutton')).toHaveCount(0);
  await expect(card.getByRole('button', { name: 'remove' })).toBeEnabled();
});

test('Yuey edits a trained style\'s prompts and deletes it with its run', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  const card = dialog.locator('.entry-card').filter({ hasText: 'kev' }).first();
  await card.getByText('dice prompts').click();
  await card.getByLabel('style_kev_4030 dice prompts').fill('kev. Breakbeat.\nkev. Jungle.');
  await card.getByRole('button', { name: 'save prompts' }).click();
  await expect(dialog.getByText("saved style_kev_4030's prompts")).toBeVisible();
  expect(await calls(page, 'yuey_update_lora')).toEqual([{ id: 'style_kev_4030', change: { action: 'prompts', prompts: ['kev. Breakbeat.', 'kev. Jungle.'] } }]);
  page.once('dialog', (confirm) => void confirm.dismiss());
  await card.getByRole('button', { name: 'delete files' }).click();
  expect(await calls(page, 'yuey_update_lora')).toHaveLength(1);
  page.once('dialog', (confirm) => void confirm.accept());
  await card.getByRole('button', { name: 'delete files' }).click();
  await expect(dialog.getByText('deleted kev and its training run')).toBeVisible();
  expect((await calls(page, 'yuey_update_lora'))[1]).toEqual({ id: 'style_kev_4030', change: { action: 'remove' } });
  await expect(dialog.getByText('your LoRAs (1)')).toBeVisible();
});
