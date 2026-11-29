import { test, expect } from '@playwright/test';

const calls = (page, command) => page.evaluate((name) =>
  window.testCalls.filter((call) => call.command === name).map((call) => call.args), command);

test('Yuey imports a LoRA pair with each part at its own strength', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog).toContainText('kev');
  await expect(dialog.getByText('instrumental only')).toBeVisible();
  await expect(dialog.getByText('needs preparing')).toBeVisible();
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

test('Yuey changes an import strength and prepares an outdated one', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await dialog.getByLabel('adapter strength').fill('0.7');
  await dialog.getByRole('button', { name: 'save', exact: true }).click();
  await expect(dialog.getByText(/converted old-import again/)).toBeVisible();
  expect(await calls(page, 'yuey_update_lora')).toEqual([{ id: 'old-import', change: { action: 'strengths', values: { any: 0.7 } } }]);
  await expect(dialog.getByRole('button', { name: 'prepare 1' })).toHaveCount(0);
});

test('Yuey LoRAs wait for Yuey to stop and for a runtime with the converter', async ({ page }) => {
  await page.goto('/tests/ui/?yuey-loras=running');
  let dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog.getByText('stop Yuey to add or change LoRAs.')).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'remove' })).toBeDisabled();
  await page.goto('/tests/ui/?yuey-loras=stopped&no-converter');
  dialog = page.getByRole('dialog', { name: 'Yuey LoRAs' });
  await expect(dialog.getByText(/this one has no yue2-lora-convert/)).toBeVisible();
  await expect(dialog.getByLabel('name')).toBeDisabled();
  await expect(dialog.getByRole('button', { name: 'add LoRA' })).toBeDisabled();
  await expect(dialog.getByText('your LoRAs (2)')).toBeVisible();
});
