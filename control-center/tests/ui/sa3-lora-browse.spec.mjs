import { test, expect } from '@playwright/test';

const calls = (page, command) => page.evaluate((name) =>
  window.testCalls.filter((call) => call.command === name).map((call) => call.args), command);

const card = (dialog, name) => dialog.locator('article').filter({ has: dialog.page().getByText(name, { exact: true }) });

test('SA3 browse shows each registry LoRA in its install state', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(dialog.getByRole('tab', { name: 'browse' })).toHaveAttribute('aria-selected', 'true');
  await expect(card(dialog, 'keygen').getByRole('button', { name: 'install' })).toBeEnabled();
  await expect(card(dialog, 'keygen')).toContainText('keygen groove');
  await expect(card(dialog, 'keygen')).toContainText('+1 more');
  await expect(card(dialog, 'succession')).toContainText('installed');
  await expect(card(dialog, 'kev')).toContainText('you have v1');
  await expect(card(dialog, 'neon')).toContainText('anonymous');
  await expect(card(dialog, 'neon')).toContainText('community');
  await expect(card(dialog, 'keygen')).not.toContainText('official');
  await expect(card(dialog, 'neon')).toContainText('n30n');
  await expect(dialog.getByText(/ratatat was taken down from the registry \(uploader asked\)/)).toBeVisible();
  await expect(dialog.getByText('registry v1').first()).toBeVisible();
  // A LoRA an older converter prepared still works: no "needs preparing".
  await expect(dialog.getByText('ready', { exact: true })).toHaveCount(4);
  await expect(dialog.getByText('needs preparing')).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: /^prepare/ })).toHaveCount(0);

  await card(dialog, 'keygen').getByRole('button', { name: 'LukHash on YouTube ↗' }).click();
  await card(dialog, 'keygen').getByRole('button', { name: 'request takedown' }).click();
  expect(await calls(page, 'open_registry_link')).toEqual([
    { url: 'https://www.youtube.com/channel/UCPOeoWonGJfK6wM3S8hZ0Tw' },
    { url: 'mailto:takedowns@example.com?subject=takedown%20request%3A%20sa3-medium%2Fkeygen' },
  ]);

  await dialog.getByLabel('search the LoRA registry').fill('neurofunk');
  await expect(dialog.locator('article')).toHaveCount(1);
  await dialog.getByLabel('search the LoRA registry').fill('zzz');
  await expect(dialog.getByText('nothing matches "zzz".')).toBeVisible();
});

test('SA3 browse installs with progress and remembers the tab', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped&hold-install');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await card(dialog, 'keygen').getByRole('button', { name: 'install' }).click();
  await expect(card(dialog, 'keygen').getByText('downloading 50%')).toBeVisible();
  // One install at a time.
  await expect(card(dialog, 'neon').getByRole('button', { name: 'install' })).toBeDisabled();
  await page.evaluate(() => window.finishInstall());
  await expect(dialog.getByText('installed keygen. refresh the plugin\'s LoRA menu to use it.')).toBeVisible();
  await expect(card(dialog, 'keygen')).toContainText('installed');
  expect(await calls(page, 'install_sa3_registry_lora')).toEqual([{ id: 'keygen', name: 'keygen', update: false }]);

  await dialog.getByRole('tab', { name: 'from a file' }).click();
  await page.reload();
  await expect(page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByRole('tab', { name: 'from a file' }))
    .toHaveAttribute('aria-selected', 'true');
  await page.evaluate(() => localStorage.clear());
});

test('SA3 browse asks for another name when one is taken, and updates in place', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await card(dialog, 'koan').getByRole('button', { name: 'install' }).click();
  const name = card(dialog, 'koan').getByRole('textbox');
  await expect(name).toHaveValue('koan-2');
  await name.fill('kev');
  await expect(card(dialog, 'koan').getByRole('button', { name: 'install' })).toBeDisabled();
  await name.fill('koan-registry');
  await card(dialog, 'koan').getByRole('button', { name: 'install' }).click();
  await expect(card(dialog, 'koan')).toContainText('installed as koan-registry');

  await card(dialog, 'kev').getByRole('button', { name: 'update' }).click();
  await expect(dialog.getByText('updated kev to v2. its strength is unchanged.')).toBeVisible();
  expect(await calls(page, 'install_sa3_registry_lora')).toEqual([
    { id: 'koan', name: 'koan-registry', update: false },
    { id: 'kev', name: 'kev', update: true },
  ]);
});

test('SA3 browse waits for SA3 to stop and recovers from being offline', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=running&running');
  let dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(card(dialog, 'keygen').getByRole('button', { name: 'install' })).toBeDisabled();
  await expect(card(dialog, 'keygen').getByRole('button', { name: 'install' })).toHaveAttribute('title', 'stop SA3 to install');

  await page.goto('/tests/ui/?sa3-loras=stopped&registry-offline');
  dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(dialog.getByRole('alert')).toContainText("Can't reach the LoRA registry");
  await page.evaluate(() => { window.registryBack = true; });
  await dialog.getByRole('button', { name: 'try again' }).click();
  await expect(card(dialog, 'keygen')).toBeVisible();
});
