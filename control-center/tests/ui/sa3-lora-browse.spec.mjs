import { test, expect } from '@playwright/test';

const calls = (page, command) => page.evaluate((name) =>
  window.testCalls.filter((call) => call.command === name).map((call) => call.args), command);

const card = (dialog, name) => dialog.locator('article').filter({ has: dialog.page().getByText(name, { exact: true }) });

// The manager opens on your LoRAs; the registry is its own view.
async function openRegistry(page, query = 'sa3-loras=stopped') {
  await page.goto(`/tests/ui/?${query}`);
  await page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByRole('button', { name: 'browse the registry' }).click();
  return page.getByRole('dialog', { name: 'LoRA registry' });
}

test('SA3 LoRAs open on your list, which marks registry installs', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(dialog.getByText('your LoRAs (4)')).toBeVisible();
  await expect(dialog.locator('article')).toHaveCount(0);
  await expect(dialog.getByText('registry v1').first()).toBeVisible();
  // A LoRA an older converter prepared still works: no "needs preparing".
  await expect(dialog.getByText('ready', { exact: true })).toHaveCount(4);
  await expect(dialog.getByText('needs preparing')).toHaveCount(0);
  await expect(dialog.getByRole('button', { name: /^prepare/ })).toHaveCount(0);
  // Nothing goes online until the registry is opened.
  expect(await calls(page, 'browse_sa3_lora_registry')).toEqual([]);
});

test('SA3 registry shows each LoRA in its install state', async ({ page }) => {
  const dialog = await openRegistry(page);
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

  await card(dialog, 'keygen').getByRole('button', { name: 'LukHash on YouTube ↗' }).click();
  // The address is spelled out to copy: a mailto link needs a mail app set up.
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard',
    { value: { writeText: async (text) => { window.copied = text; } } }));
  await card(dialog, 'keygen').getByRole('button', { name: 'request takedown' }).click();
  const takedown = dialog.getByRole('group', { name: 'request takedown of keygen' });
  await expect(takedown).toContainText('takedowns@example.com');
  await expect(takedown).toContainText('takedown request: sa3-medium/keygen');
  await takedown.getByRole('button', { name: 'copy address' }).click();
  await expect(takedown.getByRole('button', { name: '✓ copied' })).toBeVisible();
  expect(await page.evaluate(() => window.copied)).toBe('takedowns@example.com');
  await takedown.getByRole('button', { name: 'open mail app ↗' }).click();
  await card(dialog, 'keygen').getByRole('button', { name: 'request takedown' }).click();
  await expect(takedown).toHaveCount(0);
  expect(await calls(page, 'open_registry_link')).toEqual([
    { url: 'https://www.youtube.com/channel/UCPOeoWonGJfK6wM3S8hZ0Tw' },
    { url: 'mailto:takedowns@example.com?subject=takedown%20request%3A%20sa3-medium%2Fkeygen' },
  ]);

  await dialog.getByLabel('search the LoRA registry').fill('neurofunk');
  await expect(dialog.locator('article')).toHaveCount(1);
  await dialog.getByLabel('search the LoRA registry').fill('zzz');
  await expect(dialog.getByText('nothing matches "zzz".')).toBeVisible();

  // The corner arrow is the other way back.
  await dialog.getByRole('button', { name: 'back to your LoRAs' }).click();
  await expect(page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByText('your LoRAs (4)')).toBeVisible();
});

test('SA3 registry installs with progress, and back shows the new LoRA', async ({ page }) => {
  const dialog = await openRegistry(page, 'sa3-loras=stopped&hold-install');
  await card(dialog, 'keygen').getByRole('button', { name: 'install' }).click();
  await expect(card(dialog, 'keygen').getByText('downloading 50%')).toBeVisible();
  // One install at a time.
  await expect(card(dialog, 'neon').getByRole('button', { name: 'install' })).toBeDisabled();
  await page.evaluate(() => window.finishInstall());
  await expect(dialog.getByText('installed keygen. refresh the plugin\'s LoRA menu to use it.')).toBeVisible();
  await expect(card(dialog, 'keygen')).toContainText('installed');
  expect(await calls(page, 'install_sa3_registry_lora')).toEqual([{ id: 'keygen', name: 'keygen', update: false }]);

  // The search and back button stay reachable while the cards scroll.
  await page.setViewportSize({ width: 1024, height: 420 });
  await dialog.locator('article').last().scrollIntoViewIfNeeded();
  await expect(dialog.getByRole('button', { name: '← your LoRAs' })).toBeInViewport();
  await expect(dialog.getByRole('button', { name: 'back to your LoRAs' })).toBeInViewport();
  // Only the cards scroll; the modal itself stays put.
  expect(await dialog.evaluate((modal) => modal.scrollTop)).toBe(0);
  await dialog.getByRole('button', { name: '← your LoRAs' }).click();
  await expect(page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByText('your LoRAs (5)')).toBeVisible();
});

test('SA3 registry asks for another name when one is taken, and updates in place', async ({ page }) => {
  const dialog = await openRegistry(page);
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

test('SA3 registry fetches a fresh copy each time it opens', async ({ page }) => {
  const dialog = await openRegistry(page);
  await expect(card(dialog, 'keygen')).toBeVisible();
  await expect(dialog.locator('article')).toHaveCount(5);

  // Published while gary4local is open: going back and browsing again shows it.
  await page.evaluate(() => window.publishToRegistry('fresh'));
  await dialog.getByRole('button', { name: '← your LoRAs' }).click();
  await page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByRole('button', { name: 'browse the registry' }).click();
  await expect(card(dialog, 'fresh')).toBeVisible();
  expect(await calls(page, 'browse_sa3_lora_registry')).toHaveLength(2);

  // Offline on the next look: the last copy stays, under the error.
  await page.evaluate(() => { window.registryDown = true; });
  await dialog.getByRole('button', { name: 'back to your LoRAs' }).click();
  await page.getByRole('dialog', { name: 'SA3 LoRAs' }).getByRole('button', { name: 'browse the registry' }).click();
  await expect(dialog.getByRole('alert')).toContainText("Can't reach the LoRA registry");
  await expect(card(dialog, 'fresh')).toBeVisible();
});

test('SA3 registry waits for SA3 to stop and recovers from being offline', async ({ page }) => {
  let dialog = await openRegistry(page, 'sa3-loras=running&running');
  await expect(dialog.getByText('stop SA3 to install LoRAs.')).toBeVisible();
  await expect(card(dialog, 'keygen').getByRole('button', { name: 'install' })).toBeDisabled();
  await expect(card(dialog, 'keygen').getByRole('button', { name: 'install' })).toHaveAttribute('title', 'stop SA3 to install');

  dialog = await openRegistry(page, 'sa3-loras=stopped&registry-offline');
  await expect(dialog.getByRole('alert')).toContainText("Can't reach the LoRA registry");
  await page.evaluate(() => { window.registryBack = true; });
  await dialog.getByRole('button', { name: 'try again' }).click();
  await expect(card(dialog, 'keygen')).toBeVisible();
});
