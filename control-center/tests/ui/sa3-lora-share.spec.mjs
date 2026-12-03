import { test, expect } from '@playwright/test';

const calls = (page, command) => page.evaluate((name) =>
  window.testCalls.filter((call) => call.command === name).map((call) => call.args), command);

const entry = (dialog, name) => dialog.locator('.entry-card').filter({ has: dialog.page().getByText(name, { exact: true }) });

test('only your own prepared LoRAs can be shared', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(entry(dialog, 'koan').getByRole('button', { name: 'share' })).toBeVisible();
  // kev, ratatat and succession came from the registry.
  await expect(dialog.getByRole('button', { name: 'share' })).toHaveCount(1);
  // Nothing was shared, so nothing goes online and there is no shared list.
  expect(await calls(page, 'refresh_sa3_shared_loras')).toEqual([]);
  await expect(dialog.getByText('shared with the registry')).toHaveCount(0);
});

test('sharing a LoRA sends the form and shows it in review', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped&hold-share');
  await entry(page.getByRole('dialog', { name: 'SA3 LoRAs' }), 'koan').getByRole('button', { name: 'share' }).click();
  const dialog = page.getByRole('dialog', { name: 'share a LoRA' });
  const form = dialog.getByRole('form', { name: 'share koan' });
  await expect(form.getByLabel('registry name: what people install it as')).toHaveValue('koan');
  await expect(form).toContainText('its 4 dice prompts go with it, such as “breakcore, glitch”, “neurofunk bass”, “glitch drums”');

  const submit = form.getByRole('button', { name: 'share for review' });
  await form.getByLabel('registry name: what people install it as').fill('My Koan');
  await expect(form).toContainText('lowercase letters, numbers, - and _');
  await expect(submit).toBeDisabled();
  await form.getByLabel('registry name: what people install it as').fill('my-koan');

  await form.getByLabel('title (optional)').fill('my koan');
  await form.getByLabel('description (optional)').fill('breakcore\nand glitch');
  await form.getByLabel('credited as (optional; blank is anonymous)').fill('  ');
  await form.getByRole('button', { name: 'add a link' }).click();
  await form.getByLabel('link 1 label').fill('KOAN Sound');
  await form.getByLabel('link 1 address').fill('http://youtube.com/@koansound');
  await expect(form).toContainText('the address for “KOAN Sound” must start with https://.');
  await expect(submit).toBeDisabled();
  // A real parameter after "&" has to go by hand, and the message says which character.
  await form.getByLabel('link 1 address').fill('https://www.youtube.com/watch?v=abc&t=3');
  await expect(form).toContainText("the address for “KOAN Sound” can't contain “&”.");
  // YouTube's share tracker is dropped: it's what puts an "&" in most YouTube links.
  await form.getByLabel('link 1 address').fill('https://youtube.com/playlist?list=PLkoan&si=AbC-123_x');
  await expect(form.locator('.hint.bad')).toHaveCount(0);
  await form.getByLabel('link 1 address').blur();
  await expect(form.getByLabel('link 1 address')).toHaveValue('https://youtube.com/playlist?list=PLkoan');
  await form.getByRole('button', { name: 'add a link' }).click();
  await form.getByRole('button', { name: 'remove link 2' }).click();
  await submit.click();

  await expect(form.getByRole('progressbar', { name: 'sharing koan' })).toHaveAttribute('aria-valuenow', '50');
  await expect(form).toContainText('uploading 50%');
  await expect(dialog.getByRole('button', { name: 'back to your LoRAs' })).toBeDisabled();
  await page.evaluate(() => window.finishShare());

  const manager = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(manager.getByText('sent koan for review')).toBeVisible();
  await expect(entry(manager, 'koan').getByText('in review')).toBeVisible();
  await expect(entry(manager, 'koan').getByRole('button', { name: 'share' })).toHaveCount(0);
  await expect(manager.getByRole('list', { name: 'shared with the registry' })).toContainText('koan as my-koan');
  await expect(manager.getByRole('list', { name: 'shared with the registry' })).toContainText('waiting for review');
  expect(await calls(page, 'share_sa3_lora')).toEqual([{
    name: 'koan',
    form: {
      id: 'my-koan', displayName: 'my koan', description: 'breakcore\nand glitch', triggerWord: null, author: null,
      links: [{ label: 'KOAN Sound', url: 'https://youtube.com/playlist?list=PLkoan' }],
    },
  }]);
});

test('a refused upload says why and keeps the form', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped');
  await page.evaluate(() => { window.shareRefusal = "The registry refused it: the review queue is full right now; try again in a few days"; });
  await entry(page.getByRole('dialog', { name: 'SA3 LoRAs' }), 'koan').getByRole('button', { name: 'share' }).click();
  const form = page.getByRole('form', { name: 'share koan' });
  await form.getByLabel('title (optional)').fill('kept');
  await form.getByRole('button', { name: 'share for review' }).click();
  await expect(form.getByRole('alert')).toContainText('the review queue is full');
  await expect(form.getByLabel('title (optional)')).toHaveValue('kept');
  await expect(form.getByRole('button', { name: 'share for review' })).toBeEnabled();
  await form.getByRole('button', { name: 'cancel' }).click();
  await expect(page.getByRole('dialog', { name: 'SA3 LoRAs' })).toBeVisible();
});

test('a declined LoRA shows the reason and can be shared again', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped&sa3-shared&review=declined');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  const list = dialog.getByRole('list', { name: 'shared with the registry' });
  await expect(list).toContainText('declined: sounds like the registry koan');
  await expect(list).toContainText('declined: too quiet to hear');
  await expect(entry(dialog, 'koan')).toContainText('the registry declined it: sounds like the registry koan');
  await expect(entry(dialog, 'koan').getByText('declined', { exact: true })).toBeVisible();
  await expect(entry(dialog, 'koan').getByRole('button', { name: 'share' })).toBeVisible();
  expect((await calls(page, 'refresh_sa3_shared_loras')).length).toBe(1);

  await list.getByRole('listitem').filter({ hasText: 'too quiet' }).getByRole('button', { name: 'dismiss' }).click();
  await expect(list.getByRole('listitem')).toHaveCount(1);
});

test('an approved LoRA says where it is listed', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped&sa3-shared&review=approved');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  await expect(dialog.getByRole('list', { name: 'shared with the registry' })).toContainText('listed as my-koan v1');
  await expect(entry(dialog, 'koan').getByText('in the registry')).toBeVisible();
  await expect(entry(dialog, 'koan').getByRole('button', { name: 'share' })).toHaveCount(0);
});

test('a LoRA in review can be withdrawn', async ({ page }) => {
  await page.goto('/tests/ui/?sa3-loras=stopped&sa3-shared');
  const dialog = page.getByRole('dialog', { name: 'SA3 LoRAs' });
  const row = dialog.getByRole('list', { name: 'shared with the registry' }).getByRole('listitem').filter({ hasText: 'my-koan' });
  await expect(row).toContainText('waiting for review');
  page.once('dialog', (confirm) => confirm.accept());
  await row.getByRole('button', { name: 'withdraw' }).click();
  await expect(row).toContainText('withdrawn');
  await expect(dialog.getByText('withdrew my-koan')).toBeVisible();
  await expect(entry(dialog, 'koan').getByRole('button', { name: 'share' })).toBeVisible();
  expect(await calls(page, 'withdraw_sa3_shared_lora')).toEqual([{ submission: 'a'.repeat(32) }]);
});
