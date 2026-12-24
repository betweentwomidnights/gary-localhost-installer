import { expect, test } from '@playwright/test';

test('choosing wannabe v3 offers its download, and nothing until then', async ({ page }) => {
  await page.goto('/tests/ui/?controls&service=yuey');
  await page.getByRole('button', { name: 'close storage settings', exact: true }).click({ position: { x: 5, y: 5 } });
  const tokenizer = page.getByRole('combobox', { name: 'audio tokenizer', exact: true });
  await expect(tokenizer).toHaveValue('mothersuperior-v9');
  const download = page.getByRole('button', { name: 'download wannabe v3', exact: true });
  await expect(download).toHaveCount(0);

  await tokenizer.selectOption('wannabe-v3');
  await download.click();
  await expect(page.getByRole('status')).toHaveText('Downloading model');
  await expect(download).toHaveCount(0);
  await page.evaluate(() => window.finishDownload());
  await expect(page.getByRole('status')).toHaveText('wannabe v3 is ready. save to start using it.');

  await page.getByRole('button', { name: 'defaults', exact: true }).click();
  await expect(tokenizer).toHaveValue('mothersuperior-v9');
});

test('a downloaded wannabe v3 is saved with the other settings', async ({ page }) => {
  await page.goto('/tests/ui/?controls&service=yuey&tokenizer');
  await page.getByRole('button', { name: 'close storage settings', exact: true }).click({ position: { x: 5, y: 5 } });
  await page.getByRole('combobox', { name: 'audio tokenizer', exact: true }).selectOption('wannabe-v3');
  await expect(page.getByRole('button', { name: 'download wannabe v3', exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'save', exact: true }).click();
  expect(await page.evaluate(() => window.savedYueyGeneration)).toEqual({
    instrumentalMethod: 'transfer', instrumentalAdapter: true, naturalMaxSeconds: 96, semanticTokenizer: 'wannabe-v3', spliceSource: false,
  });
});

test('keeping the recording is off until chosen, and saved', async ({ page }) => {
  await page.goto('/tests/ui/?controls&service=yuey');
  await page.getByRole('button', { name: 'close storage settings', exact: true }).click({ position: { x: 5, y: 5 } });
  const keep = page.getByRole('checkbox', { name: /keep my recording/ });
  await expect(keep).not.toBeChecked();
  await keep.check();
  await page.getByRole('button', { name: 'save', exact: true }).click();
  expect((await page.evaluate(() => window.savedYueyGeneration)).spliceSource).toBe(true);
  await page.getByRole('button', { name: 'defaults', exact: true }).click();
  await expect(keep).not.toBeChecked();
});

test('a runtime that cannot convert it says so', async ({ page }) => {
  await page.goto('/tests/ui/?controls&service=yuey&old-runtime');
  await page.getByRole('button', { name: 'close storage settings', exact: true }).click({ position: { x: 5, y: 5 } });
  await page.getByRole('combobox', { name: 'audio tokenizer', exact: true }).selectOption('wannabe-v3');
  await page.getByRole('button', { name: 'download wannabe v3', exact: true }).click();
  await expect(page.getByRole('alert')).toHaveText("Update yuey's runtime to add this tokenizer.");
});

test("yuey's models list the tokenizer apart from the precisions", async ({ page }) => {
  await page.goto('/tests/ui/?service=yuey');
  await expect(page.getByText('optional audio tokenizer')).toBeVisible();
  const row = page.locator('.model-row').filter({ hasText: 'wannabe v3' });
  await expect(row).toHaveCount(1);
  await row.getByRole('button', { name: 'Download', exact: true }).click();
  await expect(row).toContainText('Downloading model');
  await expect(page.getByRole('combobox', { name: /precision/ }).locator('option')).toHaveCount(3);
});
