// Part F smoke test driver (REQ-F-12): open the console, check an order, read the result.
const { chromium } = require('playwright');
(async () => {
  const url = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Check order' }).click();
  await page.locator('#predict-btn').click();
  await page.locator('#eta-text').filter({ hasText: /\d+–\d+ mins/ }).waitFor({ timeout: 15000 });
  await page.locator('#risk-text').filter({ hasText: /\d+%/ }).waitFor({ timeout: 15000 });
  const eta = await page.locator('#eta-text').innerText();
  const risk = await page.locator('#risk-text').innerText();
  await browser.close();
  if (errors.length) { console.log('CONSOLE ERRORS', errors); process.exit(1); }
  console.log('SMOKE OK', eta, risk);
})().catch((e) => { console.error(e); process.exit(1); });
