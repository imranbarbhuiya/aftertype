// Exercise the alternate Stories controls in offline Chrome. This forces the
// WebKit CSS branch for repeatable checks, independent of browser detection.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { homedir } = require('node:os');
const { join } = require('node:path');
const { chromium } = require(
  process.env.PLAYWRIGHT_PATH || join(homedir(), '.local/share/playwright/node_modules/playwright'),
);
const { words } = JSON.parse(readFileSync(join(__dirname, 'story/model.json'), 'utf8'));

async function check(page) {
  const html = readFileSync(join(__dirname, 'index.html'), 'utf8');
  const test = '(-webkit-touch-callout:none) or (-webkit-nbsp-mode:space)';
  assert(html.includes(test));
  await page.setContent(html.replaceAll(test, '(display:block)'));
  assert.equal(await page.locator('script').count(), 0);
  assert.equal(await page.locator('nav a:visible').filter({ hasText: 'Train' }).getAttribute('href'), 'webkit.html');

  async function prediction(text, first) {
    const deadline = Date.now() + 90000;
    do {
      const state = await page.evaluate(() => {
        const s = getComputedStyle(document.querySelector('.capture'));
        if (+s.getPropertyValue('--ready') !== 1 || !document.querySelector('.engine').offsetWidth)
          return null;
        return {
          ids: Array.from({ length: 128 }, (_, i) => +s.getPropertyValue('--slot' + i)),
          winner: +getComputedStyle(document.querySelector('.step.first')).getPropertyValue('--winner'),
        };
      });
      if (state) {
        if (first) assert.equal(words[state.winner], first);
        if (text) {
          const tokens = text.toLowerCase().match(/[a-z]+|[.]/g);
          const ids = tokens.map((t) => (words.includes(t) ? words.indexOf(t) : 2));
          assert.deepEqual(state.ids, Array(128).fill(0).concat(ids).slice(-128));
        }
        return;
      }
      await page.waitForTimeout(100);
    } while (Date.now() < deadline);
    throw Error('Stories input did not settle');
  }

  await prediction(null, 'beach');
  await page.locator('#showed').check();
  await prediction(null, 'park');
  await page.locator('#custom').check();
  await page.locator('#run').check();
  await prediction('Once upon a time there was');
  await page.locator('#paragraph').check();
  const input = page.locator('#comma');
  await prediction(await input.inputValue(), 'ball');
  await input.fill('now with');
  assert.equal(await page.locator('#comma:invalid').count(), 1);
  assert.equal(await page.locator('.engine').isVisible(), false);
  for (const text of [words.slice(3, 131).join(','), 'now,with']) {
    await input.fill(text);
    await input.blur();
    await prediction(text);
  }
  await page.locator('#gave').check();
  await prediction(null, 'beach');
  await page.locator('#paragraph').check();
  await prediction('now,with');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
}

(async () => {
  const browser = await chromium.launch({ channel: 'chrome', chromiumSandbox: true, args: ['--mute-audio'] });
  try {
    const page = await browser.newPage({
      offline: true, javaScriptEnabled: false, viewport: { width: 390, height: 870 },
    });
    page.setDefaultTimeout(90000);
    await check(page);
    console.log('Preset, six-word and long prompt controls passed in Chrome', browser.version());
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
