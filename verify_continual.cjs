// Run Chrome offline with page scripts disabled. Only the test process reads CSS.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { readFileSync } = require('node:fs');
const { homedir } = require('node:os');
const { join, resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(
  process.env.PLAYWRIGHT_PATH || join(homedir(), '.local/share/playwright/node_modules/playwright'),
);

function inspect(full) {
  const style = (selector) => getComputedStyle(document.querySelector(selector));
  function read(element, name) {
    const s = element.getPropertyValue('--' + name);
    if (!s.trim() || !Number.isFinite(+s)) throw Error('Missing ' + name);
    return +s;
  }
  const run = style('.run');
  const view = style('.prompt-output');
  const keys = [
    'busy',
    'lessons',
    'request',
    'receipt',
    'trained',
    'count',
    'corpusReady',
    'replay',
    'compact',
  ];
  const data = Object.fromEntries(keys.map((key) => [key, read(run, key)]));
  data.promptReady = read(view, 'promptReady');
  data.feedback = style('.bar').display !== 'none';
  if (!full) return data;
  const list = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const alphabet = "_abcdefghijklmnopqrstuvwxyz .,'!";
  const decode = (ids) =>
    ids
      .map((i) => alphabet[i])
      .join('')
      .replaceAll('_', '');
  const text = (sty, k, n, offset = 0) => decode(list(n, (i) => read(sty, k + (i + offset))));
  const model = style('.model'),
    start = style('.f0');
  data.weights = list(1080, (i) => read(model, 'w' + i));
  data.first = list(1080, (i) => read(start, 'w' + i));
  data.recent = list(3, (i) => text(model, 'last', 16, i * 16)).filter(Boolean);
  data.batch = list(3, (i) => text(run, 'c', 16, i * 16)).filter(Boolean);
  function generated(selector) {
    const node = document.querySelector(selector + ' .readout');
    let context = list(8, (i) => read(getComputedStyle(node), 'in' + i));
    const prompt = decode(context);
    const answer = [];
    for (const glyph of node.querySelectorAll('.glyph')) {
      const s = getComputedStyle(glyph);
      const actual = list(8, (i) => read(s, 'in' + i));
      if (actual.join() !== context.join()) throw Error('Invalid context shift ' + selector);
      const winner = read(s, 'winner');
      answer.push(winner);
      context = context.slice(1).concat(winner);
    }
    return { prompt, output: decode(answer) };
  }
  data.probes = data.recent.map((_, i) => generated('.probe' + i));
  data.free = generated('.prompt-output');
  return data;
}

async function exercise(browser, path, mode, practice) {
  const preset = mode === 'Preset';
  const webkit = mode === 'WebKit';
  const compact = preset || webkit;
  const input = (text) => (webkit ? text.replaceAll(' ', '_') : text);
  const page = await browser.newPage({
    offline: true,
    javaScriptEnabled: false,
    serviceWorkers: 'block',
    viewport: compact ? { width: 390, height: 880 } : { width: 1050, height: 930 },
  });
  page.setDefaultTimeout(60000);
  const requests = [];
  page.on('request', (req) => requests.push(req.url()));
  const url = pathToFileURL(path).href;
  if (preset) {
    const branch =
      '@supports (-webkit-touch-callout:none) or (-webkit-nbsp-mode:space) or (not (field-sizing:content))';
    const html = readFileSync(path, 'utf8');
    assert(html.includes(branch));
    await page.setContent(html.replaceAll(branch, '@media all'));
  } else await page.goto(url);
  assert.equal(await page.locator('script').count(), 0);
  const read = async (condition) => {
    const deadline = Date.now() + 90000;
    let result;
    do {
      result = await page.evaluate(inspect, false);
      if (condition(result)) return result;
      await page.waitForTimeout(40);
    } while (Date.now() < deadline);
    throw Error('Timed out ' + JSON.stringify(result));
  };
  const settled = async (n) => {
    await read((x) => !x.busy && x.lessons === n && x.corpusReady && x.promptReady);
    return page.evaluate(inspect, true);
  };
  const initial = await settled(0);
  if (webkit) {
    assert.equal(await page.locator('#corpus').inputValue(), 'The_kite_is_red.');
    assert.equal(await page.locator('select').count(), 0);
  } else assert.equal(await page.locator('.custom-link').isVisible(), preset);
  assert.equal(initial.compact, +compact);
  assert.equal(initial.recent.length, 0);
  assert.deepEqual(initial.first, initial.weights);
  await page.locator('#practice').setChecked(practice);
  const states = [initial],
    history = [];
  const lines = ['The kite is red.', 'My cat is gray.', 'A star is gold.'];
  if (practice && !compact) lines.push('Snow is white.');
  for (const [i, line] of lines.entries()) {
    if (i) {
      if (preset) await page.locator('#corpus-menu').selectOption(String(i));
      else await page.locator('#corpus').fill(input(line));
    }
    const previous = states.at(-1);
    const t = performance.now();
    // Click directly from the editor, before the font has read the replacement.
    await page.locator('.run label:visible').click();
    const progress = await read((x) => x.busy && x.feedback && x.trained > 0);
    assert(progress.trained < (compact ? 16 : 24));
    const during = await page.evaluate(inspect, true);
    assert.deepEqual(
      during.first,
      previous.weights,
      'Did not continue from the last learned weights',
    );
    assert.deepEqual(during.batch, [line.toLowerCase(), ...(practice ? history.slice(0, 2) : [])]);
    assert.equal(
      during.count,
      during.batch.reduce((n, s) => n + s.length - 1, 0),
    );
    const end = await settled(i + 1);
    assert.equal(end.receipt, end.request);
    assert.equal(end.feedback, false);
    history.unshift(line.toLowerCase());
    assert.deepEqual(end.recent, history.slice(0, 3));
    assert.notDeepEqual(end.weights, previous.weights);
    for (const [j, query] of end.probes.entries()) {
      const expected = history[j];
      assert.equal(query.prompt, expected.split(' ')[0].slice(0, 8));
      if (practice && i < 3)
        assert((query.prompt + query.output).startsWith(expected), expected + ' failed');
    }
    console.log(
      mode,
      practice ? 'practice' : 'new only',
      i + 1,
      Math.round(performance.now() - t) + 'ms',
      end.probes.map((q) => (q.prompt + q.output).split(/[.!]/)[0]),
    );
    states.push(end);
  }
  if (!preset) {
    await page.locator('#prompt').fill(input('My cat'));
    await page.locator('#prompt').blur();
    await page.setViewportSize({ width: 390, height: 880 });
  } else await page.locator('#prompt-menu').selectOption('5');
  const final = await settled(lines.length);
  assert.equal(final.free.prompt, 'my cat');
  assert.deepEqual(final.weights, states.at(-1).weights);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  if (!preset) {
    await page.locator('#corpus').fill(webkit ? 'Bad space' : 'wrong?');
    assert(await page.locator('#corpus').evaluate((x) => !x.validity.valid));
    assert.equal(
      await page.locator('.run').evaluate((x) => getComputedStyle(x).pointerEvents),
      'none',
    );
  }
  await page.locator('button[type=reset]').click();
  await page.waitForTimeout(350);
  const reset = await settled(0);
  assert.deepEqual(reset, initial, 'Reset changed the random start');
  assert.deepEqual(requests, preset ? [] : [url]);
  await page.close();
  return { practice, steps: compact ? 16 : 24, lines, states: [...states, final] };
}

(async () => {
  const browser = await chromium.launch({
    channel: 'chrome',
    chromiumSandbox: true,
    args: ['--mute-audio'],
  });
  const runs = [];
  try {
    console.log('Offline Chrome', browser.version());
    const path = resolve(process.argv[2] || 'continual.html');
    const webkit = resolve(process.argv[3] || 'webkit.html');
    runs.push(await exercise(browser, path, 'Desktop', true));
    runs.push(await exercise(browser, path, 'Desktop', false));
    runs.push(await exercise(browser, path, 'Preset', true));
    runs.push(await exercise(browser, webkit, 'WebKit', true));
    runs.push(await exercise(browser, webkit, 'WebKit', false));
  } finally {
    await browser.close();
  }
  execFileSync('uv', ['run', '--python', '3.13', join(__dirname, 'learn/check_continual.py')], {
    input: JSON.stringify(runs),
    stdio: ['pipe', 'inherit', 'inherit'],
    env: {
      ...process.env,
      PYTHONPATH: __dirname,
      OPENBLAS_NUM_THREADS: '1',
      VECLIB_MAXIMUM_THREADS: '1',
      OMP_NUM_THREADS: '1',
      PYTHONDONTWRITEBYTECODE: '1',
    },
  });
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
