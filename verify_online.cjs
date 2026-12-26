// Exercises a local file in Chrome's offline mode. Scripts in the page are disabled.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { homedir } = require('node:os');
const { join, resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(
  process.env.PLAYWRIGHT_PATH || join(homedir(), '.local/share/playwright/node_modules/playwright'),
);

function snapshot(full) {
  const css = getComputedStyle(document.querySelector('.ask-math'));
  const num = (k) => {
    const v = css.getPropertyValue('--' + k);
    if (v === '' || !Number.isFinite(+v)) throw Error('Invalid --' + k);
    return +v;
  };
  const ready = ['cueReady', 'targetReady', 'askReady', 'pending', 'pulse'].map(num);
  if (ready.join('') !== '11100') return { ready };
  const row = (len, f) => Array.from({ length: len }, (_, i) => f(i));
  const text = (name) =>
    row(8, (i) => "_abcdefghijklmnopqrstuvwxyz .,'!"[num(name + i)])
      .join('')
      .replaceAll('_', '');
  const result = {
    cue: text('cue'),
    target: text('target'),
    ask: text('ask'),
    n: num('n'),
    output: num('askKnown') ? text('askLetter') : null,
    same: num('cueSame'),
    allowed: num('cueAllow'),
    q: num('cueQ'),
  };
  if (full) {
    result.s = row(22, (i) => row(22, (j) => num('s' + Math.min(i, j) + '_' + Math.max(i, j))));
    result.w = row(8, (i) => row(22, (j) => num('w' + i + '_' + j)));
  }
  return result;
}

async function exercise(browser) {
  const url = pathToFileURL(resolve(process.argv[2] || 'online.html')).href;
  const page = await browser.newPage({
    offline: true,
    javaScriptEnabled: false,
    serviceWorkers: 'block',
  });
  const requests = [];
  page.on('request', (req) => requests.push(req.url()));
  page.setDefaultTimeout(5000);
  await page.goto(url);
  assert.equal(await page.locator('script').count(), 0);
  const edit = async (id, value, blur = true) => {
    const field = page.locator('#' + id);
    await field.fill(value);
    if (blur) await field.blur();
  };
  const read = async (full = false) => {
    for (let i = 0; i < 100; i++) {
      const data = await page.evaluate(snapshot, full);
      if (!data.ready) return data;
      await page.waitForTimeout(20);
    }
    throw Error('Timed out waiting for the input readers or a weight update');
  };
  const before = await read(true);
  assert.equal(before.output, null);
  assert.equal(before.n, 0);
  const lessons = new Map(),
    states = [];
  let checks = 0;
  async function teach(cue, target) {
    await edit('cue', cue);
    // Clicking straight from the answer field must teach the new value.
    await edit('target', target, false);
    await page.locator('.actions label:visible').click();
    const result = await read(true);
    const key = cue.toLowerCase();
    assert.equal(result.cue, key);
    assert.equal(result.target, target.toLowerCase());
    lessons.set(key, target.toLowerCase());
    assert.equal(result.n, lessons.size);
    assert.equal(result.same, 1, 'Missed just-taught ' + cue);
    assert.equal(
      result.output,
      lessons.get(result.ask) ?? null,
      'Unexpected recall for ' + result.ask,
    );
    states.push(result);
  }
  async function recallAll() {
    for (const [cue, target] of lessons) {
      await edit('ask', cue);
      const result = await read();
      assert.equal(result.ask, cue);
      assert.equal(result.output, target, 'Recall ' + cue + ' after write ' + states.length);
      checks++;
    }
    const last = await read(true);
    assert.deepEqual(last.w, states.at(-1).w, 'Read modified weights');
    assert.deepEqual(last.s, states.at(-1).s, 'Read modified covariance');
  }
  for (const pair of [
    ['Lily', 'kite'],
    ['Max', 'ball'],
    ['Mia', 'apple'],
    ['Ben', 'moon'],
    ['Lily', 'sun'],
    ['Cedar', 'sailboat'],
    ['Toby', 'top hat'],
    ['April', 'RED'],
    ['Rin', 'bee!'],
    ['primrose', 'ice'],
    ['Lee', 'A, B.'],
    ["O'Neil", 'violet'],
    ['fern', 'leaf'],
  ]) {
    await teach(...pair);
    if ([2, 5, 13].includes(states.length)) await recallAll();
  }
  await edit('cue', 'Extra');
  await edit('ask', 'Extra');
  const full = await read(true);
  assert.equal(full.allowed, 0);
  assert.equal(full.output, null);
  assert.equal(full.n, 12);
  await edit('target', 'oops?');
  assert(await page.locator('#target').evaluate((el) => !el.validity.valid));
  for (const pair of [
    ['April', 'green'],
    ['Max', 'dog'],
    ['Ben', 'cake'],
    ['Lily', 'star'],
  ])
    await teach(...pair);
  await recallAll();
  await page.setViewportSize({ width: 390, height: 850 });
  const narrow = await read(true);
  assert.deepEqual(narrow.w, states.at(-1).w, 'Resize modified weights');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  await page.locator('button[type=reset]').click();
  await page.waitForTimeout(200);
  assert.deepEqual(await read(true), before, 'Reset did not empty memory');
  assert.deepEqual(requests, [url]);
  console.log(
    states.length,
    'writes,',
    checks,
    'exact recalls, overflow, invalid input, resize and reset passed',
  );
  return states;
}

(async () => {
  const browser = await chromium.launch({
    channel: 'chrome',
    chromiumSandbox: true,
    args: ['--mute-audio'],
  });
  let states;
  try {
    console.log('Offline Chrome', browser.version());
    states = await exercise(browser);
  } finally {
    await browser.close();
  }
  execFileSync('uv', ['run', '--python', '3.13', join(__dirname, 'learn/check_online.py')], {
    input: JSON.stringify(states),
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
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
