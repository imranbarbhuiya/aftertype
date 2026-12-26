// Run with node verify_learning.cjs [train.html]. Set PLAYWRIGHT_PATH to the
// absolute directory of an existing Playwright installation if needed.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { homedir } = require('node:os');
const { join, resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { isDeepStrictEqual } = require('node:util');
const { chromium } = require(process.env.PLAYWRIGHT_PATH ||
  join(homedir(), '.local/share/playwright/node_modules/playwright'));

// The automation context reads computed values. The page runs no scripts.
function read(steps) {
  const number = (style, key) => {
    const text = style.getPropertyValue('--' + key).trim();
    if (!text || !Number.isFinite(Number(text))) throw Error('Invalid --' + key + '=' + text);
    return Number(text);
  };
  const vector = (style, prefix, n) =>
    Array.from({ length: n }, (_, i) => number(style, prefix + i));
  const frames = Array.from(document.querySelectorAll('.frame')).slice(0, steps + 1);
  const states = frames.map(element => getComputedStyle(element));
  const updates = states.slice(0, -1);
  const output = getComputedStyle(document.querySelector('.readout'));
  return {
    weights: states.map(s => vector(s, 'w', 376)),
    gradients: updates.map(s => vector(s, 'g', 376)),
    losses: [...updates.map(s => number(s, 'loss')), number(output, 'loss')],
    probabilities: vector(output, 'p', 10),
    attention: vector(output, 'a', 3),
    winner: number(output, 'winner'),
    predictions: vector(output, 'guess', 48),
    correct: number(output, 'correct'),
  };
}

async function verify(browser) {
  const url = pathToFileURL(resolve(process.argv[2] || 'train.html')).href;
  const page = await browser.newPage({
    offline: true, javaScriptEnabled: false, serviceWorkers: 'block',
  });
  const requests = [];
  page.on('request', req => requests.push(req.url()));
  await page.goto(url);
  assert.equal(await page.locator('script').count(), 0);

  const traces = [];
  const defaults = { seed: 11, flip: false, edits: {}, query: [0, 3, 8] };
  async function capture(name, steps, changes = {}) {
    assert(await page.locator('#s' + steps).isChecked(), name + ' step');
    const data = await page.evaluate(read, steps);
    const trace = { name, steps, ...defaults, ...changes, ...data };
    assert.equal(await page.locator('.grade').isVisible(), !Object.keys(trace.edits).length);
    traces.push(trace);
    console.log(name, 'step', steps, 'loss', data.losses.at(-1), 'winner', data.winner);
    return data;
  }
  const clickLabel = id => page.locator('label[for="' + id + '"]').click();
  async function setQuery([first, second, verb]) {
    for (const [id, value] of Object.entries({ first, second, verb })) {
      await page.locator('#' + id).selectOption(String(value));
    }
  }
  await capture('untrained', 0);
  await clickLabel('s4');
  await capture('partial', 4);
  await clickLabel('s8');
  await capture('eight', 8);
  await clickLabel('s16');
  await capture('sixteen', 16);
  await clickLabel('s32');
  const trained = await capture('trained', 32);
  const query = [1, 5, 9];
  await setQuery(query);
  const changed = await capture('other query', 32, { query });
  assert(isDeepStrictEqual(changed.weights, trained.weights), 'Query changed the weights');
  await setQuery(defaults.query);
  await clickLabel('flip');
  const flipped = await capture('reversed', 32, { flip: true });
  assert.notEqual(flipped.winner, trained.winner);
  await page.locator('#examples summary').click();
  await page.locator('#y0').selectOption('6');
  await capture('override', 32, { flip: true, edits: { 0: 6 } });
  await page.locator('button[type="reset"]').click();
  await capture('reset', 0);
  await page.locator('#seed').selectOption('0');
  await clickLabel('s32');
  await capture('other seed', 32, { seed: 0 });

  // Supply a rule that the HTML has never seen. Every training answer
  // names a friend of the selected person, never either input name.
  await page.locator('button[type="reset"]').click();
  const friends = [5, 4, 6, 7, 1, 0, 2, 3];
  const edits = {};
  for (let i = 0; i < 32; i++) {
    const left = Math.floor(i / 4);
    const right = (left + 1 + Math.floor(i / 2) % 2) % 8;
    edits[i] = friends[i % 2 ? right : left];
    assert(![left, right].includes(edits[i]));
    await page.locator('#y' + i).selectOption(String(edits[i]));
  }
  await clickLabel('s32');
  const buddy = await capture('friends', 32, { edits });
  assert.equal(buddy.winner, friends[0]);
  await clickLabel('flip');
  const again = await capture('friends, all answers locked', 32, { edits, flip: true });
  assert(isDeepStrictEqual(buddy.weights, again.weights), 'Preset leaked past overrides');
  // Check the whole lesson table separately from the focused numeric traces.
  // Jump straight from zero to 32 first so each timing covers every update.
  const sweep = [];
  for (const seed of [11, 0, 1, 2, 3]) {
    for (const flip of [false, true]) {
      await page.locator('button[type="reset"]').click();
      await page.locator('#seed').selectOption(String(seed));
      if (flip) await clickLabel('flip');
      for (const steps of [0, 32, 4, 8, 16]) {
        const start = performance.now();
        if (steps) await clickLabel('s' + steps);
        const row = await page.locator('.readout').evaluate(element => {
          const s = getComputedStyle(element);
          const number = key => Number(s.getPropertyValue('--' + key));
          return {
            steps: number('steps'),
            predictions: Array.from({ length: 48 }, (_, i) => number('guess' + i)),
            correct: number('correct'),
          };
        });
        assert.equal(row.steps, steps);
        sweep.push({ seed, flip, ...row, ms: Math.round(performance.now() - start) });
      }
    }
  }
  assert.deepEqual(requests, [url]);
  return { traces, sweep };
}

async function main() {
  const browser = await chromium.launch({
    channel: 'chrome', chromiumSandbox: true, args: ['--mute-audio'],
  });
  let traces;
  try {
    console.log('Offline Chrome', browser.version());
    traces = await verify(browser);
  } finally {
    await browser.close();
  }
  execFileSync('uv', ['run', '--python', '3.13', join(__dirname, 'learn/check.py')], {
    input: JSON.stringify(traces), stdio: ['pipe', 'inherit', 'inherit'],
    env: { ...process.env, OPENBLAS_NUM_THREADS: '1', VECLIB_MAXIMUM_THREADS: '1' },
  });
}

main().catch(error => { console.error(error); process.exitCode = 1; });
