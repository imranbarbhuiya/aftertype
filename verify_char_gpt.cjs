// Run with node verify_char_gpt.cjs [char.html]. Set PLAYWRIGHT_PATH to the
// absolute directory of an existing Playwright installation if needed.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { homedir } = require('node:os');
const { join, resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { isDeepStrictEqual } = require('node:util');
const { chromium } = require(process.env.PLAYWRIGHT_PATH ||
  join(homedir(), '.local/share/playwright/node_modules/playwright'));

// Playwright reads the computed numbers. The page runs no scripts.
function read(steps) {
  const number = (style, key) => {
    const text = style.getPropertyValue('--' + key).trim();
    if (!text || !Number.isFinite(Number(text))) throw Error('Invalid --' + key + '=' + text);
    return Number(text);
  };
  const vector = (style, prefix, n) =>
    Array.from({ length: n }, (_, i) => number(style, prefix + i));
  const output = getComputedStyle(document.querySelector('.readout'));
  const ready = ['corpusReady', 'promptReady', 'trained'].map(key =>
    output.getPropertyValue('--' + key).trim());
  if (ready[0] !== '1' || ready[1] !== '1' || ready[2] !== String(steps)) return { ready };

  const states = Array.from(document.querySelectorAll('.frame')).slice(0, steps + 1)
    .map(element => getComputedStyle(element));
  const glyphs = Array.from(document.querySelectorAll('.glyph'), el => getComputedStyle(el));
  // Every generated character must become the newest input to the next
  // glyph, including after both font readers have been active together.
  for (let i = 1; i < glyphs.length; ++i) {
    const previous = glyphs[i - 1];
    const expected = vector(previous, 'in', 8).slice(1).concat(number(previous, 'winner'));
    if (vector(glyphs[i], 'in', 8).some((id, j) => id !== expected[j])) {
      throw Error('Context failed to advance at character ' + i);
    }
  }
  const bars = Array.from(document.querySelectorAll('.chart i'), el =>
    Number(getComputedStyle(el).opacity) > 0);
  if (bars.length !== 33 || bars.some((on, i) => on !== (i <= steps))) {
    throw Error('Loss chart should stop at step ' + steps);
  }
  const value = id => document.getElementById(id).value;
  return {
    corpus: value('corpus'),
    prompt: value('prompt'),
    temperature: Number(value('temp')),
    seed: Number(value('seed')),
    corpusIds: vector(output, 'corpus', 48),
    promptIds: vector(output, 'prompt', 8),
    weights: states.map(s => vector(s, 'w', 1080)),
    gradients: states.slice(0, -1).map(s => vector(s, 'g', 1080)),
    losses: states.map(s => number(s, 'loss')),
    correct: number(output, 'correct'),
    hits: vector(output, 'hit', 48),
    chart: vector(output, 'L', steps + 1),
    winners: glyphs.map(s => number(s, 'winner')),
    probabilities: glyphs.map(s => vector(s, 'p', 31)),
    attention: glyphs.map(s => vector(s, 'a', 8)),
  };
}

async function verify(browser) {
  const url = pathToFileURL(resolve(process.argv[2] || 'char.html')).href;
  const page = await browser.newPage({
    offline: true, javaScriptEnabled: false, serviceWorkers: 'block',
  });
  page.setDefaultTimeout(90000);
  const requests = [];
  page.on('request', req => requests.push(req.url()));
  await page.goto(url);
  assert.equal(await page.locator('script').count(), 0);

  const traces = [];
  async function capture(name, steps) {
    assert(await page.locator('#s' + steps).isChecked(), name + ' step');
    // Font loading and input measurement can take several layout passes.
    const deadline = Date.now() + 90000;
    for (;;) {
      const data = await page.evaluate(read, steps);
      if (!data.ready) {
        assert.equal(data.winners.length, 24);
        traces.push({ name, steps, ...data });
        console.log(name, 'step', steps, 'loss', data.losses.at(-1));
        return data;
      }
      if (Date.now() >= deadline) throw Error(name + ' timed out, readiness ' + data.ready);
      await new Promise(resolve => setTimeout(resolve, 80));
    }
  }
  const train = steps => page.locator('label[for="s' + steps + '"]').click();
  const reset = () => page.locator('button[type="reset"]').click();
  async function edit(id, value) {
    const field = page.locator('#' + id);
    await field.fill(value);
    await field.blur();
    assert.equal(await field.inputValue(), value);
  }
  async function invalid(id, value) {
    await edit(id, value);
    assert(await page.locator('#' + id).evaluate(el => !el.validity.valid));
    const ready = await page.locator('.readout').evaluate((el, key) =>
      getComputedStyle(el).getPropertyValue('--' + key + 'Ready'), id);
    assert.notEqual(ready.trim(), '1', 'Accepted invalid ' + id);
  }

  const initial = await capture('untrained', 0);
  assert.equal(initial.temperature, 0);
  await train(8);
  const partial = await capture('partial', 8);
  await train(32);
  const trained = await capture('trained', 32);
  assert(isDeepStrictEqual(trained.weights.slice(0, 9), partial.weights), 'Checkpoint changed');
  assert.equal(trained.correct, trained.corpus.length);
  await page.locator('#temp').selectOption('0.7');
  const sampled = await capture('sampled', 32);
  assert.equal(sampled.temperature, 0.7);
  assert(isDeepStrictEqual(sampled.weights, trained.weights), 'Temperature changed weights');
  await edit('prompt', 'Hi, Mia!');
  const changed = await capture('changed prompt', 32);
  assert(isDeepStrictEqual(changed.weights, trained.weights), 'Prompt changed weights');

  await reset();
  const restored = await capture('reset', 0);
  assert(isDeepStrictEqual(restored, initial), 'Reset failed to restore the initial state');
  await edit('corpus', 'The kite is blue. A ball is red.');
  await train(32);
  const swapped = await capture('reversed colors', 32);
  assert.equal(swapped.correct, swapped.corpus.length);
  assert(!isDeepStrictEqual(swapped.winners, trained.winners), 'Training text ignored');
  await reset();
  await invalid('prompt', 'oops?');
  await reset();
  await invalid('corpus', 'oops?');
  await reset();

  // Exercise all 31 characters, the final training slot and an empty context.
  await edit('corpus', "Sphinx of black quartz, judge my vow! It's time.");
  await edit('prompt', '');
  await train(8);
  const edited = await capture('new corpus', 8);
  assert(isDeepStrictEqual(edited.weights[0], initial.weights[0]), 'Initialization changed');
  assert(!isDeepStrictEqual(edited.weights.at(-1), partial.weights.at(-1)), 'Corpus ignored');
  await reset();
  assert(isDeepStrictEqual(await capture('reset corpus', 0), initial), 'Corpus reset failed');
  // Change the prompt before the sixteen-pass corpus scan has finished.
  for (const [i, [line, prefix]] of [
    ['We love cats! We love dogs! We love cats!', 'We love'],
    ['The kite is blue. A ball is red.', 'The kite'],
    ['I fed Pip some jam. Pip wanted more.', 'I fed Pi'],
  ].entries()) {
    await edit('corpus', line);
    await edit('prompt', prefix);
    await capture('overlapping reads ' + (i + 1), 0);
  }
  assert.deepEqual(requests, [url]);
  return traces;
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
  execFileSync('uv', ['run', '--python', '3.13', join(__dirname, 'learn/check_char.py')], {
    input: JSON.stringify(traces), stdio: ['pipe', 'inherit', 'inherit'],
    env: { ...process.env, OPENBLAS_NUM_THREADS: '1', VECLIB_MAXIMUM_THREADS: '1',
      OMP_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
  });
}

main().catch(error => { console.error(error); process.exitCode = 1; });
