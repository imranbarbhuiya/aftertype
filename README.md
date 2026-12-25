# Aftertype

**[Try Aftertype](https://aftertype.parbez.me/) · [Use the font-free keyboard](https://aftertype.parbez.me/tap)**

Aftertype is a 291,995-parameter language model that completes English words in Chrome’s CSS engine. It predicts one letter at a time from the last eight characters. Four attention heads, a hidden layer and the next-token scores all run in the stylesheet. Each demo is a single HTML file you can open offline. There’s no JavaScript, WebAssembly, inference server or separate download for the weights.

In this [23-second demo](https://github.com/user-attachments/assets/4ffdcacc-07e6-483e-9560-e767b6e0fb34), `comp` becomes `complete`. Watch what happens to `sty` when you switch off one attention head. The edit uses browser captures with a cursor overlay and condensed timing.

https://github.com/user-attachments/assets/4ffdcacc-07e6-483e-9560-e767b6e0fb34

## Try it

Open either demo in desktop Chrome or download the corresponding HTML file for offline use.

- [Type or tap](https://aftertype.parbez.me/) · [index.html](index.html) accepts two groups of four typed letters. Type `comp`, press Tab, and type `ut`. The blue suggestion changes from `lete` to `er`. Click either field to edit it.
- [Tap only](https://aftertype.parbez.me/tap) · [tap.html](tap.html) accepts up to eight on-screen keystrokes and has no embedded font. Tap `tran` to get `transformation`.

The on-screen keys also work after typing. Use ⌫ to undo taps or Reset to clear everything. **Finish word** generates up to 12 tokens, including a possible stop. Uncheck it for a single prediction. The five bars show the most likely choices for the immediate next token.

Try `sty`, then disable Head 3. The suggestion changes from `style` to stopping at `sty`. Each row of the attention map shows how one head weights the eight positions. Dots mark left padding. The controls remove each head’s contribution before the hidden layer.

Try `san`. The model completes it as `sanding`, a word absent from all 24,000 training entries. That ability to combine familiar patterns can also produce odd spellings. Try `be` and you’ll get `beation`.

## How CSS reads a word

**Tapping** checks a radio button. The selector `.decode:has(#key0s:checked)` sets `--tap0` to 19, the index of `s`. CSS reveals the next group of keys until all eight slots are full. Undo selects the previous group’s blank radio button.

**Typing** is trickier. CSS can measure a text field that grows with its contents using `field-sizing: content`. But how do you tell `ab` from `ba` if the same letters normally add up to the same width?

[Letter Meter](typefont.py) is a 4,024-byte TrueType font with blank glyphs. Its OpenType `ccmp` rules give each letter a different advance depending on its position. The first letter contributes its alphabet index, the second contributes 27 times its index, and the next two use 27² and 27³. Zero means padding. At the nominal 64px font size, one unit is 4 CSS pixels.

| Typed | Base-27 calculation | Nominal width |
| --- | --- | ---: |
| `ab` | 1 + 2 × 27 | 220px |
| `ba` | 2 + 1 × 27 | 116px |
| `san` | 19 + 1 × 27 + 14 × 729 | 41,008px |

**Why zoom matters.** At fractional zoom, dividing the measured width by a fixed 4px could turn `san` (10,252) into `ran` (10,251). The model would then finish the wrong prefix as `rangel`. The font now gives the digit zero an advance of 729 units. CSS measures that glyph with `1ch`, so the field and the ruler scale together.

```css
/* 100cqi is the full width of the field's sizing container. */
#type:not(:placeholder-shown) + .measure > .rail.second {
  --typed: round(nearest, 100cqi / 1ch * 729, 1);
}
```

The font splits large advances into smaller glyphs to avoid clipping at high zoom. Two nested containers measure four letters each, so CSS never has to preserve eight base-27 digits in one number. Registered integer properties capture each measurement before it passes to the next container. Division, `round(down, …)` and `mod()` recover the letters. The font contains no predictions or model weights. Both input paths feed the same network.

## How CSS predicts the next letter

**Choose which weights to use.** Three embedding tables each have 729 rows of 128 values. Adjacent pairs from the last four positions select one row per table through nested container style queries. For `comp`, those pairs are `mp`, `om` and `co`. That selects 384 coefficients out of 279,936 in the tables. The vectors modify the hidden layer. Pairs never seen at a given position during training have all-zero rows. No table stores completions.

**Run the network.** The newest token supplies a query for each head. CSS evaluates scaled dot products across all eight positions, adds learned position biases, applies softmax and mixes the values. A residual embedding, the selected letter-pair vectors and a 128-unit ReLU feed a 27-way readout covering a–z and end of word. Registered numeric properties keep intermediate results from expanding into long expressions.

**Pick the winner.** CSS finds the largest of the 27 scores with `max()`. Each lower score gets a penalty of 27 added to its token ID using `sign()`. Then `min()` picks the lowest unpenalized ID, breaking ties deterministically. Only the first step needs a final softmax to display probabilities.

**Generate more letters.** The first step runs on a `div`. Each subsequent step runs on a nested `span` that inherits the winner, drops the oldest letter and recomputes the scores. An end token hides the rest with `content-visibility: hidden`. Keeping the container in the style tree fixed a case in Chromium 152 where switching Head 3 back on left stale letters on screen.

**Fit the weights in one file.** The checkpoint stores large tensors as signed 8-bit values with per-channel scales. Small biases remain floating point. The compiler offsets each letter-pair weight by 127 and packs three into a 24-bit integer. CSS unpacks just the selected rows. For example, the middle weight is `mod(round(down, var(--A0) / 256, 1), 256) - 127` before applying its scale. The complete typing demo is 1.93 MB uncompressed.

## Measurements

Both models trained on the same 24,000 words. Each was scored on the same 1,000 held-out words, counting all 7,813 positions including word endings. Accuracy measures one next-token choice at a time.

| Predictor | Correct | Accuracy |
| --- | ---: | ---: |
| Most frequent token | 1,000 | 12.80% |
| Most frequent continuation of the previous letter | 1,593 | 20.39% |
| Original 12,043-parameter model | 2,577 | 32.98% |
| Quantized 291,995-parameter model | 3,009 | 38.51% |

The two models differ in context length (four vs. eight letters), sampling weights, dropout and training schedule, so the comparison does not isolate the effect of model size. Before quantization the new model scored 3,020/7,813 (38.65%). Quantization cost 11 correct predictions.

### What does a prediction cost?

We measured the change in Chrome’s `RecalcStyleDuration` when replacing the entire first input with a prefix. The figures cover style recalculation only. They exclude page load, layout, paint and automation overhead. This was one run in Chrome 159 on a shared Apple M3 Mac with page scripts disabled. The original model ran from the local HTML file and the current model ran from the live demo.

| Mode | Decisions across 96 updates | Median per update | 95th percentile |
| --- | ---: | ---: | ---: |
| [Original](https://github.com/imranbarbhuiya/aftertype/tree/99ed7c1), up to 8 tokens | 426 | 26.52 ms | 51.24 ms |
| Current, up to 12 tokens | 609 | 95.25 ms | 156.16 ms |
| Current, next token only | 96 | 18.34 ms | 24.76 ms |

Each mode used four warm-ups (`try`, `zzzz`, `x`, `san`), followed by three passes over these 32 prefixes. The 95th percentile uses nearest rank.

```text
a ab abl able b be bee c co com comp d di dif f fo
for g go h he i in l la lang p pr pre s sty tran
```

All 1,131 decisions, including end tokens, matched an independent NumPy implementation. Across the two current modes, maximum absolute error was below 0.000005 for 5,184 next-token probabilities and below 0.000002 for 6,144 attention values.

This is a word completer. It can invent spellings and has no sentence context. The typing path depends on Chromium’s font metrics and CSS support. We tested 17 prefixes at 14 CSS zoom levels from 50% to 500% in Chromium 152. If a browser changes the typed prefix, try the [font-free edition](https://aftertype.parbez.me/tap).

## Build and verify

Python is only used for training, compilation and reference checks. Run these commands from the repository root with uv installed. The supplied checkpoint is sufficient to build both pages.

```sh
uv run --python 3.13 build.py
uv run --python 3.13 reference.py sty comput tran
uv run --python 3.13 test_model.py
uv run --python 3.13 verify.py
```

Open the generated `check.html` in Chrome. Its 17 model cases compare the shipped stylesheet with Python for the winning token, all 27 probabilities and all 32 attention values. A separate check measures `san` and `zzzz` in real input fields at 91.1% CSS zoom. CSS itself displays Pass or Fail.

For a one-step build in another directory, run `uv run --python 3.13 build.py --steps 1 --out-dir one-step`. The compiler targets this checkpoint format and architecture.

### Training

The trainer takes the first 25,000 alphabetic entries of at least three letters from [Peter Norvig’s word frequency list](https://www.norvig.com/ngrams/), shuffles with a fixed seed and holds out the last 1,000 words. Training windows are sampled in proportion to frequency raised to 0.30. Training and held-out evaluation download the data if `count_1w.txt` is absent and verify its checksum.

Training overwrites `weights.json`. Rebuild after training to update both demos.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 train.py
uv run --python 3.13 reference.py
uv run --python 3.13 build.py
```
