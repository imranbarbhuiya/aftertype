# Aftertype

Aftertype predicts the next letter of an English word in Chrome’s CSS engine. It has 291,995 parameters, four attention heads and eight characters of context. Both demos run offline as single HTML files. No JavaScript, WebAssembly, server or model download runs when you open them.

## Try it

Download either file and open it in desktop Chrome.

- [Keyboard and typing](index.html) accepts two groups of four typed letters. Type `comp`, press Tab, and type `ut`. The blue suggestion changes from `lete` to `er`. Click either field to edit it.
- [HTML and CSS only](tap.html) accepts up to eight on-screen keystrokes and has no embedded font. Tap `tran` to get `transformation`.

The on-screen keys also work after typing. Use ⌫ to undo taps or Reset to clear everything. **Finish word** generates up to 12 tokens, including a possible stop. Uncheck it for a single prediction. The five bars always show probabilities for the immediate next token.

Try `sty`, then disable Head 3. The suggestion changes from `style` to stopping at `sty`. Each row of the attention map shows how one head weights the eight positions. Dots mark left padding. The controls remove each head’s contribution before the hidden layer.

## How it fits in CSS

**Read the prefix.** The on-screen keyboard uses radio buttons, `:checked` and `:has()`. The typing edition also contains a 3,972-byte font with no neural weights. It encodes letters as positional widths in base 27. At 64px, `ab` measures 4 × (1 + 2 × 27) = 220px. Two nested containers measure the two fields independently. CSS division and `mod()` recover the letters. The two four-digit numbers keep the calculation within browser precision.

**Choose which weights to use.** Three tables each hold 729 learned vectors of 128 values. Adjacent pairs from the last four positions select one row per table through nested container style queries. For `comp`, those pairs are `mp`, `om` and `co`. That selects 384 coefficients out of 279,936 in the tables. The vectors modify the hidden layer. No table stores completions.

**Run the network.** The newest token supplies a query for each head. CSS evaluates scaled dot products across all eight positions, adds learned position biases, applies softmax and mixes the values. A residual embedding, the selected letter-pair vectors and a 128-unit ReLU feed a 27-way readout covering a–z and end of word. Registered numeric properties keep intermediate results from expanding into long expressions.

**Generate more letters.** The same rules run on each nested span. A span inherits the winning token, drops the oldest letter and recomputes scores. An end token hides the remaining spans. The first pass also computes the displayed probabilities. Only the first span is needed in single-letter mode.

The checkpoint stores large tensors as signed 8-bit values with per-channel scales. Small biases remain floating point. The compiler packs three letter-pair weights into each 24-bit CSS integer, then unpacks only the selected rows. Packing reduced the typing edition from about 3.1 MB to 1.93 MB.

## Measurements

Both models trained on the same 24,000 words. Each was scored on the same 1,000 held-out words, counting all 7,813 positions including word endings. Accuracy measures one next-token choice at a time.

| Predictor | Correct | Accuracy |
| --- | ---: | ---: |
| Most frequent token | 1,000 | 12.80% |
| Most frequent continuation of the previous letter | 1,593 | 20.39% |
| Original 12,043-parameter model | 2,577 | 32.98% |
| Quantized 291,995-parameter model | 3,009 | 38.51% |

The larger model also changes sampling weights and uses dropout, so this comparison does not isolate the effect of model size. Before quantization the new model scored 38.65%.

Chrome 159 on one Apple silicon Mac, offline with page scripts disabled. The table reports the change in Chrome’s cumulative style recalculation time across each input update. Each run used four warm-ups followed by 32 prefixes repeated three times. These timings exclude page load, layout, paint and automation overhead.

| Mode | Decisions across 96 updates | Median per update | 95th percentile |
| --- | ---: | ---: | ---: |
| Original, up to 8 tokens | 381 | 16.85 ms | 36.85 ms |
| Larger, up to 12 tokens | 540 | 55.11 ms | 110.82 ms |
| Larger, next token only | 96 | 14.20 ms | 16.71 ms |

Across 349 browser checks, all 1,464 generated decisions matched the NumPy reference, including end tokens and repeated states. Maximum absolute error was below 0.000005 for 9,423 next-token probabilities and below 0.000003 for 11,168 attention values. Checks covered typing, tapping, mixed input, undo, reset, single-step prediction and disabling individual heads.

This model completes individual words and can invent spellings. Only desktop Chrome was verified. Use ordinary font settings and 100% zoom for physical typing, or use the font-free edition.

## Build and verify

Python is only used for training, compilation and reference checks. Run these commands from the repository root with uv installed. The supplied checkpoint is sufficient to build both pages.

```sh
uv run --python 3.13 build.py
uv run --python 3.13 reference.py sty comput tran
uv run --python 3.13 test_model.py
uv run --python 3.13 verify.py
```

Open the generated `check.html` in Chrome. Its 16 cases compare the shipped stylesheet with Python for the winning token, all 27 probabilities and all 32 attention values. CSS itself displays Pass or Fail. The checks bypass the input controls, which you can exercise separately in either demo.

For a one-step build in another directory, run `uv run --python 3.13 build.py --steps 1 --out-dir one-step`. The compiler targets this checkpoint format and architecture.

### Training

The trainer takes the first 25,000 alphabetic entries of at least three letters from [Peter Norvig’s word frequency list](https://www.norvig.com/ngrams/), shuffles with a fixed seed and holds out the last 1,000 words. Training windows are sampled in proportion to frequency raised to 0.30. Training and held-out evaluation download the data if `count_1w.txt` is absent and verify its checksum.

Training overwrites `weights.json`. Rebuild after training to update both demos.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 train.py
uv run --python 3.13 reference.py
uv run --python 3.13 build.py
```
