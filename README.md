# Aftertype

Open [index.html](index.html) directly in desktop Chrome. It works offline. Type up to four letters, then tap up to eight more. The on-screen backspace undoes a tap. Click the word to return to typing after undoing all taps. Reset clears both inputs and restores all four heads. [tap.html](tap.html) works entirely through HTML radio buttons and CSS, with no embedded font.

Try `sty`. Watch the top five probabilities and toggle Head 3. The model completes the word as `style`. With that head silenced it generates `styptor`. The dots on the attention map are left padding. Each row shows the share of attention at each position, rounded independently. A high value means a head read more from that position. It does not establish which letter caused the result.

## What executes

1. In both pages, `:has()` reads checked radio buttons. The full page also has one text field. A 3,972-byte font gives its first four letters advances in base 27. At 64px the word `ab` measures 4 × (1 + 2 × 27) = 220px. CSS reads that width through a container, then decodes it by division and `mod()`. The font contains no model parameters. Use ordinary browser font settings and 100% zoom if measurements look wrong.
2. Four letter IDs select learned query, key, value and residual embeddings with container style queries. Only the latest position needs a query. Each of four heads uses eight dimensions, scaled dot products, learned position biases and softmax. The feed-forward network applies a 128-unit ReLU and a residual readout. The result is a score for each letter and one word-end token.
3. The first pass computes all 27 probabilities. Every pass takes the highest score. Nested spans inherit the winning token and shift the context one letter left. Eight spans bound the length of the suggestion. A word-end token hides the remaining spans. All arithmetic uses CSS, and the HTML contains neither a word list nor precomputed completions.

The stylesheet has 12,043 learned parameters. The model handles individual words, can invent spellings and never sees more than four letters at a time. The physical input is a prefix reader, so its displayed caret marks the prediction boundary even when the native insertion point moves.

## Training and checks

Python is only for training, building and comparison. With uv installed, run these from this directory. The two build commands use the supplied weights. Retraining overwrites them.

```sh
uv run --python 3.13 reference.py sty worl appl
uv run --python 3.13 reference.py
uv run --python 3.13 build.py
python3 inline.py
```

To retrain, run `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 train.py` before rebuilding. Training and the held-out evaluation fetch [Peter Norvig’s word frequencies](https://www.norvig.com/ngrams/) if the original count_1w.txt is absent. Both verify its checksum. The trainer takes the first 25,000 alphabetic entries of at least three letters, shuffles them deterministically, and reserves 1,000 words. Training windows are sampled in proportion to word frequency raised to 0.65. Evaluation gives each held-out position equal weight and includes the word-end token.

The exported model correctly predicts 2,577 of 7,813 held-out positions (32.98%). Choosing the most frequent continuation for the preceding letter gets 1,593 (20.39%). Always choosing the most common token gets 1,000 (12.80%).

In desktop Chrome 159 with page JavaScript disabled and the browser offline, 262 checks across both pages matched the NumPy reference for 1,068 generated decisions, counting end tokens and repeated states. The largest absolute error among 7,074 next-token probabilities was below 0.000007. These checks included typing, tapping, mixed input, undo and reset. Other browsers were not tested.
