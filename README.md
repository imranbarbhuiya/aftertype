# Aftertype

**[Stories](https://aftertype.parbez.me/) · [Train a GPT](https://aftertype.parbez.me/continual) · [Train in Safari](https://aftertype.parbez.me/webkit) · [Lite](https://aftertype.parbez.me/lite) · [Attempts](https://aftertype.parbez.me/attempts)**

Aftertype runs trained language models in the browser’s CSS engine. In desktop Chrome, type an opening in the text field and press Tab. CSS computes attention, next-token probabilities and a new draw for each generated word or period. Each demo is a single HTML file you can open offline. There’s no JavaScript, WebAssembly, inference server or separate download for the weights.

Explore [seven earlier experiments](#earlier-attempts) on the site or [download ten intermediate versions](#download-the-other-experiments) to compare them offline.

## Can the same GPT keep learning?

[Watch the 32-second demo](https://github.com/user-attachments/assets/bf5b9733-025b-4420-8848-9e4b215264fd). The first run forgets the kite. The second practices earlier sentences as it learns. Both runs were captured in offline Chrome, with training pauses shortened and captions and a pointer added in the edit.

https://github.com/user-attachments/assets/bf5b9733-025b-4420-8848-9e4b215264fd

On the homepage, choose **Train** to open [Continual learning](https://aftertype.parbez.me/continual) in desktop Chrome, or download [continual.html](continual.html) for offline use. Each lesson trains the same **1,080-parameter character GPT**. It starts from random weights and carries all of them into the next lesson.

1. Train on `The kite is red.` Leave **Practice the last two** checked.
2. Replace the sentence with `My cat is gray.` and train again. Then do the same with `A star is gold.`
3. Look at **Recall**. The model gets the first word of each line, up to eight characters. It generates the blue text one character at a time. Try your own prefix in the separate prompt field.
4. Reset, turn practice off and repeat. On the second lesson in Chrome, “The” now produced “The cat is gray.” The model kept its weights but lost the kite.

These are selected examples. Try other lines of 2–16 characters with different first words. Use a period or exclamation mark to end each sentence. Two lines with the same prompt always get the same greedy completion. The display stops at the first generated period or exclamation mark, or after 16 generated characters. The model has no learned stop token.

### Training on Safari and iPhone

Open [Train in Safari](https://aftertype.parbez.me/webkit) or save [webkit.html](webkit.html) for offline use. Use an underscore for each space in both fields. Try `The_kite_is_red.`, `My_cat_is_gray.` and `A_star_is_gold.` in order. The model sees spaces. Tap **Train** after each edit. To generate from a prefix, type it under **Try a prompt** and leave the field.

The homepage and Attempts use CSS feature checks to choose the **Train** link. Each browser downloads one standalone trainer. The original [Continual learning](https://aftertype.parbez.me/continual) link still offers presets in compatible Safari versions and a link to the typing version. Switching pages starts a fresh model.

The [WebKit reader](learn/char_input.py) resolves each width on a parent element before saving the three character IDs. This avoids losing earlier measurements when the field resizes. A larger invisible font keeps an empty group from rounding to the letter `a`. The [compiler](learn/continual_css.py) uses arithmetic to select values on engines without CSS `if()`, skips the computation for absent replay lines and scales gradients by 10,000 to keep small values from rounding through zero. Adam cancels that scale before updating the weights.

In [offline Chrome 159](verify_continual.cjs) with scripts disabled, all 1,080 weights at the start of each later lesson matched the preceding saved values. Across ten lessons the largest absolute difference from a NumPy run starting at the browser’s previous weights was under 0.0008. All 736 generated character IDs checked against the browser’s saved weights agreed with NumPy, including characters past the first punctuation mark.

In macOS WebKit 27.2 with page scripts disabled, the typing version completed the three examples. All 160 checked character IDs matched the reference using the browser’s saved weights. The largest per-lesson weight difference rounded to 0.00068. This was a WebKit framework test on a Mac. Physical iPhone performance may differ.

### What carries over?

The [CSS trainer](learn/continual_css.py) reuses the character GPT’s attention, feed-forward layer, backpropagation and Adam updates. Each line has an independent eight-character context. Its first character supplies context and every later character is a target. Each lesson runs 24 steps in the desktop trainer or 16 in the Safari trainer and preset mode. Adam’s moments restart. The learning rate is 0.05 for the first lesson and 0.055 thereafter, with β₁ = 0.6 and β₂ = 0.999.

A bank of [CSS view timelines](learn/registers.py) passes the last step’s weights back to the start of the next run. The final step moves invisible markers and acknowledges the selected Train button in the same layout. That acknowledgment stops the updates. Delayed transitions hold the positions between lessons. The colored strip shows the current weights. Reset or reload clears the state.

The page also keeps the three most recent lines for the recall display. With practice enabled, the new lesson includes up to two previous sentences in the batch. With practice off, only the new sentence contributes gradients. This is a test of memorization on a tiny rolling window. Earlier lessons can still be forgotten.

### How much does practice help?

The [NumPy comparison](compare_continual.py) uses 64 sets of three short, synthetic sentences. Each set starts at seed 11. After the third lesson the model gets only the first word of each line. A match requires the full sentence including punctuation.

| Training condition | Earlier lines | Newest line | All three in a set |
| --- | ---: | ---: | ---: |
| Carry weights, train on the new line alone | 0/128 | 51/64 | 0/64 |
| Restart weights each lesson, practice earlier lines | 100/128 | 48/64 | 35/64 |
| Carry weights and practice earlier lines | **115/128** | **54/64** | **47/64** |

These are reference results for the 24-step configuration. The middle row is a numerical control that holds the practice data, learning rates and step counts fixed. Practice accounts for most of the gain on these examples. Carrying weights also helped. The test measures recall of training sentences and says nothing about performance on unseen stories.

## Can CSS remember a lesson after you replace the text?

Open [Online learning](https://aftertype.parbez.me/online) or save [online.html](online.html) and disconnect. Here “online” means the model learns one example at a time. It’s a small associative network, separate from the character GPT.

1. Teach **Lily → kite**. Leave **Ask about** set to Lily.
2. Replace both training fields with **Max → ball** and teach again. The answer for Lily should still be **kite**.
3. Change **Ask about** to Max. Update Lily’s object to **sun**. Max should still have the ball. Ask about Lily again to check the correction.

Desktop Chrome accepts up to eight characters in each field. Leave a field to read it. Safari lets you pair any of the names and objects in the menus. The page can learn up to **12 names** and still accept corrections when full. Similar internal representations and rounding can cause mistakes. Reset or reload to clear the model.

### Where does the memory live?

The [network](learn/online_model.py) maps the name to 22 fixed sine features. Eight rows of 22 learned weights predict the object, one character per row. Each lesson adjusts the **176 weights** using the prediction error. A symmetric matrix tracks which directions have already been used so that new lessons interfere less with old ones. A correction reuses the existing direction. The model never needs to replay old examples.

The [stylesheet](learn/online_css.py) represents each of 430 numbers with the position of an invisible marker. That covers the weights, 253 entries of the symmetric matrix and a count. Each marker’s CSS view timeline drives an animation on an ancestor, feeding the value back into the next calculation. Delayed transitions hold the old values steady while CSS computes and commits one update. The colored grid shows the actual weights.

In offline Chrome 159 with scripts disabled, [the browser check](verify_online.cjs) compared 17 updates against NumPy and got all 30 recall checks right, including after four corrections at capacity. The largest absolute weight difference was 0.00073. This checks a specific sequence of lessons. It doesn’t guarantee perfect recall for arbitrary inputs.

## Can CSS train a GPT on a sentence you type?

Open [Character GPT](https://aftertype.parbez.me/char) in desktop Chrome, or save [char.html](char.html) and disconnect. It starts with **1,080 randomly initialized parameters**. The stylesheet trains a small causal transformer on your text, then generates 24 characters one at a time. All the math runs in CSS, including backpropagation and Adam.

1. Leave the seed at 11 and the prompt at `The kite`. At step 0 the model misses all 32 characters in the training line.
2. Choose **Train 32 steps**. Watch the guesses change as the loss drops. The completion becomes `the kite is red. a ball is blue.` The blue text comes from feeding each prediction back into the next step.
3. Change the training line to `The kite is blue. A ball is red.` and press Tab. With the same prompt and initial weights, the colors in the output reverse.
4. Try `We love cats! We love dogs! We love cats!` and prompt `We love`. With the same trained weights, changing temperature from Off to 1.0 makes the second animal switch from cats to dogs.

On an Apple M3 Mac, a run from step 0 to step 32 took about six seconds in an already open Chrome tab. The page can pause during each group of updates. The green letters show where the model predicted the right character **given the actual preceding text**. Both kite examples reached 32/32. That measures memorization of one line. When a prefix has several possible endings, even a good fit can miss some letters. The model knows no English before training, has no end token, and keeps generating past the end of a short example.

### How do the characters get into CSS?

The [input reader](learn/char_input.py) builds an invisible OpenType font. When you leave a field, a sequence of font features selects three characters at a time. Their combined width encodes three base-32 digits. CSS measures the width in units of a reference glyph, extracts the IDs with `round()` and `mod()`, and holds each group using delayed transitions. The training line and the prompt have separate readers. Editing the prompt leaves the training weights alone.

The limit is 48 training characters and eight prompt characters. English letters are folded to lowercase. Spaces, periods, commas, straight apostrophes and exclamation marks have their own IDs. Zero is reserved for padding. If the colored letters disagree with what you typed, try Chrome at 100% zoom.

Safari offers preset lines and prompts because WebKit has trouble retaining successive font measurements. Choosing **Red kite**, **Blue kite**, **Pets** or **Bird** returns to step zero. The prompt follows the line unless you choose one manually. Tap **Train 16 steps** to begin. The training indicator appears before the first batch, and the progress bar advances as batches finish.

### What runs on the page?

- The [builder](build_char_gpt.py) embeds four reproducible random starting vectors. Each character in the line becomes a next-character prediction task. Up to eight earlier characters feed a single attention head with learned relative keys, followed by a 16-unit feed-forward layer. The block uses residual connections, RMS normalization and SiLU.
- The [compiler](learn/char_css.py) emits both the forward formulas and their derivatives. CSS evaluates mean cross-entropy on the non-padding targets, adds the gradients from all the examples and applies full-batch Adam. Nested elements pass the updated weights and moments to the next step. Desktop Chrome runs up to 32 steps at a learning rate of 0.055 and pauses every four steps to show progress. Preset mode limits the work to 16 steps at 0.061 and pauses every two steps.
- A separate chain of 24 elements runs the trained model. Each element shifts its chosen character into the next eight-character window. Temperature Off takes the largest logit. Sampling uses a fixed random sequence and keeps characters with more than 5% of the most likely character’s probability.
- Chrome 159 with scripts and networking disabled matched all 288 generated character IDs in twelve checks against [NumPy](learn/char_model.py). The largest absolute weight difference over those runs was 0.000267. Comparing gradients at the browser’s own weights gave a maximum absolute difference below 0.000046. The [numerical tests](test_char_gpt.py) also check every parameter against finite differences.

See [Build and verify](#character-gpt) for the commands.

## Can a stylesheet train a model?

Open [Train on names](https://aftertype.parbez.me/train) in Chrome, or save [train.html](train.html) and disconnect. This page trains a **376-parameter, single-head attention model from scratch**. CSS computes the loss, backpropagates gradients and runs Adam. The file contains random starting weights and the training examples. It contains no trained checkpoint.

1. Look at `Mia Lily dax`. With the default seed, the untrained model guesses **Zoe**.
2. Choose **Train 32 steps**. The top prediction changes to **Mia**. The green bars show how much attention goes to each input. The loss chart and weight colors come from the same computation.
3. Choose **Flip answers**. The training labels reverse. The same initial weights and the same prompt now produce **Lily**.
4. Try **Edit the 32 training answers**. Each answer can be any of the eight names, including a name outside the prompt. Edited answers stay fixed when you flip the others. Reset clears the edits.

The lesson has eight names and two made-up words. Each example starts with two names and a word, then supplies a target for the fourth token. The first preset uses the first name for `dax` and the second for `wug`. The model scores all ten tokens. The 48 test prompts use name pairs absent from training in **both** orders. Expanding the results shows every prediction. Editing an answer hides the preset score because a custom rule has no known answer key.

### What happens inside CSS?

The [compiler](learn/compiler.py) writes the formulas once. Each training step runs the same rules on nested HTML elements.

- The form sets the seed, the 32 target IDs and the step count via `:has()` and `:checked`. Python draws five reproducible random starting vectors at build time.
- Token and position embeddings feed eight-dimensional queries, keys and values. The last token attends to all three positions. A linear layer turns the weighted sum into ten scores. CSS computes the mean cross-entropy using a numerically stable softmax.
- The compiler traces the operations to generate derivative expressions. CSS evaluates those expressions on the current batch, summing contributions where multiple examples share a projection. Adam updates the weights and two moving averages per weight. A child element receives the new state through inherited custom properties.
- A separate forward pass uses the resulting weights to answer the selected prompt. Changing this prompt leaves the training data and weights alone. Each configuration describes a finite run of up to 32 updates. The page saves no weights between visits.

This is a small supervised next-token task with fixed inputs and editable answers. It has no free-text training, feed-forward block or long-form generation. The larger [Stories](https://aftertype.parbez.me/) model still uses weights trained offline.

### What did it learn?

Seed 11 was chosen to give a clear demonstration. It got 7/48 right before training and 48/48 after 16 and 32 steps on the original preset. On the reversed preset it also got 48/48 after training. Across the five available seeds and both presets, the score was 462/480 after 16 steps and 460/480 after 32. Extra steps sometimes reduced accuracy on unseen pairs. These totals repeat the same 48 prompts under ten conditions.

For a custom lesson, pair Mia with Ava, Ben with Sam, Tom with Max and Lily with Zoe. Fill in the first person’s friend for `dax` and the second person’s friend for `wug`. None of the 32 answers appears in its input. With seed 11, Chrome picked **Ava** for `Mia Lily dax` and got all 48 test answers right. This mapping was selected after trying several. Flipping the preset with every answer overridden left every weight unchanged.

In Chrome 159 with networking and page scripts disabled, the [browser checks](verify_learning.cjs) agreed with [NumPy](learn/reference.py) on all 2,400 test predictions across five step settings, five seeds and both presets. In twelve detailed comparisons, maximum absolute error was below 0.000067 for 99,264 weight values and 0.000018 for 94,752 gradient values. Floating-point rounding can affect very close predictions in other configurations.

On a shared Apple M3 Mac, a jump from 0 to 32 steps took a median of 0.70 seconds across the ten conditions (0.59–1.18 seconds). This measures the automated click through reading the computed test results in an already open tab. It excludes loading the page.

In iOS 27.3 Simulator Safari, the default example went from Zoe to Mia after 32 updates, then Lily after reversing the answers. The untrained score was 7/48 and both final scores were 48/48. The detailed numerical checks above cover Chrome. Two changes helped Safari. A small second moment rounded to zero when read through a CSS variable, so the optimizer stores the first moment and epsilon at a million times their values and the second moment at a trillion times its value. Those factors cancel in Adam. The winner also uses numeric differences because a style query comparing a fraction to its own maximum could miss a match.

## Where did the key go?

Open [Spatial memory](https://aftertype.parbez.me/) in desktop Chrome or save [index.html](index.html) for offline use. The opening story puts a key inside a box, the box inside a bag, and the bag in one of two people's hands.

> The key was in a box. The box was in a bag. Mia took the bag. Ben ran to the park. Mia ran to the beach. The key was now at the **beach**.

Change only `Mia took` to `Ben took` and press Tab. The two people still run to the same places, but the first prediction changes from **beach** (86.3%) to **park** (91.2%). The arrows show the path the model followed. With Mia carrying the bag, it reads **key → box → bag → Mia → beach**.

Try these edits on the original opening.

- End with `The key was still inside the` to stop at the first container, **box**.
- Switch **Spatial** off. The previous model picks **box** even when asked for the destination.
- Try `Tom had a bag. The key was in the bag. Tom went to the store. He dropped the bag. Tom went to the park. The key was now at the`. Remove `He dropped the bag.` to change the answer from **store** to **park**.

These are first predictions before sampling. Set **Temperature** to **Off** for the highest-scoring word.

### What does it learn?

Spatial adds **3,530 trained parameters** to the frozen Story events model, for **1,330,502** in total. A [32-unit ReLU network](story/spatial.json) reads short clauses. Its inputs are counts of [word classes](story/spatial.py), the final class or a boundary marker, and whether a person appears before the action. Names and objects keep their own IDs for lookup. The classifier sees only their classes.

The [trainer](train_spatial.py) uses 114,688 synthetic observations of individual clauses and 171,317 prefixes from the training stories that teach the reader to pass. It never trains on a complete route or its final answer. At a boundary it can record a person moving, an object changing places or hands, or a person carrying an object. It can also skip the clause. An unfinished phrase can request the immediate container, the outer location or neither.

The network chooses the operation. The [CSS compiler](story/spatial_css.py) implements the following rules with custom properties and style queries.

1. Keep up to twelve updates from complete clauses of at most 16 tokens inside the selected 32- or 128-token context. Discard a fact when its left boundary leaves the window.
2. Replay the updates in order. A pickup links the bag to its carrier. A move changes the carrier’s location, so the bag and everything in it move together. A drop replaces the link to the carrier with their location at that moment.
3. Follow the newest link for each word, up to six links. An outer-location query with a cycle, an unresolved carrier or a path beyond that limit gets no extra score. An immediate-container query follows just one link.
4. A location answer takes priority over the Events, Roles and owner name scores. It can raise one score by at most 14 and at most 2 above the previous highest score. Without a location answer the existing readers still run.

### How often does it follow the right route?

The [location test](compare_spatial.py) uses 48 situations with two versions apiece, tested both nearby and after a delay. For the distant versions, neither possible answer is in the final 32 tokens and that suffix is identical within each pair. A pair counts only when **both** top predictions are right over the full vocabulary. The tests were written independently and scored after the checkpoint and lookup rules were frozen.

| Pairs solved | Events | Spatial |
| --- | ---: | ---: |
| Person moves | 12/16 | 16/16 |
| Object travels with a person | 4/16 | 16/16 |
| Object changes hands | 0/16 | 16/16 |
| Object stays behind | 7/16 | 15/16 |
| Outer building | 0/16 | 14/16 |
| Container | 14/16 | 16/16 |
| **Total** | **37/96** | **93/96** |

Individual answers improved from 100/192 to 187/192. For 16 additional pairs with an irrelevant edit, both answers stayed correct in 16/16 pairs, up from 11/16.

A separate [route test](compare_routes.py) swaps two containers along a path while keeping both destinations fixed. It reuses eight scenes and includes walks with three to six links, a second move and a drop followed by a move. Spatial got all 96 outer locations right, up from zero. Both models got all 32 immediate containers right. These controlled stories assume that possessions travel with the carrier until released.

**Where it breaks.** The query `The building with the shell was the` can fail after `The jar held a shell. The bag held the jar. Tom took the bag to the house. Sue left the barn.` The model handles “the shell was in the jar” better than “the jar held a shell.” Objects with the same noun share a key. An unnamed actor generally defaults to the last recorded actor or recipient. The reader treats “it” as the most recently tracked item. It cannot infer coordinates or plan a route through a map.

### Cost and regressions

Both versions got **87,491 of 169,754** held-out TinyStories predictions right (51.540%). Both perplexities round to 7.1436. Spatial identified 30 possible queries and supplied a location just once. The earlier [return](compare_returns.py), [reversal](compare_stack.py) and [handoff](compare_updates.py) scores held at 168/168, 60/60 and 44/64. The uncompressed file grew by 0.21 MB to 18.40 MB.

With networking and page scripts disabled, Chrome 159 passed all 39 [compiled checks](verify_stories.py). Across 32 settings at widths of 390 and 1,280 pixels, all 42 generated tokens matched Python. The maximum absolute error was below 0.000008 for 32,832 first-token probabilities and 9,576 attention values.

On a shared Apple M3 Mac, I alternated offline pages and entered the Jerry prompt below with a lowercase initial `j`, temperature 0.6 and seed 27164. Both models generated the same seven tokens. Across three edits each, the median time from Tab to completion was 4.74 s for Events (4.49–5.23 s) and 5.62 s for Spatial (4.92–6.51 s). Device load matters. On a separate 110-token prompt at 390 pixels, switching back to 128 tokens took 83 s under heavy memory pressure and 3.9 s on a quieter run.

## Who got the ball back?

Download [events.html](events.html) and open it in Chrome to try Story events. The opening ends just before a name.

> Jerry kicked the ball. Timmy caught it. He gave it to Lily. Lily gave it back. The ball was now with **Timmy**.

Change `Timmy` to `Ben` and press Tab. The leading word switches from **Timmy** (71.2%) to **Ben** (71.7%). Change `Lily gave it back` to `Lily kept it` and the prediction switches to **Lily**. Turn off **Events** on the original prompt and the previous model puts **a** first (32.9%). These are first-token probabilities. Turn off **Temperature** to always take the top choice.

The arrows show the last four changes of holder for the object in the question. Try replacing the ending with `The boy who kicked the ball was` or `The boy who caught the ball was`. The history stays **Jerry → Timmy → Lily → Timmy**, but the answers are **Jerry** and **Timmy**.

### Which parts are learned?

The **1,326,972-parameter** model keeps all the Story roles weights frozen. A new [4,971-parameter network](story/events.json) learns which events to record and what to ask about them. The [vocabulary classes](story/events.py), rules for resolving references and the return operation are hand-written. The [stylesheet](story/event_css.py) runs both the network and the rules for each prediction.

1. A 32-unit ReLU layer reads word-class counts, the last class or a boundary marker, and whether a name came before the action. At a period or selected conjunction, it can record a holder, pass, show, return or skip. For an unfinished clause it can ask for a current, first or previous holder, an actor or recipient, or pass.
2. CSS keeps the ten most recent recorded events. Each holds the verb class, object reference and names on either side of the action. It replays complete clauses of up to 16 tokens inside the selected 32- or 128-token window, oldest first. A clipped clause whose left boundary is missing cannot supply a fact.
3. Each object has its own history. A handoff saves the previous holder and a return undoes one handoff. With `it`, a named giver's most recently held object still in their possession takes precedence over the most recent object in the story. With an unnamed giver, the reader assumes the current holder.
4. When the reader finds an answer, it replaces the boosts from **Roles** and **Track owners**. It raises one score by at most 14, capped at 2 above the previous highest score. Repetition penalties and sampling still apply. Without an answer, the original model takes over.

The [trainer](train_events.py) used 81,920 synthetic observations and 47,010 prefixes from the first 2,048 training stories where the next token wasn't a recognized person. Those prefixes teach it to abstain. Retraining for 14 epochs reproduced the packaged weights byte for byte.

### Can it follow several handoffs?

Two tests written independently after the weights were frozen compare the highest-scoring word across the full vocabulary. The prompts reuse situations with controlled edits. Each count measures predictions across those variations.

| Test | Story roles | Story events |
| --- | ---: | ---: |
| Who got it back? | 0/48 | 48/48 |
| Who gave it away next? | 8/48 | 48/48 |
| The holder kept it or did not return it | 34/48 | 48/48 |
| Two successive returns | 0/24 | 24/24 |
| **[Return and giver test](compare_returns.py)** | **42/168** | **168/168** |
| **[Zero to four returns](compare_stack.py)** | **9/60** | **60/60** |

The first test swaps two objects in 12 situations. The second asks five questions along each of 12 routes. It keeps the endpoints fixed, swaps two intermediate people and hides all candidate names outside the last 32 tokens. Events got both versions right in all 12 pairs where the answer changed. The exercise defines each “gave it back” as retracing one step. Real conversation can give it a different meaning.

On the [development prompts](compare_events.py) used to refine the reader, current holders improved from 46/96 to 96/96 and earlier actors from 20/96 to 85/96. The older [handoff test](compare_updates.py) improved from 37/64 to 44/64 and [actor and place pairs](compare_roles.py) from 75/96 to 77/96.

**Where it breaks.** Try `A bird dropped a key. Luna picked it up. Then Ann took the key from her. The one who picked up the key was`. The model chooses Ann instead of Luna. The short clauses and fixed vocabulary miss some actions, ambiguous pronouns can bind to the wrong person and two different balls share one history.

### Does this improve ordinary stories?

On 169,754 held-out TinyStories prefixes, the new reader identified 11 possible queries and supplied zero answers. Both models got **87,491** next words or periods right (51.540%) with perplexity 7.1436. The gains above are specific to the tested questions. The uncompressed page grew from 17.95 MB to 18.19 MB.

With networking and page scripts disabled, Chrome 159 passed all 49 [compiled checks](verify_stories.py). Across 28 interactive settings at widths of 390 and 1,280 pixels, all 40 generated tokens and expert selections matched Python. Maximum absolute error was below 0.000007 for 28,728 first-token probabilities and 9,120 attention values.

For a speed comparison on a shared Apple M3 Mac, I alternated offline pages and entered the painting prompt below with a lowercase initial `m` at temperature 0.6 and seed 27164. Both produced the same seven tokens. Across three edits per model, median time from Tab to completion was 4.31 s (4.07–4.46) for Roles and 4.59 s (4.57–4.92) for Events. The ranges show the variation in these short runs.

## Who painted the star?

Download [roles.html](roles.html) and open it in Chrome to try Story roles. The first prediction comes from a **1,322,001-parameter model** that can link a word in the current phrase to a person or place mentioned up to 128 tokens ago.

> Mia painted a star. Lily painted a fish. The girl who painted the star was **Mia**.

Change only the last `star` to `fish` and press Tab. The leading prediction changes from **Mia** (48.9%) to **Lily** (61.1%). The underline shows the earlier word that received the extra weight. The number next to **Roles** tells you how far back it was. Switch Roles off and the old model ranks `a` and `happy` first on those two prompts. The percentages refer to the first prediction before sampling. Turn **Temperature** off to always take the highest score.

Try a place too. Type `The apple was in the box. The key was in the cup. They found the apple in the`. Change the last `apple` to `key` to switch the top choice from `box` to `cup`.

### What the extra 6,358 parameters do

1. The [vocabulary map](story/roles.py) assigns each token a hand-written class and a matching key. Some verb forms such as `run` and `ran` share a key. CSS shifts the packed numbers through two alternating sets of custom properties, including for words the model generates.
2. The [reader](role_stories.py) takes up to nine tokens from the current clause. It looks for matching keys in earlier clauses. Each match can point to a person or place up to seven tokens to either side. A clause boundary or a negation between them blocks the link.
3. A trained 24-unit ReLU network reads the classes of the query words. It scores each link by the position of the query word, the signed distance to the answer and the kind of answer. The [CSS compiler](story/role_css.py) rounds the scores to eighths. CSS `max()` picks the best positive link, breaking ties in favor of the more recent answer. If none qualifies, the model leaves the scores alone.
4. The reader can raise one logit by at most 12 and leave it at most 2 above the previous best. A positive read from **Track owners** takes priority over a conflicting name. If both readers back the same person, only the larger boost counts. Repetition penalties and sampling come afterwards.

The [trainer](train_roles.py) keeps the entire Experts checkpoint frozen. It draws 49,152 randomized examples, of which 49,138 have at least one usable link to the correct answer. It also uses 110,599 prefixes from the training stories where a candidate exists but the next token is none of those candidates. These teach it to pass. The loss sums the probabilities of all matching links before taking the logarithm. Only the [new weights](story/roles.json) need training.

### How often does it follow an edit?

A separate agent wrote [208 test prompts](compare_roles.py) independently of training. For each of the 96 person and place pairs we swapped the two names or places and asked the same question. A pair counts only if the top word is right **both times**, across the entire vocabulary. The far versions insert extra text into the same stories and leave the last 32 tokens identical within a pair.

| Pairs solved | Experts | Roles |
| --- | ---: | ---: |
| Person, nearby | 1/24 | 17/24 |
| Person, distant | 2/24 | 17/24 |
| Place, nearby | 1/24 | 19/24 |
| Place, distant | 17/24 | 22/24 |
| **Both edits correct** | **21/96** | **75/96** |

Counting each prompt separately gives 66/192 and 155/192. On the other 16 prompts, an incidental detail changed while the expected answer stayed fixed. Accuracy there went from 7/16 to 13/16. The weights were frozen before scoring. We then adjusted how the two readers share credit after seeing errors on the older [handoff test](compare_updates.py). The pair counts above stayed the same. The older handoff score rose from 35/64 for Experts to 37/64 for Roles.

**Where it breaks.** Try `First Jerry kicked the ball. Then Timmy caught it. The boy who caught the ball was`. The model picks Jerry because it gives more weight to the repeated word `ball` than to `caught`. It can also confuse where a trip started with where it ended. On the earlier [reasoning probes](compare_reasoning.py), the physical and cause-and-effect scores stayed at 2/24 and 9/24. These results measure a narrow retrieval skill.

### What does it cost?

On 169,754 held-out TinyStories predictions, the top choice was correct **87,491** times (51.540%), down three from Experts (51.542%). Perplexity rose from 7.1430 to 7.1436. On the same [160 sampled stories](compare_memory.py), 54 repeated a three-token sequence, up from 52. Both models mentioned the original subject after 32 tokens in 79 stories. Neither reached the length cap.

The standalone file grew from 16.82 MB to 17.95 MB before compression. Story roles starts at temperature 0.6. Experts still starts at 0.9. For a timing comparison, I used the same kite prompt, seed 27164 and temperature 0.9 on both. I alternated the pages, changing the case of the first letter and pressing Tab. Both produced the same nine tokens. Across three edits per model in offline Chrome 159 on a shared Apple M3 Mac, median time from Tab to completion was 4.69 seconds for Experts (4.66–4.87) and 5.04 seconds for Roles (4.92–5.45).

With JavaScript and networking disabled, Chrome passed all 56 [compiled checks](verify_stories.py). A separate interactive run matched Python on all 25 generated tokens and expert selections across 19 settings. Maximum absolute error stayed below 0.000007 for 19,494 first-token probabilities and 5,700 attention values. The run included a name exactly 128 tokens back, both memory lengths and a handoff with owner tracking on and off.

### Can I try it on an iPhone?

On a compatible iPhone, open [Stories](https://aftertype.parbez.me/) and tap **Mia** or **Ben**. The downloadable versions have different pairs of buttons. [Story events](events.html) uses **Timmy** and **Ben**, [Story roles](roles.html) uses **Star** and **Fish**, and [Mixture of experts](experts.html) uses **Gave** and **Showed**. These buttons supply the opening tokens. The same full model calculates the next word on the phone. It starts with one prediction so you can check the answer quickly. Choose a sentence length to continue.

Choose **Custom** to enter up to six words, one per box, then tap **Generate**. Empty boxes are skipped. A period takes one box and words outside the vocabulary appear as `?`. Choose **Long** for one field with up to 128 tokens on the homepage. Use commas in place of spaces, for example `Lily,had,a,blue,ball.,One,day,she,went,to,the,park,and,lost,her`. The model keeps the most recent 128 words and periods. Desktop Chrome accepts ordinary spaces.

Why boxes or commas? In iOS 27.3 Simulator Safari, the blank font measured `now with` as the sum of two individual widths. The desktop reader expects the pair to encode a single number. The simulator also dropped earlier measurements as it stepped through the prompt. The [Long reader](story/reader.py) resolves both IDs on a parent element and uses commas to keep the words in one shaping run. The [alternate reader](story/alternate.py) gives each word its own CSS size container so it needs neither cross-space shaping nor timed captures. Stories and the downloadable [Story events](events.html), [Story roles](roles.html), [Mixture of experts](experts.html) and [Object memory](objects.html) use this reader. Older experiments can still stall on the same input.

If the full page is too heavy or the browser lacks required CSS features, open [Lite](https://aftertype.parbez.me/lite) directly. Its [compiler](build_lite.py) caches the final 64-number representation and memory adjustments for each of six prompts. The stylesheet runs the trained output layer, computes scores for all 1,023 words and the period, and uses grid order to show the top three. Lite only predicts one token and has no free typing.

## How does a million-weight model fit in CSS?

Download [experts.html](experts.html) and open it in desktop Chrome to try Mixture of experts. This version has **1,315,643 parameters**. Exactly 1,048,576 of them live in 32 feed-forward networks. One network runs per prediction.

Try hovering over different blue words. The number underneath tells you which expert contributed to each prediction. The strip always marks the first one. In the default story, Expert 7 contributes to the prediction of `Ben` (96.6%). Change the second `gave` to `showed` and press Tab to make `Mia` the top prediction (99.3%). Choose **Block 3** to inspect the new attention weights, or turn **Experts** off to run [Object memory](#who-has-the-kite-now) on the same prompt.

### How CSS selects an expert

1. The first two blocks and the 128-token story memory produce a 64-number representation of the current context. The [router](expert_stories.py) chooses an expert from that representation. Identical last words can take different paths depending on what came before them.
2. A third attention pass forms four fresh queries using that same representation. It reads the last 24 keys and values already stored for Block 2. Each key can include information from eight earlier tokens. This saves a second set of projections and keeps the local attention span at 32 tokens.
3. The [stylesheet](story/expert_css.py) uses the routing decision inside CSS `if()` to select the coefficients of one **64 → 256 → 64** ReLU network. CSS custom functions multiply groups of 64 inputs by signed integer weights. One shared definition handles the input projection and four more handle the output projection. Each output channel has its own scale.
4. The model adds both corrections to the original representation before scoring the vocabulary. The older recall, association and ownership layers still use the original representation. The next token starts a new routing decision.

| Component | Parameters |
| --- | ---: |
| Frozen Object memory model | 258,812 |
| New attention query, output and relative position biases | 6,240 |
| Routing tree with 31 planes and thresholds | 2,015 |
| 32 feed-forward networks, 32,768 weights each | 1,048,576 |
| **Total** | **1,315,643** |

The entire bank ships in the file. Each token uses 32,768 of its weights. The other 31 experts supply no terms to that token’s prediction.

### Training the new layers

The [trainer](train_experts.py) starts from the existing quantized story model and leaves its weights fixed. It fits a five-level decision tree to 81,920 contextual states from the training split. Each node splits its states at the median along their leading principal axis. This gives the experts similar amounts of work without assigning them hand-written roles.

The attention and expert weights train together on the same pinned TinyStories sample used by the earlier models. The trainer draws 16 random spans per step for 12,000 steps, each with 160 input positions. Those 30,720,000 positions include repeated draws, story boundaries and unknown targets. The loss excludes boundaries and unknown targets. It includes the original word recall scores. The separate association and ownership adjustments are applied during inference. The saved projections use per-output 8-bit quantization.

### Did the larger model improve?

On the same 169,754 next-token targets from 1,024 held-out TinyStories passages, the new model got **2,988 more correct**. The router used all 32 experts. The least used handled 4,225 predictions and the most used handled 6,001.

| Model | Top choice correct | Accuracy | Perplexity ↓ | Words last seen 33–128 tokens back |
| --- | ---: | ---: | ---: | ---: |
| Object memory | 84,506 | 49.781% | 7.8938 | 46.308% |
| Third attention pass alone | 84,528 | 49.794% | 7.8966 | 45.953% |
| Experts without the third attention pass | 87,081 | 51.298% | 7.2183 | 47.684% |
| Both additions | 87,494 | 51.542% | 7.1430 | 47.812% |

The middle rows switch off one contribution at a time after training. Both additions learned together, so these checks measure what the saved model relies on. They do not compare independently trained alternatives.

In [160 sampled stories](compare_memory.py) using the same ten openings, eight seeds and two temperatures, repeated triples appeared in 52 stories, down from 59. Both models mentioned the opening subject after 32 generated tokens in 79 stories. Neither hit the 128-token cap.

### Does it reason better?

The results are mixed. A separate agent wrote [192 new prompts](compare_reasoning.py) before scoring. Each pair changes one fact or swaps roles, except for eight control pairs where the intended answer stays fixed. The model sees only the story prefix. The table counts how often the intended continuation ranked first across the whole vocabulary. Other words may also make sense.

| Test | Object memory | Mixture of experts |
| --- | ---: | ---: |
| Physical properties and actions | 2/24 | 2/24 |
| Cause and effect | 6/24 | 9/24 |
| Nearby actors and locations | 14/64 | 14/64 |
| Distant actors and locations | 32/64 | 32/64 |
| Unchanged-answer controls | 6/16 | 6/16 |

The near and far tests repeat the same scenarios at different distances. The older association layer can help once a clue is far enough back. Both models missed all 32 nearby actor questions. In a separate comparison of just the two intended alternatives, the new model preferred the right one on 30 of the 48 physical and cause-and-effect prompts, up from 28. It got both edits right for 6/24 pairs, up from 4/24.

The [handoff tests](compare_updates.py) slipped from 37/64 to 35/64, including 15/32 pairs with both answers correct, down from 16. The [older association tests](compare_associations.py) fell from 121/160 to 117/160. Both models got 40/96 on the [ownership transfer set](compare_transfer.py). Better next-token accuracy on ordinary text still leaves major gaps in tracking people and their belongings.

### What does Chrome actually run?

In offline Chrome 159 with JavaScript disabled, **203 generated tokens and all 203 routing decisions** matched Python across 44 settings. That run reached 30 experts. All 41 [standalone checks](verify_stories.py) passed, including two short prompts for the remaining routes. Across the 44 settings, maximum absolute error stayed below 0.000011 on 45,144 first-token probabilities and 46,284 attention weights.

Before adding the iPhone controls, both pages completed the same nine-token continuation at temperature 0.9 and seed 27164. I alternated the models in three fresh offline Chrome contexts per model. The edit lowercased the first letter of the prompt, which reruns the reader without changing the input IDs. Times below are medians with ranges, starting at navigation or pressing Tab and ending when the ninth token appeared.

| Model | Uncompressed HTML | Open to completion | Edit to completion |
| --- | ---: | ---: | ---: |
| Object memory | 12.24 MB | 6.21 s (5.87–6.52) | 5.68 s (5.64–5.92) |
| Mixture of experts | 16.81 MB | 7.71 s (6.40–9.10) | 7.37 s (5.92–8.08) |

With the iPhone controls included, the files are 12.25 MB and 16.82 MB respectively. The shared Apple M3 Mac was under heavy load. These paired runs show the added cost on this machine. Times from earlier experiments below used different workloads.

## Who has the kite now?

Download [objects.html](objects.html) and open it in desktop Chrome to try Object memory. The model runs locally with **258,812 parameters**.

> Lily had a kite. Lily gave the kite to Mia. Mia gave the kite to Ben.

The story continues for more than 32 tokens before asking *The kite was now with …*

1. Choose **1 token** and set **Temperature** to **Off**. The owner row shows **Lily → Mia → Ben**. The first prediction is `Ben` at **96.5%**.
2. Change the second `gave` to `showed` and press Tab. The row stops at **Mia**, now the top prediction at **99.0%**. The last 32 tokens are identical in both versions.
3. Turn off **Track owners**. With either verb, the previous model’s top choice is `a`. You can also switch memory to **32** to remove those events from the input.

These are next-token probabilities. The model can be confidently wrong, especially when the same noun refers to two different objects.

### How the model updates a fact

The [CSS compiler](story/object_css.py) adds a small key-value memory to [Associative memory](#who-had-the-kite). An object’s word ID is the key. Its latest inferred owner is the value.

- **Write.** A 16-unit neural filter reads a moving window of ten tokens. When a person or object appears with the other present in that window, the filter decides whether to store the most recent pair. It learned from examples of transfers, non-transfers, negation and other mentions. CSS adds each token’s contribution to the current result and nine future ones.
- **Replace.** A container style query selects the object’s register. On the next token, CSS replaces the owner and timestamp for that object alone. A write expires when any of its ten inputs leaves the memory window. The display can show the last three unexpired writes for the opening. Only the latest one affects prediction.
- **Read.** A second 16-unit filter combines the recent phrase with the transformer output. It can raise the score of the owner of a mentioned object, or of the objects held by a mentioned person. CSS applies those adjustments before softmax on every step.

The [word groups](story/objects.py) are hand-defined. They include 83 object words and 43 names or family terms. The trained weights decide when to write and read. Pronouns only work when an appropriate name and object are close enough. Two kites share a single slot. The memory resets when you edit the prompt.

### Why fewer parameters than the two-million-parameter model?

[Long stories](https://aftertype.parbez.me/long) used 2,122,232 parameters. Two tables of common two- and three-word endings accounted for **1,966,176** of them (92.6%). Every prediction used one 48-number row from each table. [Two blocks](#two-blocks-in-a-stylesheet) replaced those tables with shared computation and trained a new model from scratch. The training schedule and amount of training data changed too.

| Model | Parameters | Held-out next-word or period accuracy |
| --- | ---: | ---: |
| Long stories | 2,122,232 | 42.195% |
| Two blocks | 191,940 | 48.121% |
| Story memory | 219,123 | 49.777% |
| Associative memory | 246,505 | 49.789% |
| Object memory | 258,812 | 49.781% |
| Mixture of experts | 1,315,643 | 51.542% |
| Story roles | 1,322,001 | 51.540% |
| Story events | 1,326,972 | 51.540% |
| Spatial memory | 1,330,502 | 51.540% |

All nine rows use the same 169,754 targets from 1,024 held-out TinyStories passages. Moving from Associative memory to Object memory added 12,307 parameters and lost 12 correct predictions overall. Perplexity went from 7.8928 to 7.8938. Across the same 160 sampled stories, 59 repeated a three-token sequence, up from 58. The model still loses the plot.

### Testing changes of owner

A separate agent wrote [32 pairs of handoff prompts](compare_updates.py) and eight control pairs. The weights were frozen before scoring. The two versions of each test keep word counts and the latest 32 tokens fixed. A pair counts as correct only if the model’s highest-scoring token matches the intended answer in both versions.

| Test | Associative memory | Object memory |
| --- | ---: | ---: |
| Predict the owner | 3/32 | 19/32 |
| Predict the object | 15/32 | 18/32 |
| All individual predictions | 18/64 | 37/64 |
| Both versions correct | 5/32 | 16/32 |

The model solved both versions of five of eight chains of transfers, but only two of eight pairs involving two objects. On controls where the correct answer stayed fixed, the top choice changed once in eight pairs and was correct in both versions of three. These hand-written tests measure a narrow skill. Some prompts also allow other reasonable continuations.

In offline Chrome 159 with JavaScript disabled, 219 generated tokens matched Python across 51 settings. The maximum absolute error was below 0.000008 across 52,326 first-step probabilities and 22,860 attention weights.

### What does tracking owners cost?

I loaded each file locally on a shared Apple M3 Mac and edited the same prompt in Chrome 159. I used the [Associative memory opening](story/association_ui.py) with the final `Lily` changed to `Mia`. Both models generated 12 tokens at temperature 0.9 and seed 27164. Times start when I pressed Tab and show the median of three runs per model.

| Model | Uncompressed HTML | First token | All 12 tokens |
| --- | ---: | ---: | ---: |
| Associative memory | 11.78 MB | 2.17 s | 3.78 s |
| Object memory | 12.24 MB | 2.46 s | 4.29 s |

The new layer added 0.46 MB and about half a second to this continuation. The default openings yield different lengths, so timing them directly would hide some of that cost.

## Who had the kite?

Download [associations.html](associations.html) and open it in desktop Chrome to try Associative memory. Lily has a blue kite and Mia has a blue ball. Both facts are outside the model’s 32-token attention span when it reaches *Lily went to get her blue …*

1. Choose **1 token** and set **Temperature** to **Off**. With **Associations** on, `kite` leads at **97.2%**. The underline points to the mention 48 tokens back that raised its score.
2. Turn **Associations** off. With the same prompt and attention weights, `ball` leads at **82.1%**. The model remembers both objects but has lost the order of the opening sentences.
3. Turn **Associations** back on, change the last `Lily` to `Mia` and press Tab. The prediction changes to `ball`. For a harder test, keep the ending fixed and swap only `kite` and `ball` at the start. The word counts and the latest 32 tokens stay exactly the same.

### How a stylesheet follows a clue

The new model has **246,505 parameters**. It keeps the 219,123 parameters of [Story memory](#can-css-remember-a-story) fixed. The [additional layer](story/association_css.py) runs before sampling on every prediction, including the generated continuation.

- The query contains up to 12 recent tokens. If a sentence has only one to four words so far, the query can include part of the previous sentence. This gives the model a chance to resolve an ending like *It was a …*
- For each eligible word, CSS looks up its latest mention from 18 to 128 tokens back. It compares the words within five positions on either side with the query, stopping at periods. The gap keeps the query and the older phrase separate. Selecting **32** also limits this search to 32 tokens.
- A 24-unit neural layer combines the transformer output with learned vectors for the query. It controls how strongly matches on each side affect names, colors and other content words. CSS shares those match scores across the vocabulary. A CSS function uses the age of each word to retrieve its score adjustment before softmax. The underline appears when this raises the top candidate’s score. It refers to the first prediction even if sampling chooses a different word.

### Does it remember who owns what?

Each test swaps two earlier facts, then asks about each role in both versions. A clean sweep takes four correct next words from the full vocabulary. Every edit lies outside the latest 32 tokens. These are hand-written diagnostics, so the different sets tell different stories.

| Test | Story memory | Associations | All four right with Associations |
| --- | ---: | ---: | ---: |
| [Four familiar patterns at three distances](compare_memory.py) | 12/48 | 48/48 | 12/12 |
| [Ownership, location, names and colors](compare_associations.py) | 16/160 | 115/160 | 23/40 |
| [Fresh ownership stories](compare_transfer.py) | 10/96 | 34/96 | 3/24 |

The first two sets informed development. A separate agent wrote the last set. I froze the weights before testing it. On those new stories, the model preferred the right object over the other one in both versions of 23 of 48 pairs, up from zero. Other words often scored higher than either object. In two of eight checks involving a third person, swapping the other two people’s objects also changed the top prediction for that person.

The gain on ordinary prose was small. On the same 169,754 held-out TinyStories targets used below, top-1 accuracy moved from **49.777% to 49.789%** and perplexity from 7.9011 to 7.8928. The model got 79 more distant words right (45.979% to 46.316%) and lost 60 correct predictions elsewhere. Across 160 sampled stories, 58 repeated a three-token sequence, down from 64. The opening subject appeared after token 32 in 78 stories, down from 79. These counts say little about plot coherence.

### Chrome verification and cost

Offline Chrome 159 with JavaScript disabled matched the Python reference for all 330 generated tokens across 113 settings. Across 115,938 first-step probabilities and 35,748 attention weights, the maximum absolute difference was below 0.000009. The checks included every combination of the four switchable heads, all four temperatures, both memory lengths and both settings of Associations.

The uncompressed file grew from 10.93 MB to 11.78 MB. These are medians of three runs per page on a shared Apple M3 Mac in fresh offline Chrome contexts. Openings differ, but each produced 12 tokens. The edit used the same 52-token prompt asking about Mia and produced the same 12 tokens on both pages. Times exclude download.

| Page | First token on open | Two sentences on open | First token after edit | Two sentences after edit |
| --- | ---: | ---: | ---: | ---: |
| Story memory | 2.24 s | 3.57 s | 2.08 s | 3.51 s |
| Associative memory | 2.43 s | 4.06 s | 2.20 s | 3.93 s |

## Can CSS remember a story?

Download [memory.html](memory.html) and open it in desktop Chrome to try Story memory. This model has **219,123 parameters**. Its two attention blocks still use 32 tokens. A separate learned memory can use the most recent **128 tokens**, including the generated continuation.

[Watch the 27-second Story memory demo](https://github.com/user-attachments/assets/6a804331-0834-4167-b9aa-629fdb958001). The recording uses real Chrome output with a pointer overlay and shortened pauses between edits.

https://github.com/user-attachments/assets/6a804331-0834-4167-b9aa-629fdb958001

1. Select **1 token**, set **Temperature** to **Off** and leave **Memory** at **128**. The opening mentions Lily’s ball 42 tokens before the prediction. The model gives `ball` **77.4%**.
2. Change the first `ball` to `kite` and press Tab. The highest probability moves to `kite` at **35.8%**.
3. Select **32**. The earlier part fades. With either object, the model now sees exactly the same input and gives the same distribution. Its first choice is `home`.

I chose this example to show the difference. Temperature Off takes the highest score. With sampling enabled the blue text can differ from the first choice. Each word or period counts as one token, including unknown words shown as `?`. The field accepts up to 1,920 characters. Generation stops at the chosen length or 128 new tokens. An ellipsis marks the limit.

### What the browser remembers

- The [blank font](story/wordfont.py) reads two word IDs per measurement. After the first 20 OpenType stylistic sets, it uses 44 character variants. Several shorter glyph substitutions work together to reach the oldest pair in 64 passes.
- CSS [records the most recent position](story/memory_css.py) of each word. Each word has a learned weight for appearing 33–128 tokens back, another for the latest 32 and an extra adjustment for the last four. A gate driven by the second block scales the first two adjustments.
- Each token contributes a learned vector of 24 numbers. CSS keeps a running sum, adding the incoming vector and subtracting the one that leaves the window. It sums signed integer weights before applying their scales. A learned projection mixes the normalized sum into the second block’s output. No story text or continuation is stored in the weights as a lookup result.
- **Reduce repeats** remembers the two tokens preceding a word at its last occurrence in the opening and its last two generated occurrences. After the first prediction, a matching pair costs 3.5 logit points in addition to the existing repeat rule. These sampling controls remember the run separately from the model’s rolling window.

### What improved and what still breaks

The [evaluation](memory_stories.py) uses the same 1,024 held-out passages and 169,754 next-token targets as [Two blocks](#two-blocks-in-a-stylesheet). Each prediction uses the true prefix. The distant subset consists of 23,400 target words last seen 33–128 tokens back. The two Memory rows use identical weights and different history lengths.

| Model | Correct | Top-1 accuracy | Perplexity ↓ | Distant words |
| --- | ---: | ---: | ---: | ---: |
| Two blocks | 81,688 | 48.121% | 8.913 | 35.432% |
| Memory at 32 | 82,853 | 48.808% | 8.628 | 35.115% |
| Memory at 128 | 84,499 | 49.777% | 7.901 | 45.979% |

Expanding the same model’s memory added 2,542 correct predictions on distant words and lost 896 on other targets, for a net gain of 1,646. Comparing against Two blocks also includes additional training and a different architecture.

For a separate [generation test](compare_memory.py), each model continued ten openings with eight seeds at temperatures 0.9 and 1.2. All runs used eight-sentence mode with both controls enabled. Each count is out of 160 stories.

| Model | Opening subject mentioned after 32 generated tokens | Repeated triple | New name | Hit token cap |
| --- | ---: | ---: | ---: | ---: |
| Two blocks | 33 | 88 | 71 | 0 |
| Memory at 32 | 34 | 47 | 44 | 0 |
| Memory at 128 | 79 | 64 | 41 | 1 |

The subject check looks for one preselected noun per prompt. Repetition counts any recurring sequence of three tokens including the opening and periods. The name check shares its list with the sampler. These are diagnostics, and reusing a noun alone says little about the plot. The sampler also changed between versions.

On 24 hand-written prompt pairs that changed a single distant cue, the longer memory favored the corresponding answer over the alternative in both versions of 14 pairs. Both shorter models scored zero. Swapping two characters while keeping the same earlier words exposed a limit. The summary loses word order, and the word adjustments share one distance band beyond 32. None of the 12 two-role tests recovered both associations. The model can remember two people and still confuse who owns what.

### Chrome checks and performance

In Chrome 159, offline with page JavaScript disabled, **254 generated tokens across 57 settings** matched the Python reference. The maximum absolute error was below 0.000008 across 58,482 first-step probabilities and 26,436 attention weights. These checks covered all 16 head combinations, both memory lengths, the oldest input position and edits beyond the window. A separate run matched through the 128-token limit and showed the ellipsis.

The extra memory takes time. These are medians of three runs per page in fresh offline Chrome 159 contexts on a shared Apple M3 Mac. The two pages open on different prompts. The edit uses the same opening about Lily losing her ball and both versions produce the same eight tokens.

| Page | First token on open | Two sentences on open | First token after edit | Two sentences after edit |
| --- | ---: | ---: | ---: | ---: |
| Two blocks | 1.03 s | 1.49 s (8 tokens) | 0.76 s | 1.24 s |
| Story memory | 2.54 s | 4.26 s (12 tokens) | 2.18 s | 3.17 s |

The [CSS memory code](story/memory_css.py) copies a measured integer directly into a registered property before matching its ID. In Chrome 159, a registered integer set to `calc(var(--wide) * var(--slot))` with inputs 1 and 678 can serialize as 678 while failing `@container style(--token:678)`. A direct `var(--slot)` copy matches. The opening edit to `kite` exercises this path.

## Two blocks in a stylesheet

Download [deep.html](deep.html) and open it in desktop Chrome to try Two blocks. Edit the opening and press Tab. Try **1 token** to examine a prediction, then **8 sentences** to let it continue. Generation stops at the selected length or 128 new tokens, whichever comes first. An ellipsis marks the token limit. The text field accepts up to 480 characters, including letters, spaces, commas and periods. The last 32 words and periods reach the model. A question mark stands for an unknown word.

The [two-block transformer](story/depth.py) learns from scratch using the same vocabulary as the earlier story models. It replaces the large suffix tables with two rounds of causal attention and feed-forward computation. Each block uses four attention heads, a 64-channel residual stream, RMS normalization and a 128-unit ReLU layer.

- **Block 1** reads each token and up to eight predecessors. For example, the state for `ball` can carry information from `blue`.
- **Block 2** reads the latest 24 of those states. The earliest state can see another eight tokens back. This gives the final prediction a 32-token span.
- **Attention** shows the weights used for the first prediction. Switch blocks to inspect them. Switch off a head in Block 2 to remove its contribution. Empty positions receive zero attention.
- **Temperature** controls sampling. Higher settings make less likely words easier to draw, which can change the subject or break a sentence. Off chooses the highest remaining score. The first prediction panel always shows the model probabilities before sampling.
- **Reduce repeats** discourages repeated pairs and triples of tokens. **Fewer new names** lowers the odds of introducing another character once one of [38 names](story/depth.py) has appeared. It allows introductions after `friend`, `named` or `called`. Both controls apply after the first draw and remember the run even after tokens leave the attention window.

The [CSS compiler](story/depth_css.py) folds the projections that depend on only one token into the embedding lookup. The blank font still reads pairs of token IDs in 16 passes. CSS processes the opening in order and caches both blocks’ keys and values in inherited custom properties. Each generated word shifts the caches. CSS computes the new queries, attention, hidden layers, vocabulary scores and sampled token in the page. Each state sees only its own token and earlier tokens. The model also learns how much to adjust each word’s score when it appears in the last 32 tokens or the last four. A learned gate uses the second block’s output to scale the 32-token adjustment.

### Does it tell a better story?

Try the opening about Lily losing her blue ball. Two blocks gives `ball` **67.9%**, up from **51.1%** on [Long stories](https://aftertype.parbez.me/long). On a fresh load, choose **1.2** and **8 sentences**. At seed 27164 the model introduces Tim, who thinks he can help Lily find the ball. By the seventh sentence it has switched to two birds.

I tested both models on the same 169,754 positions in 1,024 held-out TinyStories passages. Each prediction used the real preceding tokens. The [evaluation below](#testing-the-extra-context) defines the split and the subset of words last seen 9–32 tokens back.

| Model | Parameters | Correct | Top-1 accuracy | Perplexity ↓ | Older words | Other targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long stories | 2,122,232 | 71,627 | 42.195% | 13.586 | 49.448% | 40.26% |
| Two blocks | 191,940 | 81,688 | 48.121% | 8.913 | 56.504% | 45.89% |

That’s **10,061 more correct predictions** with about one eleventh as many parameters. Training data volume, training schedule, recall and architecture all changed, so this comparison cannot isolate the effect of adding a block.

The [free-running comparison](compare_depth.py) uses ten openings, eight seeds, temperatures 0.9 and 1.2, repeat reduction and an eight-sentence target. Each column counts runs out of 160. Repeated triples include the opening and periods. The new-name check uses the same 38 names as the control. A new character can make sense, and either metric can miss a change of subject.

| Model and sampling controls | Repeated triple | Name absent from opening | Stopped early |
| --- | ---: | ---: | ---: |
| Long stories, 96-token limit | 94 | 66 | 0 |
| Two blocks with the earlier sampler, 96 | 100 | 83 | 4 |
| Two blocks with both new controls, 96 | 88 | 70 | 5 |
| Two blocks with both controls, 128 | 88 | 71 | 0 |

### Browser checks and speed

In offline Chrome 159 with JavaScript disabled, **286 generated tokens across 51 states** matched the [Python reference](deep_stories.py). The maximum absolute difference was below 0.000015 across 52,326 first-step probabilities and 27,456 second-block attention weights. A separate 109-token run also matched through the eighth period.

The 9.65 MB Two blocks page took a median **0.91 s** to show its first token and **1.34 s** to lay out the default eight-token continuation. The earlier Sampling page took **0.34 s** and **0.81 s** for its own 15-token example. These are three local runs per page in fresh Chrome 159 contexts on a shared Apple M3 Mac. They exclude download time. The examples differ in prompt, seed and output length.

## Long stories and the context switch

[Long stories](https://aftertype.parbez.me/long) runs a larger context experiment in one [offline HTML file](long.html). Leave the example in place and change **Context** from **32** to **8**. Watch the first prediction, then switch back. Both settings use the same weights, seed and sampling controls. At 8, CSS replaces the oldest 24 positions with padding at every step. The faded part of your opening stays visible for comparison.

Try `Lily had a blue ball. One day she went to the park and lost her`. With 32 tokens visible, the model assigns **51.1%** to `ball`. At 8 it assigns **2.7%**. Replace the first `ball` with `toy`. The full model now gives `toy` **82.9%**. The eight-token distribution stays identical because the edit is outside its window. I chose this example to show a clear effect. You can verify the probabilities in the [Python reference](long_stories.py) or the page’s first-step CSS properties. The page lists only the top three.

The input accepts up to 480 characters. Each word or period uses one token, including an unknown word shown as `?`. The reader keeps the last 32 tokens. Choose **8 sentences** to generate up to eight new periods or 96 tokens, whichever comes first. An ellipsis marks the token cap. The attention panel shows eight positions at a time across all four heads. Position 32 is the most recent input. A head’s percentages add up across all 32 positions before rounding.

### What changed inside the stylesheet

- The [79,464-byte blank font](story/wordfont.py) uses 16 OpenType stylistic sets. Each one skips a different number of trailing tokens and encodes the next two IDs as a width. The [reader](story/reader.py) waits for each measurement before starting the next one. Its last pass reads positions 1 and 2.
- The model keeps the same 1,023 words and two learned suffix tables as Stories. It adds 96 position biases and 2,046 word-specific coefficients. For each ordinary word the model learns how seeing it anywhere in the window changes its score, plus a second adjustment for seeing it in the last four positions.
- On each [token lookup](story/lookup.py), CSS records the position of the word in an inherited custom property. The [scoring rule](network_css.py) subtracts that position from the current step. A word last seen 32 positions ago no longer counts. Repeated occurrences update the same property. The separate **Reduce repeats** control tracks generated word pairs for the entire run.
- Each new token supplies 20 keys and 20 values. Chrome resolves these into integers once. The next step shifts the saved projections for the other 31 tokens and recomputes attention using the latest query.

### Testing the extra context

The [fine-tuning script](long_stories.py) starts from the [Stories checkpoint](story/model.json), freezes its two suffix tables and samples 3,276,800 training windows with replacement from 5,415,037 eligible positions in the first 32,768 passages. The [additional checkpoint](story/long.json) stores the updated tensors and a checksum of the base model. The compiled page includes everything.

The test uses the first 1,024 passages on the held-out side of the same TinyStories split. It supplies the actual preceding tokens at each step, keeps unknown inputs and skips unknown targets and the first token of each story. Runs of sentence-ending punctuation become a period. **Older words** counts only target words last seen 9 to 32 tokens back. This subset tests reuse of earlier vocabulary. It excludes punctuation and favors models that can see those words.

| Model on the same 169,754 targets | Correct | Top-1 accuracy | Perplexity ↓ | Accuracy on 35,714 older words |
| --- | ---: | ---: | ---: | ---: |
| 32 tokens | 71,627 | 42.195% | 13.586 | 49.448% |
| Same model with only 8 visible | 67,375 | 39.690% | 17.023 | 35.619% |
| 32 tokens with both word-presence adjustments disabled | 68,558 | 40.387% | 15.994 | 37.915% |
| Original 8-token Stories checkpoint | 65,546 | 38.612% | 21.958 | 33.485% |

Showing the same model 32 tokens instead of eight added 4,252 correct predictions overall. It gained 4,939 on older words and lost 687 on everything else (40.26% versus 40.77%). Only the first two rows isolate context length. The original Stories checkpoint also differs in training data and learned weights. Its score below uses a different test set. These results measure next-token accuracy. Longer continuations can still repeat, drift or lose track of characters.

In an offline Chrome 159 run with page JavaScript disabled, all **441 generated tokens across 76 states** matched Python. The test covered all 16 combinations of attention heads, both context lengths, all four groups of attention positions, edits, three shuffles and the 96-token cutoff. Maximum absolute error was under 0.000005 across 77,976 first-step probabilities and 56,448 attention weights. The 9.98 MB page took a median **1.22 s** to show its first token and **1.72 s** to lay out its 12-token default continuation across three local Chrome 159 runs on a shared Apple M3 Mac. The earlier eight-token homepage took 0.96 s and 1.49 s for its own 15-token example in the same session. Each run used a fresh browser context with networking and JavaScript disabled. The prompts and output lengths differ, and these times exclude download. Choose **1 token** to keep comparisons quick.

## Eight-token sampling

Download [sampling.html](sampling.html) and open it in desktop Chrome to try the 2,120,090-parameter sampling model. With the opening `Once upon a time there was a little`, select **Four sentences**. The default seed of 12 gives this continuation.

> Once upon a time there was a little dog named Max. Max liked to play with the toys all day long. One day Max found a big box. He was very excited and wanted to play too.

Click **Shuffle** to try another continuation of the same prompt. Or type a new opening, then click **Continue** or press Tab. The dark text shows what the model read. Blue words are generated. Predictions can take several seconds, especially for longer runs.

- **Temperature** changes how much weight the model gives alternatives. Try 0.6, 0.9 or 1.2. Off always takes the highest remaining score.
- **Reduce repeats** lowers the score of a word that last followed the same token. Try `The sun` with temperature off, then toggle the checkbox. This breaks a loop in the second sentence.
- **First prediction** shows the three highest model probabilities before sampling. Pick a rank to force that first choice across runs. **Auto** lets CSS choose freely, including words outside the top three.
- **Length** controls when generation stops. Choose a single token or up to one, two or four new periods. An ellipsis means the run hit its 48-token limit. The network learned from pairs of sentences, so four-sentence stories can lose the thread.

The input accepts up to 120 characters using A–Z, spaces, commas and periods. Only the last eight tokens reach the network. Commas and spaces separate words. Each period is a token. Words outside the **1,023-word vocabulary** share one learned unknown token, shown as `?`. Your original text stays in the editable field.

### Sampling inside CSS

[Shuffle](story/sampling.css) combines a CSS `random()` value with a clock that runs briefly on each activation. Once the clock pauses, the displayed seed stays fixed. Seeds can repeat, and different seeds sometimes produce the same text. The opening example uses a fixed seed so you can reproduce it on a fresh load.

At each step the [sampler](story/sampling.py) advances the seed with `mod(state * 251, 65521)` and divides the result by 65,521 to get a number between zero and one. CSS drops candidates whose probability is at most 10% of the leading candidate’s probability. It scales the remaining scores by temperature and accumulates their weights in blocks of 32. The draw selects the first token whose cumulative weight exceeds its share of the total.

For repeat control, a container style query remembers the preceding token each time a word is generated. If that same token comes up again, the word gets a 2.5-point logit penalty before sampling. Periods are exempt. This memory lasts for the run, even after those words leave the eight-token attention window.

In a [paired Python comparison](compare_sampling.py), 55 of 160 runs contained a repeated three-token sequence with repeat control off, versus 9 with it on. The comparison used the same ten prompts and sixteen seeds, temperature 0.9 and four-sentence mode. The count includes the prompt and periods. This small comparison measures repetition only.

### How one field supplies eight tokens

1. The [78,192-byte Story Meter font](story/wordfont.py) turns each recognized word into a blank ligature. If a word breaks into multiple fragments, the font collapses them to a single unknown token. For example, `catcat` counts as one unknown word.
2. Four OpenType stylistic sets (`ss01` through `ss04`) each measure a different pair, starting at the end. Each pair contributes a width encoding `older_id × 1026 + newer_id`. A zero means padding. The digit zero supplies a matching `1ch` ruler so the width and ruler scale together under zoom.
3. On blur, [CSS](build_stories.py) switches sets in order. Each transition starts the next pass. CSS splits the measurement into two IDs immediately because a seven-digit intermediate value can lose precision when reused in Chrome. Long transition delays hold the other six slots steady. Refocusing cancels pending passes and clears the slots.
4. Once all eight IDs are ready the field returns to its normal font and the model runs. Two tables of 20,480 frequent contexts plus one fallback each supply **1,966,176** of the parameters. Their learned 48-value vectors feed the hidden layer. CSS scores all 1,026 IDs for the first prediction, excludes padding and unknown from selection and can emit 1,023 words or a period. Each nested prediction shifts the window and recomputes attention.

### Story model results

The [trainer](stories.py) uses the first 128 MiB of the [TinyStories V2 GPT-4 training file](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). It splits at a story boundary near 90%, then builds the vocabulary and context tables on the training side. It keeps adjacent pairs of period-terminated sentences with 4–12 words each, normalizes case and commas, filters to the vocabulary and removes duplicate pairs. This produced 338,561 training pairs and 5,613,102 prediction targets. During training, 3% of word positions in the input are randomly masked as unknown.

Evaluation uses 5,000 distinct held-out pairs after excluding training pairs. Individual sentences can appear in both splits. With the opening word supplied, every prediction uses the actual preceding tokens. The 83,730 targets include 10,000 periods.

| Predictor | Correct next tokens | Accuracy |
| --- | ---: | ---: |
| Most frequent continuation of the previous token | 25,520 | 30.48% |
| Quantized story model | 40,209 | 48.02% |

Perplexity was 9.750. This measures next-token prediction on filtered text. Coherence over two generated sentences is a separate challenge. The sentence model below uses a different vocabulary and evaluation set.

### Faster generation in CSS

The eight-token sampler is **9.62 MB** uncompressed, down from **18.51 MB** with the same checkpoint. The compiler changed how Chrome finds weights and how much work it does for each prediction.

- **Context lookup.** The [compiler](story/lookup.py) groups the 40,960 learned rows into 1,151 buckets per table. CSS uses the remainder of a context ID to select a bucket and checks the quotient with a custom `@function`. A missing key gets the learned fallback. This reduces the table lookup to 2,302 container rules. Each 48-bit integer carries six signed weights. CSS keeps the literal unregistered until it extracts the bytes.
- **Attention.** After a prediction, seven tokens stay in the window. CSS passes their keys and values to the next step and looks up only the incoming token. It recomputes attention using the new query and the position biases for the shifted window.
- **Score bounds.** The first prediction computes every probability. Later steps score the first 128 eligible IDs, then [bound the remaining scores](story/sampling.py). ReLU outputs are nonnegative, so their sum times the largest positive output weight bounds a candidate’s hidden contribution. If even that upper bound plus the direct score falls below the sampling cutoff, CSS skips the 48-term dot product. Whole groups of 32 ineligible IDs can skip the sampling math too.

The table compares the [previous homepage](https://github.com/imranbarbhuiya/aftertype/blob/2ad6a269b7ede1123b231b81364753e787480e43/index.html) with this version on a shared Apple M3 Mac. Each cell shows the median and full range of three runs in Chrome 159, in milliseconds. Both files ran locally in fresh browser contexts with JavaScript and networking disabled. Each run started with the default opening and seed 12. Timings end when the expected tokens are present in layout and exclude download time.

| Action | Previous (ms) | Optimized (ms) |
| --- | ---: | ---: |
| Open to first token | 688 (672–750) | 351 (342–439) |
| Open to two sentences, 15 tokens | 2,154 (2,058–2,223) | 907 (860–1,056) |
| Extend to four sentences, 33 tokens total | 2,812 (2,722–3,099) | 1,271 (1,233–1,302) |
| Switch back to Next token | 25 (11–132) | 7 (6–44) |

When this sampler was the homepage, its compressed HTML response in Chrome was **3.05 MB**. Across three fresh visits per build, the median time from navigation to the default two-sentence result fell from **8.85 seconds** (7.12–9.18) to **3.13 seconds** (2.76–3.49). Those times include the network and will vary with connection speed and device load.

In a separate local Chrome 159 run with page scripts and networking disabled, all **302 decisions in 62 states** matched the [Python reference](stories.py). The run covered all 16 attention-head combinations, four-sentence generation, forced ranks, all temperatures, repeat control and four shuffles. Maximum absolute error was below 0.000004 across 63,612 first-step probabilities and 9,664 attention weights. A separate Chrome check matched all 40,960 learned table rows and both fallbacks against the checkpoint.

The demo can still use substantial browser memory. Try **Next token** for a cheaper preview.

**Hosting note.** The homepage, training demos, [Lite](https://aftertype.parbez.me/lite) and [Long stories](https://aftertype.parbez.me/long) allow HTTP compression. On Cloudflare, a configuration rule disables Real User Monitoring for the exact hostname `aftertype.parbez.me` so the edge does not inject an analytics script. If you host a copy with automatic analytics, disable injection for your hostname or keep `no-transform` on these pages too. See [the response headers](_headers) for the pages that still use `no-transform`.

### Two-sentence version

The downloadable [two-sentence version](stories.html) uses the same checkpoint and chooses the highest score after the first prediction. It stops after two new periods or 26 tokens. Try `Lily found a` to get “Lily found a big box. She wanted to see what was inside.” This complete pair is absent from the training and evaluation sets.

In the original Chrome 159 offline run with page scripts disabled, all 235 decisions across 51 states matched the Python reference. Maximum absolute error was below 0.000006 across 52,326 first-step probabilities and 7,520 attention weights. The checks included 10 CSS zoom settings from 50% to 500%, a 390px viewport, unfamiliar words and a mid-read edit. A separate stress test passed 35 interrupted reads. Other engines and zoom settings may behave differently.

The two-sentence file is 18.05 MB uncompressed. On a shared Apple M3 Mac, the median Chrome style recalculation time across 12 prompt changes in **Next token** mode was 95.5 ms. The median for changing the next-word rank three times on the default two-sentence example was 1.82 seconds. These timings exclude load, layout, painting and time spent waiting between font measurements.

## Earlier attempts

Visit [Attempts](https://aftertype.parbez.me/attempts) to trace how Aftertype went from completing one word to training a model in the browser.

- **Writing** · Start with the [first prototype](https://aftertype.parbez.me/first), then try [word completion](https://aftertype.parbez.me/words), [one sentence](https://aftertype.parbez.me/sentences) and [long stories](https://aftertype.parbez.me/long).
- **Training** · [Learn a rule from names](https://aftertype.parbez.me/train), [train a character GPT on one line](https://aftertype.parbez.me/char) or [teach one pair at a time](https://aftertype.parbez.me/online).

The first prototype has 12,043 parameters and retains the original font metrics. Try 100% zoom or use the on-screen keys if it misreads your input.

### Download the other experiments

Each link opens a standalone HTML file in this repository. Download the raw file and open it in desktop Chrome. The [build instructions](#build-and-verify) cover these versions too.

- **Input and generation** · [Tap-only keyboard](tap.html), [two sentences](stories.html), [sampling](sampling.html) and [two blocks](deep.html)
- **Story memory** · [128-token context](memory.html), [associations](associations.html), [object ownership](objects.html) and [mixture of experts](experts.html)
- **Story reasoning** · [Roles](roles.html) and [events](events.html)

## Generate a sentence

The sentence model has **1,097,696 parameters** and predicts whole words. Open [Sentences](https://aftertype.parbez.me/sentences) in desktop Chrome or download [sentences.html](sentences.html). Choose **A big**. The three most likely next words are `bird` (41.0%), `dog` (30.0%) and `cat` (4.3%). Choose **cat** and watch the rest of the sentence change.

> A big cat named Tom lived in a small house.

That exact sentence is absent from the normalized training and evaluation sets. The browser generates it one token at a time. Switch off **Finish sentence** to see just the next prediction. The rank you choose stays active across prompts until you change it or press Reset.

**Type your own** accepts one or two words from the 255-word vocabulary, separated by one space. Try `the sky` or `she saw`. The model learns when to predict a period. An ellipsis means it ran out of steps. It can repeat itself, invent odd scenes or stop mid-thought. Its vocabulary and eight-word context are suited to short story sentences.

### From two typed words to a sentence

1. [Word Meter](sentence/wordfont.py) encodes each known word as a blank OpenType ligature. A space before the second word changes its advance. The measured width represents `first_id + 257 × second_id`. HTML validates the vocabulary before CSS decodes the measurement.
2. Two sparse tables hold 1,048,704 of the model’s parameters. Each table contains 8,192 frequent two- or three-word contexts plus a learned fallback. Container style queries select just two 64-value vectors per prediction. They modify a neural hidden layer. The tables contain no output strings.
3. The [shared CSS compiler](network_css.py) emits the attention and readout math. CSS scores 255 words and a period. At the first step it finds the top three choices by masking each winner in turn. The selected word becomes part of the next step’s context. Later steps always take the highest score, up to 12 predictions including the period.

The attention display shows the first prediction. Each head distributes its attention over eight positions. The **Padding** column sums the positions before the supplied words. Uncheck a head to remove its contribution.

### Sentence model results

The trainer takes the first 128 MiB of the synthetic [TinyStories V2 GPT-4 training file](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) and splits at a story boundary near 90%. It selects the vocabulary on the training side. It keeps period-terminated sentences of 5–12 words that fit the vocabulary, lowercases them, removes commas and drops duplicates. This gave 114,134 distinct training sentences and 924,169 next-token examples. Evaluation uses 5,000 distinct sentences from the remaining stories after excluding training matches.

Given the first word, each prediction uses the actual preceding words. The 41,444 targets include 5,000 periods. Accuracy measures the next token within this vocabulary. It does not measure how often the model generates a grammatical sentence.

| Predictor | Correct next tokens | Accuracy |
| --- | ---: | ---: |
| Most frequent continuation of the previous word | 12,343 | 29.78% |
| Quantized sentence model | 19,682 | 47.49% |

In Chrome 159, offline with page scripts disabled, all 1,411 decisions in 184 valid input states matched the NumPy reference. The other ten cases covered empty or invalid input. Maximum absolute error was below 0.000005 across 47,104 first-step probabilities and 45,152 attention values. The standalone page is 7.84 MB uncompressed.

Generating several words takes time. On a shared Apple M3 Mac in that run, Chrome’s median style recalculation time was 320 ms across 19 changes of next-word rank and 427 ms across 66 typed-field replacements. These timings exclude loading, layout and painting. Turn off **Finish sentence** for a single step.

## Complete a word

The 291,995-parameter word model predicts one letter at a time from the last eight characters.

In this [23-second demo](https://github.com/user-attachments/assets/4ffdcacc-07e6-483e-9560-e767b6e0fb34), `comp` becomes `complete`. Watch what happens to `sty` when you switch off one attention head. The edit uses browser captures with a cursor overlay and condensed timing.

https://github.com/user-attachments/assets/4ffdcacc-07e6-483e-9560-e767b6e0fb34

- [Type or tap](https://aftertype.parbez.me/words) · [words.html](words.html) accepts two groups of four typed letters. Type `comp`, press Tab, and type `ut`. The blue suggestion changes from `lete` to `er`. Click either field to edit it.
- The downloadable [tap-only version](tap.html) accepts up to eight on-screen keystrokes and has no embedded font. Tap `tran` to get `transformation`.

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

## Word model results

Both versions of the word completer trained on the same 24,000 words. Each was scored on the same 1,000 held-out words, counting all 7,813 positions including word endings. Accuracy measures one next-token choice at a time.

| Predictor | Correct | Accuracy |
| --- | ---: | ---: |
| Most frequent token | 1,000 | 12.80% |
| Most frequent continuation of the previous letter | 1,593 | 20.39% |
| Original 12,043-parameter model | 2,577 | 32.98% |
| Quantized 291,995-parameter model | 3,009 | 38.51% |

The two models differ in context length (four vs. eight letters), sampling weights, dropout and training schedule, so the comparison does not isolate the effect of model size. Before quantization the new model scored 3,020/7,813 (38.65%). Quantization cost 11 correct predictions.

### What does a prediction cost?

We measured the change in Chrome’s `RecalcStyleDuration` when replacing the entire first input with a prefix. The figures cover style recalculation only. They exclude page load, layout, paint and automation overhead. This was one run in Chrome 159 on a shared Apple M3 Mac with page scripts disabled. The original model ran from the local HTML file and the 291,995-parameter model ran from the live word demo.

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

This is a word completer. It can invent spellings and has no sentence context. The typing path depends on Chromium’s font metrics and CSS support. We tested 17 prefixes at 14 CSS zoom levels from 50% to 500% in Chromium 152. If a browser changes the typed prefix, try the on-screen keyboard or download the [font-free edition](tap.html).

## Build and verify

Python is only used for training, compilation and reference checks. Run these commands from the repository root with uv installed. The supplied checkpoints are sufficient to build the model demos. The [archive](attempts.html) and [original prototype](first.html) are static files.

### Continual learning

```sh
uv run --python 3.13 build_continual.py
uv run --python 3.13 build_continual.py --webkit
uv run --python 3.13 test_continual.py
uv run --python 3.13 compare_continual.py
node verify_continual.cjs
node verify_webkit_stories.cjs
```

The [browser test](verify_continual.cjs) needs Chrome and Playwright. It checks the weights handed from one lesson to the next, automatic and custom prompts, practice on and off, rollover after a fourth line, resize and reset. It also forces preset mode and runs the standalone WebKit trainer in Chrome. These tests cover both CSS implementations. The [Stories input test](verify_webkit_stories.cjs) exercises presets, six-word input, validation and the 128-token limit by enabling the WebKit CSS branch in Chrome. Testing in Safari separately is still necessary. The test driver reads computed styles from outside the page with page scripts and networking disabled.

### Online learning

```sh
uv run --python 3.13 build_online.py
uv run --python 3.13 test_online.py
node verify_online.cjs
```

The browser test needs Chrome and Playwright. Set `PLAYWRIGHT_PATH` to the installed package if necessary. It also checks that reading leaves the weights untouched, a thirteenth name is refused and Reset restores the initial state.

### Character GPT

To reproduce the checks, use Python through uv, plus Chrome and an existing Playwright installation for the [browser test](verify_char_gpt.cjs). Set `PLAYWRIGHT_PATH` to the absolute path of the Playwright package if needed.

```sh
uv run --python 3.13 build_char_gpt.py
uv run --python 3.13 test_char_gpt.py
node verify_char_gpt.cjs char.html
```

### In-browser training on names

```sh
uv run --python 3.13 build_learning.py
uv run --python 3.13 test_learning.py
node verify_learning.cjs
```

The build writes `train.html`. The unit tests check all 376 derivatives by finite differences, including on custom labels. The optional browser verifier needs Chrome and Playwright. Set `PLAYWRIGHT_PATH` to the absolute path of an existing Playwright installation if it is outside `~/.local/share/playwright/node_modules/playwright`. The script drives Chrome from outside the page and compares its computed CSS properties against [the reference](learn/check.py). No test code is shipped in the page.

### Spatial memory

```sh
uv run --python 3.13 build_stories.py --spatial
uv run --python 3.13 test_spatial.py
uv run --python 3.13 compare_spatial.py
uv run --python 3.13 compare_routes.py
uv run --python 3.13 compare_updates.py --model spatial
uv run --python 3.13 compare_returns.py --model spatial
uv run --python 3.13 compare_stack.py --model spatial
uv run --python 3.13 memory_stories.py --spatial --evaluate
uv run --python 3.13 verify_stories.py --spatial
```

Open `check-spatial.html` in Chrome to compare CSS against the [Python reference](spatial_stories.py). Each step checks the reader decision, predicted location and the full path as well as the previous readers. To try a prompt, run `uv run --python 3.13 memory_stories.py --spatial --temperature 0.6 "Your opening"`. To retrain just this reader, run `uv run --python 3.13 train_spatial.py` and rebuild.

### Story events

```sh
uv run --python 3.13 build_stories.py --events
uv run --python 3.13 test_events.py
uv run --python 3.13 compare_events.py
uv run --python 3.13 compare_returns.py
uv run --python 3.13 compare_stack.py
uv run --python 3.13 compare_updates.py --model events
uv run --python 3.13 compare_roles.py --model events
uv run --python 3.13 memory_stories.py --events --evaluate
uv run --python 3.13 compare_memory.py --model events --stories
uv run --python 3.13 verify_stories.py --events
```

Open `check-events.html` in Chrome. It compares the archived Events page with [Python](event_stories.py), including the reader’s decision, answer and four history positions at each step. To replay an opening, use `uv run --python 3.13 memory_stories.py --events --temperature 0.6 "Your opening"`. To retrain the reader, run `uv run --python 3.13 train_events.py` and rebuild the page.

### Story roles

```sh
uv run --python 3.13 build_stories.py --roles
uv run --python 3.13 test_roles.py
uv run --python 3.13 compare_roles.py
uv run --python 3.13 compare_updates.py --model roles
uv run --python 3.13 compare_reasoning.py
uv run --python 3.13 memory_stories.py --roles --evaluate
uv run --python 3.13 compare_memory.py --model roles --stories
uv run --python 3.13 verify_stories.py --roles
```

Open `check-roles.html` in Chrome to check the archived Story roles page against Python. To replay an opening, use `uv run --python 3.13 memory_stories.py --roles --temperature 0.6 "Your opening"`. To retrain only the reader, run `uv run --python 3.13 train_roles.py` and rebuild the page.

### Mixture of experts

```sh
uv run --python 3.13 build_stories.py --experts
uv run --python 3.13 build_lite.py
uv run --python 3.13 memory_stories.py --experts --evaluate --ablate
uv run --python 3.13 compare_reasoning.py
uv run --python 3.13 compare_updates.py --model experts
uv run --python 3.13 compare_memory.py --model experts --stories
uv run --python 3.13 test_experts.py
uv run --python 3.13 verify_stories.py --experts
```

Open `check-experts.html` in Chrome. Each check covers the selected expert, the generated token and all three attention passes. To predict from another opening, run `uv run --python 3.13 memory_stories.py --experts "Your opening"`. Use `--objects` in place of `--experts` to skip the two new branches.

To retrain on Apple silicon, run `uv run --python 3.13 train_experts.py`, then rebuild. The [checkpoint](story/experts.json) holds the extra tensors and identifies its frozen base by hash. The trainer and evaluator accept `--corpus` for the same pinned TinyStories sample.

### Object memory

```sh
uv run --python 3.13 build_stories.py --objects
uv run --python 3.13 memory_stories.py --objects --evaluate
uv run --python 3.13 compare_updates.py
uv run --python 3.13 compare_memory.py --model objects --stories
uv run --python 3.13 test_objects.py
uv run --python 3.13 verify_stories.py --objects
```

Open `check-objects.html` in Chrome. To replay a prompt, use `uv run --python 3.13 memory_stories.py --objects "Your opening"`. Replace `--objects` with `--associations` to disable the new layer.

Run `uv run --python 3.13 train_objects.py` to retrain only the [new filters](story/objects.json), then rebuild. The [NumPy trainer](train_objects.py) learns when to write from 305,042 labeled windows in [32,768 randomized stories](story/handoffs.py). The reader trains against the frozen base model’s next-token probabilities on those stories and 341,737 positions from 2,048 TinyStories training passages. It skips positions where there is no matching memory to read. The trainer and evaluator accept `--corpus` for a local copy of the pinned sample.

### Associative memory

```sh
uv run --python 3.13 build_stories.py --associations
uv run --python 3.13 memory_stories.py --associations --evaluate
uv run --python 3.13 compare_memory.py --model associations --stories
uv run --python 3.13 compare_associations.py
uv run --python 3.13 compare_transfer.py
uv run --python 3.13 test_associations.py
uv run --python 3.13 verify_stories.py --associations
```

Open `check-associations.html` in Chrome for the CSS checks. To inspect another prompt, run `uv run --python 3.13 memory_stories.py --associations "Your opening"`. Omit `--associations` to use the previous model. Add `--short` for 32 tokens.

To retrain only this layer, run `uv run --python 3.13 train_associations.py`, then rebuild. The [NumPy trainer](train_associations.py) reads 685,736 target positions from 4,096 passages on the training side of the pinned TinyStories sample and [generates](story/facts.py) 49,152 randomized questions and 16,384 follow-up positions. It skips positions where no scores can change. Synthetic positions have 0.22 times the weight of story positions. The [checkpoint](story/associations.json) records the SHA-256 of the base weights it requires.

### Story memory

```sh
uv run --python 3.13 build_stories.py --memory
uv run --python 3.13 memory_stories.py --evaluate
uv run --python 3.13 compare_memory.py --stories
uv run --python 3.13 test_memory.py
uv run --python 3.13 verify_stories.py --memory
```

Open `check-memory.html` in Chrome for the reader, first distribution, both attention maps and generated IDs. Use `memory_stories.py --short` with a prompt to try the 32-token setting. The [trainer](train_memory.py) starts from the Two blocks checkpoint. On Apple silicon, `uv run --python 3.13 train_memory.py` fine-tunes the full network for 8,000 steps using 12 chunks of 193 tokens per step from the training side of the pinned corpus. Both attention and memory reset at story boundaries. Training uses MLX. Compilation and reference inference work without it.

### Two blocks

```sh
uv run --python 3.13 build_stories.py --deep
uv run --python 3.13 deep_stories.py --seed 27164 --temperature 1.2 --sentences 8 "Lily had a blue ball. One day she went to the park and lost her"
uv run --python 3.13 deep_stories.py --evaluate
uv run --python 3.13 compare_depth.py
uv run --python 3.13 compare_depth.py --model deep --original-sampler
uv run --python 3.13 compare_depth.py --model deep --full-length
uv run --python 3.13 test_depth.py
uv run --python 3.13 verify_stories.py --deep
```

Open `check-deep.html` in Chrome to check the decoded inputs, first distribution, top three IDs, generated tokens and both attention maps. The [NumPy reference](deep_stories.py) uses the same quantized checkpoint as CSS. Its defaults are seed 27164, temperature 0.9 and both controls enabled. Use `--no-reduce` or `--allow-names` to switch them off independently. The comparison script uses a shared 96-token limit by default. Use `--full-length` to reproduce the Two blocks limit.

Only retraining needs Apple silicon and MLX. Run `uv run --python 3.13 train_depth.py` to replace [story/deep.json](story/deep.json), then rebuild. The [trainer](train_depth.py) uses the vocabulary from Stories and the training side of the same pinned 128 MiB sample. Each of 16,000 steps samples 48 chunks of 65 tokens with replacement. Each chunk gives up to 64 predictions. The loss skips unknown targets and story boundaries. The trainer and evaluator accept `--corpus` for a local copy.

### Eight-token sampler and earlier stories

```sh
uv run --python 3.13 build_stories.py
uv run --python 3.13 stories.py --temperature 0.9 --seed 12 --reduce-repeats --sentences 4 "Once upon a time there was a little"
uv run --python 3.13 compare_sampling.py
uv run --python 3.13 test_stories.py
uv run --python 3.13 verify_stories.py --sample
uv run --python 3.13 verify_stories.py
```

The build writes `index.html`, `events.html`, `roles.html`, `experts.html`, `objects.html`, `associations.html`, `memory.html`, `deep.html`, `sampling.html`, `stories.html` and `long.html`. To replay a run, use the seed shown on the page and the same prompt, temperature, length and repeat setting. Add `--rank 1`, `--rank 2` or `--rank 3` for a forced first choice. The CLI assumes all heads are active and prints vocabulary words in lowercase.

Open `check-sampling.html` in Chrome for 62 green checks of the eight-token sampler, or `check-stories.html` for 60 checks of the earlier two-sentence version. They cover all eight decoded IDs, the first-step distribution, the top three choices and each step’s winner and attention values.

Run `uv run --python 3.13 stories.py --evaluate` to reproduce the held-out results. To retrain, run `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 stories.py --train`, then rebuild the page. Training replaces [story/model.json](story/model.json). Both commands verify the sample checksum and accept `--corpus /path/to/TinyStoriesV2-GPT4-train.txt` to use a local copy.

### Long stories

```sh
uv run --python 3.13 build_stories.py --long
uv run --python 3.13 long_stories.py --window 32 --sentences 8 "Lily had a blue ball. One day she went to the park and lost her"
uv run --python 3.13 long_stories.py --window 8 "Lily had a blue ball. One day she went to the park and lost her"
uv run --python 3.13 test_long_stories.py
uv run --python 3.13 verify_stories.py --long
uv run --python 3.13 long_stories.py --evaluate
```

The long-context CLI defaults to temperature 0.9, seed 12 and repeat control on. Open `check-long.html` in Chrome for 49 green checks that compare the compiled reader and model with Python. Each case checks all 32 input IDs, the first 1,026 probabilities, the top three choices and every generated ID and attention weight.

To fine-tune again, run `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 long_stories.py --train`. This replaces `story/long.json`. Evaluation and training both accept `--corpus` as above. If you replace the base Stories checkpoint, rerun this step before building the long model. The build checks that the two checkpoints match.

### Sentence model

```sh
uv run --python 3.13 build_sentences.py
uv run --python 3.13 sentences.py "the sun" "one day"
uv run --python 3.13 sentences.py --rank 3 "a big"
uv run --python 3.13 test_sentences.py
uv run --python 3.13 verify_sentences.py
```

Open `check-sentences.html` in Chrome. It checks 52 predictions across six examples, including a generation that reaches the step limit. CSS compares every decision and attention value with Python and checks the full first-step distribution and top three IDs.

To reproduce the held-out evaluation, run `uv run --python 3.13 sentences.py --evaluate`. To retrain, use `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 sentences.py --train`. Training replaces [sentence/model.json](sentence/model.json). Rebuild the page afterward. Both commands download and verify the sample unless you pass `--corpus /path/to/TinyStoriesV2-GPT4-train.txt`.

### Word model

```sh
uv run --python 3.13 build.py
uv run --python 3.13 reference.py sty comput tran
uv run --python 3.13 test_model.py
uv run --python 3.13 verify.py
```

Open the generated `check.html` in Chrome. Its 17 model cases compare the shipped stylesheet with Python for the winning token, all 27 probabilities and all 32 attention values. A separate check measures `san` and `zzzz` in real input fields at 91.1% CSS zoom. CSS itself displays Pass or Fail.

For a one-step build in another directory, run `uv run --python 3.13 build.py --steps 1 --out-dir one-step`. The compiler targets this checkpoint format and architecture.

### Word model training

The trainer takes the first 25,000 alphabetic entries of at least three letters from [Peter Norvig’s word frequency list](https://www.norvig.com/ngrams/), shuffles with a fixed seed and holds out the last 1,000 words. Training windows are sampled in proportion to frequency raised to 0.30. Training and held-out evaluation download the data if `count_1w.txt` is absent and verify its checksum.

Training overwrites `weights.json`. Rebuild after training to update both demos.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --python 3.13 train.py
uv run --python 3.13 reference.py
uv run --python 3.13 build.py
```
