# captcha-solver

Local, synthetic-trained captcha readers. `solve.py` auto-routes by image size
(and, where two share one, by content) and runs on CPU with the included weights.

> Ships code, the synthetic data generators, and pretrained weights — no captcha
> images. Every *model* here is trained on synthetic data only. The model-free
> readers are the exception worth naming. kaveri, udyam, ngt, hrmut and mhigr
> ship a library of individual glyph bitmaps extracted from real captchas, since
> a template cover is only as good as the templates. gujhc and madhc ship font
> renders refined on real train images, and karhc ships GD's own font 5 bitmaps. Use only against services
> you are authorized to automate. Endpoint URLs are placeholders; set
> `SECURIMAGE_URL` to your own. MIT licensed.

| type | size | style | model | held-out real accuracy |
|---|---|---|---|---|
| numeric | 120×40 | 6 digits, thin `#ccc` lines | threshold + segment + per-digit CNN | 100% (48/48 digits) |
| securimage | 215×80 | 6 lowercase-alnum, wavy warp | CRNN+CTC, faithful renderer, length-6 beam | 98.8% exact (81/82) |
| gst | 182×50 | 6 digits, hatch grid + fisheye | CRNN+CTC on RGB, SimpleCaptcha port | 99.0% exact (97/98), 99.83% digits |
| mca | 200×80 | 6 mixed-case alnum, line noise (MCA's format **before Nov 2026**) | exact ink mask → CRNN+CTC + real fine-tune | 75.0% exact single-shot, ~97% within 3 fetches |
| mca2 | 200×80 | 6 of 2-9 + A-Z without `0 1 5 8 I O`, coloured blurred glyphs at random heights, wavy lines over text (MCA's format **since Nov 2026**) | darkness map → 6 fixed slot windows → one shared CNN (synthetic + real) | **59/60 exact (359/360 chars)** held-out; 55/60 above gate, all correct; 6/6 live |
| epfo | 150×50 | 5 alnum, gradient background | background subtraction → sprite-exact synth → CRNN+CTC | **100% exact (44/44)** |
| kaveri | 200×60 | 6 uppercase-alnum, lines under text | exact ink mask → sprite cover, **no model** | **210/210 exact and unique** |
| udyam | 225×80 | 6 uppercase-alnum, lines over text | luminance ink mask → template cover, **no model** | **36/36 exact**, margin > 0 on 2520/2520 glyphs |
| itat | 150×42 | 6 mixed-case alnum, blue lines over text (ITAT's format **before Oct 2026**) | darkness projection → CRNN+CTC, case-insensitive + augmented real fine-tune | 36.7% exact / 85.0% char (11/30), ~84% within 4 fetches |
| itat2 | 150×38 | 6 of 1-9 + A-Z without `O`, per-glyph face/tilt, dense blue lines (ITAT's format **since Oct 2026**) | darkness projection → CRNN+CTC, 11-face synthetic pretrain + real fine-tune | **90.0% exact (27/30), 97.2% char**; 10/10 within 3 fetches |
| ngt | 120×40 | 6 lowercase-alnum, pastel speckle under text | exact black mask → fixed-grid glyph lookup, **no model** | **40/40 exact** held-out, 239/239 exact cover |
| bharatkosh | 150×40 | 6 mixed-case alnum, per-glyph face/size/rotation, two fixed bars | blinded bar rows → CRNN+CTC, **vote across `New=0` re-renders**, label-free fine-tune | **83.3% exact (20/24), 97.2% char** voted over 5 renders; 87.5% case-folded; 82.5% from one render |
| hrmut | 60×20 | 6 white mixed-case alnum on green (Haryana Jamabandi: mutation page and DSNakal `/DSNakal/Captcha`) | fixed-font glyph cover, **no model** | **30/30 exact** original test, **33/33 exact** DSNakal test, every gated read correct; confidence-gated ≤3-image replay **10/10** and **11/11** |
| mhigr | 100×30 | 6 green uppercase-alnum, green speckle | fixed-font glyph cover, **no model** | **100% exact (30/30)**; confidence-gated ≤3-image replay **10/10** |
| gujhc | 200×50 | 5 lowercase-alnum (no `z`), black/blue/red, line over text | green-channel transmittance cover, pens from font outlines, **no model** | **30/30 exact**; 28/30 above gate (all correct); 282/300 harvested above gate |
| madhc | 120×60 | 6 overlapping grey digits | additive −log cover of AHGBold digits, **no model** | **30/30 exact**; 300/300 harvested at fidelity ≥ 0.998 |
| calhc | 120×36 | 6 of `2346789abcdefghjmnpqrtuxyz`, per-glyph font/size/tilt | mews/captcha port → CRNN+CTC, synthetic-only | **30/30 exact**; 299/300 harvested above gate |
| karhc | 100×20 | 6 black digits, faint lavender noise | GD font 5 on a fixed grid → bitmap lookup, **no model** | **30/30 exact**; 92/92 harvested above gate |
| k2 | 200×50 | 5 of `abcdefghkmnprwxy2345678`, black on transparent, one curve | DejaVu Sans 48 transmittance cover, **no model** | 4/4 native captures (labels checked by eye); 40/40 in its source project |
| cersai | 200×45 | 6 green mixed-case alnum | native-height glyph templates, beam over 6 | **40/40 exact held-out** (39 above gate, all correct); 187/200 unlabelled above gate, 24/24 spot-checked |
| aphc | 110×33 | `<a>plus<b>` white on grey; answer is the sum | 14 fixed 16×13 bitmaps, **no model** | **44/44** (40 fresh captures checked by eye) |
| hrrera | 130×40 | 6 mixed-case alnum, NIC PHP GD (HR, J&K, Assam) | whitespace segments → glyph bitmaps | 180/180 server-accepted gold; live 1775/1776 HR |
| pbrera | 100×38 | 6 uppercase hex (Punjab, Chandigarh) | dark-ink threshold → Tesseract vote (**needs tesseract**) | 60/60 server-accepted gold; live 462/596 (77.5%) |
| hprera | 130×35 | 6 mixed-case alnum | Arial cover + Tesseract (**needs tesseract, scipy**) | live 27/30; no images kept |
| mcacdm | 120×38 | 6 red mixed-case alnum on grey (MCA CDM export) | GD font 5 cells at a fixed origin, **no model** | **75/75 exact held-out** at confidence 1.0 |
| cestat | 100×35 | 4 visible (of 6) black serif chars on cyan | Latin Modern Roman Bold cells at fixed pens, **no model** | **60/60 exact held-out** |
| sci | 220×80 | `a ± b` with per-glyph size/tilt; answer is the result | connected pieces → operator by shape, digits by k-NN exemplars, **no model** | 58/60 renders exact, 52/52 accepted correct; **30/30** voted over 2 renders |
| dcourts | 225×85 | 5 case-folded alnum, securimage-wp (warp, lines, noise) | Securimage 4 renderer port → CRNN+CTC + real fine-tune, **vote across re-renders** | 151/160 renders exact (94.4%), 98.9% char; **39/40** voted over 3 renders, **40/40 within 2 guesses** |
| tgrera | 158×48 | 5 of 19 uppercase letters, navy Times Italic on a dot lattice | fixed 25 px slots, joint template cover, **no model** | **78/78 exact held-out** |
| garera | 200×45 | 6 mixed-case alnum, Arial Italic, per-glyph tilt | segment → per-glyph CNN (synthetic + real fine-tune) | **53/53 held-out**; 10/10 accepted live |
| uprera | 150×35 | 5 of 27 uppercase/digits, MSCaptcha green, random fonts | 30 px slots → per-glyph CNN | 34/40 exact (85%), 97% char; 33/34 accepted correct |

```bash
pip install torch numpy pillow       # inference deps (scipy is training-only)
python solve.py path/to/captcha.png  # auto-routes by size
```

**As a package:** `pip install .` gives `import captcha_solver`. It identifies
the captcha from the image, reads it, and can retry by itself: it re-fetches on
low-confidence or ambiguous reads and, given a `submit` callback, on answers
the site rejects. See [PACKAGE.md](PACKAGE.md) and the API reference in [docs/API.md](docs/API.md). The wheel bundles every model
(~160 MB).

Lower level: `solver/api.py`: `solve_bytes`, `solve_with_retry`, `warmup`,
and for Bharatkosh `solve_bharatkosh_group` / `solve_bharatkosh_with_rerender`.

---

## Numeric captcha (120×40)

Dark `#333` digits with lighter `#ccc` diagonal lines on white — a PHP-GD captcha
(confirmed by the PNG fingerprint: `pHYs 3780` = libgd 96 DPI, zlib `CINFO=6` from
libpng). Since the digits are darker than the lines, one brightness threshold
removes the lines, reducing the task to reading 6 isolated digits.

```
image ─► threshold (#ccc out) ─► segment (6 cells, 28×28) ─► CNN ─► "233120"
```

- `solver/preprocess.py` — threshold at gray 128.
- `solver/segment.py` — vertical-projection split into 6 digit cells.
- `solver/synth.py` — synthetic generator (8 fonts, ±13° rotation, per-digit
  jitter, `#ccc` lines drawn over the glyphs). Trained on synthetic only.
- `solver/model.py` — 3-conv CNN → 10 classes.

```bash
python3 gen_corpus.py 1000 corpus    # synthetic corpus
python3 train.py                     # -> solver/model.pt
python3 solve.py path/to/img.png     # prints text + min per-digit confidence
```

Trained on 1000 synthetic images, the model reaches 100% exact / 100% digit
accuracy on held-out real samples. A change of font, distortion, or length would
need `solver/synth.py` updated to match, then a re-train.

---

## Securimage captcha (215×80)

[Securimage](https://github.com/dapphp/securimage) grayscale captcha: 6 lowercase
alphanumeric characters (`a-z`, `2-9`), a sinusoidal warp, and curvy noise lines.
Threshold + segment fails here (lines are as dark as the text and the warp moves
characters off fixed positions), so the reader is whole-image: **CRNN + CTC**.

### A faithful renderer is the key lever

The model trains on synthetic images only; each accuracy gain came from porting
Securimage's own GD algorithm more faithfully (`solver/securimage.py`):

1. **Font** — AHGBold (`fonts/AHGBold.ttf`), matched to the letterforms.
2. **Exact 3-pole radial warp** (`distortedCopy`), computed in output space and
   sampled from an upscaled text canvas — the biggest single gain.
3. **Upright, tightly-packed text** (`use_text_angles=false`, `dist=rand(-2,0)`).
4. **Measured colours/opacity** — ink flat gray 50; lines `#707070` at 0.8
   opacity. The 0.8 opacity keeps descenders readable *through* a crossing line
   instead of erased (real histogram spikes at 50 / 99 / 140 = text /
   line-over-text / line-over-background).
5. **Length-6 CTC beam decode** (`ctc_beam_decode`) — best exactly-6-char
   decoding; separates adjacent repeats via the blank.

Architecture notes: CRNN+CTC generalises where a flatten+fixed-head CNN only
memorises (the warp moves characters off fixed positions). Input `192×64`
collapses to `T=24`; the 64px height preserves vertically-distinguished detail
(descenders, `6`/`8`, `a`/`2`). CTC loss runs on CPU (unimplemented on Apple MPS).

```bash
python3 train_securimage.py 40       # synthetic-only -> solver/securimage_model.pt
python3 eval_securimage.py           # score against labeled real sets
```

### Results (held-out real, never trained on any real image)

| set | exact | note |
|---|---|---|
| real_test (12) | 12/12 | |
| real_eval (40) | 39/40 | random draw |
| fresh random 30 | 30/30 | labeled blind |
| **total (82)** | **81/82 (98.8%)** | single-shot |
| coverage (1300) | 1300/1300 length-6 | mean confidence 0.99 |

Residual ~1%: a noise line *fully* covering a distinguishing feature (`g`'s hook →
`9`, `y`'s descender → `v`) — partly inherent once the feature is erased. These
are the lowest-confidence reads; since a captcha is re-requestable and always
length 6, a low-confidence read can trigger a retry on a fresh image.

(Labeled real evaluation images are not included in this repo.)

---

## GST portal captcha (182×50)

Six black digits over a grey gradient, crossed by a black hatch grid and one red
curve. Unlike the two above this is **not** PHP-GD: there is no `pHYs` chunk and
the zlib header is `78 da` (`CINFO=7`, best-compression), the signature of Java's
`ImageIO` writer.

### Identifying the generator

The image is produced by **SimpleCaptcha** (Java, `nl.captcha`). Three
independent measurements pin it down:

1. **Grid pitch.** `FishEyeGimpyRenderer` computes
   `hspace = height/(height/7+1)` and `vspace = width/(width/7+1)`. For 182×50
   that is exactly `6` and `6` — the measured pitch — and the lines land on
   `x = 6,12,…,180`, `y = 6,12,…,48`, exactly as observed.
2. **A circular warp.** The same renderer then applies a fisheye inside a circle
   of radius `ranInt(width/4, width/3)` = 45..60 centred on (91, 25). Real
   captchas have *perfectly straight* grid lines outside that circle and warped
   ones inside — which is why whole-column blackness holds at `x ≤ 36` and
   `x ≥ 144` but breaks in between.
3. **The background.** `GradiatedBackgroundProducer` paints a Java
   `GradientPaint` from (0,0) `DARK_GRAY` to (w,h) `WHITE`, i.e.
   `64 + 191·(x·w + y·h)/(w²+h²)`. Predicted vs measured agrees to a mean
   absolute error of ~0.9 grey levels *at every radius* — which also proves the
   background is composited **behind** the already-fisheyed ink layer rather than
   being warped with it, matching `Captcha.Builder.build()`.

Layer order, therefore: transparent layer ← text ← red curve ← grid + fisheye;
then the gradient behind; then a 1px border on top. `solver/gst.py` ports this,
including Java's `(int)` truncation inside the fisheye resample.

Two details are *not* stock SimpleCaptcha and are fitted from real samples:

- the red curve spans the full width with **no antialiasing** (real images
  contain exactly one non-grey colour, `#ff0000`), whereas stock
  `CurvedLineNoiseProducer` spans `0.1w..0.9w` with antialiasing on;
- the font is a Verdana-lineage bold face, not the stock Arial/Courier.

### The font is the one open variable

The server is Linux, so the Java font name resolves through fontconfig to
whatever is installed. Matching real glyph shapes (IoU over the pristine strip
left of the fisheye circle, scoring only pixels the grid never touches) ranks
**DejaVu Sans Condensed Bold** first (0.775), then DejaVu Sans Bold / Tahoma
Bold / Verdana Bold (~0.74). Rather than bet on one face, training randomises
over that shortlist.

The *geometry*, by contrast, is measured and pinned: after undoing the fisheye
and masking the grid, real ink spans `x 13..125` (112px for 6 digits) at height
28 with baseline 37. Each face is auto-scaled to reproduce a mean digit ink width
of 18.67px, and the pen advances by each glyph's **ink** width (not its advance
width) — which is what makes real digits sit tightly packed.

### Endpoint behaviour (measured)

- **`?rnd=` is cache-busting, not a seed.** The same `rnd` requested twice
  returns two *different* images, and omitting it entirely still returns a valid
  captcha. Nothing about the image depends on the value.
- **The captcha is session-bound via `CaptchaCookie`.** Every response sets
  `CaptchaCookie=<32 hex>` (Domain=`.gst.gov.in`, `Secure`, `HttpOnly`) and the
  value rotates on *every* GET — three successive calls through one jar gave
  three distinct cookies. (That rotation is measured; that the server keys the
  expected answer off the newest cookie is the natural reading of it, but
  confirming it needs a real form submission, which I did not do.) Treat only
  the last image fetched as valid, and fetch and post through one cookie jar.
- `TS0134d082` is the F5 BIG-IP ASM (WAF) cookie. That WAF rejects a *spoofed*
  browser UA (a bare `Mozilla/5.0` without matching client hints returns a
  200-with-HTML "Request Rejected" page); plain curl's default UA is accepted.

```bash
python3 download_gst.py 400 gst_raw  # plain curl; a spoofed browser UA trips the WAF
python3 train_gst.py 55              # synthetic-only -> solver/gst_model.pt
python3 finetune_gst.py 12           # self-training on unlabeled reals
python3 eval_gst.py                  # score against gst_labels.json
```

### Results (98 real captchas)

| model | exact | per-digit |
|---|---|---|
| synthetic-only (no real image used at all) | 94/98 (95.9%) | 584/588 (99.32%) |
| + self-training on unlabeled reals, **held-out test half** | **49/49 (100%)** | 294/294 (100%) |
| + self-training, all 98 | 97/98 (99.0%) | 587/588 (99.83%) |

**The labels were the bottleneck, not the model.** These 98 were first labeled by
reading the fisheye-inverted images by eye, and 10 were flagged at the time as
not confidently readable. Scoring against those first-pass labels put the model
at 85.7% exact. Every disagreement was then re-examined against the image at 8×
zoom and adjudicated by the repo owner — and **10 of the 11 were labeling
mistakes, not model errors**. Re-scoring against the corrected labels moves the
model from 85.7% to 99.0%.

The single remaining error is `g0004`: truth `222646`, read as `222546`, one
digit at the fisheye's point of maximum magnification. Notably the adjudicated
truth there matched *neither* the original label (`227646`) nor the model
(`222546`) — evidence the adjudication was an independent read rather than a
rubber-stamp of the prediction.

Two caveats worth keeping: 49/49 on the test half is a small sample (95% Wilson
CI `[92.7, 100]`), so read it as "no observed errors", not as proof of
perfection; and the adjudication UI displayed the model's guess alongside the
image, which is not a blind protocol even though the `g0004` result argues
against anchoring. The epoch was selected on the dev half using the
pre-correction labels.

The one residual error sits at the fisheye's centre, where the image is
magnified ~4× and stroke detail is destroyed — the same region that produced
most of the *labeling* difficulty. The distortion is invertible (`undistort` in
`solver/gst.py`), which is what made the images readable enough to label and
adjudicate at all; inference still reads the raw image, because the per-image
radius estimator is biased by ~3px (Java truncates where the inverse rounds).

---

## MCA portal captcha (200×80)

Six mixed-case alphanumeric characters over a dense field of straight grey noise
lines. This one is by far the easiest, for a structural reason worth stating:
the image contains **exactly three colours** — background 230, noise 150, ink 0 —
with no antialiasing, and the noise is drawn *under* the text. So an exact
equality test on pure black recovers every glyph whole and unbroken, and the
noise cannot affect recognition at all. The generator does not model it.

What remains is genuinely variable: each character gets its own size and
weight/slant, with cap heights spanning 12–21px *within a single captcha*, so the
reader must be scale-invariant. `solver/mca.py` renders text only — random
DejaVu Sans face per character, per-image base size with per-character jitter —
onto the measured geometry (baseline y≈50, start x≈66) and reads it with a
CRNN+CTC over 62 classes.

### Endpoint behaviour: the Akamai cookies are a red herring

The endpoint returns `multipart/mixed` with both a PNG and a WAV (the
accessibility audio captcha); `download_mca.py` splits them. It sits behind
Akamai Bot Manager, and the obvious assumption — that the `ak_bmsc` / `bm_sv`
tokens are what let you through — is **wrong**. Ablating one cookie at a time:

| request | result |
|---|---|
| all cookies | 200 |
| drop `ak_bmsc` | 200 |
| drop `bm_sv` | 200 |
| **no cookies at all** | **200** |

What actually gates it is the *header fingerprint*. Dropping one header at a
time from a complete Chrome-XHR set, only two are individually fatal:
`user-agent` and `referer` (and the referer must be an mca.gov.in URL —
example.com is rejected). But those two alone still fail: Akamai scores the set
as a whole. Adding headers back one at a time, it took 8 of them (`accept`,
`accept-language`, the three `sec-ch-ua*` client hints and `sec-fetch-dest`)
before it returned 200 — that count is specific to the order I added them in, so
read it as "most of a real Chrome XHR's headers", not as a minimal basis.

So **no browser session is needed** and `MCA_COOKIE` is optional. Sporadic 403
bursts are rate limiting, not cookie expiry — the downloader backs off.

For reference, the tokens themselves are `~`-separated and opaque:
`ak_bmsc` = 32-hex GUID ~ a 30-char all-zero flag field ~ a 400-char base64
payload that decodes to a 300-byte AES blob; `bm_sv` = 32-hex GUID ~ 192-byte
blob ~ a counter. Both blobs start `0x6000…`, and `bm_sv`'s embeds `17af3b17`
— the serving edge node, `23.175.59.23`, the same address Akamai prints in its
`Reference #18.17af3b17.…` denial pages.

```bash
python3 download_mca.py 400 mca_raw  # no cookie needed
python3 train_mca.py 45              # synthetic-only -> solver/mca_model.pt
python3 finetune_mca.py 25           # fine-tune on hand-labeled reals
python3 eval_mca.py                  # scores the held-out split (--all for every label)
```

### The font could not be identified — so train on real labels instead

Segmenting glyphs out of the labeled reals and matching them against 30+
candidate faces gives a best mean IoU of only 0.67 (Arial Bold) with no face
clearly winning, and rendering aliased rather than antialiased barely moves it
(0.664 → 0.670). Side by side the real strokes are consistently *thinner* than
the bold templates. The face remains unidentified.

Since MCA ink is exactly separable, the captchas are trivial to read by eye and
therefore cheap to label in bulk. 184 were hand-labeled and split
110 train / 30 dev / 44 test (`finetune_mca.py`); the test split is never
trained on and never used to pick the epoch.

### Results (44 held-out real captchas)

| model | exact | per-character |
|---|---|---|
| synthetic-only | 15/44 (34.1%) | 214/264 (81.1%) |
| + fine-tuned on 110 real labels | 28/44 (63.6%) | 247/264 (93.6%) |
| + fine-tuned on 230 real labels | 33/44 (75.0%) | 250/264 (94.7%) |
| **+ fine-tuned on 321 real labels** | **33/44 (75.0%)** | **250/264 (94.7%)** |

Labelling is **saturated**: going from 230 to 321 training images (395 of the 397
corpus captchas are now labelled) moved neither metric by a single character.
The first doubling, 110 → 230, was worth +7 points; the next 40% was worth zero.
Whatever is left is not a data-volume problem.

The portal validates **case-sensitively**, so the strict column is the only one
that counts. Doubling the labelled training set moved exact accuracy 63.6% →
70.5%; the CIs (`[48.9, 76.2]` vs `[55.8, 81.8]`) still overlap at n=44, but the
direction is consistent and per-character improved too. The 44-image test set is
pinned by filename in `mca_split.json` rather than re-derived from a seed, so
adding training labels cannot silently reshuffle it.

### Skip the unreadable ones instead of guessing

`l` and `I` are both plain vertical bars at the same height, so a read
containing one is close to a coin flip — and since the portal is
case-sensitive, guessing costs a failed submission. Measured on held-out reals:

| | share of captchas | exact accuracy |
|---|---|---|
| read contains `l` or `I` | 16% | **28.6%** |
| read contains neither | 84% | **83.8%** |

So the right move is not a better model — more labels demonstrably do not help — but a cheaper decision: **throw that
captcha away and fetch another.** `solve_with_retry(..., avoid_ambiguous=True)`
(the default) does this — it refetches whenever the read contains a character
from `api.AMBIGUOUS[kind]`. Cost is ~1.4 fetches per solve:

| fetches | cumulative success |
|---|---|
| 1 | 68.2% |
| 2 | 89.9% |
| 3 | **96.8%** |
| 4 | 99.0% |

That turns a 75% single-shot reader into a ~97% pipeline without touching the
model. Captchas are free to re-request, so the only cost is latency.

Of the residual character errors, roughly a third are these bar confusions, and
the rest split between case slips (`s`→`S`, `W`→`w`, `V`→`v` — height-resolvable,
so more labels keep eating them) and genuine shape errors. ~94 corpus images
remain unlabelled; `mca_ambiguous.json` lists the labels that still rest on an
unresolved `l`/`I` call, so training can exclude them rather than learn a guess.

Most of the residual error is case and homoglyph collisions: `I`↔`l`, `s`↔`S`,
`c`↔`C`, `O`↔`0`, `V`↔`v`.

### Case is *partly* recoverable — via relative height

An earlier version of this note claimed case was unresolvable, on the grounds
that `s` and `S` are the same shape at different scales. That is true of an
isolated glyph and false in context: every character sits on one shared baseline
at one shared font size, so a lowercase `s` reaches only x-height while a
capital `S` reaches cap-height. Measured over the labelled glyphs, relative
height (glyph height ÷ tallest glyph in the same image) separates:

| pair | lowercase | uppercase | 1-D accuracy |
|---|---|---|---|
| o/O | 0.737 | 0.990 | 100% |
| c/C | 0.726 | 0.971 | 100% |
| x/X | 0.748 | 0.973 | 100% |
| u/U | 0.751 | 0.953 | 100% |
| s/S | 0.760 | 0.943 | 95% |
| k/K, l/I, 0/O, 1/l | ~1.0 | ~1.0 | 38–61% (chance) |

The split is exactly what typography predicts: the cue exists for x-height
letters and is genuinely absent for full-height ones (`k`/`K` and `l`/`I` are
both ascender-height; `0`/`O` and `1`/`l` are both full-height). So `I`↔`l` and
`O`↔`0` really are irreducible; the x-height cases are not.

**The generator was destroying this cue.** Within a real image the height spread
among full-height glyphs is only `(max-min)/mean = 0.044` — font size is
essentially constant per image, and what looks like per-character size
randomisation is mostly cap-height vs x-height. The generator was jittering size
±3pt, giving a spread of 0.208 — **4.8× too wide** — so in training a lowercase
`o` could out-tower an uppercase `O` and the model correctly learned to ignore
height. `make_mask` now scales by `base × (1 + N(0, 0.015))`, matching reality.

Retraining on the corrected generator cut pure-case errors from **7 to 4**, as
predicted, but genuine shape errors drifted 5 → 7, so the totals were flat:
28/44 vs 29/44 exact, 247/264 vs 246/264 characters. At n=44 those CIs overlap
almost entirely (`[48.9, 76.2]` vs `[51.1, 78.1]`) — a one-image swing is noise.
Separating a 5-point difference here would need ~700 labelled test images.

**The reliable lever from here is more labels, not more renderer archaeology:**
110 training images is thin for 62 classes, and the genuine-shape errors
(`C`→`O`, `a`→`9`, `r`→`m`) are the kind that more real data fixes. Also worth
confirming whether the portal validates case-insensitively — if it does, the
case column stops mattering and the effective rate is the case-insensitive row.

---

## EPFO portal captcha (150×50)

Five characters on a grey gradient with no noise lines at all. Two measurements
turn this from a modelling problem into a reconstruction problem.

### The background is a constant

The image is entirely greyscale and the background is a **fixed vertical
gradient that is byte-identical in every captcha** — 255 at y=0, falling to 128
at y=25, back to 249 at y=49, constant along each row (verified against 40
samples: zero variation). So ink extraction is exact subtraction rather than a
threshold heuristic.

### The font is a sprite sheet, not TrueType

The first attempt approximated the font with DejaVu and scored **27.3% exact**
despite 92.4% on its own synthetic validation. The confusions gave it away —
`M→I` ×9, `W→I` ×8, `V→I` ×3, wide glyphs collapsing to a narrow bar.

Measuring per-character ink widths explained why: they are quantised with *zero*
variance — `M`=8, `1`=8, `L`=8, `T`=8, `W`=10 — at every threshold tried. No
scalable font does that. Normalising to true alpha (`pixel = bg·(1−alpha)`)
showed all instances of each character are **pixel-identical, max deviation
0.004**. The renderer blits fixed bitmaps.

So `solver/epfo.py` does not approximate the font; it **replays the sprites
extracted from labelled images** (`solver/epfo_glyphs.json`, 32 glyphs) at the
measured layout (`solver/epfo_layout.json`). Every metric now matches:

| | real | synthetic |
|---|---|---|
| glyph height | 12.08 | 12.10 |
| glyph width | 8.13 | 8.17 |
| stroke density | 4.46 | 4.41 |
| 5-segment rate | 1.00 | 1.00 |

### The charset is 32, not 36

`I`, `N` and `O` never occur in 280 labelled characters while the other 33 are
uniform (χ² p = 0.52); P(three given characters absent by chance from a 36-char
set) is 5×10⁻¹¹. A further catch: the single labelled `0` had a descender tail
and was byte-identical to `Q` — a mislabel. The real charset is
`1-9` + `A-Z` minus `I N O` — **32 characters, with `0` excluded too.**

That matters beyond correctness: excluding `0`/`O` and `1`/`I` removes exactly
the homoglyph pairs that cap the MCA reader at 75%. EPFO has no ambiguous pairs,
which is why it reaches 100%.

### Endpoint behaviour (measured)

The captcha URL carries an `_HDIV_STATE_` token. Replaying a copied URL without
the matching JSESSIONID 302s to `error.jsp`; but the token is **reusable within
its session** (three fetches on one token gave three different captchas). So
`download_epfo.py` loads the establishment-search page, scrapes the freshly
minted token, and re-mints on expiry.

```bash
python3 download_epfo.py 400 epfo_raw
python3 train_epfo.py 35             # synthetic-only -> solver/epfo_model.pt
python3 eval_epfo.py                 # score against the held-out split
```

### Results (44 held-out real captchas, trained on synthetic only)

| model | exact | per-character |
|---|---|---|
| DejaVu approximation, 36-char set | 12/44 (27.3%) | 79.6% |
| **extracted sprites, 32-char set** | **44/44 (100%)** | **220/220 (100%)** |

No real image was used for training — the 56 labels exist only to evaluate and
to extract the sprites. 44/44 is a small sample (95% CI `[92.0, 100]`), so read
it as "no observed errors", not proof of perfection.

---

## Udyam portal captcha (225×80)

`udyamregistration.gov.in/CaptchaControl.aspx` — 6 characters, navy on a pale
blue gradient under the tricolour. Like Kaveri it is read by covering the ink
with fixed glyph bitmaps, so there is no model, no training script and no `.pt`;
`solver/udyam_glyphs.json` is 25KB.

**The noise lines are drawn over the text, and it does not matter.** This is the
one structural difference from Kaveri, where the lines sit underneath and
`rgb == (0,0,0)` recovers every glyph whole. Here they are *alpha-blended*: a
line crossing ink keeps the ink's red and green and lifts only blue —
`(25,60,153)`, `(25,60,175)`, `(25,100,196)` — so the crossed pixels stay dark
while the same line over the pale background stays light. A luminance cut
recovers them, and glyphs stop fragmenting.

**Subpixel phase, not occlusion, is what varies.** Recovering the occluded
pixels moves the exact-duplicate rate only 61.8% → 64.7%. Matching with ±2px
alignment collapses 147 apparent bitmap variants into 34 — the full 33-character
alphabet, plus a second phase for `5`. Those two `5`s are kept apart rather than
merged: at IoU 0.828 they sit *above* the closest genuinely distinct pair (`E`
vs `F`, 0.794), so any threshold that merged them would risk merging those.

**Glyphs overlap, so the reader covers rather than segments.** A merged `WX`
spans 55 columns where `W` (35px) and `X` (27px) need 62 — they share 7. No
vertical cut yields both, and cutting to complete the `W` leaves an
X-minus-left-edge that is a pixel-perfect `K`. Scoring each piece on its own
merit therefore ranks the wrong reading joint-first; only the X's orphaned
lower-left stroke, unexplained by `W` and `K` together, distinguishes them. So
each glyph is anchored on the leftmost ink its predecessors left over — as the
Kaveri reader anchors on a pixel — and whole readings are scored by cover.

| | |
|---|---|
| alphabet | 33 chars — no `0`, `I` or `O`, so no homoglyph pairs and no `AMBIGUOUS` entry |
| labelled | **36/36 exact**, of which **26/26** have touching glyphs |
| substitution margin | positive on **2520/2520** glyphs (min 0.17, median 0.70) |
| confidence | real 0.869…0.99 vs scaled-text 0.744, rotated 0.684, black 0.120 |

The headline is the **substitution margin**, not the accuracy: for every glyph,
swapping in the runner-up character explains the pixels measurably worse. That
is a property of the images, not an estimate from a sample. It is the graded
counterpart of Kaveri's exact-cover uniqueness — the text here is antialiased,
so no cover is pixel-exact and confidence never legitimately reaches 1.0.

What the margin cannot catch is the one human step: the 34 bitmaps were mapped
to characters by eye. A mislabelled class corrupts every read containing it
while leaving every margin healthy, which is what the labels and
`eval_udyam.py --sprites` are for.

Two measurement traps, both of which produced wrong readers before being fixed:

* the border `(100,130,180)` and the green bar `(0,128,0)` are both dark enough
  to pass any ink test, so the reader works on a fixed band, not the raw image;
* a 2px speck of line residue 20 rows below the text is too narrow to disturb
  segmentation but stretches a glyph's bounding box from 25 rows to 46, which
  silently corrupted the `U`, `H` and `F` templates built from those crops.

Endpoint: a user-agent **denylist** (`curl/8.x` and `python-requests` get a
`403 Forbidden - Access denied due to bot User-Agent`; an empty UA, `Mozilla/5.0`
and even `x` get 200) — the same shape as Kaveri, the opposite of GST. Unlike
Kaveri it is **session-bound**: a stock ASP.NET `CaptchaControl` holding the
answer in session state, so only the most recently fetched image is submittable,
as for Securimage. How the answer is submitted is deliberately not documented —
the captcha guards forms taking an Aadhaar or Udyam number, so confirming the
validate contract would mean posting identifiers to a live government portal.

---

## ITAT portal captcha (150×42)

`itat.gov.in/captcha/show` — six mixed-case alphanumeric characters, near-black
and antialiased, each at its own **random rotation**, drawn on white under a
dense field of **light-blue straight lines and colour speckle**. This is the
Income Tax Appellate Tribunal's case-status / e-filing captcha.

### Identifying the generator

Two fingerprints pin it to **CodeIgniter's `create_captcha()` GD helper**:

1. every response sets the CodeIgniter session cookies `ci_session`,
   `csrf_cookie_name` and `uid`; and
2. the PNG carries libgd's `pHYs` chunk = 3780 ppm (96 DPI) — the same PHP-GD
   signature as the numeric captcha at the top of this file, and the marker that
   it is drawn by GD rather than Java's `ImageIO` (GST) or .NET (Udyam).

The response's `Content-Type` is even `text/html`: the controller just echoes
the image bytes, so validity is the PNG magic, not the header. The helper is
heavily customised from stock — truecolor (3000+ colours per image, so
`imagecreatetruecolor`, not the palette default), black antialiased text, no
border, and light-blue **line** noise rather than the stock pink spiral — but
the create_captcha DNA is unmistakable: one TTF face for the whole word, each
glyph placed with a random angle.

### The ink is colour-separable, but the noise fragments it

The text is near-black `(0,0,0)` while every noise colour is bright — the lines
cluster around `(151,206,252)` and the speckle is scattered light dots. So a
**darkness projection** collapses the two:

```
d = 1 - max(r, g, b) / 255      # ink -> ~1, white -> 0, light-blue line -> ~0.01
```

That is the whole preprocessing story, and it is applied identically to real and
synthetic images, so there is no train/test skew. What it does **not** do is
repair the text: the noise is drawn **over** the glyphs (632 blue pixels sit
flanked by ink on both sides across 20 images — the signature of a line cutting
through a stroke), and where an opaque line crosses, the darkness there drops to
~0, punching a hole. This is Udyam's layering, but Udyam's lines are
alpha-blended so a luminance cut *recovers* the crossed pixel; ITAT's are opaque
enough to erase it. Rather than try to fill the holes, the generator
**reproduces** them — it draws the same blue-lines-over-text before projecting —
so the model trains on the same broken strokes it will read. That is the
Securimage lesson (model the noise that touches the ink), reached through a
colour projection that discards the noise that doesn't.

### Why a model, and why case-insensitive

Random per-character rotation rules out the template-cover approach that reads
Kaveri, Udyam and EPFO: those need pixel-identical fixed-pose glyphs, and a
random angle destroys that. So ITAT is a whole-image **CRNN + CTC** over the
darkness map, like Securimage and MCA.

The captcha renders **mixed case** — lowercase `p`, `u`, `w` with descenders and
x-heights appear next to capitals. Case is read **case-insensitively**: every
glyph folds to one uppercase class. Two reasons. First, for full-height letters
(`K`/`k`, `S`/`S` at cap size) case is not recoverable from the glyph at all —
the wall that caps the case-*sensitive* MCA reader at 75%. Second, the submit
contract could not be verified (that would mean posting to a live ITAT form), so
whether the portal even validates case is unknown, and folding is the choice
that fails safe if it does not. The generator therefore renders each letter as
lower- **or** upper-case at random while labelling the one folded class, so the
model learns both glyph shapes map to it.

Folding case also removes the case-homoglyphs (`c`/`C`, `s`/`S`, …). The census
over the labelled corpus shows `0 1 I O` never occur, which removes the
digit/letter homoglyphs too. So — as for EPFO and Udyam — **no ambiguous pair
survives**, and there is no `AMBIGUOUS` entry to retry around.

### The renderer pins geometry, because the font is not identified

The real face is a **thin, narrow** sans: six glyphs span ~116px (aspect ~0.55,
i.e. condensed) at ~31px cap height with stroke/cap ~0.07. None of the bundled
faces is it, and — as with MCA — it could not be identified. So the generator
does what the GST reader does with its font: it **pins the geometry** rather than
trusting the face. Glyphs are laid out (DejaVu Sans Condensed, the narrowest
bundled face) with proportional advance and per-character rotation, then the
whole word's ink bbox is scaled to the measured real target and lightly eroded
toward the measured stroke width. The synthetic ink statistics then match the
real corpus — bbox 116×31, stroke ~2.2px — leaving one residual gap: the
letterform *weight* (DejaVu is denser than the real face). That gap is exactly
what real-label fine-tuning closes, the same division of labour as MCA.

### Endpoint behaviour (measured)

- **No user-agent gate at all.** `curl/8.x`, `python-requests`, an empty UA,
  `Mozilla/5.0` and even `x` every one returns 200 with a valid PNG. That is a
  *third* distinct anti-bot posture in this repo, and the reason the memory note
  says never to reuse a header recipe: Kaveri and Udyam run a UA **denylist**,
  MCA wants most of a real Chrome header set, GST rejects a spoofed browser UA —
  and ITAT checks the UA not at all.
- **Session-bound (inferred, not confirmed).** Within one cookie jar `ci_session`
  is minted on the first fetch and then persists, and this is a CodeIgniter app,
  whose idiomatic captcha stores the expected word in the session. The natural
  consequence is that only the most recently fetched image is submittable — the
  Securimage/Udyam pattern. That is read off the cookie behaviour, not a form
  submission, so `download_itat.py` fetches each captcha on a **fresh session**
  (no jar) to get independent samples, and a live caller should fetch and submit
  through one jar, treating only the last image as valid. How the answer is
  submitted is deliberately not documented, for the same reason as Udyam.

```bash
python3 download_itat.py 400 itat_raw  # no UA gate; fresh session per image
python3 train_itat.py 15               # synthetic-only -> solver/itat_model.pt
python3 finetune_itat.py 30            # augmented fine-tune on hand-labeled reals
python3 eval_itat.py                   # score the held-out split (--all for every label)
```

### Results (held-out real captchas, case-insensitive)

111 captchas were hand-labelled (adjudicated against the model's reads at 8×
zoom, since cold-reading this noise is error-prone) and pinned into a seeded
split — 61 train / 20 dev / 30 **test**. The test 30 are never trained on and
never used to pick the epoch.

| model | test exact | test char |
|---|---|---|
| synthetic-only (no real image used at all) | 0/30 | 20.6% |
| + real fine-tune on 61 labels | 5/30 (16.7%) | 76% |
| **+ affine augmentation of the reals** | **11/30 (36.7%)** | **85.0%** |

Two things drove the numbers, in order of size:

**The synthetic base barely transfers — 20.6% char — because the font is wrong.**
The real face is a thin sans that could not be identified, and DejaVu Condensed
(pinned to the right geometry) is still visibly heavier; the CRNN learns
DejaVu-specific features that do not fire on the real strokes (every glyph
collapses toward `L`/`T`/`F` on real input). This is a larger domain gap than
MCA's (whose synthetic already read reals at ~81% char), and it is why a real
fine-tune is not optional here.

**Augmentation, not more synthetic, was the lever.** Fine-tuning on 61 real
labels overfit hard — 100% on the train images, ~70% on held-out — because
oversampling 61 images verbatim just memorises pixels. Showing each one under a
small random affine jitter each epoch (`finetune_itat.py:augment`) turned 61
images into effectively many and lifted held-out exact from 16.7% to 36.7% and
char from 76% to 85%, with no new labels. The dev-exact rate moved 1/20 → 8/20 —
the memorisation breaking.

**Retry does the rest.** The captcha is length-6, homoglyph-free and free to
re-request, so a wrong read costs a fetch, not a failed submission. Submitting
every read on a fresh captcha each try (single-shot exact 36.7%):

| fetches | cumulative success |
|---|---|
| 1 | 36.7% |
| 2 | 60% |
| 3 | 75% |
| 4 | **84%** |
| 5 | 90% |

Confidence is only a weak gate (mean 0.938, yet 63% of single reads are
imperfect; at a 0.95 cut, 57% of reads pass at 53% exact) — the same "confidence
is not accuracy" caveat as GST — so the reliable knob is the retry count, not a
threshold.

**The ceiling here is labels, as it was for MCA.** 61 training images is thin for
31 classes, the residual errors are genuine shape/rotation confusions
(`D`↔`P`, `Y`↔`V`, `G`↔`6`, `8`↔`9`) that more real data eats, and the
hand-labels themselves carry read noise on this hard captcha, which caps the
measurable char rate below the model's true rate. The lever from here is more
labels, not more renderer archaeology.

### Caveat: case-sensitivity is unverified

The reader folds case because case is partly unreadable and the submit contract
is unverified. If a portal check ever shows ITAT validates case-sensitively, this
reader's folded output would need re-casing — which the glyph often cannot
support (see the MCA section on why case is only partly recoverable). Treat the
case-insensitive number as the honest ceiling for what the image supports, not as
a claim that a case-sensitive submission would match.

---

## NGT portal captcha (120×40)

`greentribunal.gov.in/sites/all/modules/custom/case_status/captcha.php` — six
lowercase alphanumeric characters in pure black on white, scattered with pastel
single-pixel noise. This is the National Green Tribunal's case-status captcha,
and it is the easiest artifact in this repo by a wide margin: it is **fully
invertible**, so the reader is a dictionary lookup and the accuracy claim is a
proof about the generator rather than a measurement of a model.

### The palette reconstructs the generator

The PNG is a *palette* image (`imagecreate`, not truecolor) carrying libgd's
`pHYs` = 3780 ppm — the PHP-GD fingerprint, the same lineage as the numeric
captcha at the top of this file. The ink is exactly `(0,0,0)`; every other
non-white pixel has all three channels in `[150,255]`. So one equality test,
`rgb == (0,0,0)`, is the entire preprocessing story, with a 154-level gulf
beneath it.

The decisive measurement, though, is not in the pixels but in the `PLTE` chunk,
which is **52 entries in every single image** — white, black, and exactly 50
noise colours — while only 41–49 noise pixels are ever *visible*.

A palette entry survives its pixel being overdrawn. So the missing noise colours
are the ones painted underneath the glyphs, and that fixes the layer order:
noise first, text last. **The ink therefore cannot be damaged** — not as a lucky
observation extrapolated from a sample, but as a consequence of the drawing
order, with the palette as the evidence for the order.

```php
$im = imagecreate(120, 40);
imagecolorallocate($im, 255,255,255);          // PLTE[0] background
imagecolorallocate($im, 0,0,0);                // PLTE[1] text
for ($i = 0; $i < 50; $i++)                    // PLTE[2..51]
    imagesetpixel($im, rand(0,119), rand(0,39),
        imagecolorallocate($im, rand(150,255), rand(150,255), rand(150,255)));
imagestring($im, 5, 20, 10, $code, $black);    // font 5 = gdFontGiant, 9x15
imagepng($im);
```

Contrast ITAT, whose opaque lines are drawn *over* the text and erase strokes,
forcing the renderer to reproduce the damage so the model can learn to read
through it. Here there is nothing to reproduce and nothing to learn.

### Which makes it a lookup table

The text sits on a fixed grid — origin `x = 20`, pitch `9`, rows `13..24` — and
across the corpus there is not one black pixel outside it. Segmenting the cells
yields exactly **36 pixel-identical clusters with zero singletons**: the full
`0-9a-z` charset. No rotation, no antialiasing, no warp.

```
PNG ─► ink = (rgb == 0) ─► 6 cells at x=20+9k ─► 36-key lookup ─► "kqip8x"
```

So there is no model, no synthetic renderer to fit, and no fine-tune — and
unlike Kaveri, not even a cover search, because the grid is fixed. Reading is
six array slices and six dictionary lookups.

### The font is identified, not guessed

`imagestring($im, 5, ...)` is GD's built-in font 5 = **`gdFontGiant`**, 9×15
(*not* `gdFontLarge`, which is font 4 at 8×16 — the measured 9px pitch is what
tells them apart). The shipped bitmaps are extracted from real captchas, but the
36 labels are checked against libgd's own `src/gdfontg.c` in
`tests/test_ngt_font.py`, and all 36 match exactly.

That check is not ceremony. The cluster→character map is 36 hand decisions read
off a montage, and the three riskiest — `1`, `l` and `i` — are mutually 6 pixels
apart. A hand-labelled evaluation could never catch a transposition there,
because whoever misread the montage would misread the eval set the same way. The
canonical font is indexed by *ASCII code*, so it is ground truth that owes
nothing to anyone's eye.

It also turns the geometry from fitted into derived: the 36 alphanumeric glyphs
put ink in exactly font rows 3..14, so the reader's 12-row crop of the 15-row
cell is lossless by construction rather than a bounding box that fit the sample.

### Confidence is a proof, and routing is a content test

Confidence is `1.0` **only** when all six cells match a template byte for byte
*and* no ink lies outside the grid. For this generator that means the read is
correct — it is not a softmax that happens to be saturated, which is why the
retry gate to use here is `min_conf=1.0` rather than the usual 0.90.

Matching is deliberately **exact or bust**: an inexact cell reports its nearest
label but can never reach 1.0. With `1`/`l`/`i` only 6px apart, a
nearest-neighbour fallback would flip them on three bad pixels and never say so.

`120×40` is also the gstat numeric captcha's size — the only size collision in
this repo — so `solve_bytes` routes it by content. gstat's palette is `#333` ink
and `#ccc` lines and *cannot* emit a pure-black pixel (measured: 0 across 1024
images), while NGT's thinnest possible word, six `r`, still carries 126. The
margin is structural, not merely empirical.

### Endpoint behaviour (measured)

- **The UA gate is an allowlist crossed with a denylist.** The user-agent must
  contain `mozilla` *and* must not contain a tool token: `Mozilla/5.0` and even
  `MyBot Mozilla/5.0` return 200, while `curl/8.7.1`, `python-requests`,
  `Wget/1.21`, `Googlebot`, an empty UA and `Mozilla/5.0 curl` all return 403.
  That is a **fourth** distinct anti-bot posture here, and the reason the rule
  is never to reuse a header recipe.
- **The host rate-limits at ~10 requests per window, and a blocked request
  refreshes the block.** At one request per 8s the successes between 429s ran
  10, 10, 10, 10, 9, 10. An opening burst of ~50 requests in 90s tripped a 429
  that did *not* clear across 7 minutes of backed-off polling — while going
  silent for 5 minutes cleared it immediately. So `download_ngt.py` waits blocks
  out instead of probing them: that is throughput, not courtesy.
- **Drupal 7**, setting `SSESS<hash>` (secure, HttpOnly, SameSite=Strict). The
  idiomatic implementation keeps the expected word in `$_SESSION`, so only the
  most recently fetched image should be submittable — the Securimage/GST/ITAT
  pattern. That is inferred from cookie behaviour, **not confirmed**: as with
  Udyam, Kaveri and ITAT, how the answer is submitted is deliberately not
  documented or probed.

```bash
python3 download_ngt.py 250 ngt_raw   # paces itself; waits out 429s in silence
python3 mkglyphs_ngt.py ngt_raw --split ngt_split.json   # -> solver/ngt_glyphs.json
python3 eval_ngt.py                   # score the held-out split
```

### Results

The first number needs **no labels at all**, so no hand-reading error can
flatter it. Every cell of every image either matches a template byte for byte or
it does not:

| measurement | result |
|---|---|
| images whose six cells all match a template byte for byte | **239/239** |
| confidence mean / min | **1.0000 / 1.0000** |
| distinct reads | 239/239 |
| charset coverage | 36/36 classes |

Because the cover is exact, "confidence 1.0" and "correct" are the same
statement here — the property none of the CRNN readers in this file can offer.

The second checks the one thing exactness cannot. A mislabelled class would
corrupt every read containing it while leaving the cover perfectly exact:
exactness proves the *shape* was found, only labels prove the *character* is
right. 40 held-out images were read by eye and scored against a glyph library
built from the 190 **train** images only:

| set | exact | chars |
|---|---|---|
| **held-out (40)** | **40/40 (100%)** | **240/240 (100%)** |

The split is seeded and pinned in `ngt_split.json`, and the honesty rule is
enforced rather than remembered: `mkglyphs_ngt.py` stamps `built_from` inside
the library and `eval_ngt.py` refuses to print a held-out number unless it reads
`train-split`. Templates derived from the images being scored would otherwise
inflate it silently — the trap this README documents for MCA, which reads 96.5%
over all its labels against 75.0% held out.

One caveat on how those labels were produced. Nine of the 240 characters were
`1`, `l` or `i`, which differ by 6 pixels and cannot be cold-read reliably at
1×. They were adjudicated at 26× zoom on the distinguishing features — the foot
serif is 6px wide on `1` and 4px on `l`, and `i` has a blank row under its dot —
the same "adjudicated at zoom" approach the ITAT labels use. All nine confirmed
the first-pass read, but that part of the score is confirmatory rather than
blind.

**Drift is loud.** If the portal changes font, grid, or layer order, no exact
cover exists and confidence falls off 1.0 immediately instead of returning
confident nonsense. `selfimprove.py check` watches exactly that, and for this
kind the normal series is a flat line at 1.000, so any movement is signal rather
than noise.

---

## Bharatkosh portal captcha (150×40)

`bharatkosh.gov.in/NTRPHome/GenerateCaptcha` — the Non-Tax Receipt Portal. Six
mixed-case alphanumeric characters, **each drawn in its own typeface, size,
rotation and two-colour gradient**, over a few hundred pastel specks, with two
opaque pastel bars ruled across the whole image. It is the hardest single image
in this repo, and the only portal here that will show you the same answer
again, drawn differently, whenever you ask.

### Identifying the generator

The stack is **ASP.NET MVC** (`ASP.NET_SessionId`), and the PNG carries
`sRGB` + `gAMA` + `pHYs` chunks with zlib header `78 5e` — **GDI+
(`System.Drawing`)**, not libgd (whose tell is a lone `pHYs`) and not Java
ImageIO (no `pHYs`, `78 da`). It is served as `Content-Type: image/gif`, which is
simply wrong: the body is a PNG, so validity is the magic, not the header.

### What is fixed, and what is not

Measured over 1497 harvested images (300 answers × 5 renders):

| property | measurement |
|---|---|
| size / mode | `150×40` RGBA, alpha always 255 |
| glyphs | per glyph: own face (sans, serif and rounded in one image), size, rotation up to ~±30°, two-colour gradient fill; neighbours overlap |
| bars | **rows 14–16 and 24–26, x = 1..149, in 1497/1497 images**, one flat colour each, drawn **last** — nothing survives under them |
| specks | ~340 per image, pastel (min channel p10 151); drawn **under** the text: 3 pastel pixels sit inside dark ink across 30,605 ink px, against ~520 if they were drawn on top |
| ink | ~500 colours per image — no ink colour to key on |

**Not invertible.** The same character in the same answer renders as visibly
different shapes (random face × size × rotation is a continuous family), so the
bitmap-cover route that reads Kaveri, Udyam and NGT is closed — for ITAT's
reason and then some. It is a CRNN + CTC.

**The bars are a constant, so they are blinded, not modelled.** They are the
only destructive noise and they never move, so `solver/bharatkosh.py:ink_map`
zeroes those six rows for real and synthetic input alike. The model sees one
consistent blind band instead of hundreds of bar colours and learns nothing
about bars at all. The ink map is `1 - min(r,g,b)/255` (every glyph fill is far
from white in *some* channel; pastel specks are not), with isolated pixels
removed. What the band costs is real — a tilted `A` with one foot in the lower
bar leaves a `4` — and no single image gets that back.

### The endpoint re-renders one answer on request

| request | result |
|---|---|
| `?New=1`, or no parameter | draws a **new** text into the session |
| `?New=0` on an existing session | **re-renders the same text** — fresh faces, sizes, rotations, colours, specks |
| `?New=0` with no session | 500 |

So the unit of reading is not an image but a **group** of K renders of one
answer. `vote` scores each candidate word — the union of every render's beam —
by its **summed CTC log-likelihood across renders**, and confidence is the
winner's posterior over the candidates. Summing likelihoods rather than
majority-voting strings means three renders each unsure about a *different*
glyph still out-vote their own mistakes. That the re-render leaves the
*submittable* answer unchanged is inferred from the text staying constant, not
confirmed by posting a form.

### The charset is 54: `0 1 I O i l o w` never occur

Measured two independent ways. The synthetic-only model's voted reads of 297
groups (1782 characters, ~29 expected per class) contain the eight **once**
between them — and a model can mislabel a class but cannot hide it: a real `O`
must come out as *something*, yet `0` + `O` + `o` sum to 1 against ~86 expected,
and `1` + `I` + `i` + `l` to 0 against ~115. `W` sits at 33 alone, so `w` is not
being folded into it. Separately, the hand-read characters contain none of
them: 0 of 198 (P = 1.3 × 10⁻¹² under a uniform 62). That is the classic
confusable-glyph blocklist, plus `w` (≈ `W` once glyph size is random). The
census also caught a labelling error: the one `O` among the hand labels, in
`b0005`, could not be resolved on re-reading, and that group moved to
`bharatkosh_ambiguous.json`.

Carrying the impossible classes was not harmless — they were the top
single-render confusions (`j→i` 14, `p→o` 13, `M→I` 3), the EPFO lesson again.
Removing them needed no retraining: the checkpoint was converted by slicing the
output layer, which leaves every kept class's logit unchanged — the same as
forbidding the eight at decode time.

Case is kept: every other case pair (`c/C`, `s/S`, `v/V`, `x/X`, `z/Z`, …)
occurs in both cases at about the uniform rate.

### No hand label is spent on training

Hand-reading this captcha is unreliable even with five renders side by side: of
46 answers read, 13 (28%) went to `bharatkosh_ambiguous.json` rather than be
guessed — 12 at first reading, plus `b0005` after the census flagged it. Every one of the 33 that could be
read is **held out** — pinned by *group* id (never by image, or renders of a
test answer would leak) in `bharatkosh_split.json`: 9 `dev` (checkpoint
selection) and 24 `test` (scored once per model, never used to choose). A test
enforces that `dev ∪ test` is exactly the label set.

The real-image signal comes from the endpoint instead.
`finetune_bharatkosh.py` pseudo-labels an unlabelled group when its vote is
≥ 0.99 confident **and** at least 4 of its 5 single reads already equal the
vote. It is 4, not 5, on purpose: a unanimous group teaches nothing, and the
group with one dissenting render is exactly a real image the model gets wrong,
labelled by its four siblings. 246 of 267 unlabelled groups qualified (1227
renders), shown under per-epoch affine jitter (the ITAT lesson) and mixed with
fresh synthetic data.

```bash
python3 download_bharatkosh.py 300 5 bharatkosh_raw  # 300 answers x 5 renders; no gate
python3 train_bharatkosh.py 40        # synthetic only -> solver/bharatkosh_model.pt
python3 finetune_bharatkosh.py 12     # agreement pseudo-labels, no hand labels
python3 eval_bharatkosh.py            # both legs on the test split (--split dev, --census)
```

### Results

Two legs, as for NGT: one needs no labels, the other needs held-out labels.

**Leg 1 — label-free, on 60 fresh answers** (harvested after the fine-tune ran,
never labelled). How often does a single render read the same as its group's
vote?

| model | render = vote | unanimous answers |
|---|---|---|
| synthetic only | 275/300 (91.7%) | 42/60 (70.0%) |
| **+ agreement fine-tune** | **297/300 (99.0%)** | **57/60 (95.0%)** |

"Fresh" is load-bearing. On the 246 groups the fine-tune trained on, agreement
rising is memorisation by construction, and the 21 it rejected were chosen *by*
disagreement — folding those 21 into the "never trained on" set dragged the
synthetic model to 82.5%, against 91.7% on fresh answers alone.
`finetune_bharatkosh.py` records both sets in `bharatkosh_pseudo.json`, and the
eval prints the fresh line separately.

**Leg 2 — 24 held-out hand-labelled answers**, voted over K renders (K < 5
averaged over every K-subset of the five):

| K renders | synthetic only | folded | **+ fine-tune** | **folded** |
|---|---|---|---|---|
| 1 | 96/120 (80.0%) | 84.2% | 99/120 (82.5%) | 86.7% |
| 2 | 83.3% | 87.5% | 83.3% | 87.5% |
| 3 | 83.3% | 87.5% | 83.3% | 87.5% |
| 4 | 83.3% | 87.5% | 83.3% | 87.5% |
| 5 | 20/24 (83.3%) | 21/24 (87.5%) | **20/24 (83.3%)** | **21/24 (87.5%)** |

At K = 5 that is 140/144 characters (97.2%). The 9 `dev` answers read 7/9 voted
throughout.

### What the vote bought, and what it could not

The design's testable claim was that voted accuracy rises steeply with K,
because renders are independent draws. **On the labelled answers it does not:**
+3.3 points from K = 1 to K = 2, then flat. The design named that outcome in
advance as the one that rules out "more votes" as the lever.

The four remaining errors show why: `7→Z`, `r→t`, `r→f` and `u→U` (case).
**Every render of its answer shares each one**, at vote confidence 1.00. Voting
removes *render* noise — the leg-1 disagreements, a glyph cut by a bar in one
render and whole in the next — and has nothing to say about a confusion the
model makes on every drawing. Nor can the fine-tune: its labels are the model's
own votes, so it can teach one render to agree with the vote (91.7% → 99.0%
above) but never correct a unanimous mistake. That is exactly the pattern in the
table: K = 1 caught up with K = 5, and K = 5 did not move.

Two consequences:

- **Confidence cannot gate these errors.** All four wrong reads score 1.00. The
  retry that helps is a *new answer* after the portal rejects a submission, not
  another look at the same one. If answers are independent at the measured
  83.3%, that is ~97% within two submissions and ~99.5% within three — derived,
  not measured. `solve_bharatkosh_with_rerender` still earns its keep on the
  render-noise errors, and costs one fetch whenever the first render is
  confident, which after the fine-tune is most of the time.
- **Some of the four may be my misreads.** They are the pairs a human also
  confuses on this image (`r`/`t`/`f`, `7`/`Z`, `u`/`U`), and unlike NGT, whose
  labels were checked against libgd's font source, this font mix has no
  independent ground truth. The labels stand as first read, and the score is
  reported as measured. Either way the next lever is more (and adjudicated)
  labels or a closer generator, not more votes.

### Endpoint behaviour (measured)

- **No request gate.** No UA, an empty UA, `curl/8.x` and `python-requests/2.31`
  all get 200; no cookie or referer is needed for a first fetch. Another posture
  again — so, again, no header recipe was carried over.
- **No rate limit hit.** 1500 requests at 2 s spacing drew zero blocks. The trip
  point was not searched for.
- **Session-bound (inferred).** `ASP.NET_SessionId` is set on the first fetch and
  persists; `New=0` re-renders what that session holds. So one jar per answer —
  `download_bharatkosh.py` takes a fresh jar per group — and a live caller should
  fetch, re-render and submit through one jar. How the answer is submitted is
  deliberately not documented.
- A `curl` timeout can return a **truncated PNG** that still starts with the
  magic; three such renders were caught by a failing eval. The harvester now
  requires the `IEND` chunk.

### Caveat: case, and the submit contract

The read is case-sensitive, and whether the portal validates case is unknown —
finding out means posting to a live form. Hence the two columns above. There is
no `AMBIGUOUS` entry to retry around, unlike MCA: the case-pair letters are in
most reads, so skipping them would skip most captchas, and case caused only one
of the test errors.

---

## Self-improvement loop

Captcha generators change without warning, and the failure is silent: the model
keeps returning confident nonsense and the scraper simply stops finding results.
`selfimprove.py` is built around that risk.

```bash
python3 selfimprove.py check                 # drift + regression, exit 1 on trouble
python3 selfimprove.py harvest --kind gst --n 200
python3 selfimprove.py adapt   --kind gst    # self-train on confident pseudo-labels
python3 selfimprove.py report
```

Three properties matter more than the automation itself:

**`adapt` cannot make things worse.** It self-trains on high-confidence pseudo-
labels but keeps the new weights *only* if the held-out labelled set does not
regress; otherwise it restores the backup and exits non-zero. Pseudo-labelling
drifts into reinforcing its own mistakes, so an ungated loop is worse than none.

**Confidence is never treated as accuracy.** GST reads above 0.99 confidence
were still only 88% correct. Every accuracy claim comes from human labels.

**Accuracy is measured on the held-out split only.** Scoring all labels would
include images the model was fine-tuned on and has memorised — MCA reads 96.5%
over all 395 labels versus 75.0% on its 44 held-out ones. A detector built on
the inflated number stays green while real accuracy falls.

`check` needs no labels at all to catch the common case: it watches served image
size, valid-length rate, charset validity, and confidence against the previous
run, all recorded in `selfimprove_state.json`.

---

## Programmatic use

`solver/api.py` is a CPU, in-process API — no network, only needs
torch/numpy/pillow (scipy is training-only). See `examples/ecourts_securimage.py`.

```python
from solver.api import warmup, solve_bytes, solve_with_retry

warmup(securimage=True, gst=True)            # load models once at startup
text, conf, kind = solve_bytes(image_bytes)  # ('6yyzch', 0.998, 'securimage')

def fetch():                                 # re-request on the SAME session
    return session.get(url, params={"_": time.time()}).content
code, conf, kind, tries = solve_with_retry(fetch, min_conf=0.90, kind="securimage")
```

Routing is by native image size: 150×40 → `bharatkosh`, 150×42 → `itat`, 150×50 → `epfo`, 182×50 →
`gst`, 200×60 → `kaveri`, 200×80 → `mca` / `mca2` (by colour count), 215×80 → `securimage`, 225×80 →
`udyam`. The one exception is 120×40, shared by `gstat` and `ngt` and resolved
by content — gstat's ink is `#333` and never pure black, NGT's is.

Bharatkosh reads best from several renders of one answer, so it has its own
helper. `fetch(new)` must request `?New=1` when `new` is true and `?New=0`
otherwise, on the session the form will be submitted through:

```python
from solver.api import solve_bharatkosh_with_rerender

def fetch(new):
    return session.get(URL, params={"New": 1 if new else 0}).content
code, conf, renders, texts = solve_bharatkosh_with_rerender(fetch, min_conf=0.90)
```

It spends re-renders before new texts (a re-render never changes the answer),
and the read it returns always belongs to the text the session holds.

Securimage is **session-bound**: each captcha request rotates the server-side
code, so only the most recently fetched captcha is valid to submit.
`solve_with_retry` returns the last read via the same `fetch` session — submit it
before fetching again. The GST captcha behaves the same way.

---

## Layout

- `captcha_solver/` — the installable public API (`identify`, `solve`,
  `solve_with_retry`, `solve_url`, `warmup`, CLI); `setup.cfg` installs
  `solver/` inside it as `captcha_solver.engine`
- `solver/` — renderers, models, decode, pipeline, `api.py`
- `train_securimage.py`, `train_gst.py`, `train_mca.py`, `train_epfo.py`,
  `train_itat.py`, `train_bharatkosh.py`, `train.py`, `gen_corpus.py`,
  `finetune_gst.py`, `finetune_mca.py`, `finetune_itat.py`,
  `finetune_bharatkosh.py`
- High Courts: `download_hc.py`, `finalize_hc_labels.py`, `mkglyphs_gujhc.py`,
  `mkglyphs_madhc.py`, `train_calhc.py`, `eval_hc.py` (see the section below)
- ITAT's 2026 format: `train_itat2.py`, `finetune_itat2.py` (labels pinned by
  `finalize_hc_labels.py itat2`, scored by `eval_hc.py itat2`)
- `mkglyphs_udyam.py`, `mkglyphs_ngt.py` — rebuild the Udyam / NGT glyph
  libraries from a corpus (Kaveri's equivalent lives in
  `solver.kaveri.extract_sprites`)
- `selfimprove.py` — drift detection and gated self-training
- `eval_ngt.py`, `eval_securimage.py`, `eval_gst.py`, `eval_mca.py`, `eval_epfo.py`,
  `eval_kaveri.py`, `eval_udyam.py`, `eval_itat.py`, `eval_bharatkosh.py`
- `download_ngt.py`, `download_gst.py`, `download_mca.py`, `download_epfo.py`,
  `download_securimage.py`, `download_kaveri.py`, `download_udyam.py`,
  `download_itat.py`, `download_bharatkosh.py`
- `tests/` — `python3 -m unittest discover -s tests -v`
- `tests/gdfontgiant_alnum.json` — the 36 alphanumeric bitmaps of GD's built-in
  font 5, transcribed from libgd `src/gdfontg.c` (original BDF copyright Libor
  Skarvada). Reference data for verifying the NGT labels; the reader itself does
  not use it.
- `examples/ecourts_securimage.py`
- `fonts/AHGBold.ttf` — Alte Haas Grotesk Bold (via the Securimage project)
- `fonts/DejaVu*.ttf` — DejaVu fonts (Bitstream Vera / Arev licence,
  `fonts/DejaVu-LICENSE`), used by the GST, MCA and ITAT renderers
- `fonts/DejaVuSansMono.ttf` — DejaVu Sans Mono 2.37 (same licence), the
  Gujarat HC font
- `fonts/mews/` — the six fonts bundled with mewebstudio/captcha (OFL / Apache
  2.0 / Ubuntu Font Licence, licence files alongside), used by the Calcutta HC
  renderer at training time only
- the Bharatkosh renderer loads Windows core faces (Arial, Verdana, Tahoma, …)
  from `/System/Library/Fonts/Supplemental` by path at *training* time only; they
  are not redistributed here, and inference never touches a font


## India public green GIF readers (`hrmut`, `mhigr`)

These readers cover six glyphs using individual pixel templates. HR's red
channel isolates white text; a 128 threshold absorbs GIF palette/subpixel
variation. MH's dark-green foreground is separated from the brighter speckle.
The cover checks the whole ink map, with a distinct-word margin; it never looks
up a full captcha answer. The libraries contain **train glyphs only**.

Two independent, shuffled visual passes supplied all labels. Disagreements were
re-viewed at pixel scale; four HR adjudications are recorded separately. No
solver outputs supplied labels. HR fetched 150 images, dropping 28 unreadable
I/l cases: 82 train / 10 validation / **30 final test**. IGR fetched 119 images
(120 attempts, one HTTP 503): 79 / 10 / **30 final test**, no unreadable drops.
Collection was one worker, image-URL GETs only, at least three seconds apart.
A 503 stopped IGR collection; one attempt resumed after a 30-minute pause.

The README table's replay uses ten disjoint three-image groups from the pinned
final test split. The helper stops at the first confident read and is compared
to **that image's** label; it cannot choose a correct answer with an oracle.
Average images used: HR **1.2**, IGR **1.4**. Accepted single-image precision was
21/22 and 17/17 respectively. These are offline policy replays on fresh collected
images, **not live form acceptance rates**. Single-shot accuracy excludes the
explicit unreadable drops. HR's indistinguishable I/l bars force a refresh.

**DSNakal (Dec 2026).** `jamabandi.nic.in/DSNakal/Captcha` serves the same
generator as the mutation page (60×20 GIF, white Arial Bold on `#008000`).
The October library read it at only 26/33. It was built from 82 images, and
GDI's sub-pixel positions give glyph widths it had never seen (a 4 px `t`, for
instance). Fixing that took more train glyphs, not a new reader. 120 DSNakal
images were fetched, one worker at ≥3 s spacing, logged as kind
`hrmut_dsnakal` in the ledger. They were labelled in two blind passes (one
disagreement, adjudicated at pixel scale), and the 24 with an `I`/`l` bar were
dropped. The first 40 fetches were pinned as `test_dsnakal` (33 readable)
before any of them were trained on. The other 63 joined the train split
(145 images, 262 glyph variants).

| held-out set | Oct library (82 train) | Dec library (145 train) |
|---|---|---|
| original test (30) | 27/30; gated reads 22/22 correct | **30/30**; gated reads **28/28** correct |
| `test_dsnakal` (33) | 26/33; gated reads 21/22 correct | **33/33**; gated reads **29/29** correct |
| validation (10) | 8/10 | 9/10 |

The re-score also turned up a test label error. Both original passes had
labelled `hrmut_032` as `CKq6my`, but its pixels show `CKg6mv` (a closed
descender bowl, and no ink below the baseline on the last glyph). It is
corrected in `hrmut_adjudication.json`, and both columns above use the
corrected label. About 20% of DSNakal images contain an `I`/`l` bar. Those
score 0 and force a re-fetch, just as they do on the mutation page. Eight
fresh live reads: 6 cleared the gate (all correct), and 2 asked for a
re-fetch.

Use `solve_with_retry(..., kind="hrmut", max_tries=3, min_conf=0.97)` or
`kind="mhigr", min_conf=0.90`. The helper enforces HR's 0.97 floor, including
auto-routing; a final exhausted read may still be below threshold, so a caller
must check confidence before submitting. Fetch through the form's current
session and submit the last fetched answer before any refresh.

`finalize_india_labels.py` pins the split and preserves an existing final test
when more training images are labelled. It also pins `test_dsnakal` for `hrmut`
(`eval_india.py hrmut --split test_dsnakal`). `mkglyphs_india.py KIND --font FONT`
uses matching Arial Bold (HR) / Arial (MH) solely for initial train glyph
boundaries; forced-label cover refines them. No licensed font or raw image is
shipped. `eval_india.py KIND` and `selfimprove.py check --kinds hrmut mhigr`
report held-out accuracy. Neither reader has weights to pseudo-train.

Image-only collection is available through `download_india.py KIND N DIR` with
`HRMUT_CAPTCHA_URL` / `MHIGR_CAPTCHA_URL` set to an authorized public image URL.
It refuses more than 150 cumulative attempts per kind and stops on any error.
Do not run a second collector or use it against login/OTP pages.


## High Court readers (`gujhc`, `madhc`, `calhc`, `karhc`)

Four High Court case-status captchas, each from a different generator. Each
was identified from its own pixels before any reader was chosen.

| kind | endpoint | generator |
|---|---|---|
| gujhc | `gujarathc-casestatus.nic.in/gujarathc/CaptchaServlet?ct=S` | Java SimpleCaptcha |
| madhc | `hcmadras.tn.gov.in/securimage_show.php?namespace=contact&…` | PHP Securimage, digits, no warp |
| calhc | `www.calcuttahighcourt.gov.in/captcha/default?<8 random>` | Laravel mews/captcha (old release) |
| karhc | `judiciary.karnataka.gov.in/captcha.php` | PHP GD `imagestring` font 5 |

**Endpoint behaviour (measured).** Gujarat answers 200 with an *empty* body
unless `ct=S` is present; the page's `MainPage.js` builds
`CaptchaServlet?ct=S&tm=<ms>`. It also drops kept-alive connections every few
dozen requests. Karnataka speaks **TLS 1.3 only**, so a Python linked against
LibreSSL 2.8 (the macOS system `python3`) fails with
`TLSV1_ALERT_PROTOCOL_VERSION`. Its JPEG is served as `text/html`, so sniff the
magic. None of the four gates on user agent. `download_hc.py KIND N DIR`
collects at one request per 3 s and stops on any non-image response.

**gujhc: an additive cover in the green channel.** SimpleCaptcha's
`DefaultWordRenderer` draws DejaVu Sans Mono 40 from x = round(0.05·W) = 10 on
baseline H − round(0.25·H) = 37. It advances each pen by
`(int) getVisualBounds().getWidth()`, the truncated *outline* width, which
`mkglyphs_gujhc.py` computes from the font file. Truncation reads validation
10/10 against 1/10 for rounding, so every pen position follows from the
characters. All three ink colours have green = 0, so `−log(G/247)` sums the
glyphs whatever the draw order. The noise line, an aliased 4 px polygon from
x=0 to x=W, is fitted on the text-free margins and masked out. Errors are
scored in transmittance, because −log clips on opaque pixels. `z` occurs 0
times in 760 labelled characters (≈21 expected), so it is excluded.
Low-confidence reads are almost all `h`/`n` or `t`/`l` where the line covers
the distinguishing stroke; retry those.

**madhc: −log makes overlaps add.** Securimage draws AHGBold digits at 32 px
(24 pt at GD's 96 dpi), #323232 at 80% opacity, baseline 41. It steps by each
glyph's ink box minus 0–2 px (13/15/17 px; 11/13/15 after a `1`). One layer
reads 91 and two overlapping layers read ≈58, so `−log((I−50)/205)` turns
overlapping digits into a sum. The reader is a beam search over digit and pen
position. Templates start as FreeType renders and are median-refined on the
train split, because GD hints `1` a pixel differently.

**calhc: a CRNN trained on a renderer port.** Per character, mews picks one
of its six bundled fonts, size `rand(26,36)`, angle `rand(−15,15)`, and pins the
upper-left of GD's `imagettfbbox` to `(4 + k·116/6, 6)`. That box's top is
not the glyph's ink top. Real ascender and x-height glyphs share a baseline,
and x-height tops sit 5 px lower, so `solver/calhc.py` hangs glyphs from each
font's cap height. That one fix took real char accuracy from 68% to 93% at
epoch 2. The site keeps `sensitive` off: mews lowercases both the drawn text
and the submission, and the default character list removes `0 1 5 i k l o s v
w`, so no homoglyph pair can occur. The background is flat #c4c4c4 with no noise
lines, saved as libgd JPEG q75 4:2:0. Training is synthetic-only
(`train_calhc.py`). Real labels only pick the checkpoint, and only non-test ones.

**karhc: six bitmap lookups.** GD's font 5 (gdFontGiant, 9×15) sits at origin
(25, 0) in every harvested image. The reader matches each cell against the
bitmaps transcribed from libgd's `src/gdfontg.c`, so no template was learned
from an image. Confidence is the margin to the runner-up digit relative to the
two bitmaps' distance, capped by fit. JPEG blur holds clean reads near 0.85–0.9,
so the gate is 0.70.

**Labels and splits.** Each kind had two independent blind visual passes (no
reader output consulted), and disagreements were re-viewed at pixel scale.
madhc: 80 images, 0 disagreements. gujhc: 152, 0. karhc: 64, 0. calhc: 80, with
4 dropped as unreadable to both labellers (a/q stems merged into a neighbour, a
Khand g/9, a glyph hidden under a bold `m`), recorded in
`calhc_adjudication.json`. `finalize_hc_labels.py` pins 30 test and 10
validation images per kind by filename; later labels only join train. Gates
(`solver.api.GATES`) were chosen on validation.

**Caveats.** Thirty test images per kind can show that errors are rare, not
how rare. 30/30 bounds the true exact rate at ≥ 90% (95% one-sided). The
label-free legs (`eval_hc.py`, every harvested image) are the larger
measurement, but a confident wrong read cannot appear in them. Unreadable
Calcutta images exist in production too. They should come back below the
gate, and the caller should then fetch a new captcha on the same session.

```bash
python3 eval_hc.py gujhc            # labelled test leg + label-free leg
python3 selfimprove.py check --kinds gujhc madhc calhc karhc
```


## ITAT's October 2026 format (`itat2`)

ITAT re-tuned its captcha in October 2026. `itat.gov.in/captcha/show` now
serves **150×38** instead of 150×42. `identify` routes the new size to
`itat2`. The old `itat` reader still handles 150×42 in case the old format
comes back. The strict size check is how the change was caught: the package
raised `UnsupportedCaptcha` instead of returning confident nonsense.

Same family as before: CodeIgniter/GD, near-black glyphs each rotated on its
own, and light-blue lines and speckle drawn over the text, so the same darkness
projection separates the ink. Nearly every measurement moved, though. Glyphs
are about 21 px tall (was 28.6), there is half the ink (197 px vs 421), ink
columns cover 43% of the word span (was 67%), and line pixels cover 54% of the
frame. `solver/itat2.py` re-tunes the renderer to those numbers, measured on
100 real images, and picks a face per glyph from 11 bundled fonts, since the
real faces are unidentified and vary glyph to glyph.

Labels: 192 images had two blind passes plus a third-reader adjudication of
the 50 disputes. **14 were dropped.** Two were unreadable. Twelve hinged on a
flat-topped 3 vs 5, which this generator draws almost identically: the
adjudicator's rule for them conflicted with a 5 both labellers agreed on, so
none of those calls was trusted. The census (852 agreed characters) never shows
`O` or `0`, so the charset is the other 34. Unlike the old format, it includes
`1`, `I` and `L`.

Training: 13 synthetic epochs read real images at only 73% char, mostly
systematic font misses (the "dagger" `I`→`1`, the spurred `G`→`Q`, `J`→`1`).
A 30-epoch fine-tune on 128 real train labels, with jittered copies mixed with
fresh synthetic and the epoch chosen on 20 validation images, took that to the
held-out **27/30 exact, 175/180 characters**.

**Confidence is weak here; use `submit`.** On test, all three wrong reads
scored below the 0.90 gate (27/27 accepted were right). On validation, 3 of 19
accepted reads were wrong at 0.91–0.99. Across both splits about 93% of
accepted reads are correct. The retry that fixes the rest is the portal
rejecting the answer, so call `solve_with_retry(fetch, submit)`.

```bash
python3 train_itat2.py 13 && python3 finetune_itat2.py 30
python3 eval_hc.py itat2
```

## MCA's November 2026 format (`mca2`)

`www.mca.gov.in/bin/mca/generateCaptchaWithHMAC` switched generators in Nov
2026 without changing size, so 200×80 is now split by content: the old image is
exactly three flat colours, the new one ~1700 (measured: old corpus ≤ 3, new ≥
316 across 398 + 400 images). The old `mca` reader stays for the old format.

Composition: background (242,244,246), a pale rounded border, pale speckle;
six glyphs, each in one of six palette hues (blue, green, dark green, crimson,
navy, purple), a DejaVu-Sans-like face in plain/bold/oblique, ~14 px cap
height, in fixed slots at x ≈ 24 + 30·i (±7 px) at random heights; three wavy
polylines drawn **over** the text (one can hide a `T`'s whole crossbar); a soft
blur over everything. Every hue has min(R,G,B) ≈ 50–80, so the darkness map
`1 − min(R,G,B)/255` weighs all six equally. The census over 237 labels never
shows `0 1 5 8 I O`; the charset is the other 30.

Reader: glyphs never overlap and sit in fixed slots, so one small CNN classifies
a 40-px window around each slot (three shifted windows averaged). A CRNN+CTC
over the same input stayed at the blank-only plateau for 13 epochs; the slot
classifier reached 24/25 validation after one. Trained on 144k synthetic slot
windows plus the 152 real train captchas at random ±6 px shifts.

Labels: 237 read by eye; the 60-image test block (n0060–n0119) was labelled
cold before any model existed. The accessibility WAV is an independent second
reader: Whisper-small transcribed each test clip, and the one non-sound-alike
disagreement (n0075, `J` vs `T`) was re-examined and corrected to `T`; n0112's
`K` was corrected to `Y` after the model and the audio both read `Y` and a zoom
confirmed it. Both corrections are recorded in `mca2_ambiguous.json`. The WAV
clips are not byte-identical across instances, so audio is a cross-check, not a
shortcut.

Result on the pinned test split: **59/60 exact, 359/360 characters**; the miss
(`K`→`Y`) scored 0.45. Gate 0.80 (validation: 25/25 correct, lowest 0.845)
accepts 55/60 test reads, all correct. Six fresh live captchas read 6/6.

```bash
python3 download_mca2.py 400 mca2_raw
python3 train_mca2.py 12            # selects on validation, scores test once
python3 eval_mca2.py test
```

### HP RERA document captcha

`solver.hprera.solve_image(image_bytes)` reads the public ViewOpenFile 130x35
challenge using local Arial glyph coverage and a local Tesseract fallback.
It returns `(answer, confidence)` without network calls or training writes.
The caller must verify the answer through the portal's ViewValidatedFile form,
preserving the session, hidden Path and anti-forgery token in memory.

The document mirror imports this reader directly, as it does the other RERA
readers. Run the server-verified evaluation from the mirror directory:

```sh
python3 -B /Users/deveshrohan/Downloads/captcha-solver/solver/hprera_eval.py --samples 30
```

It uses the mirror's shared host lock and 1.5-second pacing. Captcha images and
answers stay in memory; recognized document prefixes are buffered in memory and
discarded, with a 16 MiB cap on other responses. No S3 upload or manifest write is performed. Accuracy, distinct challenge
count, transport-unverified cases and the frozen reader hash are recorded in
`docs/runtime/round4-hp-captcha-eval.json`; the Round 4 mirror report includes the
live result. To isolate the measurement, stop the HP mirror worker first with
`docs/hp.STOP`, then remove that file after evaluation.


## Readers collected from other projects (`k2`, `cersai`, `aphc`, `hrrera`, `pbrera`, `hprera`)

On 2026-11-03 the whole disk was searched for captcha-solving code outside
this repo. These six readers were brought in from it. Each one is
offline and routed by image size like the rest.

| kind | came from | captcha URL |
|---|---|---|
| k2 | blrMent `scripts/local/captcha-solver/solver/k2.py` | `k2.karnataka.gov.in/wps/PA_*/CustomSimpleCaptchaServlet` |
| cersai | blrMent `scripts/local/records/captcha.py` + `captcha-lab/` | `www.cersai.org.in/CERSAI/captcha.jpg` (after `home.prg`) |
| aphc | litigation-corpus `crawlers/aphc_site.py:read_captcha` | `digi-courts.aphc.ap.gov.in/csis_ap/loadCaptcha?date=<ms>` |
| hrrera, pbrera, hprera | blrMent-corpus `rera-states/` harvesters (files already in `solver/`) | per state portal |

**k2 and gujhc share 200×50.** `_route_200x50` tells them apart. K2 is an
RGBA PNG whose ink is the alpha channel. Gujarat HC is opaque RGB with a mean
of at least 176. A K2 image whose alpha was stripped is entirely black, so it
still routes to k2 and reads as unreadable. Pass native bytes: a K2
screenshot (201×51) is refused, not guessed.

**cersai** labels are the source project's 100 human transcriptions, with
the same frozen 60/40 split (`cersai_split.json`). The templates come from
the 60 training captures only. Goa RERA is also 200×45; it is not wired
(see below), so that size routes to cersai.

**aphc** returns the sum, not the expression. `solver.aphc.read(image)`
gives `('77plus8', 85, worst_px)`. Confidence is `1 - worst/60`. The source
refused a read above 30 px, which is the 0.5 gate.

**RERA.** The readers in `solver/*rera*.py` belong to the RERA harvesters,
which import them directly and keep writing new train glyphs
(`add_accepted` / `learn` rewrite `*_glyphs.json`). The package wires three
of them, read-only:

* `hrrera` serves every 130×40 NIC PHP GD portal (Haryana, J&K, Assam).
  `asrera` and `jkrera` are the same reader. On 60 server-accepted captures
  from each state, `hrrera` alone reads 180/180 above its gate. Its
  Tesseract fallback scores 0.5, so it can never pass the 0.95 gate, and the
  kind works without Tesseract installed.
* `pbrera` is Tesseract voting over four thresholds. Confidence is
  votes/4.
* `hprera` is an Arial glyph cover with a Tesseract fallback.

The gold labels for hrrera and pbrera are answers the portal accepted for
these same readers. That proves they agree with the portal, but it is
survivor-biased, so the live accept rates in the table are the honest
numbers.

The harvesters' own `uprera`, `tgrera` and `garera` readers were weak live
(11%, 63% and 6% accepted), so they are not wired. New readers replace them
(see the next section). `cgrera` is not wired either: CG's code is generated
in the browser, so there is no image to read.

```sh
python3 download_hc.py aphc 40 aphc_raw        # 1.5-3 s between images
python3 -m pytest tests/test_more_readers.py   # real-image tests skip without *_raw/
```

## Readers built for the remaining portals (`dcourts`, `sci`, `cestat`, `mcacdm`, `tgrera`, `garera`, `uprera`)

The other projects read these with Tesseract or Claude vision, or had weak
readers. Each one was rebuilt here from its own captures, labelled by eye or
accepted by the server. Each has its own `*_labels.json`, `*_split.json` and
`*_eval.json`. Templates and fine-tunes come from the train split only.

| kind | captcha URL | generator |
|---|---|---|
| dcourts | `https://<district>.dcourts.gov.in/?_siwp_captcha&id=<scid>` | securimage-wp plugin defaults (Securimage 4.0.0-RC2) |
| sci | `https://www.sci.gov.in/?_siwp_captcha&id=<scid>` | securimage-wp, math mode |
| cestat | `https://cestat.gov.in/captcha?rand=<r>` (after `/casestatus`) | GD `imagettftext`, Latin Modern Roman 10 Bold |
| mcacdm | `https://mcacdm.nic.in/captcha.php?context=company\|llp` | GD `imagestring`, font 5 |
| tgrera | `https://rerait.telangana.gov.in/SearchList/SearchCaptcha` | Times Italic on a dot lattice |
| garera | `https://rera.goa.gov.in/reraApp/captcha.jpg?x=<ns>` | Arial Italic, no antialiasing |
| uprera | `up-rera.in` MSCaptcha `CaptchaImage` | MSCaptcha |

**District courts.** The S3WaaS district sites run the securimage-wp plugin
on its defaults, checked against the plugin's source. They are 225×85, with 5
characters from `abcdefghijkmnopqrstuvwxzyABCDEFGHJKLMNPQRSTUVWXZY0123456789`
in AHGBold, a `#F2F2F2` background, and text, lines and noise all in
`#7D7D7D`. `solver/dcourts.render` is a line-by-line port of Securimage 4's
`doImage`. A CRNN is pretrained on fresh renders and then fine-tuned on
eye-labelled real ones.

Validation ignores case, so the reader predicts 36 case-folded classes.
Three facts about the portal shape how it is fetched and read:

* **The code is sticky.** Re-fetching the same `scid` re-renders the same
  code with a new warp, noise and lines, and a wrong guess doesn't change it.
  The reader votes across renders (`solve_group`). The retry loop also tries
  runner-up readings after a rejection.
* **The page is cached.** Every visitor sees one `scid` until the cache turns
  over. The plugin makes a new code for any 40-hex id it doesn't know, which is
  how `download_dcourts.py` collects distinct codes.
* **`g`/`9` and `o`/`0` are hard even by eye.** Codes that stayed ambiguous
  across four renders were left unlabelled (`dcourts_skipped.json`) rather
  than guessed.

Training needs a CPU pass. BatchNorm running statistics come out wrong when
this model trains on MPS here: training loss fell to 0.1 while eval-mode
accuracy fell to 2%. So `train_dcourts.py` recomputes them on CPU from fresh
renders before every evaluation and save.

Measured on 40 held-out codes, 160 renders, all labelled by eye
(`dcourts_eval.json`):

| | result |
|---|---|
| one render | 151/160 exact (94.4%), 98.9% of characters |
| voted over 2 / 3 / 4 renders | 39/40 codes |
| 3 renders + runner-up guesses (`solve_with_retry` with `submit`) | 40/40 within 2 submissions |

The miss is `g` read as `9`. The right word was the runner-up, at 0.31.
Pretraining on renders alone reached 97.4% exact on the non-test real
renders. Fine-tuning on 93 eye-labelled codes left the test numbers
unchanged, and that model is the one shipped. The gate is 0.5, set on the
val split.

**Supreme Court.** It is the same plugin in math mode: `a + b` or `a - b`,
with a from 1 to 10 and b from 1 to 5, so results run from 1 to 14 and are
never negative. Each glyph has its own size and tilt. The reader splits the
image into pieces of ink. It decides the operator by shape: a `+` has a
column-ink peak and a `-` is flat. It reads each digit by nearest exemplars,
using its bitmap, box size and holes. A `10` written as one joined piece is
its own class. The plain page is cached, so add `?nc=<random>` for a fresh
`scid`.

**CESTAT** draws 6 characters at fixed 23 px pens, but the image is only 100
px wide, so characters 5 and 6 fall outside it. The reader returns the 4 that
are visible. The case-status page's own script fills the captcha field with
`111111`, so the site looks like it does not check it.

**MCA CDM** is libgd's built-in font 5 at origin (30, 10). The digit and
lowercase cells match libgd's own bitmaps byte for byte. `context=company`
and `context=llp` render the same. The host is TLS 1.3 only.

**RERA (TG, GA, UP).** TG is model-free, and its test set includes 14 answers
the server accepted. GA's CNN also got 10/10 accepted on the live search. GA
returns `l` for the `I`/`l` bar, and the portal accepted `l` every time. For UP,
wait about 4 s before submitting: MSCaptcha rejects fast answers, even
correct ones. Its remaining errors are small glyphs (`E`/`F`, `V`/`Y`, `3`/`9`).

```sh
python3 download_dcourts.py 40 4 kota      # one process per host; 1.5 s pacing
python3 train_dcourts.py 12 && python3 finetune_dcourts.py 30 && python3 eval_dcourts.py
python3 download_sci.py 60 sci_raw && python3 eval_sci.py
python3 download_cestat.py 150 cestat_raw && python3 eval_cestat.py test
python3 download_mcacdm.py 150 mcacdm_raw
python3 download_rera.py ga 120 && python3 train_rera.py ga pretrain && python3 train_rera.py ga finetune
```
