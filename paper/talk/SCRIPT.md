# EuclidPOLISH — Hernquist group, Fri 4 Dec 2026 — speaker script

Prezi: prezi.com/p/edit/ijwjxcvn2znt (67 clicks). Backups: prezi.com/p/edit/k8ickaxxssgz (before the
11-30 Euclid card), prezi.com/p/edit/qxxfpaw6rggl (before the 11-29
restructure), prezi.com/p/edit/ccfvjh3y8k0b (before the 11-27 slide comments), prezi.com/p/edit/tde1zyrwwauy (before the 11-25 picture
pass), prezi.com/p/edit/tubunespdpok (before the 11-25 review pass), prezi.com/p/edit/0nzro8jentfl (pre-polish).
The same lines are in Prezi's Presenter view (frames/presenter_notes.py).
Target: ~16 min of talking, the last minute a live demo of the all-sky viewer, then questions.
`[n]` is the click that brings that view up. "→" means the click only fades in an image. All of a slide's text is
on screen when you arrive.

**Slide numbers.** Every zoom stop has a number badge in its top-right corner (the 35 stops, numbered as in Prezi's
sidebar; frames/slide_badges.py). On a return the badge lists every visit, earlier ones grey, the current one bold:
title 1→32, chart 2→6, survey card 3→9, survey window 4→8→30 (bottom-right corner there), quiz 16→19,
lenses 20→23, JWST 24→29. The grey-out rides on an existing click (Prezi's multi-object fade) while you are
elsewhere, so it costs no click.

**Slide style.** Titles bold black; body text one size (380 canvas units), fragments without trailing periods;
citations one smaller size; image labels Space Grotesk Bold, white with a black outline, top-left inside the image.
Teal (#0E8C7E) is the only accent (row numbers, "THIS.", the super-resolution arrow). Every card is a white tile
(frames/card_tile.py), title slide, finale, Next and QR included; only zooms into a picture (window, lenses, JWST
galaxies) fill the screen with the picture itself. Pictures are scaled to fill each card, leaving room for the words.

**The canvas.** Four left-aligned rows, each on a light panel under one summary point; the title slide and a big QR code
to the viewer sit on the right. The start view and the zoom-out at the end are the same frame: the summary.

1. Euclid's sharp, known PSF makes super-resolution possible *(surveys, Euclid, its PSF, lenses, super-resolution, radio)*
2. Simulated TNG50 skies pass for real Euclid data *(TNG50, artifacts, fake skies, the quiz)*
3. Trained only on them, POLISH resolves 2–3× finer detail, confirmed by JWST *(network, cat, lenses, JWST)*
4. Faint flux and bright stars remain; next: Euclid DR1 and JWST *(limitations, Next)*

---

## Opening: from this to THIS (0:00–1:00)

**[0] The canvas.** "Four points; we'll come back to them at the end."
**[1] From this… to THIS.** Euclid on the left, POLISHed on the right, both on arrival. Pause. "The same Euclid data,
POLISHed. Remember this galaxy; we'll check it against JWST at the end." [2] → the title and names over the POLISHed
galaxy: "Euclid is ESA's survey telescope: a third of the sky at nearly Hubble sharpness. Today: a network that makes
Euclid sharper still, trained only on TNG50 skies."

## Point 1: Euclid's sharp, known PSF makes super-resolution possible (1:00–6:30)

**[3] Every survey trades area for sharpness.** Say the point first. On screen: "Ground: wide, blurred" and "Space:
sharp, tiny". The chart: "Each dot is a survey. Up is sharper, right is wider. Nobody is in the top-right corner."

**[4] Each box is one survey's share of the sky.** "The big box is DSS2, photographic plates of the whole sky."
[5] → Pan-STARRS, three quarters. [6] → DES, an eighth.
**[7] Coverage: the 50″ window.** The Hubble box: "Hubble's widest survey, 1.6 deg²: this small." [8] → JWST's
widest, 0.5 deg²: smaller still.
**[9] Resolution: on the same window.** No camera move: JWST's picture of the window fades in, 0.06″. [10] → Hubble,
0.09″; [11] → DES, 0.9″; [12] → DSS2, 2″. "Same sky, forty years of telescopes. Area and sharpness never came together."
*(12-02: the old flight to a frame beside the window is gone, so every stop from here on is one lower than its
bracket.)*

**[13] Back to the chart: one survey breaks the trade.** [14] → the Euclid dot, alone in the empty corner: "What is it?"
**[15] Zoom into the dot: Euclid, ESA's survey telescope.** Picture of the spacecraft and five facts: launched July 2023,
at L2; 1.2 m mirror; VIS 0.1″ pixels, 0.16″ PSF; NISP Y, J, H; 14,000 deg² in six years. "DR1, public since November,
already covers 1,900."
**[16] Euclid against every survey, same window:** the window split down the spiral like the viewer's split, Euclid on
the left, every other survey on the right, one per click:
[17] → DSS2, 2″; [18] → Pan-STARRS, 1.1″; [19] → DES, 0.9″ ("Euclid beats every survey from the ground");
[20] → Hubble, 0.09″; [21] → JWST, 0.06″ ("only these two beat Euclid, and their fields are tiny").
**[22] The sky each one covers, all at once:** [23] → every survey's box nested in one picture, Euclid's in teal:
"Only the all-sky surveys cover more than Euclid; Hubble and JWST are dots."

**[24] Euclid's PSF: sharp, stable, known.** No text on the slide: top row the ground (DES), VIS, NISP Y, J, H at one
scale and stretch; bottom row VIS in five sky regions. "Five times sharper than DES, nearly the same across the sky:
a blur we know exactly over 14,000 square degrees."

**[25] Lenses: where resolution pays off.** Four lines on screen: rings weigh galaxies, dark matter included; time
delays measure H₀; double-source lenses test cosmology; ~170,000 Euclid lenses (Collett 2015), most a few PSF widths
across. "Even Euclid is not sharp enough for most of them."

**[26] Super-resolution: undo a known blur.** The diagram: Sky → Blur → Pixelation → Noise is what Euclid records; the
teal arrow back is super-resolution. "Plain deconvolution amplifies the noise. A network trained on simulated pairs
learns what skies look like and returns a finer grid. It needs the blur known exactly, and Euclid gives us that."
[27] → the radio panel, "POLISH already does it": "In radio the PSF is known exactly from the antenna layout, so
POLISH, from Liam's group, trains on simulations and works on real data. We bring it to Euclid."

## Point 2: Simulated TNG50 skies pass for real Euclid data (6:30–9:00)

**[28] The target: 1,154 TNG50-SKIRT galaxies.** Say the point first. "Real physics and real morphology, which is your
group's work. z ≈ 0, 100 pc per pixel. We take only the morphology; colors come from Q1." The 18 on the slide: spirals, bars, rings, edge-ons,
tidal tails, ellipticals.
**[29] The simulated target has its own artifacts.** Pictures only. Top: dust-box facets (up to 70% of a galaxy's light);
bottom: box cuts, slabs, grain. "Dust-box and box-cut galaxies are left out of training; slabs and grain we check for in
the outputs."
**[30] Each target becomes a realistic Euclid image.** Captions under each panel; [31] → measured PSF and 0.1″ pixels.
[32] → real Q1 noise and artifacts (each caption appears with its panel).
**[33] Which four are real?** Give the room ~5 s. [34] → "Half are simulated. If you can't tell them apart, neither
can the network."

## Point 3: Trained only on them, POLISH resolves 2–3× finer detail, confirmed by JWST (9:00–14:30)

**[35] One network: four bands in, a 2× finer grid out.** Say the point first. "A residual CNN, VIS + Y + J + H in, the
same four bands out on a 0.05″ grid. Arcsinh inputs at eight knees; 15 million steps, about 70 A100-hours."
**[36] It learned deconvolution, not galaxies.** "What did it learn? Put a cat through the same forward model."
[37]–[39] → target, Euclid, POLISHed. [40]–[42] → face close-up: Euclid, POLISHed, target. "It restores fur it has never
seen."
**[43]–[44] Back to the quiz:** [44] → all eight POLISHed: "Real or simulated, the network treats them the same way."
**[45] Lenses, POLISHed.** [46] → zoom the Q1 ring, [47] → POLISHed; [48] → NGC 6505, [49] → POLISHed. [50] back to the
slide, then the four DR1 systems flip in place: [51]–[54]. "All six, sharpened."
**[55] JWST confirms 2–3× finer detail.** Four galaxies, each as Euclid | POLISHed | JWST side by side; say it: "In H
band, POLISHed resolves detail down to ≈0.2″; Euclid, ≈0.7″" (the 0.16″ from before is the sharper VIS PSF). [56]–[59]
zoom to each galaxy in turn, all three panels at once (the last: a clumpy irregular beside a red spiral). [60] back to
the slide.
*(12-04: the JWST and POLISHed fades are gone, since the three now sit side by side; 67 clicks.)*

## Point 4: Faint flux and bright stars remain; next: Euclid DR1 and JWST (14:30–16:30)

**[61] Where it fails: two gaps in the training set.** Say the point first. Left (caption: "Real faint galaxies lose up to 9% of flux"; the plot is real Q1 galaxies, flux within 3″ of the center): "Faint galaxies lose up to ~9% of their
flux: our training noise was too correlated." Right (caption: "Saturated stars: spikes break into streaks"; the picture names the saturated core and a diffraction spike): a very bright DR1 star as Euclid sees it: "This model never saw stars
this bright in training." [62] → POLISHed: the star breaks into streaks with a dark center.
**[63] The title galaxy again.** "Remember this galaxy: the POLISHed one from the start." [64] → "And JWST, for comparison": Euclid, POLISHed and JWST side by side, one color stretch (no caption on the
slide; say it). Let it sit.
**[65] Next.** Two pictures: a POLISHed DR1 lens and a JWST spiral. "POLISH all of Euclid DR1, then the full survey, with the same network. And super-resolve JWST: the
same recipe with JWST's own PSF."
**[66] The QR code.** "The viewer already runs on DR1: scan it. In my last minute, let me show it." Switch to the browser
tab with the viewer open (Euclid DR1, model 285; 12-04: the link on the slide opens this galaxy):
https://www.euclidpolish.app/#ra=227.900193&dec=75.384036&z=0.5961&rel=dr1
Swipe Euclid ↔ POLISHed once, zoom into one galaxy, then come back.

## Close: the four points

**[67] The whole canvas.** Read the four points, one sentence each, then take questions. The QR code stays on screen.

---

### Delivery notes
- Open each row by saying its point; close by reading the four points on the whole canvas.
- Each slide title is the takeaway; say it first, then point at the evidence.
- Pause 2–3 s after each zoom so the room can orient before you talk (Prezi motion-sickness rule).
- Before the talk: open the viewer tab and let it load the first tiles (WebGPU warm-up), so the demo starts instantly.
- Practice out loud at least twice with a timer; the end-to-end target is 16 min before the demo.
