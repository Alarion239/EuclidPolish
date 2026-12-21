# Console usability: design

Four evaluators used the console for real tasks: a morning check, a training run, judging models, a first day.
The structure (nine workspaces, shareable addresses, one component kit, no job on opening a page) works and stays.
Three things do not work, and this round fixes them.

1. **The console states things it cannot know, or that are no longer true.** Offline it says "Nothing is running". It
   credits a result to "production" after production has changed. It ranks models on test fields that predate the
   current priors without saying so.
2. **It hides what decides.** Finished and failed runs, the age of the run log, milestones without a score, and the
   table that ranks the models are missing or far down the page.
3. **Repeating a run is not trustworthy.** Two training forms exist, a clone mixes in the last run's settings, and
   nothing shows what differs from the original.

## Principles

- **Say what is known, and since when.** A page that cannot see the cluster says "unknown", never "none".
- **One name per model.** `modelName(spec)` is the only place that names a model: "EuclidPOLISH 257 at 200k steps", or
  "257 @ 200k" where space is short. Production is a badge, never a name. A result of an earlier production names it.
- **The answer first.** Each page opens with what it is for, one sentence with the result, then the table or image
  that supports it. Controls and history come after.
- **Every problem carries its remedy.** A warning is one row: what is wrong, what it affects, one link to the page
  where a confirmed action fixes it.
- **One way to do each thing.** Training is set up on Models › Train only.
- **Words are explained where they stand.** One glossary feeds tooltips, the palette and the ? sheet.

What stays: every address (labels may change), every flag and file format, every JSON key (new keys are additions), no
job on opening a page, no pinned rows over images, a confirmation before every submission, light and dark themes.
Measured numbers do not change; only their display, their labels and what stands beside them do.

## Contracts between server and pages (all additions)

| Where | Added |
|---|---|
| `GET /ensemble/universal.json` | `test_fields: {generated_at, predates: [str]}` (what the fields predate, empty when current); per model `noise_model: str\|null`, `forked_from: {id, hours\|null}\|null`; `unscored: [{spec, model_id, step, final}]`, the local milestones without a score |
| `GET /api/experiments`, `/api/experiments/<id>` | `resolved: {<spec>: {model_id\|null, current_production: bool\|null}}` for each spec of the record; `null` when the record does not say |
| `GET /api/knee-attribution/<run>` | answers with the aggregates by default; `?fields=1` gives the old full payload; `GET …/<run>/samples?model=&field=` gives one field |
| `GET /api/system/loop` | per stage `severity: "blocks"\|"numbers"\|"display"\|null` and `action_label: str\|null`; the Models stage is `unknown` when the run log is older than two days |
| `GET /api/fasrc/history` | `log_updated_at: iso\|null`, `unknown_end: int`; per row `summary: str` (model, steps, what differs from the recipe) and `failure: str\|null` (one plain sentence) |
| `POST /api/fasrc/history/import` | a job the user starts and confirms: reads the user's accounting records and run folders on the cluster and adds the missing rows, marked `source: "cluster"`. It only reads there |
| resource advice | takes `partition`; times come from runs on that partition when there are two or more, otherwise lower confidence and `measured_on` |

## Work packages

Foundation: **words** (glossary, `Term`, `modelName`, page descriptions, palette, rail), **kit** (chart text, popover
focus, the FASRC popover, job tray), **truth** (model and experiment payloads), **runlog** (history, loop, advice,
import). Then pages: **home-runs**, **train**, **models**, **sky**, **viewer-figures**, **synthetic-rest**. Each package
owns its files. Independent reviewers check each round, and the four evaluators' tasks are repeated at the end.

## Display choices

- The image viewer matches surface brightness between tiers of different pixel size by default on real sky, with a
  visible switch. Otherwise an SR frame looks four times fainter than its input. Readouts and exports stay in e⁻ per
  native pixel, and a saved choice of the user wins.
- Chart text is sans with tabular figures at 12 px: the dotted zero of the mono font reads as an 8 on a 1× screen.
