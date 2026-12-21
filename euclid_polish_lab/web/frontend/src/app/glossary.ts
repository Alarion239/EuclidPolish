/* The console's own words, defined once: <Term id> (ui/Term.tsx), the
 * palette's "Words" group and the ? sheet all read this list. Each text is two
 * or three short sentences that must agree with the code that computes the
 * thing (eval/knee_psnr.py, eval/real_metrics.py, eval/jwst_resolution.py,
 * web/viewer/synthetic_records.py, …). */

export type GlossaryEntry = {
  id: string;
  term: string;
  /** Other spellings the palette finds the word by. */
  aliases: string[];
  text: string;
  /** The page where the word matters. */
  link?: string;
};

export const GLOSSARY = [
  {
    id: "euclidpolish", term: "EuclidPOLISH", aliases: ["model", "universal", "multi-knee", "network"],
    text: "This project's model: a network that turns four-band Euclid images at 0.1″ into sharper ones at 0.05″. It reads its input through several asinh knees at once and returns electrons, so faint light and bright cores both count.",
    link: "/models/universal",
  },
  {
    id: "polish", term: "POLISH", aliases: ["baseline", "single knee", "published method"],
    text: "The published super-resolution method EuclidPOLISH grew from (Connor et al. 2022). It reads an image in one brightness stretch and returns it in the same one.",
    link: "/models/train",
  },
  {
    id: "knee", term: "Knee", aliases: ["asinh knee", "stretch"],
    text: "The brightness, in electrons, where the asinh stretch turns from linear to logarithmic. Below it differences count as they are; above it they count roughly as ratios. EuclidPOLISH reads each image through several knees.",
    link: "/models/knees",
  },
  {
    id: "integrated-psnr", term: "Integrated PSNR", aliases: ["∫PSNR", "PSNR", "knee-integrated PSNR"],
    text: "PSNR against the synthetic truth (HR blurred to the target PSF), in an asinh stretch, averaged evenly in log knee over knees from 0.1 to 10⁴ e⁻. It favors no one brightness. It is in dB per band, and higher is better.",
    link: "/models/universal",
  },
  {
    id: "holes", term: "Holes", aliases: ["hole %", "real holes"],
    text: "Bright places the SR has emptied: within the brightest 1% of LR pixels, the share of SR pixels with less than half the light the LR has there. It is measured per band on real tiles, which have no truth, and lower is better.",
    link: "/sky/compare",
  },
  {
    id: "flux-r", term: "Enclosed-flux ratio R", aliases: ["R", "R̃", "R prime", "median R", "flux ratio"],
    text: "SR flux over LR flux in boxes of 0.3″ to 1.7″ around a bright, isolated peak; the peak's R is the lowest of them. R̃ is the median over the peaks. 1 means the flux is kept, and well below 1 means an emptied core.",
    link: "/sky/compare",
  },
  {
    id: "resolution", term: "Resolution against JWST", aliases: ["resolution R", "FRC", "sharper", "blurrier", "coherence"],
    text: "The finest scale at which the SR still agrees with JWST on the same sky: the period where their coherence falls to one half, in arcseconds. Smaller is sharper. It is measured on NEXUS tiles.",
    link: "/models/universal",
  },
  {
    id: "noise-corrected-resolution", term: "Noise-corrected resolution", aliases: ["noise-corrected R", "noise corrected"],
    text: "The resolution against JWST after taking JWST's own noise out of the comparison. That noise is estimated from JWST's finest scales.",
    link: "/models/universal",
  },
  {
    id: "tier", term: "Tier", aliases: ["LR", "HR", "BHR", "Clean", "SR", "starless", "blurred HR"],
    text: "A version of a scene in the viewer: LR is the Euclid image at 0.1″ that the model reads, HR the simulated sky at 0.05″ and SR the model's output. BHR is HR blurred to the target PSF, which training aims at. Clean is HR without its stars.",
    link: "/synthetic/records",
  },
  {
    id: "prior", term: "Prior", aliases: ["priors", "galaxy model", "star prior"],
    text: "A description of the sky, fitted to Euclid Q1 data, that synthetic scenes are drawn from: how many galaxies and stars, how bright, what color and size. Activating a new one does not change records already generated.",
    link: "/synthetic/status",
  },
  {
    id: "records", term: "Records", aliases: ["TFRecords", "synthetic data", "test fields"],
    text: "The generated synthetic scenes, split into train, validate and test sets. Validation and scoring read each scene's stored LR input and its truth. With the live forward model, training reads the clean scenes and makes a new LR input at every visit.",
    link: "/synthetic/records",
  },
  {
    id: "stale", term: "Stale", aliases: ["predates", "out of date"],
    text: "Made from something that has changed since, such as an SR from an earlier production model or records older than a prior. A stale result still opens; make it again to compare like with like.",
    link: "/system/lineage",
  },
  {
    id: "production", term: "Production", aliases: ["production model"],
    text: "The one model that the console and the evaluations run when they say production. Choosing another does not remake earlier results.",
    link: "/models/universal",
  },
  {
    id: "milestone", term: "Milestone", aliases: ["checkpoint"],
    text: "A copy of a long run's weights saved at a chosen training step, such as 200k. It can be scored and compared like a finished model.",
    link: "/models/universal",
  },
  {
    id: "campaign", term: "Campaign", aliases: ["notebook", "lab notebook", "tracking"],
    text: "A titled folder of the lab notebook for one stretch of work: its log, backups and job records, stamped with the code commit. One campaign is active at a time.",
    link: "/notebook/log",
  },
  {
    id: "cluster-step", term: "Step (cluster)", aliases: ["cluster step", "pipeline step", "job step"],
    text: "One kind of job the console submits to the cluster, such as generating records or training. It is not a training step, which is one update of a network's weights.",
    link: "/runs/steps",
  },
  {
    id: "lineage", term: "Lineage", aliases: ["provenance", "sidecar"],
    text: "The record of where a product came from: its ID, what it was made from and the code commit. Look a product up by its ID or path to see what it came from and what was made from it.",
    link: "/system/lineage",
  },
  {
    id: "fasrc", term: "FASRC", aliases: ["cluster", "SLURM", "Harvard"],
    text: "Harvard's FAS Research Computing cluster, where generation and training jobs run through the SLURM queue. The console reaches it over SSH; without a connection, what runs there is unknown.",
    link: "/system/connections",
  },
] as const satisfies readonly GlossaryEntry[];

export type GlossaryId = (typeof GLOSSARY)[number]["id"];

export const WORDS: readonly GlossaryEntry[] = GLOSSARY;

export function glossaryEntry(id: GlossaryId): GlossaryEntry {
  return WORDS.find((w) => w.id === id)!;
}
