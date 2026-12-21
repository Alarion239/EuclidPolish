"""The sections of the report, in reading order. Every function returns the HTML pieces of one section."""

from __future__ import annotations

import html
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any

from . import BANDS
from .archive import DPDD
from .diagnostics import ASSOCIATED_METRICS
from .figures import cached_figure, difference_figure, mer_figure
from .page import details, image_tag, json_block, listing, table
from .text import interval_text, number

Record = dict[str, Any]


def measured(rows: Iterable[Record]) -> list[Record]:
    return [row for row in rows if row["status"] == "measured"]


def introduction(summary: Record) -> list[str]:
    verdict = (
        "Assessment delivered with the documented limits below."
        if summary["assessment_complete"]
        else "Assessment incomplete: exposure acquisition/measurement or required validation remains "
             "outstanding."
    )
    return [
        "<p class='small'>Euclid Q1_R1 · Independent diagnostic · VIS / Y / J / H</p><h1>Four-band noise "
        "assessment</h1>",
        f"<p>Generated {html.escape(summary['report_generated_at'])}. "
        f"{len(measured(summary['mer_measurements']))}/192 MER patch-band measurements; "
        f"{len(measured(summary.get('exposure_measurements', [])))} "
        "disjoint exposure-pair measurements.</p>",
        f"<p class='note'>{verdict} The diagnostic target is 5% agreement in noise amplitude, "
        "assessed with 95% uncertainty intervals. Disagreement is a "
        "result; insufficient precision is reported explicitly.</p>",
    ]


def four_band_comparison(summary: Record) -> list[str]:
    rows = []
    for band in BANDS:
        overall = summary["four_band_summary"][band]["all"]
        ratio = overall["mad_to_total_rms_ratio"]
        rows.append(
            [
                band,
                overall["legacy_mad"]["pointings"],
                number(overall["legacy_mad"]["mean"]),
                number(overall["official_rms_median"]["mean"]),
                number(ratio["mean"]),
                ratio["independent_components"],
                interval_text(ratio["ci95"]),
            ]
        )
    return [
        "<h2>Definitions and four-band comparison</h2><p>Legacy MAD is the current source-masked, "
        "plane-subtracted estimator, applied to the same patches. Official RMS is total pixel uncertainty. "
        "Their ratio compares different quantities and is not a pass/fail test of background noise. All "
        "displayed amplitudes use reference-stack-equivalent electrons/pixel; native values, product units "
        "and each conversion are retained in the numerical results.</p>",
        table(
            [
                "Band",
                "Pointings",
                "Mean legacy MAD",
                "Mean median total RMS",
                "Mean MAD / total RMS",
                "Ancestry groups",
                "Ratio 95% interval",
            ],
            rows,
        ),
        details(
            "Field summaries and descriptive associations",
            json_block(
                {
                    "fields": summary["four_band_summary"],
                    "associations": summary["mer_descriptive_associations"],
                }
            ),
        ),
    ]


def exposure_differences(by_band: dict[str, Record]) -> list[str]:
    return [
        "<h2>Independent exposure differences</h2><p>Supplied backgrounds are subtracted, WCS and "
        "photometric scales aligned, and PSFs cross-convolved. Δ=A−B; predicted VΔ=VA+VB; Z=Δ/√VΔ. No "
        "ordinary source mask or difference sigma clipping is applied. The stored sparse transformation "
        "operators represent C=L diag(v) Lᵀ, including bilinear and convolution covariance. Aperture "
        "predictions use the complete operator. Every pointing receives equal weight; shared native "
        "exposures connect bootstrap groups.</p>",
        table(
            [
                "Band",
                "Pointings",
                "Pairs",
                "Independent groups",
                "Mean std(Z)",
                "95% interval",
                "5% diagnostic",
            ],
            [
                [
                    band,
                    row["pointings"],
                    row["pair_count"],
                    row["independent_components"],
                    number(row["mean"]),
                    interval_text(row["ci95"]),
                    row["amplitude_target"],
                ]
                for band, row in by_band.items()
            ],
        ),
        "<p>Residual excess may include native pixel covariance and imperfect background, astrometric or PSF"
        " matching; it is not automatically a correction factor for the RMS maps. VIS remains provisional "
        "because the PSF snapshot coordinates could not be verified.</p>",
    ]


def residual_diagnostics(diagnostics: Record) -> list[str]:
    """Coverage, source brightness and spatial correlation of the normalized differences."""
    pointings = table(
        [
            "Band / pointing",
            "std(Z)",
            "Valid area",
            "Native exposures",
            "Bright/faint scatter",
            "Lag-one correlation",
            "3-pixel aperture variance ratio",
        ],
        [
            [
                row["band"] + " / " + row["patch_id"],
                number(row["std_z"]),
                f"{row['valid_fraction']:.1%}",
                row["native_exposure_count"],
                number(row["bright_to_faint_scatter"]),
                number(row["lag_one_correlation"]),
                number(row["aperture_variance_ratio_3px"]),
            ]
            for row in diagnostics["pointings"]
        ],
    )
    associations = table(
        ["Band", "Valid area", "Exposure count", "Bright/faint scatter", "Lag-one correlation"],
        [
            [band]
            + [f"{number(by[key]['spearman_rho'])} (n={by[key]['pointings']})" for key in ASSOCIATED_METRICS]
            for band, by in diagnostics["associations_with_std_z"].items()
        ],
    )
    return [
        "<h2>Coverage, source brightness and spatial correlation</h2><p>These comparisons retain residual "
        "structure. Bright/faint scatter compares the 90th–99th brightness percentiles with the lower half "
        "of the noisy pair mean, requiring at least ten pixels in each bin. Lag-one correlation averages "
        "horizontal and vertical covariance divided by the overall Z variance, with at least 64 pixel pairs "
        "per lag. The 3-pixel aperture variance ratio uses at least eight valid square apertures. Values are"
        " averaged within pointings. Unavailable values indicate inadequate coverage, not agreement.</p>",
        details("Inspect the 36 pointing-band diagnostic summaries", pointings),
        "<p>Descriptive Spearman correlations with pointing-level std(Z) follow. Nine selected pointings per"
        " band are too few to establish causes; the selection itself spans official VIS RMS. Spatial "
        "correlation is expected after matching, so its presence alone does not demonstrate a failure. The "
        "separate bright-star example demonstrates a halo failure of the legacy statistic, but its exposure "
        "difference is unavailable.</p>",
        associations,
    ]


def validation_sampling(selection: list[Record]) -> list[str]:
    return [
        "<h2>Exposure validation sampling</h2>",
        table(
            ["Field", "Pointing", "Stratum", "Selection VIS total RMS"],
            [
                [s["field"], s["patch_id"], s["stratum"], number(s.get("selection_vis_rms"))]
                for s in selection
            ],
        ),
        "<p class='small'>Nine distinct pointings, three per field, ranked by official VIS RMS in the "
        "central patch. Sample 31 is reserved for the separate bright-star stress case.</p>",
    ]


def saved_examples(summary: Record) -> list[str]:
    """The four saved examples, and the range of the official RMS in the bright-star one."""
    examples = [
        (r["patch_id"], r["saved_example"]) for r in summary["mer_measurements"] if "saved_example" in r
    ]
    return [
        "<h2>Saved example reproduction</h2>",
        table(
            ["Example", "Saved MAD", "Recomputed MAD", "Same pixels", "Reproduced"],
            [
                [
                    patch_id,
                    number(example["saved_mad"], 12),
                    number(example["recomputed_mad"], 12),
                    example["pixels_match_saved"],
                    example["passed"],
                ]
                for patch_id, example in examples
            ],
        ),
        "<p>The bright-star official RMS maps also have repeated extreme values, shown below in the same "
        "comparison units. Their sentinel meaning is not verified by the available metadata. The official "
        "median retains these values; it is not an independently validated background-noise amplitude. RMS "
        "panels use log10 to make their large dynamic range visible.</p>",
        table(
            [
                "Stress-case band",
                "Median total RMS",
                "Maximum RMS",
                "Area at maximum",
                "Maximum pixels with INVALID clear",
            ],
            [
                [
                    r["band"],
                    number(r["median"]),
                    number(r["maximum"]),
                    f"{r['fraction_at_maximum']:.1%}",
                    f"{r['fraction_at_maximum_with_invalid_bit_clear']:.1%}",
                ]
                for r in summary["stress_rms_range_diagnostics"]
            ],
        ),
    ]


def mer_panels(root: Path, manifest: Record, mer: list[Record]) -> list[str]:
    """One closed block per patch; saved examples first."""
    parts = [
        "<h2>Inspectable four-band MER panels</h2><p>Black legacy-mask pixels are excluded. Flags are shown "
        "separately. Each panel contains the identical crop in all layers.</p>",
    ]
    for patch in sorted(manifest["patches"], key=lambda p: (p["kind"] == "central", p["sample_id"])):
        patch_id = patch["patch_id"]
        rows = [r for r in mer if r["patch_id"] == patch_id]
        path = cached_figure(root, patch_id + "_mer", rows, partial(mer_figure, root, patch_id, rows))
        parts.append(
            details(
                f"{patch['field']} · {patch_id} · {patch['kind']}",
                image_tag(path, patch_id + " science, RMS, flags, legacy mask and residual"),
            )
        )
    return parts


def difference_panels(root: Path, differences: list[Record]) -> list[str]:
    parts = ["<h2>Differences, residual tails, and aperture variance</h2>"]
    for row in differences:
        label = f"{row['patch_id']} · {row['band']} · {row.get('pair_index', '')} · {row['status']}"
        # The parts of one block are separate lines of the page.
        parts.append(f"<details><summary>{html.escape(label)}</summary>")
        if "arrays" in row:
            stem = f"{row['patch_id']}_{row['band']}_pair{row['pair_index']}"
            path = cached_figure(root, stem, [row], partial(difference_figure, root, row))
            parts += [image_tag(path, label), json_block(row["statistics"])]
        else:
            parts.append("<p>" + html.escape(row.get("reason", "Unavailable")) + "</p>")
        parts.append("</details>")
    return parts


def median_predictions(predictions: list[Record]) -> list[str]:
    return [
        "<h2>Propagated median predictions</h2><p>These are Monte Carlo predictions at 0.1 arcsec/pixel, "
        "distinct from direct exposure-difference measurements. Exact MER layer selection and rejection are "
        "unavailable, so these conditional predictions cannot certify the MER map.</p>",
        table(
            ["Patch", "Band", "Status", "Exposures", "Draws", "Limit"],
            [
                [
                    r["patch_id"],
                    r["band"],
                    r["status"],
                    r["native_exposure_count"],
                    r.get("draws", "—"),
                    r.get("limit", r.get("reason", "")),
                ]
                for r in predictions
            ],
        ),
    ]


def limits(limitations: Iterable[str], exposures: Record | None) -> list[str]:
    """What is missing; ``exposures`` is the exposure manifest, ``None`` before any acquisition."""
    parts = ["<h2>Missing data and limits</h2>" + listing("ul", limitations)]
    if exposures is None:
        return parts
    missing = [
        [patch_id, band, row.get("archive_metadata", {}).get("obs_publisher_did", "—"), row.get("reason", "")]
        for patch_id, pointing in exposures["pointings"].items()
        for band, rows in pointing["bands"].items()
        for row in rows.values()
        if row["status"] != "acquired"
    ]
    return [
        *parts,
        details("Native exposure, background and PSF provenance", json_block(exposures)),
        table(["Patch", "Band", "Exposure", "Acquisition exclusion / unavailable reason"], missing),
    ]


def provenance(summary: Record, manifest: Record) -> list[str]:
    return [
        "<h2>Provenance and reproducibility</h2><p>euclid_polish_lab/noise_assessment/README.md lists the "
        "commands that make this report, and docs/forward_model.md describes the noise model. The embedded "
        "JSON below includes numerical definitions, conversions, checksums, processing parameters, "
        "exclusions and sampling decisions. FITS byte ranges and query responses remain in the checksummed "
        "local cache; numerical arrays and PNGs accompany this HTML.</p>",
        details(
            "Controlled validation checks",
            json_block(summary.get("implementation_validation", {"status": "not recorded"})),
        ),
        details("Measurement JSON", json_block(summary)),
        details("Acquisition manifest and archive provenance", json_block(manifest)),
        "<p>Product definitions: <a href='" + DPDD + "'>MER</a>, <a "
                                                     "href='https://euclid.esac.esa.int/dr/q1/dpdd/visdpd/dpcards/vis_calibratedquadframe.html'>VIS"
                                                     " exposures</a>, <a "
                                                     "href='https://euclid.esac.esa.int/dr/q1/dpdd/nirdpd/dpcards/nir_calibratedframe.html'>NIR"
                                                     " exposures</a>; <a "
                                                     "href='https://arxiv.org/html/2503.15305v2#S3.SS2'>MER "
                                                     "processing §3.2</a>.</p>",
        "<p class='small'>This work has made use of the Quick Release (Q1) data from the Euclid mission of "
        "the European Space Agency (ESA), accessed through NASA/IPAC IRSA. <a "
        "href='https://doi.org/10.57780/esa-2853f3b'>Euclid Q1 data DOI</a>.</p>",
    ]


def advice(recommendations: Iterable[str]) -> list[str]:
    return ["<h2>Recommendations for a later generation-model change</h2>" + listing("ol", recommendations)]
