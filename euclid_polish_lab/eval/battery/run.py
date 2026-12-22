"""Running the battery: every test on every model, one model at a time, then
the comparison table and the figures."""
from __future__ import annotations

import os
import time
import traceback
from collections.abc import Callable, Sequence

from euclid_polish_lab.eval.battery import (
    common_width,
    figures,
    flux,
    grid,
    growth,
    holes,
    outskirt_gain,
    outskirts,
    report,
    resolution,
    synthetic,
)
from euclid_polish_lab.eval.battery.common import (
    COMMON_FWHM_ARCSEC,
    Battery,
    Limits,
    ModelInfo,
    ModelRunner,
    SRCache,
    Store,
    resolve,
    write_json,
)
from euclid_polish_lab.eval.battery.records import SyntheticRecords

#: The tests in run order (``--tests`` picks a subset; figures need the others' results).
TESTS = ("synthetic", "grid", "resolution", "holes", "flux", "synflux", "outskirts", "growth", "figures")
#: Tests that run only when they are named: they answer the question of one comparison.
NAMED_TESTS = (common_width.NAME,)


def _per_model(test: str) -> list[Callable[[Battery, ModelInfo], dict]]:
    return {"synthetic": [synthetic.run],
            "grid": [grid.run],
            "resolution": [resolution.run],
            "holes": [holes.run],
            "flux": [flux.run_kron],
            "synflux": [flux.run_synthetic],
            "outskirts": [outskirts.run_deck, outskirts.run_hosts, outskirt_gain.run_gain],
            "growth": [growth.run, growth.run_epsf, growth.run_syn],
            common_width.NAME: [common_width.run]}.get(test, [])


def summaries(bt: Battery, infos: list[ModelInfo], tests: Sequence[str]) -> dict:
    """Every selected test's summary across the models (no model is run)."""
    out: dict = {}
    makers = {"synthetic": ("synthetic", synthetic.summary), "grid": ("grid", grid.summary),
              "resolution": ("resolution", resolution.summary), "holes": ("holes", holes.summary),
              "flux": ("kron", flux.kron_summary), "synflux": ("synflux", flux.synthetic_summary),
              "outskirts": ("outskirts", outskirts.summary), "growth": ("growth", growth.summary),
              common_width.NAME: (common_width.NAME, common_width.summary)}
    for test in tests:
        if test in makers:
            key, make = makers[test]
            out[key] = make(bt, infos)
    out["reference_check"] = report.reference_check(out, infos)
    return out


def run(specs: Sequence[str], out_dir: str, *, tests: Sequence[str] = TESTS, cache_dir: str | None = None,
        keep_sr: bool = False, limits: Limits | None = None, rescore: bool = False, force: bool = False,
        records_dir: str | None = None, common_fwhm: float = COMMON_FWHM_ARCSEC,
        log: Callable[[str], None] = print) -> dict:
    """Run the battery; writes ``<out>/battery.md``, ``battery.json`` and
    ``figures/``; returns the JSON payload. ``records_dir`` holds the synthetic
    test records (default: the console's). ``common_fwhm`` is the width (arcsec) at
    which :mod:`.common_width` compares the networks."""
    limits = limits or Limits()
    records = SyntheticRecords.at(records_dir)
    known = (*TESTS, *NAMED_TESTS)
    unknown = [t for t in tests if t not in known]
    if unknown:
        raise ValueError(f"unknown test(s) {unknown}; choose from {', '.join(known)}")
    infos = [resolve(s) for s in specs]
    if len({i.spec for i in infos}) != len(infos):
        raise ValueError("a model is listed twice")
    runner = ModelRunner()
    cache = SRCache(cache_dir or os.path.join(out_dir, "sr_cache"), runner.sr)
    bt = Battery(store=Store(out_dir, limits.tag, records.fingerprint), cache=cache,
                 runner=runner, limits=limits, log=log, records=records, rescore=rescore, force=force,
                 common_fwhm=common_fwhm)
    if common_width.NAME in tests:
        common_width.check(bt, infos)
    started = time.monotonic()
    log(f"battery: {len(infos)} model(s) → {out_dir}" + (f" [limits {limits.tag}]" if limits.tag else ""))
    for info in infos:
        log(f"• {info.name} ({info.spec}, {info.member}, {info.fingerprint})")
        for test in tests:
            for step in _per_model(test):
                step(bt, info)
        runner.release()
        if not keep_sr:
            keep = figures.keep_keys(bt, tests) if "figures" in tests else set()
            freed = bt.cache.prune(info, lambda key, keep=keep: not key.startswith("nexus-") or key in keep)
            if freed:
                log(f"  pruned {freed / 1e9:.2f} GB of NEXUS SR outputs (kept the figures' tiles)")
    summary = summaries(bt, infos, tests)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M"), "models": [i.__dict__ for i in infos],
            "tests": list(tests), "limits": limits.tag, "records_fp": records.fingerprint,
            "records_dir": records.folder, "sr_cache": bt.cache.root,
            "sr_computed": bt.cache.computed, "sr_read": bt.cache.read}
    paths = {"markdown": os.path.join(out_dir, "battery.md"), "json": os.path.join(out_dir, "battery.json")}

    def write(figure_list):
        meta["figures"] = figure_list
        meta["seconds"] = round(time.monotonic() - started, 1)
        payload = {"meta": meta, "table": [list(r) for r in report.table_rows(summary, infos)],
                   "paired": [list(r) for r in report.paired_rows(summary, infos)], **summary}
        write_json(paths["json"], payload)
        with open(paths["markdown"], "w", encoding="utf-8") as fh:
            fh.write(report.markdown(summary, infos, meta))
        return payload

    payload = write([])
    if "figures" in tests:
        written, failed = [], {}
        for name, job in figures.jobs(bt, infos, summary, out_dir, tests):
            try:
                written += [p for p in job() if p]
            except Exception as exc:  # noqa: BLE001 — one figure never voids the battery's numbers
                failed[name] = f"{type(exc).__name__}: {exc}"
                log(f"  ! figure {name} failed:\n{traceback.format_exc()}")
        meta["figures_failed"] = failed
        payload = write([os.path.relpath(p, out_dir) for p in written])
    log(f"battery done in {(time.monotonic() - started) / 60:.1f} min: {paths['markdown']}")
    return payload
