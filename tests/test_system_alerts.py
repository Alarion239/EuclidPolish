"""The Loop staleness service (helpers/system_alerts.py): Home's Loop strip and
System › Lineage read the same six verdicts from it."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.web.helpers import panel
from euclid_polish_lab.web.helpers import system_alerts as sa

NOW = datetime(2026, 9, 27, 12, 0, tzinfo=UTC).timestamp()
DAY = 86400.0


def iso(days_ago: float) -> str:
    return datetime.fromtimestamp(NOW - days_ago * DAY, UTC).isoformat()


def check(check_id, state, title, **patch):
    return {"id": check_id, "label": check_id, "state": state, "title": title, "detail": None, "to": None, **patch}


def alerts(**patch):
    checks = [
        check("disk", "ok", "400 GiB free on the data disk"),
        check("real-sr", "ok", "All 12 real production SRs are current", facts={"current": 12, "stale": 0}),
        check("production", "ok", "Production is 257", to="/models/universal",
              facts={"model": "universal:member_257", "label": "257"}),
        check("records-noise", "unknown", "Noise model of the local records unverified"),
        check("tracking", "ok", "Tracking log up to date"),
    ]
    return {"checks": [{**c, **patch.get(c["id"].replace("-", "_"), {})} for c in checks]}


def item(item_id, label, state, title, **patch):
    return {"id": item_id, "label": label, "state": state, "title": title, "group": "generation",
            "to": f"/synthetic/{label.lower()}", "facts": {}, "records": None, **patch}


def overview(items=None, gate=None):
    return {
        "gate": gate or {"ready": True, "blockers": []},
        "records": {"generated_at": iso(2)},
        "items": items if items is not None else [
            item("galaxy-model", "Galaxies", "ok", "Galaxy model active", facts={"version": 15},
                 records={"state": "current"}),
            item("star-prior", "Stars", "ok", "Stellar prior active", records={"state": "current"}),
            item("noise-model", "Noise", "ok", "Noise model v5",
                 facts={"noise_model": "euclid-q1-mer-noise-levels-dithered-bilinear-v5"},
                 records={"state": "unknown"}),
            item("psf", "PSF", "unknown", "ePSFs not synced to this machine"),
            item("galaxy-plots", "Galaxy plots", "ok", "Galaxy plots current", group="diagnostic"),
        ],
    }


MEMBERS = {
    "members": [{"name": f"member_{169 + i}", "status": "complete", "timeout": False, "step": 70000}
                for i in range(30)],
    "archived": [{"name": "member_168"}],
    # registered universal models: 211 predates the panel (PANEL_FIRST_MODEL = 257)
    "universal": ["member_211", "member_257", "member_258", "member_259"],
}
PLATES = {"runs": [{"tag": "prod-0926", "updated": iso(1), "renders": [
    {"band": "VIS", "model": "production", "model_label": "Production · spatial gate",
     "model_fingerprint": "p1", "created": iso(1), "sheet": "s.png", "tiles": []}]}]}
CATALOG = {"models": [{"spec": "production", "fingerprint": "p1"}]}


def stages(**patch):
    kw = {"alerts": alerts(), "overview": overview(), "members": MEMBERS, "jobs": [], "plates": PLATES,
          "catalog": CATALOG, "now": NOW, "log_updated_at": iso(0.1), **patch}
    return {s["id"]: s for s in sa.loop_stages(**kw)}


def test_six_stages_in_loop_order_each_with_one_short_reason():
    out = sa.loop_stages(alerts=alerts(), overview=overview(), members=MEMBERS, jobs=[], plates=PLATES,
                         catalog=CATALOG, now=NOW, log_updated_at=iso(0.1))
    assert [s["label"] for s in out] == ["Priors", "Records", "Models", "Production", "Real SR", "Figures"]
    assert [s["id"] for s in out] == list(sa.STAGE_LABELS)
    assert {s["state"] for s in out} == {"current"}
    s = {x["id"]: x for x in out}
    assert s["priors"]["reason"] == "galaxies v15 · stars · noise v5"
    assert s["priors"]["detail"] == "Not checked here: PSF: ePSFs not synced to this machine."
    assert s["records"]["reason"] == "built 2 d ago, after the priors"
    assert "noise model" in s["records"]["detail"]
    assert (s["models"]["reason"], s["models"]["to"]) == ("3 universal models", "/models/universal")
    assert (s["production"]["reason"], s["production"]["to"]) == ("257", "/models/universal")
    assert s["real-sr"]["reason"] == "12 current"
    assert s["figures"]["reason"] == "NEXUS plates from production"
    assert all(len(x["reason"]) <= sa.REASON_MAX for x in out)


def test_a_source_that_has_not_answered_reads_checking_never_current():
    s = stages(alerts=None, overview=None, members=None, plates=None)
    assert {x["state"] for x in s.values()} == {"loading"}
    assert {x["reason"] for x in s.values()} == {"checking"}


def test_priors_blocked_and_stale():
    blocked = stages(overview=overview(gate={"ready": False, "blockers": [
        {"id": "star-prior", "message": "activate a valid stellar calibration"}]}))
    assert blocked["priors"] == {**blocked["priors"], "state": "blocked",
                                 "reason": "blocked by 1: the stellar prior", "to": "/synthetic/status"}
    items = [({**i, "state": "warn", "title": "A newer galaxy candidate is not active",
               "detail": "v16 was fitted on 09-20."} if i["id"] == "galaxy-model" else i)
             for i in overview()["items"]]
    stale = stages(overview=overview(items))["priors"]
    assert stale["state"] == "stale" and stale["to"] == "/synthetic/galaxies"
    assert stale["reason"] == "Galaxies needs a look"
    assert stale["detail"].startswith("Galaxies: a newer galaxy candidate is not active.")
    short = [({**i, "state": "warn", "title": "Not active"} if i["id"] == "galaxy-model" else i)
             for i in overview()["items"]]
    assert stages(overview=overview(short))["priors"]["reason"] == "Galaxies: not active"


def test_records_stale_when_they_predate_a_prior_or_the_noise_model():
    items = [({**i, "records": {"state": "predates"}} if i["id"] == "star-prior" else i)
             for i in overview()["items"]]
    rec = stages(overview=overview(items))["records"]
    assert (rec["state"], rec["reason"], rec["to"]) == ("stale", "predate the stellar prior", "/synthetic/status")
    noise = stages(alerts=alerts(records_noise={"state": "bad", "title": "Training records use an older noise model"}))
    assert noise["records"]["reason"] == "use an older noise model"
    none = stages(overview={**overview(), "records": {"generated_at": None}})["records"]
    assert (none["state"], none["reason"]) == ("unknown", "no local records")


UNIVERSAL_SPEC = json.dumps([{"asinh_knees": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
                               "output_knee": 10, "learn_output_knee": True}])


def _job(jobid, name, **params):
    return {"jobid": jobid, "state": "COMPLETED", "mode": "add", "ended_at": iso(1),
            "member_names": [name], "params": params}


def test_universal_models_finished_on_fasrc_and_not_pulled():
    jobs = [
        _job("1", "member_260", member_spec=UNIVERSAL_SPEC),                       # FASRC-only
        {**_job("2", "member_261", member_spec=UNIVERSAL_SPEC), "state": "TIMEOUT"},
        {**_job("3", "member_262", member_spec=UNIVERSAL_SPEC), "state": "RUNNING", "ended_at": None},
        {**_job("4", "member_263", member_spec=UNIVERSAL_SPEC), "ended_at": iso(40)},  # too old
        _job("6", "member_257", member_spec=UNIVERSAL_SPEC),                       # registered
        _job("7", "member_265"),                                                   # not universal
        _job("8", "member_217", member_spec=UNIVERSAL_SPEC),                       # before the panel
    ]
    m = stages(jobs=jobs)["models"]
    assert (m["state"], m["reason"], m["to"]) == ("stale", "2 new on FASRC", "/models/universal")
    assert m["detail"] == ("members 260, 261 finished on FASRC and are not pulled: "
                           "Pull on Models › Universal.")
    assert sa.universal_on_fasrc(jobs, MEMBERS, NOW) == ["member_260", "member_261"]
    # a registered universal model counts as local under any spelling
    local = {**MEMBERS, "universal": [*MEMBERS["universal"], "260·psnr", "261"]}
    assert stages(members=local, jobs=jobs)["models"]["state"] == "current"


def test_the_models_stage_counts_the_universal_models_the_panel_lists(monkeypatch):
    counted = stages()["models"]
    assert (counted["state"], counted["reason"]) == ("current", "3 universal models")   # 211 left out
    one = stages(members={**MEMBERS, "universal": ["member_211", "257·psnr"]})["models"]
    assert (one["state"], one["reason"]) == ("current", "1 universal model")
    none = stages(members={**MEMBERS, "universal": ["member_211"]})["models"]
    assert (none["state"], none["reason"], none["to"]) == ("unknown", "no universal models", "/models/universal")
    # the cutoff is read at call time
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)
    assert stages()["models"]["reason"] == "4 universal models"
    jobs = [_job("1", "member_217", member_spec=UNIVERSAL_SPEC)]
    assert stages(jobs=jobs)["models"]["reason"] == "1 new on FASRC"


def test_forks_of_universal_models_are_universal_models_to_pull(tmp_path, monkeypatch):
    """A fork inherits its source's knees: a fork of a FASRC-only universal
    model (its ledger recipe) or of a local universal model (its origin.json)
    is a universal model too."""
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)
    monkeypatch.setattr(locations, "ensemble_dir", lambda: str(tmp_path))
    (tmp_path / "member_170").mkdir()
    (tmp_path / "member_170" / "origin.json").write_text(json.dumps(
        {"asinh_knees": [0.1, 1.0, 10.0], "output_knee": 10.0, "num_res_blocks": 32}))
    jobs = [{**_job("3", "member_301", fork_from="member_170"), "mode": "fork"},
            {**_job("2", "member_300", fork_from="member_211"), "mode": "fork"},
            _job("1", "member_211", member_spec=UNIVERSAL_SPEC),
            _job("0", "member_302")]                                    # a plain member: ignored
    m = stages(members={**MEMBERS, "universal": []}, jobs=jobs)["models"]
    assert (m["state"], m["reason"]) == ("stale", "3 new on FASRC")
    assert m["detail"].startswith("members 211, 300, 301 finished on FASRC")


def test_the_models_stage_classifies_with_the_ledger_rule(monkeypatch):
    """The Home loop reads ``training_jobs.ledger_universal_names`` (forks of a
    universal model resolve through their source there), not its own guess."""
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)
    seen = []

    def ledger(jobs):
        seen.append([j["jobid"] for j in jobs])
        return {"member_300"}

    monkeypatch.setattr(sa, "ledger_universal_names", ledger)
    jobs = [{**_job("9", "member_300", fork_from="member_211"), "mode": "fork"},
            _job("8", "member_211", member_spec=UNIVERSAL_SPEC)]
    m = stages(members={**MEMBERS, "universal": []}, jobs=jobs)["models"]
    assert seen and seen[0] == ["9", "8"]
    assert (m["state"], m["reason"]) == ("stale", "1 new on FASRC")       # 211: the stub says member
    assert m["detail"].startswith("member 300 finished on FASRC")


def test_production_and_real_sr_from_their_checks():
    s = stages(alerts=alerts(
        production={"state": "warn", "title": "The production model 257 cannot run",
                    "detail": "member_257 has no checkpoint"},
        real_sr={"state": "warn", "title": "450 real SR products are stale", "facts": {"current": 0, "stale": 450}},
    ))
    assert s["production"] == {**s["production"], "state": "stale", "to": "/models/universal",
                               "reason": "the production model 257 cannot run",
                               "detail": "member_257 has no checkpoint"}
    assert (s["real-sr"]["reason"], s["real-sr"]["to"]) == ("450 stale", "/sky/targets?state=stale")
    # With the per-source counts, the chip lands on exactly the sets it counted
    # (Targets' "All" also holds the catalogue sets, which this check does not count).
    by_source = stages(alerts=alerts(real_sr={"state": "warn", "title": "450 real SR products are stale", "facts": {
        "current": 0, "stale": 450, "sources": [
            {"source": "nexus", "stale": 445}, {"source": "tile", "stale": 1}, {"source": "field", "stale": 0},
            {"source": "poster", "stale": 4}]}}))
    assert by_source["real-sr"]["to"] == "/sky/targets?state=stale&set=nexus%2Cposter%2Ccached"
    none = stages(alerts=alerts(production={"state": "warn", "title": "No universal model is production",
                                            "facts": None}))["production"]
    assert (none["state"], none["reason"]) == ("stale", "no universal model is production")
    missing = stages(alerts={"checks": [c for c in alerts()["checks"] if c["id"] != "production"]})
    assert (missing["production"]["state"], missing["production"]["reason"]) == ("unknown", "not checked")


def test_figures_stale_for_legacy_or_earlier_nexus_plates_and_stale_galaxy_plots():
    legacy = {"runs": [{"tag": "old", "renders": [{"band": "temp", "model": None, "legacy": True,
                                                  "model_label": "minibatched convex all-knee RBF",
                                                  "sheet": None, "tiles": []}]}]}
    f = stages(plates=legacy)["figures"]
    assert (f["state"], f["reason"], f["to"]) == ("stale", "NEXUS plates use a legacy SR",
                                                  "/figures/plates?plate=nexus")
    assert "minibatched convex all-knee RBF" in f["detail"]
    earlier = {"runs": [{**PLATES["runs"][0], "renders": [{**PLATES["runs"][0]["renders"][0],
                                                           "model_fingerprint": "p0"}]}]}
    assert stages(plates=earlier)["figures"]["reason"] == "NEXUS plates predate this production model"
    items = [({**i, "state": "warn"} if i["id"] == "galaxy-plots" else i) for i in overview()["items"]]
    plots = stages(overview=overview(items))["figures"]
    assert (plots["reason"], plots["to"]) == ("galaxy plots need a rebuild", "/synthetic/status")
    assert stages(plates={"runs": []})["figures"]["reason"] == "no NEXUS plates yet"


def test_relative_and_member_range_match_the_console_formats():
    assert sa.relative(iso(2), NOW) == "2 d ago"
    assert sa.relative(iso(0.0001), NOW) == "just now"
    assert sa.relative("not a date", NOW) is None
    assert sa.member_range(["member_199", "member_200", "member_201", "member_205"]) == "members 199–201, 205"
    assert sa.member_range(["member_195", "member_196"]) == "members 195, 196"
    assert sa.member_range(["x"]) is None


@pytest.fixture
def sources(monkeypatch):
    calls = {"n": 0}

    def overview_payload():
        calls["n"] += 1
        return overview()

    monkeypatch.setattr(sa, "overview_payload", overview_payload)
    monkeypatch.setattr(sa.health, "alerts_payload", lambda *, fresh: alerts())
    monkeypatch.setattr(sa, "members_payload", lambda jobs=(): MEMBERS)
    monkeypatch.setattr(sa, "training_jobs", lambda: [])
    monkeypatch.setattr(sa.fasrc_jobs, "log_updated_at", lambda: datetime.now(UTC).isoformat())
    monkeypatch.setattr(sa.nexus_plates, "list_runs", lambda: PLATES)
    monkeypatch.setattr(panel, "catalog_payload", lambda: CATALOG)
    sa.clear_cache()
    yield calls
    sa.clear_cache()


def test_loop_payload_gathers_memoises_and_recomputes_when_fresh(sources):
    out = sa.loop_payload()
    assert [s["id"] for s in out["stages"]] == list(sa.STAGE_LABELS)
    assert out["counts"]["current"] == 6 and out["errors"] == {}
    sa.loop_payload()
    assert sources["n"] == 1
    sa.loop_payload(fresh=True)
    assert sources["n"] == 2


def test_a_broken_source_is_named_and_never_reads_current(sources, monkeypatch):
    def boom(jobs=()):
        raise OSError("members.json unreadable")

    monkeypatch.setattr(sa, "members_payload", boom)
    out = sa.loop_payload(fresh=True)
    models = next(s for s in out["stages"] if s["id"] == "models")
    assert models["state"] == "unknown"
    assert out["errors"] == {"members": "OSError: members.json unreadable"}


def test_a_damaged_job_log_is_named_and_the_models_do_not_read_current(sources, monkeypatch):
    def damaged():
        raise ValueError("the log of the cluster jobs cannot be read")

    monkeypatch.setattr(sa, "training_jobs", damaged)
    out = sa.loop_payload(fresh=True)
    models = next(s for s in out["stages"] if s["id"] == "models")
    assert models["state"] == "unknown"
    assert out["errors"]["jobs"] == "ValueError: the log of the cluster jobs cannot be read"


def test_a_job_log_older_than_two_days_cannot_say_the_models_are_current():
    old = stages(log_updated_at=iso(54))["models"]
    assert (old["state"], old["to"]) == ("unknown", "/runs/history")
    assert old["reason"].startswith("FASRC runs not read since ")
    assert (old["severity"], old["action_label"]) == ("display", "Import the runs from FASRC…")
    assert stages(log_updated_at=None)["models"]["reason"] == "FASRC runs not read yet"
    assert stages(log_updated_at=iso(1.9))["models"]["state"] == "current"
    # what the log already knows is still to be pulled
    jobs = [_job("1", "member_260", member_spec=UNIVERSAL_SPEC)]
    assert stages(jobs=jobs, log_updated_at=iso(54))["models"]["state"] == "stale"


def test_every_stage_says_how_much_it_matters_and_names_its_action():
    fine = stages()
    assert {(s["severity"], s["action_label"]) for s in fine.values()} == {(None, None)}
    blocked = stages(overview=overview(gate={"ready": False, "blockers": [{"id": "star-prior"}]}))["priors"]
    assert (blocked["severity"], blocked["action_label"]) == ("blocks", "Fix the priors…")
    records = stages(alerts=alerts(records_noise=check("records-noise", "bad", "Older noise")))["records"]
    assert (records["severity"], records["action_label"]) == ("numbers", "Regenerate the records…")
    real = stages(alerts=alerts(real_sr=check("real-sr", "warn", "445 are stale",
                                              facts={"stale": 445, "sources": []})))["real-sr"]
    assert (real["severity"], real["action_label"]) == ("display", "Re-run 445 tiles…")
    production = stages(alerts=alerts(production=check("production", "warn", "No production")))["production"]
    assert (production["severity"], production["action_label"]) == ("blocks", "Choose a production model…")
