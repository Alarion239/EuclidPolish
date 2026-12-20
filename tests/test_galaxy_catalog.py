"""Unit tests for the real-galaxy eval catalog builder (archive mocked)."""
import csv
import math
from types import SimpleNamespace

import pytest

from euclid_polish.catalog import archives
from euclid_polish.config import Config
from euclid_polish.eval import galaxy_catalog as gc


@pytest.fixture(autouse=True)
def _no_archive(monkeypatch):
    """A test that forgets to replace the query must fail instead of asking the archive."""
    def refused(query):
        pytest.fail("a test asked the Euclid archive")

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=refused))


def test_diam_to_area_px_matches_circle():
    # diameter 5" at 0.1"/px → radius 25 px → area = pi*25^2.
    area = gc._diam_to_area_px(5.0)
    r_px = (5.0 / 2.0) / Config.VIS_PIXEL_SCALE_ARCSEC
    assert area == pytest.approx(math.pi * r_px * r_px)


def test_galaxy_adql_has_cuts():
    q = gc.galaxy_adql(10.0, -5.0, 0.05)
    assert "catalogue.mer_catalogue" in q
    assert f"{gc._POINTLIKE_COL} = 0" in q          # extended, not a star
    assert f"{gc._SPURIOUS_COL} = 0" in q           # not an artifact
    assert f"{gc._QUALITY_COL} = 0" in q            # clean detection
    assert f"{gc._SIZE_COL} BETWEEN" in q           # size window
    assert "CIRCLE('ICRS', 10.0, -5.0, 0.05)" in q  # the cone


def test_galaxy_adql_relax_is_null_safe():
    # Strict equality `= 0` excludes NULL-encoded flags (which zeroed the cone);
    # the relaxed profile is NULL-safe: keep sources NOT flagged point-like or
    # spurious (flag IS NULL OR = 0) so genuine extended galaxies survive while
    # explicit point sources (flag = 1) are still dropped.
    strict = gc.galaxy_adql(10.0, -5.0, 0.05)
    relaxed = gc.galaxy_adql(10.0, -5.0, 0.05, relax=True)
    assert f"{gc._POINTLIKE_COL} IS NULL" not in strict        # strict: bare equality
    assert f"{gc._POINTLIKE_COL} IS NULL" in relaxed           # relaxed: NULL-safe
    assert f"{gc._SPURIOUS_COL} IS NULL" in relaxed
    assert f"{gc._QUALITY_COL} = 0" in relaxed                 # clean cut kept
    assert f"{gc._SIZE_COL} BETWEEN" in relaxed                # resolved-size cut kept


def test_galaxy_adql_relax_keeps_full_size_floor():
    # The relaxed profile no longer halves the size floor — "galaxies should be
    # galaxies" means we still require a genuinely resolved source.
    strict = gc.galaxy_adql(10.0, -5.0, 0.05)
    relaxed = gc.galaxy_adql(10.0, -5.0, 0.05, relax=True)
    import re

    def lo(q):
        return float(re.search(rf"{gc._SIZE_COL} BETWEEN ([\d.]+) AND", q).group(1))

    assert lo(relaxed) == pytest.approx(lo(strict))


def test_candidates_parse_and_mag_floor():
    rows = [
        # flux 50 µJy → mag ~19.65 → kept
        {"object_id": 1, "right_ascension": 10.01, "declination": -5.0,
         "segmentation_area": 800.0, "flux_vis_psf": 50.0},
        # flux 0.01 µJy → mag ~28.9 → too faint → dropped
        {"object_id": 2, "right_ascension": 10.02, "declination": -5.0,
         "segmentation_area": 800.0, "flux_vis_psf": 0.01},
        # non-finite flux → dropped
        {"object_id": 3, "right_ascension": 10.03, "declination": -5.0,
         "segmentation_area": 800.0, "flux_vis_psf": float("nan")},
    ]
    cands = gc._candidates_from_results(rows)
    assert [c["id"] for c in cands] == ["gal_1"]
    assert cands[0]["ra"] == 10.01 and cands[0]["dec"] == -5.0


def test_candidates_handle_none_results():
    assert gc._candidates_from_results(None) == []


class _FakeJob:
    def __init__(self, rows):
        self._rows = rows

    def get_results(self):
        return self._rows


def _fake_launch(query):
    # Field at ra=10 returns one good galaxy + one sitting ON the lens (excluded);
    # field at ra=20 returns two good galaxies.
    if "10.0," in query:
        return _FakeJob([
            {"object_id": 1, "right_ascension": 10.01, "declination": -5.0,
             "segmentation_area": 800.0, "flux_vis_psf": 50.0},
            {"object_id": 2, "right_ascension": 10.0, "declination": -5.0,
             "segmentation_area": 800.0, "flux_vis_psf": 50.0},
        ])
    return _FakeJob([
        {"object_id": 3, "right_ascension": 20.02, "declination": 30.0,
         "segmentation_area": 800.0, "flux_vis_psf": 50.0},
        {"object_id": 4, "right_ascension": 20.03, "declination": 30.01,
         "segmentation_area": 800.0, "flux_vis_psf": 50.0},
    ])


def _lens_csv(tmp_path):
    p = tmp_path / "lenses.csv"
    p.write_text("id,ra,dec,grade\nL1,10.0,-5.0,A\nL2,20.0,30.0,A\n")
    return str(p)


def test_build_draws_3n_and_excludes_lenses(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "_login", lambda **k: True)
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    out = tmp_path / "galaxies.csv"
    path, n = gc.build(str(out), n_galaxies=3, lens_catalog_path=_lens_csv(tmp_path),
                       seed=0, cone_radius_arcmin=3.0, oversample=4)
    rows = list(csv.DictReader(open(path)))
    ids = {r["id"] for r in rows}
    assert n == 3
    assert "gal_2" not in ids                       # within 10" of lens L1 → excluded
    assert ids == {"gal_1", "gal_3", "gal_4"}
    assert all(r["grade"] == "gal" for r in rows)


def test_build_emits_verbose_log(monkeypatch, tmp_path):
    # The standalone Query-galaxies step relies on build's log to be diagnosable:
    # the ADQL, the field count, and per-field raw/kept/pool counts must surface.
    monkeypatch.setattr(gc, "_login", lambda **k: True)
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    logs = []
    gc.build(str(tmp_path / "galaxies.csv"), n_galaxies=3,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    blob = "\n".join(logs)
    assert "catalogue.mer_catalogue" in blob          # ADQL echoed once
    assert "2 lens field" in blob                      # field count up front
    assert any("raw" in m and "pool" in m for m in logs)   # per-field counts


def test_build_logs_shortfall(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "_login", lambda **k: True)
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    logs = []
    # The fake fields supply only 3 unique good galaxies; ask for far more.
    gc.build(str(tmp_path / "g.csv"), n_galaxies=50,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    assert any("only" in m and "50" in m for m in logs)


def test_build_diagnoses_zero_cone(monkeypatch, tmp_path):
    # When a cone returns 0 galaxies, build re-counts each cut in isolation so
    # the offending cut is named in the log (the one reading 0 while the bare
    # cone has sources).
    monkeypatch.setattr(gc, "_login", lambda **k: True)

    def fake_launch(query):
        if "COUNT(*)" in query:
            # The bare cone has 42 sources; the point_like cut is what zeroes it.
            if f"{gc._POINTLIKE_COL} = 0" in query:
                return _FakeJob([[0]])
            return _FakeJob([[42]])
        return _FakeJob([])                            # galaxy SELECT finds nothing

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=fake_launch))
    logs = []
    gc.build(str(tmp_path / "g.csv"), n_galaxies=3,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    blob = "\n".join(logs)
    assert "breakdown" in blob and "bare cone" in blob
    assert any("42" in m for m in logs)                # bare cone count surfaced
    assert any(gc._POINTLIKE_COL in m and "0" in m for m in logs)   # culprit named
    # The breakdown probes the flag's value distribution so the NULL/polarity
    # encoding is visible (= 0 vs = 1 vs IS NULL).
    assert any(f"{gc._POINTLIKE_COL} IS NULL" in m for m in logs)
    assert any(f"{gc._POINTLIKE_COL} = 1" in m for m in logs)
    # The cascade runs once, not once per field.
    assert sum("breakdown" in m for m in logs) == 1


def test_build_relaxed_logs_profile(monkeypatch, tmp_path):
    # The default (exploratory) profile is relaxed and must say so in the log.
    monkeypatch.setattr(gc, "_login", lambda **k: True)
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    logs = []
    gc.build(str(tmp_path / "g.csv"), n_galaxies=3,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    assert any("extended" in m.lower() for m in logs)


def test_build_notes_coverage_gap_without_breakdown(monkeypatch, tmp_path):
    # A 0-raw field whose bare cone is also empty is a coverage gap, not a cut:
    # it gets a one-line note and NOT the full per-cut breakdown (which would be
    # all-zeros and uninformative).
    monkeypatch.setattr(gc, "_login", lambda **k: True)

    def fake_launch(query):
        if "COUNT(*)" in query:
            return _FakeJob([[0]])                     # bare cone empty everywhere
        return _FakeJob([])                            # no galaxies anywhere

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=fake_launch))
    logs = []
    gc.build(str(tmp_path / "g.csv"), n_galaxies=1,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    blob = "\n".join(logs)
    assert "coverage gap" in blob
    assert "breakdown" not in blob                     # no breakdown on an empty cone


def test_build_relax_forces_breakdown_even_with_data(monkeypatch, tmp_path):
    # Under the relaxed (investigation) profile the strict-cut breakdown runs on
    # the first field even though the relaxed cones return galaxies, so the
    # offending strict cut is still named.
    monkeypatch.setattr(gc, "_login", lambda **k: True)

    def fake_launch(query):
        if "COUNT(*)" in query:
            return _FakeJob([[42]])
        return _FakeJob([
            {"object_id": 7, "right_ascension": 10.05, "declination": -5.0,
             "segmentation_area": 800.0, "flux_vis_psf": 50.0}])

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=fake_launch))
    logs = []
    gc.build(str(tmp_path / "g.csv"), n_galaxies=1,
             lens_catalog_path=_lens_csv(tmp_path), seed=0, log=logs.append)
    assert any("breakdown" in m for m in logs)         # ran despite non-empty cones
    assert any("raw" in m for m in logs)               # cones did return data


def test_build_requires_auth(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "_login", lambda **k: False)
    with pytest.raises(RuntimeError) as err:
        gc.build(str(tmp_path / "g.csv"), n_galaxies=3,
                 lens_catalog_path=_lens_csv(tmp_path), seed=0)
    # the console's one Euclid archive login lives in System › Connections
    assert "System › Connections" in str(err.value)
    assert "Evaluation page" not in str(err.value)


def test_build_with_client_skips_env_login(monkeypatch, tmp_path):
    # The WebUI authenticates via euclid_session (Euclid.login on the global
    # singleton), not env vars. When an already-authenticated client is passed,
    # build must NOT re-demand EUCLID_USER/PASSWORD — it should query and write.
    monkeypatch.setattr(gc, "_login", lambda **k: False)   # env login unavailable
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    out = tmp_path / "galaxies.csv"
    path, n = gc.build(str(out), n_galaxies=3,
                       lens_catalog_path=_lens_csv(tmp_path), seed=0,
                       client=object())   # truthy stand-in for an authed EuclidCatalog
    ids = {r["id"] for r in csv.DictReader(open(path))}
    assert n == 3 and ids == {"gal_1", "gal_3", "gal_4"}


def test_build_reuses_cache_without_requery(monkeypatch, tmp_path):
    out = tmp_path / "galaxies.csv"
    out.write_text("id,ra,dec,grade\n"
                   "gal_1,10.0,-5.0,gal\ngal_2,11.0,-5.0,gal\ngal_3,12.0,-5.0,gal\n")
    called = {"login": False}
    monkeypatch.setattr(gc, "_login",
                        lambda **k: called.__setitem__("login", True) or True)
    path, n = gc.build(str(out), n_galaxies=3,
                       lens_catalog_path="does-not-exist.csv", seed=0)
    assert n == 3 and called["login"] is False      # cache satisfied → no archive call


def test_build_seed_deterministic(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "_login", lambda **k: True)
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    a, _ = gc.build(str(tmp_path / "a.csv"), n_galaxies=2,
                    lens_catalog_path=_lens_csv(tmp_path), seed=7)
    b, _ = gc.build(str(tmp_path / "b.csv"), n_galaxies=2,
                    lens_catalog_path=_lens_csv(tmp_path), seed=7)
    ids_a = [r["id"] for r in csv.DictReader(open(a))]
    ids_b = [r["id"] for r in csv.DictReader(open(b))]
    assert ids_a == ids_b


def test_cli_invokes_build(monkeypatch, tmp_path):
    import importlib
    cli = importlib.import_module("scripts.fetch_galaxy_catalog")
    captured = {}

    def fake_build(out_csv=None, *, n_galaxies, lens_catalog_path, seed=0, **kw):
        captured.update(n_galaxies=n_galaxies, lens=lens_catalog_path, out=out_csv)
        return (out_csv or "galaxies.csv"), n_galaxies

    monkeypatch.setattr(cli.galaxy_catalog, "build", fake_build)
    rc = cli.main(["--n", "6", "--lens", "lenses.csv", "--out", str(tmp_path / "g.csv")])
    assert rc == 0
    assert captured["n_galaxies"] == 6 and captured["lens"] == "lenses.csv"


EARLIER = ("id,ra,dec,grade\n"
           "gal_91,10.1,-5.0,gal\ngal_92,10.2,-5.0,gal\ngal_93,20.1,30.0,gal\n")


def _failing_launch(query):
    raise OSError("archive down")


@pytest.mark.parametrize("regenerate", [True, False])
def test_a_build_without_one_answer_raises_and_leaves_the_stored_catalog(monkeypatch, tmp_path, regenerate):
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_failing_launch))
    out = tmp_path / "galaxies.csv"
    out.write_text(EARLIER)
    with pytest.raises(RuntimeError, match=r"all 2 .*failed.*archive down") as err:
        gc.build(str(out), n_galaxies=5, lens_catalog_path=_lens_csv(tmp_path), regenerate=regenerate,
                 client=object())
    assert str(out) in str(err.value)
    assert out.read_text() == EARLIER


def test_a_partly_failed_regeneration_keeps_earlier_galaxies_and_names_them(monkeypatch, tmp_path):
    def launch(query):
        return _fake_launch(query) if "20.0," in query else _failing_launch(query)

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=launch))
    out = tmp_path / "galaxies.csv"
    out.write_text(EARLIER)
    logs = []
    _, n = gc.build(str(out), n_galaxies=4, lens_catalog_path=_lens_csv(tmp_path), regenerate=True,
                    client=object(), log=logs.append)
    ids = [row["id"] for row in csv.DictReader(out.open())]
    assert n == 4 and set(ids[:2]) == {"gal_3", "gal_4"} and ids[2:] == ["gal_91", "gal_92"]
    assert any("1 of 2" in line and "gal_91, gal_92" in line for line in logs)


def test_a_regeneration_with_every_answer_keeps_no_earlier_galaxy(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job=_fake_launch))
    out = tmp_path / "galaxies.csv"
    out.write_text(EARLIER)
    _, n = gc.build(str(out), n_galaxies=50, lens_catalog_path=_lens_csv(tmp_path), regenerate=True,
                    client=object())
    assert n == 3 and {row["id"] for row in csv.DictReader(out.open())} == {"gal_1", "gal_3", "gal_4"}


def test_a_catalog_without_its_columns_is_an_error_and_stays(tmp_path):
    out = tmp_path / "galaxies.csv"
    out.write_text("")
    with pytest.raises(ValueError, match=r"galaxies\.csv.*--regenerate"):
        gc.build(str(out), n_galaxies=5, lens_catalog_path=_lens_csv(tmp_path), client=object())
    assert out.read_text() == ""
