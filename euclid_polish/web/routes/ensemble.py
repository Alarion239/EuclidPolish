"""Routes of the Models workspace: the registered models and one model's detail,
the training jobs and curves, the production switch, archive / restore, the
universal models (payload, milestones, spectra, score, pull) and the
train-command preview. ``mode`` defaults to STARFULL; errors under
``/ensemble/`` are JSON ``{error}``.
"""

from __future__ import annotations

from flask import jsonify, request

from euclid_polish import ensemble_registry
from euclid_polish.ensemble_registry import member_name
from euclid_polish.eval.stored_models import model_table, training_curves
from euclid_polish.eval.stored_models.locations import ensemble_dir
from euclid_polish.eval.stored_models.scoring import universal_targets
from euclid_polish.web import errors
from euclid_polish.web.fasrc_gate import requires_fasrc
from euclid_polish.web.fasrc_pipeline import TaskParamError
from euclid_polish.web.helpers import milestones
from euclid_polish.web.helpers.model_archive import job_archive_member, job_restore_member
from euclid_polish.web.helpers.model_pull import job_universal_pull
from euclid_polish.web.helpers.remote_curves import remote_training_curves
from euclid_polish.web.helpers.training_jobs import (
    ledger_universal_names,
    train_command_preview,
    training_jobs,
)
from euclid_polish.web.helpers.universal_models import job_universal_score, universal_payload
from euclid_polish.web.helpers.universal_spectra import spectra_map_payload, spectra_payload
from euclid_polish.web.jobs import REGISTRY


def _mode_starless(default: str = "starfull") -> bool:
    """Star regime of a request (``?mode=`` / form ``mode=``): STARFULL unless
    it asks for ``starless``."""
    src = request.args if request.args.get("mode") is not None else request.form
    return (src.get("mode", default) or default).lower() == "starless"


def _bad(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


def _active_member_names() -> set[str]:
    """The active models of the registry that are not universal (``member_NN``)."""
    return set(ensemble_registry.load_registry(ensemble_dir())["active"])


def _universal_member_names() -> set[str]:
    """The registered universal models (standalone, ``member_NN``)."""
    return set(ensemble_registry.load_registry(ensemble_dir())["universal"])


def _form_bool(name: str, default: bool = False) -> bool:
    raw = request.form.get(name)
    if raw is None or raw == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _form_number(name: str, default, cast, *, lo=None, hi=None):
    """A form number within [lo, hi]; ValueError names the field."""
    raw = request.form.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ValueError(f"{name} must be within [{lo}, {hi}]")
    return value


def _form_list(name: str) -> list[str]:
    values = request.form.getlist(name)
    raw = ",".join(values) if len(values) > 1 else (request.form.get(name) or "")
    return [token.strip() for token in str(raw).split(",") if token.strip()]


def _register_members(app):
    @app.route("/ensemble/members.json")
    def ensemble_members_json():
        """One joined row per active member of the regime."""
        return jsonify(model_table.members_payload(_mode_starless(), training_jobs()))

    @app.route("/ensemble/member/<name>.json")
    def ensemble_member_json(name: str):
        """One model's inspector payload (active, universal or archived)."""
        try:
            detail = model_table.member_detail(name, training_jobs())
        except ValueError as exc:
            return _bad(str(exc))
        if detail is None:
            return _bad(f"unknown member {name}", 404)
        return jsonify(detail)

    @app.route("/ensemble/training-jobs.json")
    def ensemble_training_jobs_json():
        """Every ensemble_train submission in the local job log (newest first):
        Models › Train's presets, "Repeat last batch" and "Clone a past job"."""
        return jsonify({"jobs": training_jobs()})

    @app.route("/ensemble/production", methods=["POST"])
    def ensemble_production():
        """Make a registered universal model production (``model``: any
        ``universal:member_NNN`` / ``member_NNN`` / ``NNN`` spelling). Instant
        (no job)."""
        raw = (request.form.get("model") or "").strip()
        if not raw:
            return _bad("name the model (model=universal:member_NNN)")
        base = ensemble_dir()
        try:
            ensemble_registry.set_production(base, member_name(raw.removeprefix("universal:")))
        except ValueError as exc:
            return _bad(str(exc))
        name = ensemble_registry.production_name(base)
        return jsonify({"ok": True, "production": name,
                        "spec": f"universal:{name}" if name else "production"})

    @app.route("/ensemble/training-curves.json")
    def ensemble_training_curves_json():
        """Training series (rollback-deduped) for the in-browser charts —
        the registered models with a checkpoint here: joint + per-band PSNR, the
        loss series, gradient norm and step time, with the facets the lines
        color by — then the models of recent training jobs that are not pulled
        yet (``remote``: training or finished on FASRC), read live from their
        event streams. A registered model counts as local (never fetched); a
        remote entry of a model the job log created as a
        universal model carries ``universal: true``. Empty ``members`` → the
        client shows an empty state."""
        base = ensemble_dir()
        registry = ensemble_registry.load_registry(base)
        remote = remote_training_curves(
            [*registry["active"], *registry["universal"]],
            [str(t.get("name")) for t in registry["archived"]],
            universal_names=ledger_universal_names(base=base))
        return jsonify({"members": training_curves.local_training_curves() + remote})


def _register_archive(app):
    @app.route("/ensemble/archive-member", methods=["POST"])
    def ensemble_archive_member():
        """Retire one model: zip → tracking campaign, registry tombstone, folder
        deleted. The name is validated (and must be active or a registered
        universal model) before the job starts: 400 JSON."""
        try:
            name = member_name(request.form.get("member") or "")
        except ValueError as exc:
            return _bad(str(exc))
        if name not in _active_member_names() and name not in _universal_member_names():
            return _bad(f"{name} is not an active member or a universal model")
        if ensemble_registry.production_name(ensemble_dir()) == name:
            return _bad(f"{name} is the production model — make another model production first")
        job_id = REGISTRY.spawn(
            f"model: archive {name} → tracking",
            target=lambda cap: job_archive_member(cap, name=name),
        )
        return jsonify({"ok": True, "job_id": job_id})

    @app.route("/ensemble/restore-member", methods=["POST"])
    def ensemble_restore_member():
        """Restore an archived member from its tracking zip (local job)."""
        try:
            name = member_name(request.form.get("member") or "")
        except ValueError as exc:
            return _bad(str(exc))
        job_id = REGISTRY.spawn(
            f"model: restore {name} from its archive zip",
            target=lambda cap: job_restore_member(cap, name=name),
            kind="member-restore")
        return jsonify({"ok": True, "job_id": job_id})


def _register_universal(app):
    @app.route("/ensemble/universal.json")
    def ensemble_universal_json():
        """Models › Universal: every universal model the panel lists
        (single-image multi-knee) with its recipe, training time, hardware and
        test score, production's own score, and the universal models still
        only on FASRC (from the local job log). Local files only."""
        return jsonify(universal_payload(_mode_starless()))

    @app.route("/ensemble/universal/milestones.json")
    def ensemble_universal_milestones_json():
        """Models › Universal › Milestones: each long run's measured
        milestones (synthetic score per step, JWST resolution per band beside
        the reference models). Local files only."""
        return jsonify(milestones.report_payload())

    @app.route("/ensemble/universal/spectra.json")
    def ensemble_universal_spectra_json():
        """Models › Spectra: every local universal model's power spectrum
        against the truth's (coherence, transfer) and the direction structure
        of its error, from the records the score job writes. Local files
        only."""
        return jsonify(spectra_payload())

    @app.route("/ensemble/universal/spectra/<name>.json")
    def ensemble_universal_spectra_map_json(name: str):
        """One universal model's 2-D error-direction map (404 when the name is
        no local universal model or it has no spectra yet)."""
        try:
            name = member_name(name)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        payload = spectra_map_payload(name)
        if payload is None:
            return jsonify({"ok": False, "error": f"no spectra for {name} — not a local universal "
                                                  "model, or not computed yet"}), 404
        return jsonify(payload)


def _register_universal_jobs(app):
    @app.route("/ensemble/universal/score", methods=["POST"])
    def ensemble_universal_score():
        """Score the universal models (``members``: comma list, default every
        one the panel lists; ``force=1`` rescores current entries;
        ``spectra=1`` also re-runs the models whose spectra are missing or
        stale) on the test fields (local job, one at a time). Every model
        scored gets its spectra."""
        try:
            members = [member_name(token) for token in _form_list("members")]
        except ValueError as exc:
            return _bad(str(exc))
        local = universal_targets(ensemble_dir())
        unknown = [n for n in members if n not in local]
        if unknown:
            return _bad("not a local universal model with a checkpoint: " + ", ".join(unknown))
        force = _form_bool("force")
        spectra = _form_bool("spectra")
        what = ", ".join(members) if members else "every universal model"
        job, started = REGISTRY.spawn_exclusive(
            f"universal: score {what} on the test fields"
            + (" (forced)" if force else "") + (" + spectra" if spectra else ""),
            lambda cap: job_universal_score(cap, members=members or None, force=force,
                                            spectra=spectra),
            kind="universal-score")
        return jsonify({"ok": True, "job_id": job.job_id, "already_running": not started})

    @app.route("/ensemble/universal/pull", methods=["POST"])
    @requires_fasrc
    def ensemble_universal_pull():
        """Pull universal models from FASRC as standalone models (``members``:
        comma list, required; registered before the rsync, never activated).
        Active or archived names are refused up front (local job)."""
        try:
            members = list(dict.fromkeys(member_name(token) for token in _form_list("members")))
        except ValueError as exc:
            return _bad(str(exc))
        if not members:
            return _bad("name the universal models to pull (members)")
        registry = ensemble_registry.load_registry(ensemble_dir())
        tombstoned = {str(t.get("name")) for t in registry["archived"]}
        for name in members:
            if name in registry["active"]:
                return _bad(f"{name} is an active member")
            if name in tombstoned:
                return _bad(f"{name} is archived (tombstoned)")
        job, started = REGISTRY.spawn_exclusive(
            f"universal: pull {', '.join(members)} from FASRC",
            lambda cap: job_universal_pull(cap, members=members),
            kind="universal-pull")
        return jsonify({"ok": True, "job_id": job.job_id, "already_running": not started})

    @app.route("/ensemble/train/preview", methods=["POST"])
    def ensemble_train_preview():
        """The member names + ``train_ensemble.py`` command an ensemble_train
        submit with this form would run (nothing reaches FASRC)."""
        form = request.form.to_dict()
        members = request.form.getlist("members")
        if len(members) > 1:
            form["members"] = ",".join(members)
        try:
            return jsonify(train_command_preview(form))
        except (ValueError, TaskParamError) as exc:
            return _bad(str(exc))


def register(app):
    errors.json_errors_for(app, "/ensemble/")
    _register_members(app)
    _register_archive(app)
    _register_universal(app)
    _register_universal_jobs(app)
