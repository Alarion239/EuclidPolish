"""The identity of a checkpoint, in ``provenance.json`` of its folder."""

from __future__ import annotations

from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp

# --------------------------------------------------------------------------- #
# Checkpoint identity sidecar
# --------------------------------------------------------------------------- #

def test_checkpoint_provenance_round_trip(tmp_path):
    from euclid_polish.provenance.checkpoint import (
        model_id_of_checkpoint,
        read_checkpoint_provenance,
        write_checkpoint_provenance,
    )
    ckpt = tmp_path / "wdsr"
    stamp = Stamp(id=ProvId("2f9c81aa"), produced_by=ProvId("2b8e44d1"),
                  parents=(ProvId("4b1e7a90"),), schema_version=3)
    write_checkpoint_provenance(str(ckpt), stamp)
    assert read_checkpoint_provenance(str(ckpt)) == stamp
    assert model_id_of_checkpoint(str(ckpt)) == ProvId("2f9c81aa")


def test_checkpoint_provenance_absent_is_none(tmp_path):
    from euclid_polish.provenance.checkpoint import (
        model_id_of_checkpoint,
        read_checkpoint_provenance,
    )
    assert read_checkpoint_provenance(str(tmp_path)) is None
    assert model_id_of_checkpoint(str(tmp_path)) is None
