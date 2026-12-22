"""The self-check of the two FFT paths of the grid detector and of the training
penalty: it passes on a sound TensorFlow and names a batched path that is not."""
from __future__ import annotations

import tensorflow as tf

from euclid_polish_lab.eval.battery import grid_selfcheck


def test_every_stage_agrees_on_a_sound_device(capsys):
    assert grid_selfcheck.main(["--device", "/CPU:0"]) == 0
    said = capsys.readouterr().out
    assert "WRONG" not in said and "training isotropy" in said and "TensorFlow" in said


def test_a_batched_fft_that_loses_entries_is_named(monkeypatch, capsys):
    real = tf.signal.fft2d

    def broken(x, *args, **kwargs):
        out = real(x, *args, **kwargs)
        if len(out.shape) <= 4:
            return out
        flat = tf.reshape(out, (-1, out.shape[-2], out.shape[-1]))
        keep = tf.cast(tf.range(tf.shape(flat)[0]) < 16, tf.complex64)[:, None, None]
        return tf.reshape(flat * keep, tf.shape(out))

    monkeypatch.setattr(tf.signal, "fft2d", broken)
    assert grid_selfcheck.main(["--device", "/CPU:0"]) == 1
    wrong = [line for line in capsys.readouterr().out.splitlines() if "WRONG" in line]
    assert any("fft2d, rank 6" in line and "first at 16 of 144" in line for line in wrong)
    assert any("zscore of a whole image" in line for line in wrong)
    assert not any("fft2d, rank 4" in line or "statistics of stacked windows" in line for line in wrong)


def test_a_contraction_that_reads_wrong_rows_is_named(monkeypatch, capsys):
    real = tf.einsum

    def broken(equation, *operands, **kwargs):
        out = real(equation, *operands, **kwargs)
        if equation != "...ij,rij->...r" or len(out.shape) <= 3:
            return out
        flat = tf.reshape(out, (-1, out.shape[-1]))
        shifted = tf.concat([flat[:16], tf.roll(flat[16:], 1, axis=0)], axis=0)
        return tf.reshape(shifted, tf.shape(out))

    monkeypatch.setattr(tf, "einsum", broken)
    assert grid_selfcheck.main(["--device", "/CPU:0"]) == 1
    wrong = [line for line in capsys.readouterr().out.splitlines() if "WRONG" in line]
    assert any("(grid detector)" in line and "first at 16 of 196" in line for line in wrong)
    assert not any("fft2d" in line or "(training penalty)" in line for line in wrong)
