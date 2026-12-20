"""Folders of trained models with the files the console reads: checkpoint manifest, training log
and ``origin.json``."""
from __future__ import annotations

import json
import os

LOG_HEADER = ("step,wall_time,loss,psnr_stretched,psnr_raw,psnr_vis,psnr_y_e,psnr_j_e,"
              "psnr_h_e,gnorm_avg,gnorm_max,clip_norm,duration_s,combined_loss,is_baseline\n")


def write_member(base, i, *, steps=(1000, 2000), origin=None, ckpt="ckpt-5"):
    """Write ``member_<i>`` under ``base`` with a training log at ``steps``; returns its folder."""
    d = os.path.join(base, f"member_{i:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint"), "w") as f:
        f.write(f'model_checkpoint_path: "{ckpt}"\n')
    with open(os.path.join(d, f"{ckpt}.index"), "wb") as f:
        f.write(b"idx")
    rows = "".join(f"{s},1,0.5,{40 + s / 1000},90,39,41,40,40,3.0,9.0,5,{100 + s / 100},0.1,\n"
                   for s in steps)
    with open(os.path.join(d, "training_log.csv"), "w") as f:
        f.write(LOG_HEADER + rows)
    with open(os.path.join(d, "origin.json"), "w") as f:
        json.dump({"loss_norm": "l2", "seed": 1000 + i, "target_steps": 2000, **(origin or {})}, f)
    return d
