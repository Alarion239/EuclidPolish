"""The networks stored on this machine: which there are, what they are, how they score, and their outputs.

A model lives in ``<ckpt>/ensemble/member_NNN/`` whatever its class. The registry
(:mod:`euclid_polish.ensemble_registry`) says which are universal models (one multi-knee network each)
and which of them is production.

* :mod:`.model_specs` — the text names of models (``production``, ``universal:member_279``, …);
* :mod:`.model_list` — every model that can run here, and :mod:`.identity` its fingerprints;
* :mod:`.model_details`, :mod:`.training_time`, :mod:`.training_curves` — recipe and training history;
* :mod:`.model_table` — the registered models as rows, and one model in full;
* :mod:`.milestones` — the checkpoints a long run kept along the way;
* :mod:`.score_store`, :mod:`.scoring`, :mod:`.milestone_scores` — PSNR and spectra on the test fields;
* :mod:`.prediction`, :mod:`.output_store` — running a model on an image, and the stored outputs.
"""
