"""The networks stored on this machine: which there are, what they are, how they score, and their outputs.

A model lives in ``<ckpt>/ensemble/member_NNN/`` whatever its class. The registry
(:mod:`euclid_polish_lab.ensemble_registry`) says which are universal models (one multi-knee network each)
and which of them is production.

* :mod:`.model_specs` — the text names of models (``production``, ``universal:member_279``, …);
* :mod:`.locations` — the folders of the models, their scores and their outputs;
* :mod:`.model_list` — every model that can run here, and :mod:`.checkpoints` its fingerprints;
* :mod:`.networks` — loading one of them;
* :mod:`.model_details`, :mod:`.training_time`, :mod:`.training_curves` — recipe and training history;
* :mod:`.milestones` — the checkpoints a long run kept along the way;
* :mod:`.score_store`, :mod:`.scoring`, :mod:`.milestone_scores` — PSNR and spectra on the test fields;
* :mod:`.prediction`, :mod:`.output_store`, :mod:`.sr_cache` — running a model on an image, the stored
  outputs, and the cache of the images that several runs share.
"""
