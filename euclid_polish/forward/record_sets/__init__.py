"""Record sets: the training data as TFRecords of clean scenes and what Euclid delivers of them.

A set has the splits ``train``, ``validate`` and ``test``. Each split is up to four files whose records pair
by position: ``clean_<split>`` (starless scenes), ``sources_<split>.csv`` (what was drawn in them),
``hr_<split>`` (the scenes with their recorded stars, the target) and ``dirty_<split>`` (the observation of
``hr_<split>``, the input).

* :mod:`~euclid_polish.forward.record_sets.request`: which splits a run makes, their seeds and the two models.
* :mod:`~euclid_polish.forward.record_sets.files`: the files of a split, and whether they are complete.
* :mod:`~euclid_polish.forward.record_sets.shards`: the parts of a split that parallel workers write; resume.
* :mod:`~euclid_polish.forward.record_sets.description`: what a file says about itself and its scenes.
* :mod:`~euclid_polish.forward.record_sets.continuation`: whether records on disk fit the settings of a run.
* :mod:`~euclid_polish.forward.record_sets.observation`: what a file shows, compared with live training.
* :mod:`~euclid_polish.forward.record_sets.starfull`: a starless scene observed with its recorded stars.
* :mod:`~euclid_polish.forward.record_sets.serial`: one process, scenes first and then their observations.
* :mod:`~euclid_polish.forward.record_sets.parallel`: many processes, each scene observed as it is made.
"""
