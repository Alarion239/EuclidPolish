"""Pixel types by knee use: which pixels a model reads through which knees.

The console's Models › Knees › Pixel types page runs these as local jobs and shows
the figures; ``scripts/knee_pixel_types.py`` is the command line. The numerics are in
:mod:`euclid_polish_lab.eval.knee_pixel_types`.

* :mod:`.samples` reads the sampled pixels of a run and cuts their stamps;
* :mod:`.analysis` groups the pixels of one band of one model;
* :mod:`.figures` draws an analysis, :mod:`.views` writes it for the browser;
* :mod:`.comparison` compares models, :mod:`.comparison_figures` draws that;
* :mod:`.reports` writes the folders, lists them and holds the jobs of the console.
"""
