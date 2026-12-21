"""The actions of the interactive menu, by topic.

Every action is a function that asks its questions, calls the library and prints what came of it. The menus
that list the actions are in :mod:`euclid_polish_lab.cli.main`.

- :mod:`.prompts`: the questions that several actions ask, and how an action ends early
- :mod:`.archive`: the login at the Euclid archive
- :mod:`.star_catalog`: the local catalog of bright stars
- :mod:`.cutouts`: the images of those stars
- :mod:`.psfs`: the PSFs made from the images
- :mod:`.records`: the training data
- :mod:`.training`: training and scoring of models
- :mod:`.reconstruction`: super-resolution with the production model
"""
