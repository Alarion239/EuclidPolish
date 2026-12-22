# Decisions

Why the code has the values and limits it has: measurements, experiments and choices that led there, with
their dates, runs and commits. Code comments state only the reason that holds now; the history goes here.

| File | Subject |
|---|---|
| [config.md](config.md) | The constants in `euclid_polish/config.py` |
| [forward_model.md](forward_model.md) | The simulated observation: noise, bright stars, blank pixels |
| [population.md](population.md) | The fitted galaxy population: the noise removal of the colors, and the colors beyond the faint limit |
| [network_and_trainer.md](network_and_trainer.md) | The network, the losses, the penalties and the trainer |
| [training.md](training.md) | Recipes, `origin.json`, continued and diverged networks |
| [models.md](models.md) | The production networks and their scores |
| [removed_features.md](removed_features.md) | What is gone, and what replaced it |

## Adding an entry

- Put it under the heading of its topic, newest first when a topic has several.
- Say what was measured, on which data or run, with the numbers, and what was chosen.
- Name the constant or function, so that a search finds it. When a value changes, keep the old one here.
- Dates are ISO (2026-10-18). Member numbers refer to the model registry, job numbers to SLURM on FASRC.
