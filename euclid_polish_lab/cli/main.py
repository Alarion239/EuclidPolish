#!/usr/bin/env python3
"""The interactive menu of EuclidPolish: which actions there are, and where they are listed.

The actions themselves are in :mod:`euclid_polish_lab.cli.menu`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

from euclid_polish_lab.cli.menu import cutouts, psfs, reconstruction, records, star_catalog, training
from euclid_polish_lab.cli.menu.archive import ArchiveSession
from euclid_polish_lab.cli.menu.prompts import MenuItem, run_menu


def _euclid_items(session: ArchiveSession) -> list[MenuItem]:
    return [
        MenuItem("info", "📊 Show catalog info", lambda: star_catalog.show_info(session)),
        MenuItem("query", "🔍 Query bright stars catalog (region)",
                 lambda: star_catalog.query_region(session)),
        MenuItem("query_brightest", "🌟 Query brightest N stars",
                 lambda: star_catalog.query_brightest(session)),
        MenuItem("download", "⬇️  Download cutouts", lambda: cutouts.download(session)),
        MenuItem("extract_psf", "✨ Extract PSF (per band)", psfs.extract),
        MenuItem("psf_inventory", "📂 Show per-band PSF inventory", psfs.show_inventory),
        MenuItem("check", "✔️  Check cutouts integrity", cutouts.check_integrity),
        session.menu_item(),
    ]


def _sky_items() -> list[MenuItem]:
    return [
        MenuItem("generate_clean", "✨ Generate clean sky data", records.generate),
        MenuItem("convolve", "🌫️  Convolve HR to LR (dirty sky)", records.convolve),
    ]


def _training_items(session: ArchiveSession) -> list[MenuItem]:
    return [
        MenuItem("train", "🏋️  Train a new model (WDSR)", training.train),
        MenuItem("evaluate", "📈 Evaluate the production model", training.evaluate),
        MenuItem("reconstruct", "🔬 Reconstruct image (inference)", reconstruction.reconstruct),
        MenuItem("fetch_sr", "🌐 Fetch a sky position & super-resolve",
                 lambda: reconstruction.fetch(session)),
        MenuItem("inspect", "🔄 Inspect model checkpoints", training.inspect),
        MenuItem("plot_log", "📉 Plot a model's training log", training.plot_log),
    ]


def _visualization_items() -> list[MenuItem]:
    return [
        MenuItem("viz_cutouts", "🔭 Visualize Euclid cutouts", cutouts.visualize),
        MenuItem("viz_psf", "✨ Visualize PSF", psfs.visualize),
        MenuItem("viz_training", "🌌 Visualize training data", records.visualize),
        MenuItem("viz_star_positions", "⭐ Visualize star positions", star_catalog.draw_positions),
    ]


def _module(key: str, title: str, description: str, items: Callable[[], list[MenuItem]]) -> MenuItem:
    """The line of the first menu that opens the menu of one module."""
    return MenuItem(key, f"{title} - {description}",
                    lambda: run_menu(f"{title} - Select an action:", items))


def _modules(session: ArchiveSession) -> list[MenuItem]:
    return [
        _module("euclid", "🔭 Euclid Operations", "Query catalog, download cutouts, extract PSF",
                lambda: _euclid_items(session)),
        _module("sky", "🌌 Sky Generation", "Generate clean and dirty sky images", _sky_items),
        _module("training", "🧠 Model Training", "Train models, run the production model",
                lambda: _training_items(session)),
        _module("visualization", "📊 Visualization", "Visualize data and results", _visualization_items),
    ]


def main() -> None:
    """Run the menu until the user leaves it."""
    print("\n" + "=" * 60)
    print("  🌌 EuclidPolish - Super-resolution for Astronomical Images")
    print("=" * 60 + "\n")
    session = ArchiveSession()
    try:
        run_menu("Select a module:", lambda: _modules(session), leave=("exit", "❌ Exit"))
        print("\nGoodbye!")
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()
