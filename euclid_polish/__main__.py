"""``python -m euclid_polish`` is the ``euclid-polish`` command."""

import sys

from euclid_polish.cli.app import main

if __name__ == "__main__":
    sys.exit(main())
