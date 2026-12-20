"""The error for a file that exists but cannot be read."""


class DamagedFileError(ValueError):
    """A file that exists but cannot be read. Its message names the file and says what to do.

    Such a file is never taken as an empty one, because the next write would then replace it.
    """
