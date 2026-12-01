"""The library's exceptions: one small family, so callers can catch exactly what they mean.

    MicroError
    |-- DataInputError (ValueError)        malformed or inconsistent market data at a boundary
    |   `-- InvalidParameterError          a parameter outside its valid range
    |-- SequenceGapError                   updates missing from a feed: the book must be rebuilt
    `-- ChecksumMismatchError              a rebuilt book disagrees with the exchange's checksum

The rule is to fail loudly: a book that silently drifts from the exchange is worse than an
exception. Recorders catch the last two, log them and resynchronise; they never fill a gap.
"""

from __future__ import annotations


class MicroError(Exception):
    """Base class for every error raised on purpose by the library."""


class DataInputError(MicroError, ValueError):
    """Malformed or inconsistent market data passed to a public function."""


class InvalidParameterError(DataInputError):
    """A parameter outside its valid range."""


class SequenceGapError(MicroError):
    """Updates are missing: the local book can no longer be trusted and must be rebuilt."""


class ChecksumMismatchError(MicroError):
    """The local book disagrees with the checksum the exchange sent."""
