"""The exception family and the shared chart style load and behave."""

from __future__ import annotations

import pytest

from quant_micro import plotting
from quant_micro.errors import (
    ChecksumMismatchError,
    DataInputError,
    InvalidParameterError,
    MicroError,
    SequenceGapError,
)


def test_errors_subclass_the_builtins_they_stand_for() -> None:
    assert issubclass(InvalidParameterError, DataInputError)
    assert issubclass(DataInputError, ValueError)
    for err in (SequenceGapError, ChecksumMismatchError, DataInputError):
        assert issubclass(err, MicroError)
    with pytest.raises(ValueError):
        raise InvalidParameterError("bad")


def test_themes_are_distinct() -> None:
    assert plotting.LIGHT.surface != plotting.DARK.surface
    assert len(plotting.LIGHT.series) == len(plotting.DARK.series)
