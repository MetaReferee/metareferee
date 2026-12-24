"""Shared helpers for the tests."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import settings

from metareferee.core.design import Design, cube, struts_from_list

settings.register_profile("metareferee", deadline=None, max_examples=40)
settings.load_profile("metareferee")


def body_centred_rows() -> list[tuple[int, int, tuple[int, ...]]]:
    return [(1, 0, (a, b, c)) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


@pytest.fixture
def body_centred() -> Design:
    nodes = [[0, 0, 0], [0.5, 0.5, 0.5]]
    return Design("body-centred", struts_from_list(nodes, body_centred_rows(), 0.5), cube(10))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261224)
