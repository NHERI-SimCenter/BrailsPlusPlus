# Copyright (c) 2026 The Regents of the University of California
#
# This file is part of BRAILS++.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# You should have received a copy of the BSD 3-Clause License along with
# BRAILS++. If not, see <http://www.opensource.org/licenses/>.

"""Tests for the unit-count rules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from brails.utils.unit_count_rules import (
    HOUSING_CLASSES,
    LODGING_CLASSES,
    LODGING_FAMILIES,
    NONRESIDENTIAL_FAMILIES,
    RESIDENTIAL_FAMILIES,
    TIER_HOMES,
    TIER_LODGING,
    TIER_NONRESIDENTIAL,
    UNIT_COUNT_CLASSES,
    WHOLE_UNIT_MIDPOINTS,
    count_band,
    occupancy_tier,
    stated_number,
    unit_contribution,
    unit_range,
)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (3, 3),
        (2.5, 2.5),
        (np.int64(4), 4),
        (np.float32(0.5), 0.5),
        (True, None),
        (math.nan, None),
        (math.inf, None),
        ('3', None),
        (None, None),
    ],
)
def test_stated_number(value: Any, expected: Any) -> None:
    """A finite int, float or NumPy number is stated, and nothing else is."""
    assert stated_number(value) == expected


@pytest.mark.parametrize(
    ('units', 'expected'),
    [
        (0, 'RES1'),
        (1.0, 'RES1'),
        (1.9, 'RES1'),
        (2, 'RES3A'),
        (2.9, 'RES3A'),
        (3, 'RES3B'),
        (4.9, 'RES3B'),
        (5, 'RES3C'),
        (9.9, 'RES3C'),
        (10, 'RES3D'),
        (19.9, 'RES3D'),
        (20, 'RES3E'),
        (49.9, 'RES3E'),
        (50, 'RES3F'),
        (400, 'RES3F'),
    ],
)
def test_count_band(units: float, expected: str) -> None:
    """A count falls in the band whose lower bound it has reached."""
    assert count_band(units) == expected


@pytest.mark.parametrize(
    ('occupancy', 'resunits', 'expected'),
    [
        ('RES3B', 4, (4, False)),
        ('RES3B', 0, (3.5, True)),
        ('RES3B', -2, (3.5, True)),
        ('RES3B', None, (3.5, True)),
        ('RES3B', 'four', (3.5, True)),
        ('RES1', 0, (1.0, True)),
        ('RES2', 0, (1.0, True)),
        ('RES3A', 0, (2.0, True)),
        ('RES3C', 0, (7.0, True)),
        ('RES3D', 0, (14.5, True)),
        ('RES3E', 0, (34.5, True)),
        ('RES3F', 0, (100.0, True)),
        ('COM1', 12, (None, False)),
    ],
)
def test_unit_contribution(occupancy: str, resunits: Any, expected: tuple) -> None:
    """A housing record counts its units or its class midpoint."""
    assert unit_contribution(occupancy, resunits) == expected


@pytest.mark.parametrize(
    ('occupancy', 'expected'),
    [
        ('RES1', (1, 1)),
        ('RES2', (1, 1)),
        ('RES3A', (2, 2)),
        ('RES3B', (3, 4)),
        ('RES3C', (5, 9)),
        ('RES3D', (10, 19)),
        ('RES3E', (20, 49)),
        ('RES3F', (50, None)),
        ('RES3', (2, None)),
        ('RES', (1, None)),
    ],
)
def test_unit_range(occupancy: str, expected: tuple) -> None:
    """A housing occupancy class or the family RES gives its range of unit counts."""
    assert unit_range(occupancy) == expected


@pytest.mark.parametrize('occupancy', ['RES4', 'COM1', 'NONRES', 'res1'])
def test_unit_range_refused(occupancy: str) -> None:
    """An occupancy without a range of unit counts is refused."""
    with pytest.raises(ValueError, match='no range of unit counts'):
        unit_range(occupancy)


def test_families() -> None:
    """The occupancy families are eight, and lodging families name their class."""
    families = (*RESIDENTIAL_FAMILIES, *LODGING_FAMILIES, *NONRESIDENTIAL_FAMILIES)
    assert families == (
        'RES',
        'RES1',
        'RES2',
        'RES3',
        'RES4',
        'RES5',
        'RES6',
        'NONRES',
    )
    assert LODGING_FAMILIES == LODGING_CLASSES


@pytest.mark.parametrize(
    ('occupancy', 'expected'),
    [
        *((occupancy, TIER_HOMES) for occupancy in HOUSING_CLASSES),
        *((family, TIER_HOMES) for family in RESIDENTIAL_FAMILIES),
        *((occupancy, TIER_LODGING) for occupancy in LODGING_CLASSES),
        ('NONRES', TIER_NONRESIDENTIAL),
        ('COM1', TIER_NONRESIDENTIAL),
        ('IND2', TIER_NONRESIDENTIAL),
        ('res1', TIER_NONRESIDENTIAL),
        ('', TIER_NONRESIDENTIAL),
    ],
)
def test_occupancy_tier(occupancy: str, expected: int) -> None:
    """Each class or family has its tier, and any other string is nonresidential."""
    assert occupancy_tier(occupancy) == expected


def test_occupancy_tier_order() -> None:
    """Tiers rise from homes to lodging and group quarters to nonresidential uses."""
    assert TIER_HOMES < TIER_LODGING < TIER_NONRESIDENTIAL


def test_occupancy_tier_refused() -> None:
    """An occupancy that is not a string is refused."""
    with pytest.raises(TypeError, match='must be a string, not None'):
        occupancy_tier(None)


def test_whole_unit_midpoints() -> None:
    """Each class midpoint is rounded half up to whole units."""
    assert WHOLE_UNIT_MIDPOINTS == {
        'RES1': 1,
        'RES2': 1,
        'RES3A': 2,
        'RES3B': 4,
        'RES3C': 7,
        'RES3D': 15,
        'RES3E': 35,
        'RES3F': 100,
    }
