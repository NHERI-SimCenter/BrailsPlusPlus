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
    OCCUPANCY_GROUPS,
    TIER_HOUSING,
    TIER_LODGING,
    TIER_NONRESIDENTIAL,
    UNIT_COUNT_CLASSES,
    WHOLE_UNIT_MIDPOINTS,
    compute_footprint_capacity,
    count_band,
    fit_to_capacity,
    gross_area,
    occupancy_tier,
    stated_number,
    unit_capacity,
    unit_contribution,
    unit_range,
    whole_number,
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
    ('value', 'expected'),
    [(3, 3), (3.0, 3), (np.float32(3.0), 3), (-0.0, 0), (2.5, None), (True, None)],
)
def test_whole_number(value: Any, expected: Any) -> None:
    """A whole number of any numeric type is read as an int."""
    number = whole_number(value)
    assert number == expected
    assert expected is None or type(number) is int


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
    ('occupancy', 'units', 'expected'),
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
def test_unit_contribution(occupancy: str, units: Any, expected: tuple) -> None:
    """A housing record counts its units or its class midpoint."""
    assert unit_contribution(occupancy, units) == expected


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
        ('HOUSING', (1, None)),
    ],
)
def test_unit_range(occupancy: str, expected: tuple) -> None:
    """A housing occupancy class or HOUSING gives its range of unit counts."""
    assert unit_range(occupancy) == expected


@pytest.mark.parametrize(
    'occupancy', ['RES', 'NONRES', 'NONRESIDENTIAL', 'RES4', 'COM1', 'res1']
)
def test_unit_range_refused(occupancy: str) -> None:
    """An occupancy without a range of unit counts is refused."""
    with pytest.raises(ValueError, match='no range of unit counts'):
        unit_range(occupancy)


def test_groups() -> None:
    """The occupancy groups are five, in this order."""
    assert OCCUPANCY_GROUPS == ('HOUSING', 'RES4', 'RES5', 'RES6', 'NONRESIDENTIAL')


@pytest.mark.parametrize(
    ('occupancy', 'expected'),
    [
        *((occupancy, TIER_HOUSING) for occupancy in HOUSING_CLASSES),
        ('HOUSING', TIER_HOUSING),
        *((occupancy, TIER_LODGING) for occupancy in LODGING_CLASSES),
        ('NONRESIDENTIAL', TIER_NONRESIDENTIAL),
        ('RES', TIER_NONRESIDENTIAL),
        ('NONRES', TIER_NONRESIDENTIAL),
        ('COM1', TIER_NONRESIDENTIAL),
        ('IND2', TIER_NONRESIDENTIAL),
        ('res1', TIER_NONRESIDENTIAL),
        ('', TIER_NONRESIDENTIAL),
    ],
)
def test_occupancy_tier(occupancy: str, expected: int) -> None:
    """Each class or group has its tier, and any other string is nonresidential."""
    assert occupancy_tier(occupancy) == expected


def test_occupancy_tier_order() -> None:
    """Tiers rise from housing to lodging to nonresidential."""
    assert TIER_HOUSING < TIER_LODGING < TIER_NONRESIDENTIAL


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


@pytest.mark.parametrize(
    ('gross', 'expected'),
    [
        (3000.0, 10),
        (299.0, 0),
        (300.0, 1),
        (np.float64(1500.0), 5),
        (None, None),
        (math.nan, None),
        (math.inf, None),
        (0.0, None),
        (-300.0, None),
    ],
)
def test_unit_capacity(gross: Any, expected: int | None) -> None:
    """A gross area holds one housing unit per MIN_UNIT_AREA_SQFT, rounded down."""
    assert unit_capacity(gross) == expected


def test_unit_capacity_of_another_limit() -> None:
    """The least gross area per unit sets the capacity."""
    assert unit_capacity(3000.0, 400.0) == 7


def test_unit_capacity_in_doubles() -> None:
    """A float32 min_unit_area_sqft gives the capacity that 300.0 gives."""
    assert unit_capacity(2999.9999, np.float32(300.0)) == 9


@pytest.mark.parametrize('limit', [0, -300.0, True, math.nan, math.inf, '300'])
def test_unit_capacity_refused(limit: Any) -> None:
    """A least gross area per unit that is not a number above zero is refused."""
    with pytest.raises(ValueError, match='finite number above zero'):
        unit_capacity(3000.0, limit)


@pytest.mark.parametrize('stories', [1, 3, 3.0, np.int64(3)])
def test_gross_area_without_floors(stories: Any) -> None:
    """Without floors the gross area is the plan area times the story count."""
    assert gross_area(1200.0, stories) == 1200.0 * stories


@pytest.mark.parametrize(
    ('stories', 'expected'),
    [(10, 500.0 * 2 + 80.0 * 8), (12, 500.0 * 2 + 80.0 * 10), (1, 500.0)],
)
def test_gross_area_with_floors(stories: int, expected: float) -> None:
    """A podium of 2 floors under a tower of 10 counts each floor once."""
    floors = [(2, 500.0), (10, 80.0)]
    assert gross_area(500.0, stories, floors) == expected
    assert gross_area(500.0, stories, floors) <= 500.0 * stories


@pytest.mark.parametrize('kind', [np.float32, np.float16, np.int64, int])
def test_gross_area_in_doubles(kind: type) -> None:
    """A story count of any numeric type gives the area that 3.0 gives."""
    plan, towers = 6782.5557791559395, 1765.6177135731687
    floors = [(2, plan), (9, towers)]
    assert gross_area(plan, kind(3), floors) == plan * 2 + towers
    assert gross_area(plan, kind(3)) == plan * 3.0
    assert type(gross_area(plan, kind(3), floors)) is float


@pytest.mark.parametrize(
    ('plan', 'stories'),
    [
        (1200.0, 0),
        (1200.0, -1),
        (1200.0, math.nan),
        (0.0, 2),
        (None, 2),
        (1200.0, True),
    ],
)
def test_gross_area_refused(plan: Any, stories: Any) -> None:
    """A plan area or story count that is not a number above zero is refused."""
    with pytest.raises(ValueError, match='finite numbers above zero'):
        gross_area(plan, stories)


@pytest.mark.parametrize(
    'floors',
    [
        [(10, 80.0), (2, 500.0)],
        [(2, 500.0), (2, 80.0)],
        [(math.nan, 80.0), (2, 500.0)],
        [(2, 500.0), ('10', 80.0)],
        [(2, 500.0), (10, '80')],
        [(2, 500.0), (10, -80.0)],
        [(2, 500.0), (10, math.nan)],
        [(2, None), (10, 80.0)],
        [(0, 500.0), (10, 80.0)],
        [(1.5, 500.0), (10, 80.0)],
        [(2, 500.0, 1)],
    ],
)
def test_gross_area_refuses_bad_rows(floors: list) -> None:
    """Rows that gross_area does not take are refused."""
    with pytest.raises(
        ValueError, match='whole numbers of one or more in ascending'
    ):
        gross_area(500.0, 10, floors)


@pytest.mark.parametrize(
    ('asset_id', 'stories', 'limit', 'expected'),
    [
        ('a', 3, 300.0, 12),
        ('a', np.int64(3), 300.0, 12),
        ('a', 3, 250.0, 14),
        ('b', 10, 300.0, 5),
        ('b', 1, 300.0, 1),
    ],
)
def test_compute_footprint_capacity(
    asset_id: str, stories: Any, limit: float, expected: int
) -> None:
    """A footprint holds the housing units of its gross area, rounded down."""
    plan_areas = {'a': 1200.0, 'b': 500.0}
    floors = {'b': [(2, 500.0), (10, 80.0)]}
    capacity = compute_footprint_capacity(
        asset_id, stories, plan_areas, floors, limit
    )
    assert capacity == expected


@pytest.mark.parametrize(
    ('asset_id', 'stories'),
    [('c', 3), ('a', None), ('a', math.nan), ('a', 'NA'), ('a', '')],
)
def test_compute_footprint_capacity_none(asset_id: str, stories: Any) -> None:
    """A footprint without a plan area or a story count has no capacity."""
    plan_areas = {'a': 1200.0}
    assert (
        compute_footprint_capacity(asset_id, stories, plan_areas, {}, 300.0) is None
    )


@pytest.mark.parametrize('stories', [0, -1, True])
def test_compute_footprint_capacity_refused(stories: Any) -> None:
    """A story count that gross_area does not take is refused."""
    with pytest.raises(ValueError, match='finite numbers above zero'):
        compute_footprint_capacity('a', stories, {'a': 1200.0}, {}, 300.0)


@pytest.mark.parametrize(
    ('occupancy', 'units', 'capacity', 'expected'),
    [
        ('RES3C', 6, 4, ('RES3B', 4)),
        ('RES3D', None, 4, ('RES3B', None)),
        ('RES3', None, 4, ('RES3', None)),
        ('RES3', None, 1, ('RES1', None)),
        ('RES3A', 2, 0, ('RES1', 1)),
        ('RES2', 1, 0, ('RES2', 1)),
        ('RES3C', 7, 12, ('RES3C', 7)),
        ('RES3C', 8, 6, ('RES3C', 6)),
        (None, 9, 4, (None, 4)),
        (None, None, 4, (None, None)),
        ('RES3C', 6, np.int64(4), ('RES3B', 4)),
        ('RES3C', 6, np.float64(4.0), ('RES3B', 4)),
    ],
)
def test_fit_to_capacity(
    occupancy: str | None, units: float | None, capacity: int, expected: tuple
) -> None:
    """A dwelling is lowered to the occupancy class and units its capacity holds."""
    assert fit_to_capacity(occupancy, units, capacity) == expected


def test_fit_to_capacity_refused() -> None:
    """An occupancy class that is not a housing occupancy class is refused."""
    with pytest.raises(ValueError, match='not a housing occupancy class'):
        fit_to_capacity('COM1', 4, 10)


@pytest.mark.parametrize('capacity', [math.nan, None, True, 4.7, '4'])
def test_fit_to_capacity_refuses_a_capacity_that_is_not_a_whole_number(
    capacity: Any,
) -> None:
    """A capacity that is not a whole number, a bool among them, is refused."""
    with pytest.raises(ValueError, match='must be a whole number'):
        fit_to_capacity('RES3D', 30, capacity)


@pytest.mark.parametrize('capacity', [10, np.int64(10), np.float64(10.0), 10.0])
def test_fit_to_capacity_cuts_to_an_int(capacity: Any) -> None:
    """A whole capacity of any numeric type cuts a unit count to a Python int."""
    occupancy, units = fit_to_capacity('RES3D', 30, capacity)
    assert (occupancy, units) == ('RES3D', 10)
    assert type(units) is int
