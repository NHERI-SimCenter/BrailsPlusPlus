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

"""
Housing units, occupancy classes, groups and tiers, gross areas and unit capacities.

.. autosummary::

      count_band
      unit_contribution
      point_class
      stated_number
      whole_number
      unit_range
      occupancy_tier
      are_valid_floor_rows
      gross_area
      unit_capacity
      compute_footprint_capacity
      fit_to_capacity
"""

from __future__ import annotations

import math
import sys
from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from brails.types.asset_inventory import is_missing_value

# UNIT_COUNT_CLASSES holds the classes that name a unit band: the
# single-family, mobile home and multi-family classes of the Hazus Inventory
# Technical Manual, Hazus 7.0 (FEMA, June 2025), Table 4-1, p. 4-2, which Hazus 6.1
# prints alike in its own Table 4-1. The table's other residential classes, RES4 to
# RES6, carry no unit count here. The two year samplers, the unit budget, the pair
# re-draw and the observed-donor imputer's default status read the same tuple as
# their residential classes.
RES3_CLASSES = ('RES3A', 'RES3B', 'RES3C', 'RES3D', 'RES3E', 'RES3F')
UNIT_COUNT_CLASSES = ('RES1', 'RES2', *RES3_CLASSES)

# The bare multi-family class, which names no count band.
MULTI_FAMILY_CLASS = 'RES3'

# The housing occupancy classes, whose unit counts lie in the range unit_range gives.
HOUSING_CLASSES = (*UNIT_COUNT_CLASSES, MULTI_FAMILY_CLASS)

# Lower bound of each count band, the unit ranges of the occupancy classes in the
# Hazus Inventory Technical Manual, Hazus 7.0 (FEMA, June 2025), Table 4-1, p. 4-2. A
# unit count falls in the band whose lower bound it has reached.
COUNT_BANDS = (
    (50, 'RES3F'),
    (20, 'RES3E'),
    (10, 'RES3D'),
    (5, 'RES3C'),
    (3, 'RES3B'),
    (2, 'RES3A'),
    (0, 'RES1'),
)

COUNTED_FAMILIES = ('RES1', 'RES3')

# Lodging (RES4) and group quarters (RES5, RES6) count rooms or beds, not units.
LODGING_CLASSES = ('RES4', 'RES5', 'RES6')

# The occupancy groups a record states where its occupancy class is unknown: a
# building of dwelling units, lodging or group quarters, each group naming its
# occupancy class, and any other use.
HOUSING_GROUP = 'HOUSING'
NONRESIDENTIAL_GROUP = 'NONRESIDENTIAL'
OCCUPANCY_GROUPS = (HOUSING_GROUP, *LODGING_CLASSES, NONRESIDENTIAL_GROUP)

# The tiers of an occupancy class or occupancy group. Where records of different
# tiers describe one building, the lower tier number takes precedence: housing, then
# lodging, then nonresidential.
TIER_HOUSING = 0
TIER_LODGING = 1
TIER_NONRESIDENTIAL = 2

# Units a housing record contributes when its NumberOfUnits is zero, negative or
# missing: the midpoint of its occupancy class's unit band, one dwelling for RES1 and
# RES2, and a fixed count for the open RES3F band.
UNIT_MIDPOINTS = {
    'RES1': 1.0,
    'RES2': 1.0,
    'RES3A': 2.0,
    'RES3B': 3.5,
    'RES3C': 7.0,
    'RES3D': 14.5,
    'RES3E': 34.5,
    'RES3F': 100.0,
}

WHOLE_UNIT_MIDPOINTS = {c: math.floor(m + 0.5) for c, m in UNIT_MIDPOINTS.items()}

# The least gross area per housing unit, in square feet.
MIN_UNIT_AREA_SQFT = 300.0


def stated_number(value: object) -> float | int | None:
    """
    Return a feature value that states a finite number, or None.

    Args:
        value (object):
            A raw feature value.

    Returns:
        float or int or None:
            The value itself where it is an int or float within the finite range
            of a float (a bool is not), otherwise None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    number = value.item() if isinstance(value, np.number) else value
    return number if abs(number) <= sys.float_info.max else None


def whole_number(value: object) -> int | None:
    """
    Return a feature value that states a whole number, or None.

    Args:
        value (object):
            A raw feature value.

    Returns:
        int or None:
            The whole number that :func:`stated_number` reads from the value, of any
            numeric type, as an ``int``; None where it reads none or a fraction.
    """
    number = stated_number(value)
    return int(number) if number is not None and float(number).is_integer() else None


def count_band(units: float) -> str:
    """
    Return the class of the count band a unit count falls in.

    Args:
        units (float):
            A unit count, summed or per record.

    Returns:
        str:
            The class of its band in :data:`COUNT_BANDS`.
    """
    for lower_bound, name in COUNT_BANDS:
        if units >= lower_bound:
            return name
    return 'RES1'


def unit_range(occupancy: str) -> tuple[int, int | None]:
    """
    Return the least and greatest unit count of a housing occupancy class or HOUSING.

    Args:
        occupancy (str):
            A housing occupancy class of :data:`HOUSING_CLASSES`, or the occupancy
            group :data:`HOUSING_GROUP`.

    Returns:
        tuple[int, int | None]:
            The least unit count and the greatest, ``None`` where the range has no
            top: one unit for ``RES1`` and ``RES2``, the count band of
            :data:`COUNT_BANDS` for ``RES3A`` to ``RES3F``, from the least unit
            count of ``RES3A``, with no top, for the bare class, and at least one
            unit for the occupancy group.

    Raises:
        ValueError:
            If the occupancy is none of these.
    """
    lower_bounds = {band: lower for lower, band in COUNT_BANDS}
    if occupancy in RES3_CLASSES:
        above = [
            lower
            for lower in lower_bounds.values()
            if lower > lower_bounds[occupancy]
        ]
        return lower_bounds[occupancy], (min(above) - 1 if above else None)
    ranges = {
        'RES1': (1, 1),
        'RES2': (1, 1),
        MULTI_FAMILY_CLASS: (lower_bounds['RES3A'], None),
        HOUSING_GROUP: (1, None),
    }
    if occupancy not in ranges:
        msg = (
            f'{occupancy!r} has no range of unit counts: it is neither a housing '
            'occupancy class nor the occupancy group HOUSING.'
        )
        raise ValueError(msg)
    return ranges[occupancy]


def occupancy_tier(occupancy: str) -> int:
    """
    Return the tier of an occupancy class or occupancy group.

    Args:
        occupancy (str):
            An occupancy class, such as an NSI point or a local record holds, or an
            occupancy group.

    Returns:
        int:
            :data:`TIER_HOUSING` for a value of :data:`HOUSING_CLASSES` or
            :data:`HOUSING_GROUP`, :data:`TIER_LODGING` for a value of
            :data:`LODGING_CLASSES`, and :data:`TIER_NONRESIDENTIAL` for any other
            string.

    Raises:
        TypeError:
            If the occupancy is not a string.
    """
    if not isinstance(occupancy, str):
        msg = (
            'An occupancy class or occupancy group must be a string, not '
            f'{occupancy!r}.'
        )
        raise TypeError(msg)
    if occupancy in HOUSING_CLASSES or occupancy == HOUSING_GROUP:
        return TIER_HOUSING
    if occupancy in LODGING_CLASSES:
        return TIER_LODGING
    return TIER_NONRESIDENTIAL


def unit_contribution(
    occupancy_class: str, units: object
) -> tuple[float | int | None, bool]:
    """
    Return the units one NSI record contributes to a count.

    Args:
        occupancy_class (str):
            The record's parsed class.
        units (object):
            The record's unit count (``NumberOfUnits``), or None where it has none.

    Returns:
        tuple[float or int or None, bool]:
            For a housing class (:data:`UNIT_COUNT_CLASSES`), its unit count where
            that is a positive number, otherwise the class midpoint, and whether the
            midpoint was used. For any other class, None and False.
    """
    if occupancy_class not in UNIT_COUNT_CLASSES:
        return None, False
    stated = stated_number(units)
    if stated is not None and stated > 0:
        return stated, False
    return UNIT_MIDPOINTS[occupancy_class], True


def point_class(occupancy_class: str, units: float | None) -> str:
    """
    Return a record's class after the count rule.

    Args:
        occupancy_class (str):
            The record's parsed class.
        units (float or None):
            The units it contributes (:func:`unit_contribution`).

    Returns:
        str:
            The count band of ``units`` (:func:`count_band`) for a record of
            :data:`COUNTED_FAMILIES`, otherwise the class itself.
    """
    # RES3A to RES3F count as RES3
    family = 'RES3' if occupancy_class in RES3_CLASSES else occupancy_class
    if family in COUNTED_FAMILIES and units is not None:
        return count_band(units)
    return occupancy_class


def are_valid_floor_rows(floors: object) -> bool:
    """
    Tell whether the rows of a building are rows that :func:`gross_area` takes.

    Args:
        floors (object):
            The rows of a building of stacked footprints.

    Returns:
        bool:
            Whether they are a sequence of pairs of a floor count and a plan area,
            the floor counts whole numbers of one or more in ascending order and the
            plan areas numbers above zero.
    """
    if not isinstance(floors, Sequence) or any(
        not isinstance(row, Sequence) or len(row) != 2  # noqa: PLR2004
        for row in floors
    ):
        return False
    counts = [whole_number(count) for count, _ in floors]
    areas = [stated_number(area) for _, area in floors]
    return (
        all(count is not None and count >= 1 for count in counts)
        and all(lower < upper for lower, upper in zip(counts, counts[1:]))
        and all(area is not None and area > 0 for area in areas)
    )


def gross_area(
    plan_area: float, stories: float, floors: Sequence[tuple[float, float]] = ()
) -> float:
    """
    Return the gross area of a building from its plan area and story count.

    Args:
        plan_area (float):
            The area that the story count multiplies, in the unit the result takes.
            With ``floors``, it is checked and the rows give the area.
        stories (float):
            The number of floors over the plan area, which also caps the floor
            counts of ``floors``.
        floors (Sequence[tuple[float, float]], optional):
            For a building of stacked footprints whose parts give different floor
            counts, one row per floor count in ascending order: the floor count and
            the plan area, in the unit of ``plan_area``, of the parts that reach it
            or have no known floor count. Empty by default.

    Returns:
        float:
            The plan area times the story count without ``floors``. With
            ``floors``, the sum of each row's area times its floors above the row
            below, where the story count caps every row's floor count and is the
            top of the last, so that each floor is counted once over the parts
            that reach it.

    Raises:
        ValueError:
            If the plan area or the story count is not a finite number above zero,
            or ``floors`` holds rows that :func:`are_valid_floor_rows` refuses.
    """
    if any(stated_number(v) is None or v <= 0 for v in (plan_area, stories)):
        msg = (
            'A gross area needs a plan area and a story count that are finite '
            f'numbers above zero, not {plan_area!r} and {stories!r}.'
        )
        raise ValueError(msg)
    if not are_valid_floor_rows(floors):
        msg = (
            'The rows must be pairs of a floor count and a plan area, the floor '
            'counts whole numbers of one or more in ascending order and the plan '
            f'areas numbers above zero, not {floors!r}.'
        )
        raise ValueError(msg)
    # In doubles, since NumPy keeps a product with a float32 in single precision.
    stories = float(stories)
    if not floors:
        return float(plan_area) * stories
    levels = [min(float(count), stories) for count, _ in floors[:-1]]
    levels.append(stories)
    return sum(
        float(area) * (level - below)
        for (_, area), level, below in zip(floors, levels, [0.0, *levels])
    )


def unit_capacity(
    gross_area_sqft: float | None, min_unit_area_sqft: float = MIN_UNIT_AREA_SQFT
) -> int | None:
    """
    Return the whole number of housing units a gross area holds.

    Args:
        gross_area_sqft (float | None):
            The gross area, in square feet, whose housing units are counted.
        min_unit_area_sqft (float, optional):
            The least gross area per housing unit in square feet. Defaults to
            :data:`MIN_UNIT_AREA_SQFT`.

    Returns:
        int | None:
            The gross area divided by ``min_unit_area_sqft``, rounded down, or
            ``None`` where the gross area is not a finite number above zero.

    Raises:
        ValueError:
            If ``min_unit_area_sqft`` is not a finite number above zero.
    """
    if stated_number(min_unit_area_sqft) is None or min_unit_area_sqft <= 0:
        msg = (
            'The least gross area per housing unit must be a finite number above '
            f'zero, not {min_unit_area_sqft!r}.'
        )
        raise ValueError(msg)
    gross = stated_number(gross_area_sqft)
    if gross is None or gross <= 0:
        return None
    # In doubles, as gross_area computes the area.
    return math.floor(gross / float(min_unit_area_sqft))


def compute_footprint_capacity(
    asset_id: Hashable,
    stories: object,
    plan_areas: Mapping[Hashable, float],
    floors: Mapping[Hashable, Sequence[tuple[float, float]]],
    min_unit_area_sqft: float,
) -> int | None:
    """
    Return the housing units a footprint's gross area holds.

    Args:
        asset_id (Hashable):
            The footprint's id, by which ``plan_areas`` and ``floors`` are read.
        stories (object):
            The footprint's story count, a finite number above zero, or a missing
            value.
        plan_areas (Mapping[Hashable, float]):
            The plan area of each footprint in square feet.
        floors (Mapping[Hashable, Sequence[tuple[float, float]]]):
            The rows that :func:`gross_area` takes, for each building of stacked
            footprints whose parts give different floor counts.
        min_unit_area_sqft (float):
            The least gross area per housing unit in square feet.

    Returns:
        int | None:
            The capacity, ``None`` where ``plan_areas`` has no entry for the
            footprint or the story count is missing.

    Raises:
        ValueError:
            As :func:`gross_area` and :func:`unit_capacity` raise.
    """
    if asset_id not in plan_areas or is_missing_value(stories):
        return None
    return unit_capacity(
        gross_area(plan_areas[asset_id], stories, floors.get(asset_id, ())),
        min_unit_area_sqft,
    )


def fit_to_capacity(
    occupancy: str | None, units: float | None, capacity: int
) -> tuple[str | None, float | None]:
    """
    Return the occupancy class and unit count of a dwelling within its capacity.

    A capacity below one counts as one, so that a dwelling keeps at least one unit.

    Args:
        occupancy (str | None):
            A housing occupancy class of :data:`HOUSING_CLASSES`, or ``None``.
        units (float | None):
            The dwelling's stated unit count, or ``None`` where it states none.
        capacity (int):
            The whole number of housing units the building's gross area holds, as
            :func:`unit_capacity` gives it, of any numeric type. A building without
            a capacity, for which :func:`unit_capacity` gives ``None``, is not
            passed.

    Returns:
        tuple[str | None, float | None]:
            The occupancy class, which becomes the count band of the capacity
            (:func:`count_band`) where its least unit count exceeds the capacity,
            and the unit count, which becomes the capacity, as an ``int``, where the
            capacity is lower. Every other value is returned as given.

    Raises:
        ValueError:
            If the occupancy is not ``None`` and not a housing occupancy class, or
            the capacity is not a whole number.
    """
    if occupancy is not None and occupancy not in HOUSING_CLASSES:
        msg = f'{occupancy!r} is not a housing occupancy class.'
        raise ValueError(msg)
    number = whole_number(capacity)
    if number is None:
        msg = f'A unit capacity must be a whole number, not {capacity!r}.'
        raise ValueError(msg)
    most = max(number, 1)
    if occupancy is not None and unit_range(occupancy)[0] > most:
        occupancy = count_band(most)
    if units is not None and units > most:
        units = most
    return occupancy, units
