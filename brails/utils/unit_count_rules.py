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
Housing unit counts, occupancy classes, occupancy families and occupancy tiers.

.. autosummary::

      count_band
      unit_contribution
      point_class
      stated_number
      unit_range
      occupancy_tier
"""

from __future__ import annotations

import math

import numpy as np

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

# The housing occupancy classes: UNIT_COUNT_CLASSES and the bare multi-family class.
# A unit count on one of them lies in the range that unit_range gives.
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

# Families whose class is the count band of the unit count. A RES2 record keeps RES2
# whatever its unit count.
COUNTED_FAMILIES = ('RES1', 'RES3')

# The classes of lodging (RES4) and group quarters (RES5, RES6), whose records count
# rooms or beds rather than housing units.
LODGING_CLASSES = ('RES4', 'RES5', 'RES6')

# The occupancy families a local record states where its occupancy class is unknown:
# a housing use (RES) or the classes RES1 to RES3; lodging or group quarters, each
# family naming its class; and any nonresidential use.
RESIDENTIAL_FAMILY = 'RES'
RESIDENTIAL_FAMILIES = (RESIDENTIAL_FAMILY, 'RES1', 'RES2', 'RES3')
LODGING_FAMILIES = LODGING_CLASSES
NONRESIDENTIAL_FAMILIES = ('NONRES',)

# The tiers of an occupancy class or occupancy family. Where records of different
# tiers describe one building, the lower tier number takes precedence: homes, then
# lodging and group quarters, then nonresidential uses.
TIER_HOMES = 0
TIER_LODGING = 1
TIER_NONRESIDENTIAL = 2

# Units a housing record contributes when its resunits is zero, negative or missing:
# the midpoint of its class's unit band, one dwelling for RES1 and RES2, and a fixed
# count for the open RES3F band.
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

# The unit counts of UNIT_MIDPOINTS, rounded half up to whole units.
WHOLE_UNIT_MIDPOINTS = {c: math.floor(m + 0.5) for c, m in UNIT_MIDPOINTS.items()}


def stated_number(value: object) -> float | int | None:
    """
    Return a feature value that states a finite number, or None.

    Args:
        value (object):
            A raw feature value.

    Returns:
        float or int or None:
            The value itself where it is a finite int or float (a bool is not),
            otherwise None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    number = value.item() if isinstance(value, np.number) else value
    return number if math.isfinite(number) else None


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
    Return the least and greatest unit count of a housing occupancy class or of RES.

    Args:
        occupancy (str):
            A housing occupancy class of :data:`HOUSING_CLASSES`, or the occupancy
            family :data:`RESIDENTIAL_FAMILY`.

    Returns:
        tuple[int, int | None]:
            The least unit count and the greatest, ``None`` where the range has no
            top: one unit for ``RES1`` and ``RES2``, the count band of
            :data:`COUNT_BANDS` for ``RES3A`` to ``RES3F``, from the least unit
            count of ``RES3A``, with no top, for the bare class, and at least one
            unit for the family.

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
        RESIDENTIAL_FAMILY: (1, None),
    }
    if occupancy not in ranges:
        msg = (
            f'{occupancy!r} has no range of unit counts: give an occupancy class of '
            'HOUSING_CLASSES or the occupancy family RES.'
        )
        raise ValueError(msg)
    return ranges[occupancy]


def occupancy_tier(occupancy: str) -> int:
    """
    Return the tier of an occupancy class or family.

    A class and a family of the same name have the same tier.

    Args:
        occupancy (str):
            An occupancy class, such as an NSI point or a local record holds, or an
            occupancy family.

    Returns:
        int:
            :data:`TIER_HOMES` for a value of :data:`HOUSING_CLASSES` or
            :data:`RESIDENTIAL_FAMILIES`, :data:`TIER_LODGING` for a value of
            :data:`LODGING_CLASSES`, and :data:`TIER_NONRESIDENTIAL` for any other
            string.

    Raises:
        TypeError:
            If the occupancy is not a string.
    """
    if not isinstance(occupancy, str):
        msg = (
            'An occupancy class or occupancy family must be a string, not '
            f'{occupancy!r}.'
        )
        raise TypeError(msg)
    if occupancy in HOUSING_CLASSES or occupancy in RESIDENTIAL_FAMILIES:
        return TIER_HOMES
    if occupancy in LODGING_CLASSES:
        return TIER_LODGING
    return TIER_NONRESIDENTIAL


def unit_contribution(
    occupancy_class: str, resunits: object
) -> tuple[float | int | None, bool]:
    """
    Return the units one NSI record contributes to a count.

    Args:
        occupancy_class (str):
            The record's parsed class.
        resunits (object):
            The record's ``resunits``, or None where it has none.

    Returns:
        tuple[float or int or None, bool]:
            For a housing class (:data:`UNIT_COUNT_CLASSES`), its ``resunits`` where
            that is a positive number, otherwise the class midpoint, and whether the
            midpoint was used. For any other class, None and False.
    """
    if occupancy_class not in UNIT_COUNT_CLASSES:
        return None, False
    stated = stated_number(resunits)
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
