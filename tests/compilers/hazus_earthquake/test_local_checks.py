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

"""Tests of the compiler's checks of a local inventory."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from brails.compilers.hazus_earthquake import hazus_eq_inventory_compiler as hc
from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    ACCESSORY_BUILDING_KEY,
    OCCUPANCY_FAMILY_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory
from brails.utils.unit_count_rules import (
    LODGING_FAMILIES,
    NONRESIDENTIAL_FAMILIES,
    RESIDENTIAL_FAMILIES,
)
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    SEED,
    build_inputs,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

COMPILER = HazusEQInventoryCompiler(seismic_zone='4', seed=SEED)


def with_local(records: dict[Any, dict[str, Any]]) -> CompilerInputs:
    """
    Return the study area with a local inventory of the records given.

    Args:
        records (dict[Any, dict[str, Any]]):
            The features of each record, by asset id. A record whose id names a
            footprint takes the footprint's outline, and any other a square beside
            the footprints.

    Returns:
        CompilerInputs:
            The study area's data with that local inventory.
    """
    local = AssetInventory()
    for asset_id, features in records.items():
        coordinates = square(*FOOTPRINTS.get(asset_id, (100, 10, 7.5))[:3])
        local.add_asset(asset_id, Asset(asset_id, coordinates, dict(features)))
    return build_inputs()._replace(local=local)


def test_fixture_passes() -> None:
    """The fixture's local inventory passes every check."""
    COMPILER._check_inputs(build_inputs())


def test_not_an_inventory() -> None:
    """A local inventory must be an AssetInventory."""
    message = 'CompilerInputs.local must be an AssetInventory, not dict.'
    with pytest.raises(TypeError, match=re.escape(message)):
        COMPILER._check_inputs(build_inputs()._replace(local={'h01': {}}))


def test_id_not_a_string() -> None:
    """A local asset id must be a string."""
    with pytest.raises(TypeError, match=re.escape('strings, not [7]')):
        COMPILER._check_inputs(with_local({'h01': {}, 7: {}}))


def test_more_than_one_world() -> None:
    """A local inventory of more than one possible world is refused."""
    inputs = with_local({'h01': {}})
    inputs.local.n_pw = 3
    message = (
        'The local inventory holds 3 possible worlds, but a local value is the same '
        'in every world. Give the local inventory one possible world.'
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize('key', hc.RESERVED_LOCAL_FEATURES)
def test_reserved_feature(key: str) -> None:
    """A reserved feature is refused, and the message gives the remedy."""
    # Were a local NSIGrossArea of 7.0 on h02 accepted, s13 would divide NSI's
    # ReplacementCost by 7 sq ft to get the rate of h02 and of every building that
    # takes its rate from h02.
    message = (
        f"The local inventory holds ['{key}'], which the compiler reserves for "
        'values of its own (RESERVED_LOCAL_FEATURES ['
    )
    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        COMPILER._check_inputs(with_local({'h01': {}, 'h02': {key: 7.0}}))
    assert str(refusal.value).endswith(
        'Remove these features from the local records.'
    )


def test_reserved_names() -> None:
    """The reserved features are these seven, in their order."""
    assert hc.RESERVED_LOCAL_FEATURES == (
        'BLOCKGROUP_GEOID',
        'NSIGrossArea',
        'SourceString',
        'LocalAssetId',
        'LocalHeight',
        'LocalHeightSource',
        'LocalNumberOfStories',
    )


@pytest.mark.parametrize('occupancy', ['RES', 'NONRES'])
def test_family_as_class(occupancy: str) -> None:
    """An occupancy family is refused as an occupancy class."""
    inputs = with_local({'h01': {OCCUPANCY_KEY: occupancy}, 'h02': {}})
    message = (
        "1 local record(s) hold OccupancyClass RES or NONRES: ['h01']. "
        'OccupancyClass holds an occupancy class of the Hazus tables. Move RES or '
        'NONRES to OccupancyFamily, which states the use of a building whose '
        'occupancy class is unknown, and leave OccupancyClass empty.'
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'family', [*RESIDENTIAL_FAMILIES, *LODGING_FAMILIES, *NONRESIDENTIAL_FAMILIES]
)
def test_family_accepted(family: str) -> None:
    """Each of the eight occupancy families passes."""
    COMPILER._check_inputs(with_local({'h01': {OCCUPANCY_FAMILY_KEY: family}}))


def test_family_refused() -> None:
    """An unknown OccupancyFamily is refused, and each value is named once."""
    inputs = with_local(
        {
            'h01': {OCCUPANCY_FAMILY_KEY: 'RES7'},
            'h02': {OCCUPANCY_FAMILY_KEY: 'res4'},
            'h03': {OCCUPANCY_FAMILY_KEY: 'RES7'},
        }
    )
    message = (
        '3 local record(s) hold an OccupancyFamily outside RES, RES1, RES2, RES3, '
        "RES4, RES5, RES6 and NONRES: 'RES7', 'res4'."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(inputs)


def test_records_of_the_files_of_2026_11_20() -> None:
    """Records of the three kinds are refused in one error naming them."""
    inputs = with_local(
        {
            'h01': {ACCESSORY_BUILDING_KEY: True, OCCUPANCY_KEY: 'RES1'},
            'h02': {OCCUPANCY_KEY: 'RES2', UNITS_KEY: 2},
            'h03': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 0},
            'h05': {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 0},
            # h04's unit count is outside its range, but the refusal of the records
            # of the three kinds comes first.
            'h04': {OCCUPANCY_KEY: 'RES3B', UNITS_KEY: 6},
        }
    )
    message = (
        'The local inventory holds records this version of BRAILS++ does not read: '
        '1 record(s) with AccessoryBuilding true, 1 RES2 record(s) with more than '
        'one unit and 2 record(s) of a housing occupancy class with a unit count '
        "below 1, such as ['h01', 'h02', 'h03', 'h05']. The local inventory files "
        'released on 2026-11-20 hold such records.'
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(inputs)


def test_records_of_one_kind() -> None:
    """A kind of record the inventory does not hold has no clause in the message."""
    inputs = with_local({'h01': {ACCESSORY_BUILDING_KEY: np.True_}, 'h02': {}})
    message = (
        "does not read: 1 record(s) with AccessoryBuilding true, such as ['h01']."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(inputs)


def test_zero_units_without_class() -> None:
    """A zero unit count on a record without an occupancy class passes."""
    inputs = with_local(
        {'h01': {UNITS_KEY: 0}, 'h02': {UNITS_KEY: 0, OCCUPANCY_FAMILY_KEY: 'RES'}}
    )
    COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'features',
    [
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 7},
        {OCCUPANCY_KEY: 'RES3F', UNITS_KEY: 400},
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: True},
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: np.True_},
        {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 1, UNITS_IS_MINIMUM_KEY: True},
        {OCCUPANCY_KEY: 'RES4', UNITS_KEY: 120},
        {OCCUPANCY_KEY: 'COM1', UNITS_KEY: 12},
        {UNITS_KEY: 300},
    ],
)
def test_unit_count_in_range(features: dict[str, Any]) -> None:
    """A unit count in its range, flagged below it, or without a range passes."""
    COMPILER._check_inputs(with_local({'h01': features}))


def test_unit_count_outside_range() -> None:
    """A unit count outside the range of its occupancy class is refused and named."""
    inputs = with_local(
        {
            'h01': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 2},
            'h02': {OCCUPANCY_KEY: 'RES3B', UNITS_KEY: 6},
            'h03': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 4},
            'h04': {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 1},
            'h05': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 2, UNITS_IS_MINIMUM_KEY: True},
            'h06': {
                OCCUPANCY_KEY: 'RES3A',
                UNITS_KEY: 3,
                UNITS_IS_MINIMUM_KEY: True,
            },
            'h07': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 7},
            'h08': {OCCUPANCY_KEY: 'RES3A', UNITS_KEY: 1234567},
        }
    )
    message = (
        '7 local record(s) hold a unit count outside the range of their occupancy '
        'class: h01 (RES1, 2), h02 (RES3B, 6), h03 (RES3C, 4), h04 (RES3, 1), '
        'h05 (RES1, 2), h06 (RES3A, 3), h08 (RES3A, 1234567). A unit count on RES1 '
        'is 1'
    )
    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        COMPILER._check_inputs(inputs)
    assert 'Give each record the occupancy class' in str(refusal.value)


@pytest.mark.parametrize('flag', ['True', 1, np.nan])
def test_accessory_flag_not_a_bool(flag: Any) -> None:
    """An AccessoryBuilding value that is not a bool reads as false."""
    COMPILER._check_inputs(
        with_local({'h01': {ACCESSORY_BUILDING_KEY: flag, OCCUPANCY_KEY: 'RES1'}})
    )


@pytest.mark.parametrize('flag', ['True', 1, np.nan])
def test_minimum_flag_not_a_bool(flag: Any) -> None:
    """A NumberOfUnitsIsMinimum value that is not a bool reads as false."""
    inputs = with_local(
        {'h01': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: flag}}
    )
    with pytest.raises(ValueError, match=re.escape('h01 (RES3C, 3)')):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'features',
    [
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 9, STORIES_KEY: 1},
        {OCCUPANCY_KEY: 'RES3', STORIES_KEY: 1},
    ],
)
def test_no_refusal_for_area(features: dict[str, Any]) -> None:
    """No check reads the area of a building."""
    # h01's footprint is about 1,300 sq ft, and its record states one story.
    COMPILER._check_inputs(with_local({'h01': features}))


def test_stray_id() -> None:
    """A record must name a footprint."""
    message = (
        'The local inventory holds 1 record(s) whose ids no footprint holds: '
        "['z01']. Its records are read as values of the footprints with those ids."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(with_local({'h01': {}, 'z01': {}}))
