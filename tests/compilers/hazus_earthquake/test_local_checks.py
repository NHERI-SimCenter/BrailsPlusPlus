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

import math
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
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
)
from brails.inferers.hazus_inferer_earthquake.hazus_rulesets import (
    get_hazus_base_replacement_cost,
)
from brails.types.asset_inventory import Asset, AssetInventory
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    SEED,
    X0,
    Y0,
    build_inputs,
    lonlat,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

COMPILER = HazusEQInventoryCompiler(seismic_zone='4', seed=SEED)


def with_local(
    records: dict[Any, dict[str, Any]], *, polygons: bool = False
) -> CompilerInputs:
    """
    Return the study area with a local inventory of the records given.

    Args:
        records (dict[Any, dict[str, Any]]):
            The features of each record, by asset id. A record whose id names a
            footprint takes the footprint's outline, and any other a square beside
            the footprints.
        polygons (bool, optional):
            The study area's ``local_polygons``. Defaults to ``False``.

    Returns:
        CompilerInputs:
            The study area's data with that local inventory.
    """
    local = AssetInventory()
    for asset_id, features in records.items():
        coordinates = square(*FOOTPRINTS.get(asset_id, (100, 10, 7.5))[:3])
        local.add_asset(asset_id, Asset(asset_id, coordinates, dict(features)))
    return build_inputs()._replace(local=local, local_polygons=polygons)


@pytest.mark.parametrize('polygons', [False, True])
def test_fixture_passes(*, polygons: bool) -> None:
    """The fixture's local inventory passes every check in either reading."""
    COMPILER._check_inputs(build_inputs()._replace(local_polygons=polygons))


def test_not_an_inventory() -> None:
    """A local inventory must be an AssetInventory."""
    with pytest.raises(TypeError, match='must be an AssetInventory'):
        COMPILER._check_inputs(build_inputs()._replace(local={'h01': {}}))


def test_id_not_a_string() -> None:
    """A local asset id must be a string."""
    with pytest.raises(TypeError, match=re.escape('strings, not [7]')):
        COMPILER._check_inputs(with_local({'h01': {}, 7: {}}))


def test_more_than_one_world() -> None:
    """A local inventory of more than one possible world is refused."""
    inputs = with_local({'h01': {}})
    inputs.local.n_pw = 3
    with pytest.raises(ValueError, match='3 possible worlds'):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize('key', hc.RESERVED_LOCAL_FEATURES)
def test_reserved_feature(key: str) -> None:
    """A reserved feature is refused."""
    with pytest.raises(
        ValueError, match=re.escape(f"['{key}'], which the compiler writes")
    ):
        COMPILER._check_inputs(with_local({'h01': {}, 'h02': {key: 7.0}}))


def test_reserved_names() -> None:
    """The reserved features are these seven, in their order."""
    assert hc.RESERVED_LOCAL_FEATURES == (
        'BLOCKGROUP_GEOID',
        'NSIGrossArea',
        'SourceString',
        'LocalGrossArea',
        'LocalAssetId',
        'LocalHeight',
        'LocalHeightSource',
    )


@pytest.mark.parametrize('polygons', [False, True])
def test_group_as_class(*, polygons: bool) -> None:
    """An occupancy group, RES or NONRES is refused as an OccupancyClass."""
    values = ['RES', 'NONRES', 'HOUSING', 'NONRESIDENTIAL']
    records = {f'h0{n}': {OCCUPANCY_KEY: value} for n, value in enumerate(values, 1)}
    records['h05'] = {OCCUPANCY_KEY: 'RES'}
    with pytest.raises(ValueError, match='not an occupancy class') as refusal:
        COMPILER._check_inputs(with_local(records, polygons=polygons))
    assert all(str(refusal.value).count(repr(value)) == 1 for value in values)


@pytest.mark.parametrize('polygons', [False, True])
def test_class_the_tables_lack(*, polygons: bool) -> None:
    """An OccupancyClass the Hazus tables do not hold is refused and named once."""
    values = ['res1', 'RES 1', 'COM11']
    records = {f'h0{n}': {OCCUPANCY_KEY: value} for n, value in enumerate(values, 1)}
    records['h04'] = {OCCUPANCY_KEY: 'COM11'}
    with pytest.raises(ValueError, match='not an occupancy class') as refusal:
        COMPILER._check_inputs(with_local(records, polygons=polygons))
    assert all(str(refusal.value).count(repr(value)) == 1 for value in values)


@pytest.mark.parametrize(
    'occupancy', [*get_hazus_base_replacement_cost()[0], 'RES3']
)
def test_class_of_the_tables(occupancy: str) -> None:
    """Every occupancy class of the Hazus tables, and the bare RES3, passes."""
    COMPILER._check_inputs(with_local({'h01': {OCCUPANCY_KEY: occupancy}}))


def test_class_the_tables_lack_with_a_group() -> None:
    """An occupancy class the tables lack is refused, not its occupancy group."""
    inputs = with_local(
        {'h01': {OCCUPANCY_KEY: 'res1', OCCUPANCY_GROUP_KEY: 'HOUSING'}}
    )
    with pytest.raises(ValueError, match="not an occupancy class.*'res1'"):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'group', ['HOUSING', 'RES4', 'RES5', 'RES6', 'NONRESIDENTIAL']
)
@pytest.mark.parametrize('polygons', [False, True])
def test_group_accepted(group: str, *, polygons: bool) -> None:
    """Each of the five occupancy groups passes."""
    COMPILER._check_inputs(
        with_local({'h01': {OCCUPANCY_GROUP_KEY: group}}, polygons=polygons)
    )


@pytest.mark.parametrize('polygons', [False, True])
def test_group_refused(*, polygons: bool) -> None:
    """An unknown OccupancyGroup is refused, and each value is named once."""
    values = ['RES', 'RES1', 'NONRES', 'LODGING', 'housing']
    records = {
        f'h0{n}': {OCCUPANCY_GROUP_KEY: value} for n, value in enumerate(values, 1)
    }
    records['h06'] = {OCCUPANCY_GROUP_KEY: 'RES'}
    with pytest.raises(ValueError, match='OccupancyGroup other than') as refusal:
        COMPILER._check_inputs(with_local(records, polygons=polygons))
    assert all(str(refusal.value).count(repr(value)) == 1 for value in values)


@pytest.mark.parametrize(
    ('occupancy', 'group'),
    [
        ('RES1', 'NONRESIDENTIAL'),
        ('COM1', 'HOUSING'),
        ('RES5', 'RES4'),
        ('RES3', 'RES4'),
        ('RES4', 'HOUSING'),
        ('RES6', 'NONRESIDENTIAL'),
        ('COM1', 'RES5'),
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_group_contradicts_class(
    occupancy: str, group: str, *, polygons: bool
) -> None:
    """An OccupancyGroup that contradicts the OccupancyClass is refused and named."""
    inputs = with_local(
        {'h01': {OCCUPANCY_KEY: occupancy, OCCUPANCY_GROUP_KEY: group}, 'h02': {}},
        polygons=polygons,
    )
    with pytest.raises(ValueError, match='contradicts their OccupancyClass: h01'):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'features',
    [
        {OCCUPANCY_KEY: 'RES3B', OCCUPANCY_GROUP_KEY: 'HOUSING'},
        {OCCUPANCY_KEY: 'RES2', OCCUPANCY_GROUP_KEY: 'HOUSING'},
        {OCCUPANCY_KEY: 'RES5', OCCUPANCY_GROUP_KEY: 'RES5'},
        {OCCUPANCY_KEY: 'COM1', OCCUPANCY_GROUP_KEY: 'NONRESIDENTIAL'},
        {OCCUPANCY_GROUP_KEY: 'HOUSING'},
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_group_agrees_with_class(
    features: dict[str, Any], *, polygons: bool
) -> None:
    """An OccupancyGroup that agrees with the OccupancyClass, or has none, passes."""
    COMPILER._check_inputs(with_local({'h01': features}, polygons=polygons))


@pytest.mark.parametrize('key', [STORIES_KEY, UNITS_KEY])
@pytest.mark.parametrize(
    'value', [1, 2, 2.0, np.int64(3), np.float64(4.0), None, math.nan, '', 'NA']
)
@pytest.mark.parametrize('polygons', [False, True])
def test_whole_count(key: str, value: Any, *, polygons: bool) -> None:
    """A whole story or unit count of 1 or more, or a missing one, passes."""
    COMPILER._check_inputs(
        with_local({'h01': {key: value}, 'h02': {}}, polygons=polygons)
    )


@pytest.mark.parametrize(
    ('key', 'noun'), [(STORIES_KEY, 'story count'), (UNITS_KEY, 'unit count')]
)
@pytest.mark.parametrize(
    'value',
    [
        0,
        -1,
        0.5,
        1.5,
        math.inf,
        pytest.param(2**1024, id='2**1024'),
        'x',
        '2',
        'nan',
        True,
        np.True_,
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_count_not_whole(key: str, noun: str, value: Any, *, polygons: bool) -> None:
    """A story or unit count that is not a whole number of 1 or more is refused."""
    with pytest.raises(ValueError, match=f'{noun} that is not a whole number.*h01'):
        COMPILER._check_inputs(
            with_local({'h01': {key: value}, 'h02': {}}, polygons=polygons)
        )


@pytest.mark.parametrize(
    'features',
    [
        {UNITS_KEY: 0},
        {OCCUPANCY_KEY: 'COM1', UNITS_KEY: 0},
        {OCCUPANCY_GROUP_KEY: 'NONRESIDENTIAL', UNITS_KEY: 0},
        {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 0},
        {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 0, UNITS_IS_MINIMUM_KEY: True},
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_zero_units_on_any_record(
    features: dict[str, Any], *, polygons: bool
) -> None:
    """A unit count below 1 is refused whatever the occupancy class or group."""
    with pytest.raises(ValueError, match='not a whole number of 1 or more: h01'):
        COMPILER._check_inputs(with_local({'h01': features}, polygons=polygons))


@pytest.mark.parametrize(
    'features',
    [
        {OCCUPANCY_KEY: 'RES2', UNITS_KEY: 1},
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 7},
        {OCCUPANCY_KEY: 'RES3F', UNITS_KEY: 400},
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: True},
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: np.True_},
        {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 1, UNITS_IS_MINIMUM_KEY: True},
        {OCCUPANCY_KEY: 'RES4', UNITS_KEY: 120},
        {OCCUPANCY_KEY: 'COM1', UNITS_KEY: 12},
        {UNITS_KEY: 300},
        {OCCUPANCY_GROUP_KEY: 'HOUSING', UNITS_KEY: 1},
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_unit_count_in_range(features: dict[str, Any], *, polygons: bool) -> None:
    """A unit count in its range, flagged below it, or without a range passes."""
    COMPILER._check_inputs(with_local({'h01': features}, polygons=polygons))


@pytest.mark.parametrize(
    ('features', 'case'),
    [
        ({OCCUPANCY_KEY: 'RES1', UNITS_KEY: 2}, 'RES1, 2'),
        ({OCCUPANCY_KEY: 'RES2', UNITS_KEY: 2}, 'RES2, 2'),
        (
            {OCCUPANCY_KEY: 'RES2', UNITS_KEY: 2, UNITS_IS_MINIMUM_KEY: True},
            'RES2, 2',
        ),
        ({OCCUPANCY_KEY: 'RES3B', UNITS_KEY: 6}, 'RES3B, 6'),
        ({OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 4}, 'RES3C, 4'),
        ({OCCUPANCY_KEY: 'RES3', UNITS_KEY: 1}, 'RES3, 1'),
        (
            {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 2, UNITS_IS_MINIMUM_KEY: True},
            'RES1, 2',
        ),
        (
            {OCCUPANCY_KEY: 'RES3A', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: True},
            'RES3A, 3',
        ),
        ({OCCUPANCY_KEY: 'RES3A', UNITS_KEY: 1234567}, 'RES3A, 1234567'),
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_unit_count_outside_range(
    features: dict[str, Any], case: str, *, polygons: bool
) -> None:
    """A unit count outside the range of its occupancy class is refused and named."""
    message = f'outside the range of their occupancy class: h01 ({case})'
    with pytest.raises(ValueError, match=re.escape(message)):
        COMPILER._check_inputs(
            with_local({'h01': features, 'h02': {}}, polygons=polygons)
        )


@pytest.mark.parametrize('flag', ['True', 'false', 1, 0])
@pytest.mark.parametrize('polygons', [False, True])
def test_minimum_flag_not_a_bool(flag: Any, *, polygons: bool) -> None:
    """A NumberOfUnitsIsMinimum that is present and not a bool is refused."""
    inputs = with_local(
        {'h01': {UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: flag}, 'h02': {}},
        polygons=polygons,
    )
    with pytest.raises(ValueError, match='neither true nor false: h01'):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize('flag', [None, np.nan, '', False, np.False_])
@pytest.mark.parametrize('polygons', [False, True])
def test_minimum_flag_missing_or_false(flag: Any, *, polygons: bool) -> None:
    """A missing or false NumberOfUnitsIsMinimum leaves the whole range to check."""
    inputs = with_local(
        {'h01': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, UNITS_IS_MINIMUM_KEY: flag}},
        polygons=polygons,
    )
    with pytest.raises(ValueError, match=re.escape('outside the range')):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    'features',
    [
        {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 9, STORIES_KEY: 1},
        {OCCUPANCY_KEY: 'RES3', STORIES_KEY: 1},
    ],
)
@pytest.mark.parametrize('polygons', [False, True])
def test_no_refusal_for_area(features: dict[str, Any], *, polygons: bool) -> None:
    """No check reads the area of a building."""
    # h01's footprint is about 1,300 sq ft, and its record states one story.
    COMPILER._check_inputs(with_local({'h01': features}, polygons=polygons))


def test_stray_id() -> None:
    """A record must name a footprint."""
    with pytest.raises(ValueError, match=re.escape("no footprint holds: ['z01']")):
        COMPILER._check_inputs(with_local({'h01': {}, 'z01': {}}))


def test_polygon_ids_not_matched() -> None:
    """Read by polygon, a record need not name a footprint."""
    COMPILER._check_inputs(with_local({'h01': {}, 'z01': {}}, polygons=True))


def test_multipolygon_passes() -> None:
    """Read by polygon, a record may be a MultiPolygon."""
    inputs = with_local({'h01': {}, 'z01': {}}, polygons=True)
    inputs.local.inventory['z01'].coordinates = [
        square(100, 10, 5),
        square(110, 10, 5),
    ]
    COMPILER._check_inputs(inputs)


def test_no_polygon() -> None:
    """Read by polygon, every record holds a polygon with area."""
    inputs = with_local({'h01': {}, 'h02': {}}, polygons=True)
    inputs.local.inventory['h02'].coordinates = [square(30, 10, 11)[0]]
    with pytest.raises(ValueError, match="encloses an area: 'h02'"):
        COMPILER._check_inputs(inputs)
    # Read by id, the record's geometry is not read.
    COMPILER._check_inputs(inputs._replace(local_polygons=False))


def test_polygon_not_in_longitude_and_latitude() -> None:
    """Read by polygon, the polygons are in longitude and latitude."""
    inputs = with_local({'h01': {}}, polygons=True)
    inputs.local.inventory['h01'].coordinates = [
        [X0, Y0],
        [X0 + 10, Y0],
        [X0 + 10, Y0 + 10],
        [X0, Y0],
    ]
    with pytest.raises(
        ValueError, match="outside longitude and latitude in WGS84: 'h01'"
    ):
        COMPILER._check_inputs(inputs)


@pytest.mark.parametrize(
    ('rings', 'reason'),
    [
        # a bowtie, whose outline crosses itself
        ([[(10, 10), (21, 21), (21, 10), (10, 21), (10, 10)]], 'Self-intersection'),
        # a bowtie of two equal lobes, whose signed area is zero
        ([[(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)]], 'Self-intersection'),
        # an asymmetric bowtie, with lobes of unequal area
        ([[(10, 10), (30, 20), (30, 10), (10, 13), (10, 10)]], 'Self-intersection'),
        # an open ring, without its closing vertex
        (
            [[(10, 10), (21, 10), (21, 21), (10, 21)]],
            'an outline that is not closed',
        ),
        # an island drawn inside a courtyard, whose interior ring is not read
        (
            [
                [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)],
                [(15, 15), (25, 15), (25, 25), (15, 25), (15, 15)],
            ],
            'Nested shells',
        ),
    ],
    ids=[
        'bowtie',
        'symmetric bowtie',
        'asymmetric bowtie',
        'open ring',
        'island in a courtyard',
    ],
)
def test_polygon_not_valid(
    rings: list[list[tuple[float, float]]], reason: str
) -> None:
    """Read by polygon, a record whose polygon is not valid is refused and named."""
    inputs = with_local({'h01': {}, 'h02': {}}, polygons=True)
    # The symmetric bowtie is given in degrees, so that its lobes are equal.
    parts = [
        [
            [-122.0 + x / 1000, 37.0 + y / 1000] if x < 2 else lonlat(x, y)
            for x, y in ring
        ]
        for ring in rings
    ]
    inputs.local.inventory['h01'].coordinates = parts if len(parts) > 1 else parts[0]
    words = f"without interior rings: 'h01' \\({reason}"
    with pytest.raises(ValueError, match=words):
        COMPILER._check_inputs(inputs)
    # Read by id, the record's geometry is not read.
    COMPILER._check_inputs(inputs._replace(local_polygons=False))


@pytest.mark.parametrize(
    'vertex',
    [(-122.43, 37.76), [-122.43, 37.76, 3.0], [-122, 37], [math.nan, 37.76]],
    ids=['tuple', 'three values', 'integers', 'not a number'],
)
def test_vertices_not_pairs_of_numbers(vertex: Any) -> None:
    """Read by polygon, a record with a vertex that is not two floats is refused."""
    inputs = with_local({'h01': {}}, polygons=True)
    ring = inputs.local.inventory['h01'].coordinates
    inputs.local.inventory['h01'].coordinates = [vertex, *ring[1:-1], vertex]
    words = "lists of two finite floating-point numbers: 'h01'"
    with pytest.raises(ValueError, match=words):
        COMPILER._check_inputs(inputs)


def test_no_coordinates() -> None:
    """Read by polygon, a record without coordinates has no polygon."""
    inputs = with_local({'h01': {}}, polygons=True)
    inputs.local.inventory['h01'].coordinates = []
    with pytest.raises(ValueError, match="no polygon that encloses an area: 'h01'"):
        COMPILER._check_inputs(inputs)
