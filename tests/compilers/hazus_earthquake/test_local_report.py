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


"""Tests of the report's section on the local records of a compilation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from brails.constants import (
    BUILDING_TYPE_KEY,
    GROSS_AREA_KEY,
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    REPLACEMENT_COST_KEY,
    STORIES_KEY,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
    YEAR_BUILT_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory
from tests.aggregators.points_to_polygons.test_nsi_footprint_join import nsi, points
from tests.compilers.hazus_earthquake import test_local_heights as heights
from tests.compilers.hazus_earthquake import test_local_join as join
from tests.compilers.hazus_earthquake import test_stacked_local_fold as fold
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    build_inputs,
    square,
)

if TYPE_CHECKING:
    from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
        CompilationResult,
    )

pytestmark = pytest.mark.usefixtures('no_network')

# Records added to the fixture's local inventory, read by id. d01 is small and states
# no use, so the budget drops it. h03's NSI house is masked by its COM1. p01 holds an
# NSI RES3C point of 8 units. The NSI house of h04 is given 6 stories and that of h08
# no unit count. u05 is a claim whose minimum the budget replaces. u02, without an
# NSI point, states a unit count only.
ADDED: dict[str, dict[str, Any]] = {
    'd01': {YEAR_BUILT_KEY: 1950},
    'h03': {OCCUPANCY_KEY: 'COM1'},
    'h04': {BUILDING_TYPE_KEY: 'W', OCCUPANCY_KEY: 'RES1', STORIES_KEY: 2},
    'h08': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 1},
    'p01': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 1},
    'u05': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 9, UNITS_IS_MINIMUM_KEY: True},
    'u02': {UNITS_KEY: 2},
}
# The fd_ids of the NSI houses of h04 and h08.
NSI_HOUSE_H04 = 4
NSI_HOUSE_H08 = 8


@pytest.fixture(scope='module')
def by_id() -> CompilationResult:
    """
    Compile the fixture with the records of ADDED, read by id.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    inputs = build_inputs()
    inputs.nsi_points.inventory[NSI_HOUSE_H04].features[STORIES_KEY] = 6
    del inputs.nsi_points.inventory[NSI_HOUSE_H08].features[UNITS_KEY]
    # A house 30 m from any footprint, which the join leaves unlinked.
    for fd_id, point in points(nsi(950, 190, 60, 'RES1', 1)).inventory.items():
        inputs.nsi_points.add_asset(fd_id, point)
    for asset_id, features in ADDED.items():
        ring = square(*FOOTPRINTS[asset_id][:3])
        inputs.local.inventory[asset_id] = Asset(asset_id, ring, dict(features))
    return heights.compile_once(inputs)


def test_records_read_by_id(by_id: CompilationResult) -> None:
    """Every record is counted, the small one without a use included."""
    local = by_id.report.summary()['local']
    count = len(build_inputs().local.inventory | ADDED)
    assert local['records'] == count
    assert local['match'] == {'id': count}
    # d01 and five of the fixture's records state no use; u02's unit count is one.
    assert local['states_no_use'] == 6
    assert local['footprints'] == {}
    assert 'kept_apart' not in local
    assert 'dropped' not in local
    assert local['values'][YEAR_BUILT_KEY]['dropped'] == 0
    (notice,) = [
        n for n in by_id.report.summary()['notices'] if n.startswith('Local records')
    ]
    assert f'{count} in the area compiled' in notice
    assert 'dropped' not in notice


def test_claims_and_withheld_values(by_id: CompilationResult) -> None:
    """A claim is counted, and so is the unit count the budget replaces."""
    local = by_id.report.summary()['local']
    assert local['claims'] == 1
    assert local['values'][UNITS_KEY]['withheld'] == 1


def test_comparison_with_nsi(by_id: CompilationResult) -> None:
    """Local values are compared with NSI's, except where NSI's are not used."""
    values = by_id.report.summary()['local']['values']
    # l01, h04 and h08 agree with their NSI houses, and p01 does not with its RES3C.
    # h03, whose only NSI point is masked, is not compared.
    assert values[OCCUPANCY_KEY]['given'] == 6
    compared = {f: (v['nsi_equal'], v['nsi_differs']) for f, v in values.items()}
    assert compared[OCCUPANCY_KEY] == (3, 1)
    # l01 agrees, p01 does not, and h08's NSI house states no unit count.
    assert compared[UNITS_KEY] == (1, 1)
    # l01 and l02 agree, and h04's 2 is not compared with NSI's 6 of a RES1.
    assert compared[STORIES_KEY] == (2, 0)
    # h04's W agrees with NSI and q03's W does not.
    assert compared[BUILDING_TYPE_KEY] == (1, 1)


def test_nsi_points(by_id: CompilationResult) -> None:
    """The NSI points are counted by where the join placed them."""
    local = by_id.report.summary()['local']
    assert local['masked_nsi'] == 1
    assert local['nsi']['masked'] == {'points': 1, 'units': 1.0}
    assert local['nsi']['unlinked'] == {'points': 1, 'units': 1.0}
    assert local['nsi']['compatible_local']['points'] > 0
    (notice,) = [
        n for n in by_id.report.summary()['notices'] if n.startswith('Local records')
    ]
    assert '1 NSI point(s) with 1 housing unit(s)' in notice
    assert 'another tier' in notice


def test_units_of_housing_and_lodging() -> None:
    """Lodging rooms are counted apart from housing units."""
    inputs = build_inputs()
    inputs = inputs._replace(local=AssetInventory())
    for asset_id, features in (
        # Its own value, since no building of its occupancy class gives a rate.
        (
            'u04',
            {
                OCCUPANCY_GROUP_KEY: 'RES4',
                UNITS_KEY: 120,
                REPLACEMENT_COST_KEY: 1.0e6,
            },
        ),
        # Four stories, whose gross area holds its 8 units.
        ('u06', {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8, STORIES_KEY: 4}),
    ):
        ring = square(*FOOTPRINTS[asset_id][:3])
        inputs.local.add_asset(asset_id, Asset(asset_id, ring, features))
    local = heights.compile_once(inputs).report.summary()['local']
    assert local['units'] == {0: {'housing': 8.0, 'lodging': 120.0}}
    assert local['by_group']['RES4']['by_world'] == {
        0: {'housing': 0, 'lodging': 1, 'none': 0, 'nonresidential': 0}
    }


def test_records_read_by_polygon() -> None:
    """Records read by polygon count by how they found their footprint."""
    result = heights.compile_once(build_inputs()._replace(local_polygons=True))
    local = result.report.summary()['local']
    assert local['match'] == {'outline': len(build_inputs().local.inventory)}
    assert local['footprints']['removed']['outline'] == len(
        build_inputs().local.inventory
    )
    cut = heights.compile_once(
        join.give_p01_an_overture_id(join.with_polygons(join.HALVES))
    )
    local = cut.report.summary()['local']
    assert local['match'] == {'overture_id': 2}
    assert local['footprints']['removed']['overture_id'] == 1
    assert local['footprints']['remainders'] == 0
    # Pieces that leave a strip of p01 uncovered, which returns.
    pieces = {
        'k01': (join.rectangle(10, 99, 10, 27), join.PIECE),
        'k02': (join.rectangle(21.5, 99, 8.5, 27), join.PIECE),
    }
    remainder = heights.compile_once(
        join.give_p01_an_overture_id(join.with_polygons(pieces))
    )
    assert remainder.report.summary()['local']['footprints']['remainders'] == 1


@pytest.fixture(scope='module')
def fold_result() -> CompilationResult:
    """
    Compile the podium and its towers with their local records.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    inputs = fold.by_polygon(fold.PODIUM)
    fold.add_footprint(inputs, 't01', *fold.TOWERS['t01'])
    return fold.compile_merged(inputs)


def test_records_of_a_merged_footprint(fold_result: CompilationResult) -> None:
    """Each record of a merged footprint counts, with the values set aside."""
    local = fold_result.report.summary()['local']
    assert local['records'] == len(fold.PODIUM)
    values = local['values']
    assert (values[OCCUPANCY_KEY]['given'], values[OCCUPANCY_KEY]['set_aside']) == (
        3,
        2,
    )
    assert (values[STORIES_KEY]['given'], values[STORIES_KEY]['set_aside']) == (2, 1)
    # The merged building counts its 3 units once.
    assert local['units'][0]['housing'] == 3.0


def compile_podium(
    podium: dict[str, Any], tower: dict[str, Any]
) -> tuple[CompilationResult, dict[str, Any]]:
    """
    Compile a local podium and tower that the merge folds into one building.

    Args:
        podium (dict[str, Any]):
            The features of the podium's local record.
        tower (dict[str, Any]):
            The features of the tower's local record.

    Returns:
        tuple[CompilationResult, dict[str, Any]]:
            The compilation's result and the values of its section local.
    """
    inputs = fold.by_polygon(
        {
            'podium-1': (square(fold.X, fold.Y, fold.SIDE), podium),
            'tower-1': (fold.TOWERS['t01'][0], tower),
        }
    )
    fold.add_footprint(inputs, 't01', *fold.TOWERS['t01'])
    result = fold.compile_merged(inputs)
    return result, result.report.summary()['local']['values']


def test_values_the_fold_does_not_keep() -> None:
    """Lower-tier values and an occupancy class outside its range are set aside."""
    result, values = compile_podium(fold.use('RES4', 120), fold.use('RES3C', 8))
    assert set(result.logs['stacked_local_fold']['action']) == {'lower_tier'}
    assert values[OCCUPANCY_KEY]['set_aside'] == 1
    assert values[UNITS_KEY]['set_aside'] == 1
    result, values = compile_podium(fold.use('RES1', 1), fold.use('RES1', 1))
    assert set(result.logs['stacked_local_fold']['action']) == {'class_from_count'}
    assert values[OCCUPANCY_KEY]['set_aside'] == 2


def test_value_set_aside_is_not_withheld() -> None:
    """A local area the fold sets aside is not also counted as withheld."""
    _, values = compile_podium(
        fold.use('RES1', 1, **{GROSS_AREA_KEY: 900.0}),
        fold.use('RES3A', 2, **{GROSS_AREA_KEY: 400.0}),
    )
    area = values[GROSS_AREA_KEY]
    assert (area['given'], area['set_aside'], area['withheld']) == (2, 1, 1)


def test_local_heights_counted() -> None:
    """The local heights count by what their story counts became."""
    local = heights.compile_once(heights.with_heights()).report.summary()['local']
    assert local['heights'] == {
        'given': len(heights.RECORDS),
        'stories': 4,
        'written': 3,
        'replaced_nsi': 2,
    }


def test_without_local_inventory() -> None:
    """A compilation without a local inventory has no section local."""
    summary = heights.compile_once(
        build_inputs()._replace(local=None)
    ).report.summary()
    assert 'local' not in summary
    assert not any(n.startswith('Local records') for n in summary['notices'])
