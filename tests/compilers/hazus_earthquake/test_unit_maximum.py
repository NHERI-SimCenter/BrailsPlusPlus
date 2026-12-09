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
"""Tests of the unit maximum in a compilation."""

from __future__ import annotations

import json
import math
from functools import cache
from unittest import mock

import pandas as pd
import pytest

from brails.aggregators.points_to_polygons.nsi_footprint_join import REASON_NO_ROOM
from brails.compilers.compilation_report import (
    UNIT_MAXIMUM_LOCAL_CUT_COLUMNS,
    UNIT_MAXIMUM_NO_ROOM_COLUMNS,
    UNIT_MAXIMUM_NSI_CUT_COLUMNS,
    UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS,
    CompilationReport,
)
from brails.compilers.hazus_earthquake import hazus_eq_inventory_compiler as hc
from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilationResult,
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    FOOTPRINT_PROVIDER_KEY,
    GROSS_AREA_KEY,
    IMPUTATION_DONOR_KEY,
    OCCUPANCY_KEY,
    PLAN_AREA_KEY,
    SOURCE_STRING_KEY,
    STORIES_KEY,
    UNITS_KEY,
)
from brails.imputers.observed_donor_imputer.donor_records import OUTCOME_EXHAUSTED
from brails.imputers.replacement_cost.replacement_cost_imputer import (
    OUTCOME_IMPUTATION_DONOR,
)
from brails.inferers.acs_unit_budget.acs_unit_budget import (
    GAP_UNITS_BEYOND_CENSUS,
    GAP_UNITS_OVER_CAPACITY,
)
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    HEIGHT_KEY,
    OVERTURE_ID_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
)
from brails.types.asset_inventory import (
    HAZUS_EQ_SOURCE_FEATURES,
    Asset,
    AssetInventory,
)
from brails.utils.unit_converter import UNIT_TO_METER
from brails.utils.unit_count_rules import (
    HOUSING_CLASSES,
    count_band,
    gross_area,
    occupancy_tier,
    unit_capacity,
)
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    B25024_LINES,
    BG_WEST,
    FOOTPRINTS,
    METRIC_CRS,
    NSI_RECORDS,
    SEED,
    build_inputs,
    local_records,
    lonlat,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

STORIES_CODE = HAZUS_EQ_SOURCE_FEATURES.index(STORIES_KEY)
UNITS_CODE = HAZUS_EQ_SOURCE_FEATURES.index(UNITS_KEY)
N_WORLDS = 3
# Local records whose unit count the capacity of one story cuts: n01 of 1,550 sq ft
# and u11 of 2,110 sq ft.
CUT_RECORDS = {
    'n01': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8, STORIES_KEY: 1},
    'u11': {UNITS_KEY: 12, STORIES_KEY: 1},
}
# Local records cut on a drawn story count, n02 of 1,550 sq ft, and claims cut at one
# story, u04 of 2,110 sq ft and d01 of 269 sq ft.
DRAWN_RECORDS = {
    'n02': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8},
    'u04': {OCCUPANCY_KEY: 'RES3D', STORIES_KEY: 1},
    'd01': {OCCUPANCY_KEY: 'RES3', STORIES_KEY: 1},
}


def compile_area(
    inputs: CompilerInputs, n_worlds: int = N_WORLDS, **options: object
) -> CompilationResult:
    """
    Compile a study area.

    Args:
        inputs (CompilerInputs):
            The study area.
        n_worlds (int, optional):
            The number of possible worlds compiled.
        **options (object):
            Further arguments of the compiler.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    return HazusEQInventoryCompiler(
        seismic_zone='4',
        seed=SEED,
        n_worlds=n_worlds,
        projected_crs=METRIC_CRS,
        **options,
    ).compile(inputs)


@cache
def compiled() -> CompilationResult:
    """
    Compile the study area without a local inventory.

    Returns:
        CompilationResult:
            The result, shared by the tests of this module, which must not change it.
    """
    return compile_area(build_inputs()._replace(local=None))


def subset(inputs: CompilerInputs, footprints: tuple[str, ...]) -> CompilerInputs:
    """
    Return the study area cut to some footprints and the NSI points inside them.

    Args:
        inputs (CompilerInputs):
            The study area.
        footprints (tuple[str, ...]):
            The footprints kept.

    Returns:
        CompilerInputs:
            The study area without a local inventory, with only those footprints
            and their NSI points.
    """
    kept = AssetInventory()
    for asset_id in footprints:
        kept.add_asset(asset_id, inputs.footprints.inventory[asset_id])
    points = AssetInventory()
    for fd_id, asset in inputs.nsi_points.inventory.items():
        if NSI_RECORDS[fd_id][0] in footprints:
            points.add_asset(fd_id, asset)
    return inputs._replace(footprints=kept, nsi_points=points, local=None)


def capacity(features: dict) -> int:
    """
    Return the housing units a compiled building's gross area holds.

    Args:
        features (dict):
            The building's features in one world.

    Returns:
        int:
            The units its gross area holds at 300 sq ft per unit.
    """
    return unit_capacity(
        gross_area(features[PLAN_AREA_KEY], features[STORIES_KEY]), 300
    )


def values(result: CompilationResult, asset_id: str, world: int) -> dict:
    """
    Return a compiled building's features in one world.

    Args:
        result (CompilationResult):
            The compilation to read.
        asset_id (str):
            The building's asset id.
        world (int):
            The world whose features are returned.

    Returns:
        dict:
            The building's features.
    """
    return result.inventory.get_world_realization(world).inventory[asset_id].features


def test_stages_in_order() -> None:
    """The early draw runs after the story counts of NSI and before the budget."""
    timed = [
        entry['stage']
        for entry in compiled().report.summary()['timings']
        if entry['world'] is None
    ]
    order = [
        's1.2_footprints',
        's2.1_infer_story_counts',
        's2.2_nsi_join',
        's2.3_rank_story_counts',
        's3.1_story_draw',
        's3.2_unit_cut',
        's3.3_unit_budget',
        's4.1_imputation',
    ]
    assert [stage for stage in timed if stage in order] == order


def test_draw_reads_no_occupancy() -> None:
    """The draw's targets hold no occupancy class or unit count, and no status."""
    impute = hc.ObservedDonorImputer.impute_stage
    with mock.patch.object(
        hc.ObservedDonorImputer, 'impute_stage', autospec=True, side_effect=impute
    ) as imputed:
        compile_area(build_inputs())
    draw = imputed.call_args_list[0]
    targets = draw.args[1]
    assert 'w03' in targets.inventory
    for asset in targets.inventory.values():
        assert OCCUPANCY_KEY not in asset.features
        assert UNITS_KEY not in asset.features
    assert draw.kwargs.get('status') is None


def test_every_footprint_draws_a_story_count() -> None:
    """A footprint without a story count draws one in each world, at any distance."""
    result = compiled()
    log = result.logs['story_draw']
    held = {
        (row.asset_id, row.world)
        for row in log.itertuples(index=False)
        if STORIES_KEY in json.loads(row.values)
    }
    assert {asset_id for asset_id, _ in held} == set(log['asset_id'])
    for asset_id in set(log['asset_id']):
        assert {world for a, world in held if a == asset_id} == set(range(N_WORLDS))
    # f01, 3 km from every donor, takes the nearest donors at any distance.
    far = log[log['asset_id'] == 'f01']
    assert set(far.loc[far['any_distance'], 'world']) == set(range(N_WORLDS))
    assert not log.loc[log['asset_id'] != 'f01', 'any_distance'].any()


def test_dwelling_keeps_its_drawn_story_count() -> None:
    """A dwelling keeps its drawn story count, and one passed on copies another."""
    result = compiled()
    draw = result.freeze.read('s3.1_story_draw')
    log = result.logs['budget']
    log = log[log['asset_id'] == 'd01'].set_index('world')['outcome']
    imputer = result.logs['imputer']
    for world in range(N_WORLDS):
        features = result.inventory.get_world_realization(world).inventory['d01']
        stories = features.features[STORIES_KEY]
        assert features.features[SOURCE_STRING_KEY][STORIES_CODE] == 'I'
        drawn = draw.get_world_realization(world).inventory['d01'].features
        if log[world] == 'dwelling':
            assert drawn[STORIES_KEY] == stories
        else:
            assert drawn.get(STORIES_KEY) is None
            rows = imputer[
                (imputer['asset_id'] == 'd01') & (imputer['world'] == world)
            ]
            copied = [
                json.loads(values) for values in rows['values'] if values != '{}'
            ]
            assert copied[-1][STORIES_KEY] == stories
            assert copied[-1][OCCUPANCY_KEY] == features.features[OCCUPANCY_KEY]


def test_own_class_passed_on_keeps_no_drawn_story_count() -> None:
    """Passed on, a footprint of its own occupancy class has no drawn story count."""
    inputs = build_inputs()
    inputs.footprints.inventory['u04'].features[OCCUPANCY_KEY] = 'RES1'
    result = compile_area(inputs)
    draw = result.freeze.read('s3.1_story_draw')
    log = result.logs['budget']
    outcomes = log[log['asset_id'] == 'u04'].set_index('world')['outcome']
    assert set(outcomes) == {'nonresidential', 'dwelling'}
    for world in range(N_WORLDS):
        drawn = draw.get_world_realization(world).inventory['u04'].features
        held = result.inventory.get_world_realization(world).inventory['u04']
        passed = outcomes[world] == 'nonresidential'
        assert (drawn.get(STORIES_KEY) is None) == passed
        assert held.features[STORIES_KEY] is not None


def test_draw_checks_the_own_class() -> None:
    """A RES2 whose every donor is above three stories keeps its first draw."""
    # Footprints without a height, which keep the shops' 5 stories.
    inputs = subset(build_inputs(), ('u02', 'h04', 'h05', 'h07', 'h08'))
    for point in inputs.nsi_points.inventory.values():
        point.features.update({OCCUPANCY_KEY: 'COM1', STORIES_KEY: 5})
        point.features.pop(UNITS_KEY)
    local = AssetInventory()
    ring = square(*FOOTPRINTS['u02'][:3])
    local.add_asset('u02', Asset('u02', ring, {OCCUPANCY_KEY: 'RES2'}))
    result = compile_area(inputs._replace(local=local), n_worlds=1)
    log = result.logs['story_draw']
    repair = log[(log['asset_id'] == 'u02') & (log['iteration'] > 0)]
    assert list(repair['outcome']) == [OUTCOME_EXHAUSTED]
    assert result.inventory.inventory['u02'].features[STORIES_KEY] == 5


def test_budget_per_world() -> None:
    """The budget runs once per world, on that world's gross areas."""
    allocate = hc.ACSUnitBudget.allocate
    calls = []

    def kept(*args: object, **kwargs: object) -> object:
        calls.append((kwargs, allocate(*args, **kwargs)))
        return calls[-1][1]

    with mock.patch.object(
        hc.ACSUnitBudget, 'allocate', autospec=True, side_effect=kept
    ):
        result = compile_area(build_inputs())
    assert [kwargs['world'] for kwargs, _ in calls] == list(range(N_WORLDS))
    part = result.freeze.read('s3.3_unit_budget')
    budget = result.logs['budget']
    for world, (kwargs, allocation) in enumerate(calls):
        assert 'n_worlds' not in kwargs
        values = part.get_world_realization(world).inventory
        for asset_id, asset in allocation.imputed.inventory.items():
            for feature, value in asset.features.items():
                assert values[asset_id].features[feature] == value
        rows = budget[budget['world'] == world].drop(columns='world')
        assert rows.reset_index(drop=True).equals(allocation.log)
        # A footprint's gross area is its plan area times its story count there.
        held = result.inventory.get_world_realization(world).inventory['w03']
        plan = (
            AssetInventory.centroid_and_plan_area(
                build_inputs().footprints.inventory['w03'].coordinates
            )[2]
            / UNIT_TO_METER['ft'] ** 2
        )
        assert math.isclose(
            kwargs['gross_areas']['w03'], plan * held.features[STORIES_KEY]
        )


def test_without_a_donor() -> None:
    """Without any donor, the budget reads a footprint's plan area at one story."""
    # The NSI points lie beyond the join's cap of d01.
    inputs = build_inputs()
    area = subset(inputs, ('d01',))._replace(nsi_points=inputs.nsi_points)
    # A gross area of the footprint's own sets no capacity.
    area.footprints.inventory['d01'].features[GROSS_AREA_KEY] = 30000.0
    result = compile_area(area)
    log = result.logs['budget']
    plan = log['plan_area_sqft'].iloc[0]
    assert set(log['gross_area_source']) == {'caller'}
    assert set(log['capacity']) == {math.floor(plan / 300.0)}
    (notice,) = [
        n for n in result.report.summary()['notices'] if n.startswith('Story counts')
    ]
    assert '1 footprint found no donor' in notice
    assert 'Its unit count was not cut' in notice
    assert 'plan area at one story' in notice
    # A stated unit count above what the plan area holds is not cut.
    result = compile_area(
        subset(inputs, ('d01',))._replace(
            nsi_points=inputs.nsi_points,
            local=local_records({'d01': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8}}),
        )
    )
    assert result.logs['unit_cut'].empty
    for world in range(N_WORLDS):
        assert values(result, 'd01', world)[UNITS_KEY] == 8


def test_gap_notice_takes_the_largest_world() -> None:
    """The notice of the gaps gives each count's largest sum over the worlds."""
    result = compile_area(subset(build_inputs(), ('d01', 'h01', 'h03')), n_worlds=6)
    gaps = result.logs['budget_gaps']
    # d01 holds one unit in the worlds where it draws two stories.
    units = gaps.groupby('world')['units'].sum()
    assert units.min() < units.max()
    (notice,) = [n for n in result.report.summary()['notices'] if 'budget_gaps' in n]
    assert f'{int(units.max())} housing units found no footprint' in notice


def test_census_excess_notice_takes_the_largest_world() -> None:
    """The notice of units beyond the census gives each count's largest world."""
    allocate = hc.ACSUnitBudget.allocate
    # (records, units) beyond the census by world, in one block group.
    beyond = {0: (1, 6), 1: (3, 4)}

    def allocate_beyond(budget: object, *args: object, **kwargs: object) -> object:
        result = allocate(budget, *args, **kwargs)
        count, units = beyond[kwargs['world']]
        row = pd.DataFrame(
            [
                {
                    'block_group': BG_WEST,
                    'bin': '2',
                    'kind': GAP_UNITS_BEYOND_CENSUS,
                    'count': count,
                    'units': units,
                }
            ]
        )
        gaps = result.gaps[result.gaps['kind'] != GAP_UNITS_BEYOND_CENSUS]
        return result._replace(gaps=pd.concat([gaps, row], ignore_index=True))

    with mock.patch.object(
        hc.ACSUnitBudget, 'allocate', autospec=True, side_effect=allocate_beyond
    ):
        result = compile_area(build_inputs(), n_worlds=2)
    notices = result.report.summary()['notices']
    (notice,) = [n for n in notices if 'more than the census' in n]
    assert notice.startswith('In 1 block group, 3 local records hold 6 units more')


@pytest.mark.parametrize('limit', [0, -1.0, math.inf, math.nan, True, 'x'])
def test_limit_refused(limit: object) -> None:
    """A min_unit_area_sqft that is not a finite number above zero is refused."""
    with pytest.raises(ValueError, match='finite number above zero'):
        HazusEQInventoryCompiler(seismic_zone='4', min_unit_area_sqft=limit)


def test_limit_reaches_the_budget() -> None:
    """min_unit_area_sqft reaches the budget, and budget_options cannot hold it."""
    with pytest.raises(TypeError, match='min_unit_area_sqft'):
        HazusEQInventoryCompiler(
            seismic_zone='4', budget_options={'min_unit_area_sqft': 250}
        )
    with (
        mock.patch.object(hc, 'ACSUnitBudget', wraps=hc.ACSUnitBudget) as built,
        mock.patch.object(hc, 'NSIFootprintJoin', wraps=hc.NSIFootprintJoin) as join,
    ):
        result = compile_area(
            build_inputs()._replace(local=local_records(CUT_RECORDS)),
            min_unit_area_sqft=250,
        )
    assert result.report.summary()['settings']['min_unit_area_sqft'] == 250.0
    assert built.call_args.kwargs['min_unit_area_sqft'] == 250.0
    assert join.call_args.kwargs['min_unit_area_sqft'] == 250.0
    assert result.report.summary()['unit_maximum']['min_unit_area_sqft'] == 250.0
    # The cuts read min_unit_area_sqft too.
    log = result.logs['unit_cut']
    assert not log.empty
    for row in log.itertuples(index=False):
        features = values(result, row.asset_id, 0)
        area = gross_area(features[PLAN_AREA_KEY], features[STORIES_KEY])
        assert row.capacity == unit_capacity(area, 250)


def test_value_from_the_donor_of_the_story_count() -> None:
    """A building keeping a drawn story count takes a rate of its donor's tier."""
    result = compiled()
    draw = result.freeze.read('s3.1_story_draw')
    named = result.freeze.read('s4.1_donors')
    view = result.freeze.read('s4.1_view')
    log = result.logs['story_draw']
    values = result.logs['value'].set_index(['asset_id', 'world'])
    other_tier = 0
    for asset_id in ('u09', 'u14', 'u15'):
        for world in range(N_WORLDS):
            stories = draw.get_world_realization(world).inventory[asset_id]
            if stories.features.get(STORIES_KEY) is None:
                continue
            rows = log[
                (log['asset_id'] == asset_id)
                & (log['world'] == world)
                & (log['values'] != '{}')
            ]
            donor = rows['donor_id'].iloc[-1]
            held = view.get_world_realization(world).inventory
            same = occupancy_tier(
                held[donor].features[OCCUPANCY_KEY]
            ) == occupancy_tier(held[asset_id].features[OCCUPANCY_KEY])
            name = named.get_world_realization(world).inventory[asset_id]
            assert name.features.get(IMPUTATION_DONOR_KEY) == (
                donor if same else None
            )
            row = values.loc[(asset_id, world)]
            if same:
                assert row['outcome'] == OUTCOME_IMPUTATION_DONOR
                assert row['donor_id'] == donor
            else:
                other_tier += 1
                assert row['donor_id'] != donor
    # u15 draws its story count from q04, a shop, in some world.
    assert other_tier


def test_join_cuts_nsi_units() -> None:
    """NSI's units above a footprint's capacity are cut in every world."""
    inputs = build_inputs()._replace(local=None)
    inputs.nsi_points.inventory[12].features[UNITS_KEY] = 200
    handed = mock.patch.object(
        CompilationReport,
        'set_unit_maximum',
        autospec=True,
        side_effect=CompilationReport.set_unit_maximum,
    )
    with handed as set_unit_maximum:
        result = compile_area(inputs)
    for world in range(N_WORLDS):
        features = values(result, 'p01', world)
        held = capacity(features)
        assert features[UNITS_KEY] == held < 200
        assert features[OCCUPANCY_KEY] == count_band(held)
        assert features[SOURCE_STRING_KEY][UNITS_CODE] == 'R'
    (row,) = result.logs['unit_cut'].itertuples(index=False)
    assert (row.asset_id, row.stage, row.origin, row.units_after, row.written) == (
        'p01',
        's2.2_nsi_join',
        'nsi',
        held,
        True,
    )
    assert result.logs['unit_cut']['world'].isna().all()
    rows = result.report.records
    rows = rows[(rows['asset_id'] == 'p01') & (rows['stage'] == 's2.2_nsi_join')]
    assert list(rows['world']) == list(range(N_WORLDS))
    assert all('cut to the units its gross area holds' in r for r in rows['reason'])
    frames = set_unit_maximum.call_args.kwargs
    for name, columns in (
        ('nsi_cut', UNIT_MAXIMUM_NSI_CUT_COLUMNS),
        ('local_cut', UNIT_MAXIMUM_LOCAL_CUT_COLUMNS),
        ('no_room', UNIT_MAXIMUM_NO_ROOM_COLUMNS),
        ('over_capacity', UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS),
    ):
        assert list(frames[name].columns) == list(columns)
    assert frames['no_room'].empty
    cut = result.report.summary()['unit_maximum']['nsi_cut']
    assert cut[0] == {'buildings': 1, 'units_removed': 200.0 - held, 'res1': 0}


def test_story_count_reads_the_class_before_the_cut() -> None:
    """A footprint the join cuts to RES1 keeps its height's story count."""
    inputs = build_inputs()._replace(local=None)
    # u01, with a height of one story, made small enough to hold one unit, and two
    # NSI RES3A points of three stories in it.
    held = inputs.footprints.inventory['u01']
    inputs.footprints.inventory['u01'] = Asset(
        'u01', square(10, 170, 6), dict(held.features)
    )
    for fd_id, dx in ((101, 1), (102, 4)):
        features = dict(inputs.nsi_points.inventory[1].features)
        features.update(
            {'fd_id': fd_id, OCCUPANCY_KEY: 'RES3A', UNITS_KEY: 2, STORIES_KEY: 3}
        )
        inputs.nsi_points.add_asset(
            fd_id, Asset(fd_id, [lonlat(10 + dx, 172)], features)
        )
    result = compile_area(inputs)
    for world in range(N_WORLDS):
        features = values(result, 'u01', world)
        assert (features[OCCUPANCY_KEY], features[UNITS_KEY]) == ('RES1', 1)
        assert features[STORIES_KEY] == 1
    (row,) = result.logs['unit_cut'].itertuples(index=False)
    assert (row.class_before, row.class_after) == ('RES3B', 'RES1')
    assert result.report.summary()['unit_maximum']['nsi_cut'][0]['res1'] == 1


@pytest.mark.parametrize('origin', ['nsi', 'local'])
def test_merged_footprint_cut_counts_each_floor_once(origin: str) -> None:
    """A cut of a merged footprint reads the units its floors hold."""
    inputs = build_inputs()._replace(local=None)
    for asset_id, asset in inputs.footprints.inventory.items():
        asset.features.update(
            {FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER, OVERTURE_ID_KEY: asset_id}
        )
    # A tower t01 of 9 stories on the podium p01 of 4, with an NSI RES3F of 120.
    x, y, side, height, sources = FOOTPRINTS['p01']
    tower = {
        'type': 'building',
        FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER,
        OVERTURE_ID_KEY: 't01',
        HEIGHT_KEY: height + 68.0,
        SOURCES_KEY: sources,
    }
    ring = square(x + side - 9.5, y, 10)
    inputs.footprints.add_asset('t01', Asset('t01', ring, tower))
    inputs.nsi_points.inventory[12].features.update(
        {OCCUPANCY_KEY: 'RES3F', UNITS_KEY: 120, STORIES_KEY: 9}
    )
    if origin == 'local':
        # Records on both parts, the tower's first: the compiler's cut acts, and
        # the report names the head's record.
        local = AssetInventory()
        podium = square(x, y, side)
        for asset_id, part, units in (('t01', ring, 140), ('p01', podium, 150)):
            features = {OCCUPANCY_KEY: 'RES3F', UNITS_KEY: units}
            local.add_asset(asset_id, Asset(asset_id, part, features))
        inputs = inputs._replace(local=local)
    with mock.patch.object(
        CompilationReport,
        'set_unit_maximum',
        autospec=True,
        side_effect=CompilationReport.set_unit_maximum,
    ) as handed:
        result = compile_area(inputs, n_worlds=1, merge_stacked=True)
    (row,) = result.logs['unit_cut'].itertuples(index=False)
    assert row.origin == origin
    local_cut = handed.call_args.kwargs['local_cut']
    assert set(local_cut['local_id']) == ({'p01'} if origin == 'local' else set())
    features = values(result, row.asset_id, 0)
    held = unit_capacity(features[GROSS_AREA_KEY], 300)
    assert row.units_after == row.capacity == held == 108
    # The plan area times the story count would hold more.
    assert held < capacity(features)


def test_local_res1_over_two_nsi_res1_points() -> None:
    """A local RES1 over two NSI RES1 points keeps one unit and NSI's story count."""
    inputs = build_inputs()
    # u01, of one story by its height, made small enough to hold one unit.
    x, y = FOOTPRINTS['u01'][:2]
    held = inputs.footprints.inventory['u01']
    ring = square(x, y, 6)
    inputs.footprints.inventory['u01'] = Asset('u01', ring, dict(held.features))
    for fd_id, dx in ((101, 1), (102, 4)):
        features = dict(inputs.nsi_points.inventory[1].features)
        features.update(
            {'fd_id': fd_id, OCCUPANCY_KEY: 'RES1', UNITS_KEY: 1, STORIES_KEY: 2}
        )
        inputs.nsi_points.add_asset(
            fd_id, Asset(fd_id, [lonlat(x + dx, y + 2)], features)
        )
    local = AssetInventory()
    local.add_asset('u01', Asset('u01', ring, {OCCUPANCY_KEY: 'RES1'}))
    result = compile_area(inputs._replace(local=local))
    (row,) = result.logs['unit_cut'].itertuples(index=False)
    assert (row.class_before, row.units_before, row.units_after) == ('RES3A', 2, 1)
    for world in range(N_WORLDS):
        features = values(result, 'u01', world)
        assert features[OCCUPANCY_KEY] == 'RES1'
        assert (features[UNITS_KEY], features[STORIES_KEY]) == (1, 2)


def build_cut_inputs() -> CompilerInputs:
    """
    Build the test area with local unit counts above the capacity of one story.

    Returns:
        CompilerInputs:
            The inputs, with CUT_RECORDS, a local RES3C of 8 units on u02, and an NSI
            RES3C point of 6 units on n01.
    """
    # u02, of 1,076 sq ft, holds 3 units, which its own RES3C cannot hold.
    records = {
        **CUT_RECORDS,
        'u02': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8, STORIES_KEY: 1},
    }
    inputs = build_inputs()._replace(local=local_records(records))
    # An NSI RES3C point of 6 units on n01, whose local unit count outranks it.
    features = dict(inputs.nsi_points.inventory[1].features)
    features.update({'fd_id': 101, OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 6})
    inputs.nsi_points.add_asset(101, Asset(101, [lonlat(22, 302)], features))
    return inputs


def test_local_cuts() -> None:
    """Local unit counts above a stated story count's capacity are cut, and a copied one."""
    result = compile_area(build_cut_inputs())
    for world in range(N_WORLDS):
        for asset_id, expected in (
            ('n01', ('RES3C', 5)),
            ('u11', ('RES3C', 7)),
            ('u02', ('RES3B', 3)),
        ):
            features = values(result, asset_id, world)
            assert (features[OCCUPANCY_KEY], features[UNITS_KEY]) == expected
            assert features[SOURCE_STRING_KEY][UNITS_CODE] == 'R'
    log = result.logs['unit_cut']
    assert set(log['asset_id']) == {'n01', 'u11', 'u02'}
    lowered = log[log['asset_id'] == 'u02']
    assert set(zip(lowered['class_before'], lowered['class_after'])) == {
        ('RES3C', 'RES3B')
    }
    assert log['world'].isna().all()
    assert set(log['origin']) == {'local'}
    # u11's occupancy class is the band of its cut unit count, in one part.
    part = result.freeze.read('s2.2_unit_cut').inventory
    assert part['u11'].features == {UNITS_KEY: 7}
    assert result.freeze.read('s2.2_withheld_join').inventory['n01'].features == {
        UNITS_KEY: 'nsi'
    }
    rows = result.report.records
    rows = rows[rows['reason'].str.contains('gross area holds')]
    # n05 copies u11's 7 units in world 1, which s4.1 cuts to the 5 n05 holds.
    assert set(zip(rows['asset_id'], rows['source'])) == {
        ('n01', 'local'),
        ('n01', 'nsi'),
        ('u11', 'local'),
        ('u02', 'local'),
        ('n05', 'imputed'),
    }
    (copied,) = rows[rows['asset_id'] == 'n05'].itertuples(index=False)
    assert (copied.old, copied.new) == ('7', '5')
    assert (
        copied.reason
        == 'a copied unit count is cut to the units its gross area holds'
    )
    assert set(rows['world']) == set(range(N_WORLDS))
    rows = result.report.records
    own = rows[(rows['asset_id'] == 'u02') & (rows['feature'] == OCCUPANCY_KEY)]
    assert set(zip(own['action'], own['source'], own['old'], own['new'])) == {
        ('withheld', 'local', 'RES3C', 'RES3B')
    }
    counts = result.report.summary()['unit_maximum']['local_cut'][0]
    assert counts[UNITS_KEY] == {'records': 3, 'units_removed': 13.0}


def test_cuts_before_the_budget() -> None:
    """Drawn story counts and claims cut unit counts and occupancy classes."""
    allocate = hc.ACSUnitBudget.allocate
    reached = []

    def read_reached(budget: object, *args: object, **kwargs: object) -> object:
        reached.append(args[1].inventory['n02'].features[UNITS_KEY])
        return allocate(budget, *args, **kwargs)

    with mock.patch.object(
        hc.ACSUnitBudget, 'allocate', autospec=True, side_effect=read_reached
    ):
        result = compile_area(
            build_inputs()._replace(local=local_records(DRAWN_RECORDS))
        )
    log = result.logs['unit_cut']
    cut_worlds = []
    for world in range(N_WORLDS):
        for asset_id, expected in (('u04', ('RES3C', 7)), ('d01', ('RES1', 1))):
            features = values(result, asset_id, world)
            assert (features[OCCUPANCY_KEY], features[UNITS_KEY]) == expected
        # n02's unit count is cut, coded I, where its drawn story count holds fewer.
        features = values(result, 'n02', world)
        assert features[UNITS_KEY] == min(8, capacity(features))
        cut_here = features[UNITS_KEY] < 8
        assert cut_here == (features[SOURCE_STRING_KEY][UNITS_CODE] == 'I')
        # The budget of the world reads the cut unit count.
        assert reached[world] == features[UNITS_KEY]
        cut_worlds.extend([world] * cut_here)
    cut = log[log['stage'] == 's3.2_unit_cut']
    assert set(cut['asset_id']) == {'n02'}
    assert list(cut['world']) == cut_worlds != []
    claims = log[log['stage'] == 's3.3_unit_budget']
    assert set(zip(claims['asset_id'], claims['class_after'])) == {
        ('u04', 'RES3C'),
        ('d01', 'RES1'),
    }
    rows = result.report.records
    rows = rows[rows['reason'].str.contains('gross area holds')]
    assert set(zip(rows['asset_id'], rows['stage'], rows['feature'])) == {
        ('n02', 's3.2_unit_cut', UNITS_KEY),
        ('u04', 's3.3_unit_budget', OCCUPANCY_KEY),
    }
    counts = result.report.summary()['unit_maximum']['local_cut']
    for world in range(N_WORLDS):
        assert counts[world][UNITS_KEY]['records'] == (world in cut_worlds)
        assert counts[world][OCCUPANCY_KEY]['records'] == 2


def add_point(
    inputs: CompilerInputs, fd_id: int, asset_id: str, occupancy: str, units: int
) -> None:
    """
    Add an NSI point without a story count inside a footprint.

    Args:
        inputs (CompilerInputs):
            The study area, whose NSI points receive the point.
        fd_id (int):
            The point's id.
        asset_id (str):
            The footprint's asset id.
        occupancy (str):
            The point's occupancy class.
        units (int):
            The point's unit count.
    """
    x, y = FOOTPRINTS[asset_id][:2]
    features = dict(inputs.nsi_points.inventory[1].features)
    features.update({'fd_id': fd_id, OCCUPANCY_KEY: occupancy, UNITS_KEY: units})
    features.pop(STORIES_KEY, None)
    inputs.nsi_points.add_asset(
        fd_id, Asset(fd_id, [lonlat(x + 2, y + 2)], features)
    )


def test_nsi_count_cut_on_a_drawn_story_count() -> None:
    """NSI's units on a footprint without a story count are cut on the draw."""
    inputs = build_inputs()._replace(local=None)
    add_point(inputs, 202, 'n02', 'RES3D', 15)
    result = compile_area(inputs)
    log = result.logs['unit_cut']
    cut = log[log['stage'] == 's3.2_unit_cut'].set_index('world')
    assert set(cut['origin']) == {'nsi'}
    removed = result.report.summary()['unit_maximum']['nsi_cut']
    for world in range(N_WORLDS):
        features = values(result, 'n02', world)
        assert features[UNITS_KEY] == min(15, capacity(features))
        if world in cut.index:
            assert cut.loc[world, 'units_after'] == features[UNITS_KEY]
            assert removed[world]['units_removed'] == 15 - features[UNITS_KEY]
    assert not cut.empty


def test_origin_of_a_cut_is_that_of_the_unit_count() -> None:
    """A local RES3C without a unit count over NSI's units cuts NSI's units."""
    inputs = build_inputs()._replace(
        local=local_records({'n02': {OCCUPANCY_KEY: 'RES3C'}})
    )
    add_point(inputs, 202, 'n02', 'RES3C', 8)
    result = compile_area(inputs)
    log = result.logs['unit_cut']
    cut = log[log['stage'] == 's3.2_unit_cut']
    assert set(cut['asset_id']) == {'n02'}
    assert set(cut['origin']) == {'nsi'}


def test_local_count_over_nsi_cut_on_a_drawn_story_count() -> None:
    """A local unit count over NSI's, both cut on the draw, withholds both."""
    inputs = build_inputs()._replace(
        local=local_records({'n02': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 8}})
    )
    add_point(inputs, 201, 'n02', 'RES3C', 8)
    result = compile_area(inputs)
    withheld = result.freeze.read('s3.2_unit_withheld')
    withheld_join = result.freeze.read('s3.2_unit_withheld_join')
    cut_worlds = []
    for world in range(N_WORLDS):
        features = values(result, 'n02', world)
        cut_here = features[UNITS_KEY] < 8
        cut_worlds.extend([world] * cut_here)
        local = withheld.get_world_realization(world).inventory['n02'].features
        join = withheld_join.get_world_realization(world).inventory['n02'].features
        assert (local.get(UNITS_KEY), join.get(UNITS_KEY)) == (
            ('local', 'nsi') if cut_here else (None, None)
        )
    assert cut_worlds


@pytest.mark.parametrize('local', ['without', 'with', 'cut'])
def test_no_dwelling_above_its_gross_area(local: str) -> None:
    """Units fit the capacity, except NSI's on a local RES2 of stated stories."""
    result = {
        'without': compiled,
        'with': lambda: compile_area(build_inputs()),
        'cut': lambda: compile_area(build_cut_inputs()),
    }[local]()
    areas = result.freeze.read('s6.2_gross_area')
    checked = 0
    for world in range(N_WORLDS):
        held = result.inventory.get_world_realization(world).inventory
        gross = areas.get_world_realization(world).inventory
        for asset_id, asset in held.items():
            features = asset.features
            if (
                features.get(OCCUPANCY_KEY) not in HOUSING_CLASSES
                or features.get(STORIES_KEY) is None
            ):
                continue
            area = gross[asset_id].features[GROSS_AREA_KEY]
            most = max(unit_capacity(area, 300), 1)
            assert features[UNITS_KEY] <= most, (asset_id, world)
            checked += 1
    assert checked


def test_midpoint_cut_to_the_capacity() -> None:
    """A midpoint unit count is cut to the capacity, with the occupancy class."""
    inputs = build_inputs()._replace(local=None)
    # n04 has no NSI point, and the houses near it give it no unit count.
    held = inputs.footprints.inventory['n04']
    inputs.footprints.inventory['n04'] = Asset(
        'n04', held.coordinates, {**held.features, OCCUPANCY_KEY: 'RES3E'}
    )
    result = compile_area(inputs)
    for world in range(N_WORLDS):
        features = values(result, 'n04', world)
        assert features[UNITS_KEY] == capacity(features) < 20
        assert features[OCCUPANCY_KEY] == count_band(features[UNITS_KEY])
    rows = result.report.records
    rows = rows[(rows['asset_id'] == 'n04') & (rows['stage'] == 's4.1_imputation')]
    assert set(rows['feature']) == {UNITS_KEY, OCCUPANCY_KEY}
    assert all('gross area' in reason for reason in rows['reason'])
    # The footprints' occupancy class gives way to the lowered one.
    assert 'n04' in result.freeze.read('s4.1_withheld').inventory


def test_counts_of_the_nsi_cut() -> None:
    """The summary counts the buildings whose NSI unit count is cut, and the RES1."""
    inputs = build_inputs()._replace(local=None)
    # A RES3D point of 10 units in u02, of 1,076 sq ft, and a RES3B point of 3 units
    # in d01, of 269 sq ft, each of one story.
    for fd_id, asset_id, occupancy, units in (
        (101, 'u02', 'RES3D', 10),
        (102, 'd01', 'RES3B', 3),
    ):
        x, y = FOOTPRINTS[asset_id][:2]
        features = dict(inputs.nsi_points.inventory[1].features)
        features.update(
            {
                'fd_id': fd_id,
                OCCUPANCY_KEY: occupancy,
                UNITS_KEY: units,
                STORIES_KEY: 1,
            }
        )
        inputs.nsi_points.add_asset(
            fd_id, Asset(fd_id, [lonlat(x + 2, y + 2)], features)
        )
    summary = compile_area(inputs).report.summary()
    counts = summary['unit_maximum']
    for world in range(N_WORLDS):
        assert counts['nsi_cut'][world] == {
            'buildings': 2,
            'units_removed': 9.0,
            'res1': 1,
        }
        assert counts['local_cut'][world][UNITS_KEY]['records'] == 0
    assert 'local' not in summary
    (notice,) = [n for n in summary['notices'] if n.startswith('Unit counts above')]
    assert '2 buildings lost 9 NSI housing units to the cut' in notice
    assert '1 of them became RES1' in notice


def test_counts_of_a_local_cut() -> None:
    """The summary counts a local unit count cut in every world, and withheld."""
    # h01, of 1,302 sq ft, whose local height gives one story.
    local = local_records(
        {
            'h01': {
                OCCUPANCY_KEY: 'RES3C',
                UNITS_KEY: 8,
                HEIGHT_KEY: 3.0,
                'height_source': 'sbfo_1.1_roof_mean',
            }
        }
    )
    summary = compile_area(build_inputs()._replace(local=local)).report.summary()
    counts = summary['unit_maximum']['local_cut']
    for world in range(N_WORLDS):
        assert counts[world][UNITS_KEY] == {'records': 1, 'units_removed': 4.0}
        assert counts[world][OCCUPANCY_KEY]['records'] == 1
    assert summary['local']['values'][UNITS_KEY]['withheld'] == 1


def test_counts_of_units_over_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """The summary counts census units no building has room for, by block group."""
    # 60 housing units in buildings of 10 to 19 units in BG_WEST, a line the fixture
    # leaves empty.
    monkeypatch.setitem(B25024_LINES[BG_WEST], '007', (60, 5))
    result = compile_area(build_inputs()._replace(local=None), n_worlds=2)
    gaps = result.logs['budget_gaps']
    over = gaps[gaps['kind'] == GAP_UNITS_OVER_CAPACITY]
    assert not over.empty
    summary = result.report.summary()
    counts = summary['unit_maximum']['over_capacity']
    for world in range(2):
        units = over[over['world'] == world].groupby('block_group')['units'].sum()
        units = units[units > 0]
        assert counts[world]['by_block_group'] == {
            block_group: float(held) for block_group, held in units.items()
        }
        assert counts[world]['units'] == float(units.sum())
    (notice,) = [n for n in summary['notices'] if n.startswith('Unit counts above')]
    assert 'found no building with room for them' in notice


def walking_point(
    inputs: CompilerInputs,
    fd_id: int = 103,
    position: tuple[float, float] = (45, 190),
) -> CompilerInputs:
    """
    Add a walking RES3C point of 6 units, by default with u02 its one footprint near.

    Args:
        inputs (CompilerInputs):
            The study area.
        fd_id (int, optional):
            The point's id.
        position (tuple[float, float], optional):
            The point's local metric position; by default 10 m from u02, whose 1,076
            sq ft at the point's one story hold 3 units.

    Returns:
        CompilerInputs:
            The study area with the point.
    """
    features = dict(inputs.nsi_points.inventory[1].features)
    for name in ('Longitude', 'Latitude'):
        features.pop(name, None)
    features.update(
        {'fd_id': fd_id, OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 6, STORIES_KEY: 1}
    )
    inputs.nsi_points.add_asset(fd_id, Asset(fd_id, [lonlat(*position)], features))
    return inputs


def test_a_walking_point_without_room_is_unlinked() -> None:
    """The point stays unlinked, and the budget does not count its units reached."""
    result = compile_area(walking_point(build_inputs()._replace(local=None)))
    unlinked = result.logs['join_unlinked'].set_index('fd_id')
    assert unlinked.loc[103, 'reason'] == REASON_NO_ROOM
    # Every block group's reached units are those of the area without the point.
    columns = ['block_group', 'world', 'bin', 'reached_units']
    assert result.logs['budget_diagnostic'][columns].equals(
        compiled().logs['budget_diagnostic'][columns]
    )
    # Nor does the point change any building's value in any world.
    for world in range(N_WORLDS):
        values = [
            {
                asset_id: {
                    name: repr(value) for name, value in asset.features.items()
                }
                for asset_id, asset in inventory.get_world_realization(
                    world
                ).inventory.items()
            }
            for inventory in (result.inventory, compiled().inventory)
        ]
        assert values[0] == values[1]


def test_counts_of_the_points_without_room() -> None:
    """The summary counts the point left for lack of room, once for every world."""
    # A second point, with no footprint within the cap, is not counted here.
    inputs = walking_point(walking_point(build_inputs()), 104, (2000, 0))
    summary = compile_area(inputs).report.summary()
    assert summary['unit_maximum']['no_room'] == {'points': 1, 'units': 6.0}
    assert summary['local']['nsi']['unlinked'] == {'points': 2, 'units': 12.0}
    (notice,) = [n for n in summary['notices'] if n.startswith('Unit counts above')]
    assert '1 NSI point with 6 housing units' in notice
