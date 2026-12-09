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


"""Tests of the compiler's reading of local occupancy and unit counts."""

from __future__ import annotations

from typing import Any

import pytest

from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    STAGE_S2_2_COUNT_CLASS,
    STAGE_S2_2_NSI_JOIN,
    STAGE_S3_3_UNIT_BUDGET,
    STAGE_S4_1_IMPUTATION,
    CompilationResult,
    HazusEQInventoryCompiler,
    _read_local_record,
)
from brails.constants import (
    NSI_GROSS_AREA_KEY,
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    SOURCE_STRING_KEY,
    STORIES_KEY,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
    YEAR_BUILT_KEY,
)
from brails.imputers.observed_donor_imputer.donor_records import OUTCOME_NO_DONOR
from brails.inferers.acs_unit_budget.acs_unit_budget import (
    GAP_UNITS_BEYOND_CENSUS,
    OUTCOME_CLAIM,
    OUTCOME_NONRESIDENTIAL,
)
from brails.types.asset_inventory import (
    HAZUS_EQ_SOURCE_FEATURES,
    Asset,
    AssetInventory,
)
from brails.utils.unit_count_rules import (
    HOUSING_GROUP,
    NONRESIDENTIAL_GROUP,
    RES3_CLASSES,
    TIER_NONRESIDENTIAL,
    UNIT_COUNT_CLASSES,
    WHOLE_UNIT_MIDPOINTS,
    occupancy_tier,
    unit_range,
)
from tests.aggregators.points_to_polygons.test_nsi_footprint_join import nsi, points
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    METRIC_CRS,
    SEED,
    build_inputs,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

N_WORLDS = 3
OCCUPANCY_CODE = HAZUS_EQ_SOURCE_FEATURES.index(OCCUPANCY_KEY)
UNITS_CODE = HAZUS_EQ_SOURCE_FEATURES.index(UNITS_KEY)
STORIES_CODE = HAZUS_EQ_SOURCE_FEATURES.index(STORIES_KEY)
YEAR_CODE = HAZUS_EQ_SOURCE_FEATURES.index(YEAR_BUILT_KEY)
FLAGGED = {UNITS_IS_MINIMUM_KEY: True}
# Local records by footprint. The footprints h01 to h08 and r04 and r05, near the
# mobile-home park point, hold an NSI house of one unit, p01 an NSI RES3C point of 8
# units, c03 an NSI RES2 point of one unit, c05 and q02 to q04 an NSI COM1 point,
# n01 to n03, n05 and n06 the points of EXTRA_POINTS, and the others no NSI point.
RECORDS: dict[str, dict[str, Any]] = {
    'u01': {OCCUPANCY_KEY: 'RES3A', UNITS_KEY: 2},
    'h01': {OCCUPANCY_KEY: 'RES1'},
    'u02': {OCCUPANCY_KEY: 'RES2', UNITS_KEY: 1, **FLAGGED},
    'u05': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 9, **FLAGGED},
    # A donor that n04 copies: its minimum of 3 lies below the range of RES3C.
    'q01': {OCCUPANCY_KEY: 'RES3C', UNITS_KEY: 3, **FLAGGED},
    'h03': {OCCUPANCY_KEY: 'RES1', UNITS_KEY: 1, **FLAGGED},
    'u03': {OCCUPANCY_KEY: 'RES2'},
    'u04': {OCCUPANCY_KEY: 'RES3C'},
    'q02': {OCCUPANCY_KEY: 'RES1'},
    'u07': {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 6},
    'p01': {OCCUPANCY_KEY: 'RES3'},
    'u08': {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 12, STORIES_KEY: 2, **FLAGGED},
    'u09': {OCCUPANCY_KEY: 'RES3'},
    'n01': {OCCUPANCY_KEY: 'RES3', UNITS_KEY: 3, **FLAGGED},
    'u11': {OCCUPANCY_KEY: 'COM1', UNITS_KEY: 3},
    'u10': {OCCUPANCY_KEY: 'RES4', UNITS_KEY: 30},
    'u13': {OCCUPANCY_GROUP_KEY: 'RES6', UNITS_KEY: 40},
    'c05': {OCCUPANCY_GROUP_KEY: NONRESIDENTIAL_GROUP},
    'u12': {OCCUPANCY_GROUP_KEY: NONRESIDENTIAL_GROUP},
    'h02': {OCCUPANCY_GROUP_KEY: NONRESIDENTIAL_GROUP},
    'h04': {UNITS_KEY: 5},
    'q03': {UNITS_KEY: 3},
    'r05': {UNITS_KEY: 1},
    'h05': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP, UNITS_KEY: 1, **FLAGGED},
    'r04': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP, UNITS_KEY: 1, **FLAGGED},
    # A story count of its own, since NSI's 4 stories are implausible on RES2.
    'c03': {
        OCCUPANCY_GROUP_KEY: HOUSING_GROUP,
        UNITS_KEY: 1,
        STORIES_KEY: 1,
        **FLAGGED,
    },
    'h06': {UNITS_KEY: 3, **FLAGGED},
    'u14': {UNITS_KEY: 4, **FLAGGED},
    'q04': {UNITS_KEY: 2, **FLAGGED},
    'n05': {UNITS_KEY: 55, **FLAGGED},
    'h07': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'n02': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'n03': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'n06': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'u15': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'd01': {OCCUPANCY_GROUP_KEY: HOUSING_GROUP},
    'h08': {YEAR_BUILT_KEY: 1950},
    'u06': {YEAR_BUILT_KEY: 1950},
}
# NSI points beyond the fixture's: a RES3A of 2 units on n01, two mobile homes of one
# unit each on n02, a house that states no unit count on n03, a RES3F of 60 units on
# n05, a RES3B that states no unit count on n06, and two RES3A that state none on
# d01.
EXTRA_POINTS = (
    nsi(906, 25, 305, 'RES3A', 2),
    nsi(901, 55, 305, 'RES2', 1),
    nsi(902, 58, 308, 'RES2', 1),
    nsi(903, 85, 305, 'RES1'),
    nsi(905, 145, 305, 'RES3F', 60),
    nsi(904, 175, 305, 'RES3B'),
    nsi(907, 1, 211, 'RES3A'),
    nsi(908, 3, 213, 'RES3A'),
)


def compile_records(
    records: dict[str, dict[str, Any]], n_worlds: int = N_WORLDS
) -> CompilationResult:
    """
    Compile the study area with EXTRA_POINTS and local records by footprint id.

    Args:
        records (dict[str, dict[str, Any]]):
            The features of each local record, by the id of its footprint.
        n_worlds (int, optional):
            The number of possible worlds compiled. Defaults to N_WORLDS.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    inputs = build_inputs()
    for fd_id, asset in points(*EXTRA_POINTS).inventory.items():
        inputs.nsi_points.add_asset(fd_id, asset)
    local = AssetInventory()
    for asset_id, features in records.items():
        x, y, side = FOOTPRINTS[asset_id][:3]
        local.add_asset(
            asset_id, Asset(asset_id, square(x, y, side), dict(features))
        )
    return HazusEQInventoryCompiler(
        seismic_zone='4', seed=SEED, n_worlds=n_worlds, projected_crs=METRIC_CRS
    ).compile(inputs._replace(local=local))


@pytest.fixture(scope='module')
def compiled() -> CompilationResult:
    """
    Compile the study area with the local records of every reading.

    Returns:
        CompilationResult:
            The result, shared by the tests of this module, which must not change it.
    """
    return compile_records(RECORDS)


def outcome(result: CompilationResult, asset_id: str, world: int) -> tuple:
    """
    Return a building's occupancy class and unit count in one world, with codes.

    Args:
        result (CompilationResult):
            The compilation to read.
        asset_id (str):
            The building's asset id.
        world (int):
            The world whose values are returned.

    Returns:
        tuple:
            The occupancy class, its source code, the unit count and its source code.
    """
    features = result.inventory.get_world_realization(world).inventory[asset_id]
    codes = features.features[SOURCE_STRING_KEY]
    return (
        features.features.get(OCCUPANCY_KEY),
        codes[OCCUPANCY_CODE],
        features.features.get(UNITS_KEY),
        codes[UNITS_CODE],
    )


def withheld(result: CompilationResult, stage: str) -> set[tuple]:
    """
    Return the withheld rows of a report stage, which every world holds alike.

    Args:
        result (CompilationResult):
            The compilation to read.
        stage (str):
            The report stage whose withheld rows are returned.

    Returns:
        set[tuple]:
            The asset id, feature, source and reason of each row.
    """
    rows = result.report.records
    rows = rows[(rows['stage'] == stage) & (rows['action'] == 'withheld')]
    worlds = [
        set(zip(kept['asset_id'], kept['feature'], kept['source'], kept['reason']))
        for kept in (rows[rows['world'] == world] for world in range(N_WORLDS))
    ]
    assert all(rows_of_world == worlds[0] for rows_of_world in worlds)
    return worlds[0]


@pytest.mark.parametrize(
    ('asset_id', 'expected'),
    [
        ('u01', ('RES3A', 'L', 2, 'L')),
        ('h01', ('RES1', 'L', 1, 'N')),
        ('u02', ('RES2', 'L', 1, 'L')),
        ('u03', ('RES2', 'L', 1, 'I')),
        ('h03', ('RES1', 'L', 1, 'I')),
        ('q02', ('RES1', 'L', 1, 'I')),
        # Cut to the 3 units its gross area holds.
        ('u07', ('RES3B', 'R', 3, 'R')),
        ('p01', ('RES3C', 'R', 8, 'N')),
        ('u11', ('COM1', 'L', 3, 'L')),
        ('u10', ('RES4', 'L', 30, 'L')),
        ('u13', ('RES6', 'R', 40, 'L')),
        ('c05', ('COM1', 'N', None, '-')),
        ('h04', ('RES3B', 'R', 4, 'R')),
        ('q03', ('RES3B', 'R', 3, 'L')),
        ('r05', ('RES1', 'R', 1, 'L')),
        ('h05', ('RES1', 'R', 1, 'I')),
        ('h07', ('RES1', 'R', 1, 'N')),
        ('n02', ('RES3A', 'R', 2, 'N')),
        ('h08', ('RES1', 'R', 1, 'N')),
    ],
)
def test_fixed_outcomes(
    compiled: CompilationResult, asset_id: str, expected: tuple
) -> None:
    """A local record compiles to the occupancy class and unit count read from it."""
    for world in range(N_WORLDS):
        assert outcome(compiled, asset_id, world) == expected


@pytest.mark.parametrize(
    ('asset_id', 'classes', 'least'),
    [
        ('u05', ('RES3C',), 9),
        ('u04', ('RES3C',), 5),
        # Cut to the capacity of its gross area.
        ('u08', ('RES3C',), 8),
        ('u09', RES3_CLASSES, 2),
        ('n01', RES3_CLASSES[1:], 3),
        ('r04', ('RES1',), 1),
        ('c03', ('RES2',), 1),
        ('h06', ('RES3B', 'RES3C', 'RES3D', 'RES3E', 'RES3F'), 3),
        ('u14', ('RES3B', 'RES3C', 'RES3D', 'RES3E', 'RES3F'), 3),
        ('q04', RES3_CLASSES, 2),
        ('n05', ('RES3C', 'RES3D'), 5),
        ('n03', ('RES1',), 1),
        ('n06', ('RES3B',), 3),
        ('u15', ('RES1', *RES3_CLASSES), 1),
        # The band of the two RES3A records at their midpoints, 2 and 2, lowered to
        # the one unit a footprint of 269 sq ft holds.
        ('d01', ('RES1',), 1),
    ],
)
def test_claims(
    compiled: CompilationResult, asset_id: str, classes: tuple, least: int
) -> None:
    """A claim takes one of its occupancy classes and a unit count in its range."""
    log = compiled.logs['budget']
    assert (
        log.loc[log['asset_id'] == asset_id, 'outcome'].tolist()
        == [OUTCOME_CLAIM] * N_WORLDS
    )
    for world in range(N_WORLDS):
        occupancy, _, units, units_code = outcome(compiled, asset_id, world)
        assert occupancy in classes
        low, high = unit_range(occupancy)
        assert max(low, least) <= units <= (units if high is None else high)
        assert units_code == 'I'


def test_claim_of_several_nsi_records(compiled: CompilationResult) -> None:
    """d01's claim is the band of its two RES3A records' midpoints before the cut."""
    log = compiled.logs['unit_cut']
    assert set(log.loc[log['asset_id'] == 'd01', 'class_before']) == {'RES3B'}


def test_bare_res3(compiled: CompilationResult) -> None:
    """A bare RES3 takes a RES3 subclass, the band of its unit count if any."""
    assert {
        row
        for row in withheld(compiled, STAGE_S2_2_NSI_JOIN)
        if OCCUPANCY_KEY in row
    } == {
        (
            asset_id,
            OCCUPANCY_KEY,
            'local',
            'a bare RES3 takes the occupancy class whose band holds its unit count',
        )
        for asset_id in ('u07', 'p01')
    }
    assert {
        asset_id
        for asset_id, feature, source, reason in withheld(
            compiled, STAGE_S3_3_UNIT_BUDGET
        )
        if 'bare RES3' in reason and (feature, source) == (OCCUPANCY_KEY, 'local')
    } == {'n01', 'u08', 'u09'}
    for world in range(N_WORLDS):
        assert outcome(compiled, 'u08', world)[1] == 'I'
    # u08 holds its own story count, so it would donate its local occupancy class.
    assert 'u08' not in set(compiled.logs['imputer']['donor_id'])


def test_flagged_counts(compiled: CompilationResult) -> None:
    """A unit count flagged as a minimum is withheld, with the join's unit count."""
    rows = withheld(compiled, STAGE_S3_3_UNIT_BUDGET)
    assert {
        (asset_id, source)
        for asset_id, feature, source, reason in rows
        if feature == UNITS_KEY and 'flagged as a minimum' in reason
    } == {
        ('u05', 'local'),
        ('q01', 'local'),
        ('h03', 'local'),
        ('h03', 'nsi'),
        ('u08', 'local'),
        ('n01', 'local'),
        ('n01', 'nsi'),
        ('h05', 'local'),
        ('h05', 'nsi'),
        ('r04', 'local'),
        ('r04', 'nsi'),
        ('c03', 'local'),
        ('c03', 'nsi'),
        ('h06', 'local'),
        ('h06', 'nsi'),
        ('u14', 'local'),
        ('q04', 'local'),
        ('n05', 'local'),
        ('n05', 'nsi'),
    }
    # h06 states at least 3 units, which the RES1 of its NSI house cannot hold.
    assert {
        (asset_id, source)
        for asset_id, feature, source, reason in rows
        if feature == OCCUPANCY_KEY and 'cannot hold' in reason
    } == {('h06', 'derived')}
    assert 'h06' not in set(compiled.logs['imputer']['donor_id'])


def test_targets(compiled: CompilationResult) -> None:
    """A record of no stated use ranks first, and a nonresidential one passes on."""
    log = compiled.logs['budget']
    log = log[log['world'] == 0].set_index('asset_id')
    assert log.loc['u06', 'priority']
    assert {'h02', 'u12'} <= set(compiled.logs['budget_nonresidential']['asset_id'])
    assert set(log.index[log['outcome'] == OUTCOME_NONRESIDENTIAL]) >= {'h02', 'u12'}
    for world in range(N_WORLDS):
        for asset_id in ('h02', 'u12', 'u10', 'u13'):
            assert outcome(compiled, asset_id, world)[0] not in UNIT_COUNT_CLASSES
    # Lodging and group quarters are reached through their occupancy class.
    assert not {'u10', 'u13'} & set(log.index)


def test_nonresidential_target(compiled: CompilationResult) -> None:
    """u12, named NONRESIDENTIAL, gets a nonresidential occupancy class, no units."""
    for world in range(N_WORLDS):
        occupancy, _, units, _ = outcome(compiled, 'u12', world)
        assert occupancy_tier(occupancy) == TIER_NONRESIDENTIAL
        assert units is None


def test_nonresidential_target_skips_a_nearer_lodging_donor() -> None:
    """u12, named NONRESIDENTIAL, never draws its nearer lodging donors."""
    # c01 and c02, near u12, become group quarters; c04 and l02 stay nonresidential.
    lodging = {key: {OCCUPANCY_GROUP_KEY: 'RES5'} for key in ('c01', 'c02')}
    result = compile_records({**RECORDS, **lodging})
    log = result.logs['imputer']
    rows = log[log['asset_id'] == 'u12']
    assert not (rows['iteration'] > 0).any()
    assert not {'c01', 'c02'} & set(rows['donor_id'])
    for world in range(N_WORLDS):
        occupancy, *_ = outcome(result, 'u12', world)
        assert occupancy_tier(occupancy) == TIER_NONRESIDENTIAL


def test_nonresidential_target_without_a_nonresidential_donor() -> None:
    """With only lodging donors in reach, u12 takes no occupancy class and is excluded."""
    # Every donor near u12, named NONRESIDENTIAL, is lodging or group quarters.
    lodging = {
        key: {OCCUPANCY_GROUP_KEY: 'RES5'} for key in ('c01', 'c02', 'c04', 'l02')
    }
    result = compile_records({**RECORDS, **lodging}, n_worlds=1)
    log = result.logs['imputer']
    assert list(log.loc[log['asset_id'] == 'u12', 'outcome']) == [OUTCOME_NO_DONOR]
    occupancy, *_ = outcome(result, 'u12', 0)
    assert occupancy is None
    rows = result.report.exclusions
    assert list(rows.loc[rows['asset_id'] == 'u12', 'category']) == ['missing_input']


def test_notices(compiled: CompilationResult) -> None:
    """The notices count unread local unit counts and units beyond the census."""
    notices = compiled.report.summary()['notices']
    (lodging,) = [n for n in notices if 'lodging or group quarters' in n]
    assert lodging.startswith('2 local records')
    assert 'rooms or beds' in lodging
    (other,) = [n for n in notices if 'of a nonresidential use' in n]
    assert other.startswith('1 local record of a nonresidential use holds')
    (beyond,) = [n for n in notices if 'more than the census' in n]
    gaps = compiled.logs['budget_gaps']
    gaps = gaps[gaps['kind'] == GAP_UNITS_BEYOND_CENSUS]
    # Each number the notice gives is its largest one-world value over the worlds.
    per_world = gaps.groupby('world').agg(
        groups=('block_group', 'nunique'),
        count=('count', 'sum'),
        units=('units', 'sum'),
    )
    assert (
        f'In {per_world["groups"].max()} block groups, '
        f'{int(per_world["count"].max())} local records hold '
        f'{int(per_world["units"].max())} units'
    ) in beyond


def test_masked_points(compiled: CompilationResult) -> None:
    """An NSI record of another tier is masked, and none of its values is used."""
    masked = compiled.logs['join_masked']
    assert set(zip(masked['asset_id'], masked['local_occupancy'])) == {
        ('h02', NONRESIDENTIAL_GROUP),
        ('q02', 'RES1'),
        ('q03', 'RES3B'),
        ('q04', HOUSING_GROUP),
    }
    for world in range(N_WORLDS):
        realization = compiled.inventory.get_world_realization(world)
        for asset_id in ('h02', 'q02', 'q03', 'q04'):
            features = realization.inventory[asset_id].features
            codes = features[SOURCE_STRING_KEY]
            assert 'N' not in (codes[STORIES_CODE], codes[YEAR_CODE])
            assert NSI_GROSS_AREA_KEY not in features


def test_unit_counts_in_range(compiled: CompilationResult) -> None:
    """Each building of a residential occupancy class holds a unit count in range."""
    for world in range(N_WORLDS):
        realization = compiled.inventory.get_world_realization(world)
        for asset in realization.inventory.values():
            occupancy = asset.features.get(OCCUPANCY_KEY)
            units = asset.features.get(UNITS_KEY)
            if occupancy in UNIT_COUNT_CLASSES:
                low, high = unit_range(occupancy)
                assert low <= units <= (units if high is None else high)


@pytest.mark.parametrize(
    ('features', 'join_units', 'classes'),
    [
        ({OCCUPANCY_KEY: 'RES3', UNITS_KEY: 4, **FLAGGED}, None, RES3_CLASSES[1:]),
        ({OCCUPANCY_KEY: 'RES3', UNITS_KEY: 5, **FLAGGED}, None, RES3_CLASSES[2:]),
        ({UNITS_KEY: 9, **FLAGGED}, None, RES3_CLASSES[2:]),
        ({UNITS_KEY: 10, **FLAGGED}, None, RES3_CLASSES[3:]),
    ],
)
def test_classes_that_hold_a_minimum(
    features: dict, join_units: object, classes: tuple
) -> None:
    """A minimum admits each occupancy class whose greatest unit count reaches it."""
    claim = _read_local_record(features, None, join_units).claim
    assert claim.classes == classes


def test_own_unit_count_of_a_bare_res3() -> None:
    """A bare RES3 takes the band of its own unit count over the one NSI states."""
    reading = _read_local_record({OCCUPANCY_KEY: 'RES3', UNITS_KEY: 6}, None, 12)
    assert reading.derived == (STAGE_S2_2_COUNT_CLASS, 'RES3C')


def test_no_dwelling_without_units(compiled: CompilationResult) -> None:
    """A dwelling without a unit count takes the midpoint of its occupancy class."""
    rows = compiled.report.records
    rows = rows[rows['stage'] == STAGE_S4_1_IMPUTATION]
    # The targets whose donor is a claim, which donates no unit count.
    log = compiled.logs['budget']
    claims = set(log.loc[log['outcome'] == OUTCOME_CLAIM, 'asset_id'])
    assert len(rows)
    donors = compiled.logs['imputer']
    for row in rows.itertuples(index=False):
        occupancy, _, units, _ = outcome(compiled, row.asset_id, row.world)
        assert (row.action, row.feature) == ('derived', UNITS_KEY)
        # The midpoint, or fewer where the gross area holds fewer.
        cut = units < WHOLE_UNIT_MIDPOINTS[occupancy]
        assert cut == ('cut to the units its gross area holds' in row.reason)
        assert 'without a unit count' in row.reason
        picked = donors[
            (donors['asset_id'] == row.asset_id) & (donors['world'] == row.world)
        ]
        assert set(picked['donor_id'].dropna()) & claims
