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


"""Tests of the local records that the stacked merge carries."""

from __future__ import annotations

import math
from typing import Any

import pytest

from brails.aggregators.stacked_footprints.stacked_footprints import (
    StackedFootprintMerge,
    StackedMergeResult,
)
from brails.compilers.hazus_earthquake import hazus_eq_inventory_compiler as hc
from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    REMAINDER_EDIT,
    CompilationResult,
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    BUILDING_TYPE_KEY,
    FOOTPRINT_EDIT_KEY,
    FOOTPRINT_PROVIDER_KEY,
    GROSS_AREA_KEY,
    LOCAL_ASSET_ID_KEY,
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
    YEAR_BUILT_KEY,
)
from brails.inferers.stories_from_height_inferer.stories_from_height_inferer import (
    StoriesFromHeightInferer,
)
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    HEIGHT_KEY,
    OVERTURE_ID_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    LOCAL,
    METRIC_CRS,
    OSM,
    SEED,
    build_inputs,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

COMPILER = HazusEQInventoryCompiler(
    seismic_zone='4', seed=SEED, n_worlds=1, projected_crs=METRIC_CRS
)


def fold(
    *records: tuple[str, dict[str, Any]], head: str | None = None
) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    """
    Fold local records of one merged footprint, the first part the largest.

    Args:
        *records (tuple[str, dict[str, Any]]):
            Each part's key and its record's features, by decreasing plan area.
        head (str, optional):
            The head's key. Defaults to the first part's.

    Returns:
        tuple[dict[str, Any], list[tuple[str, str, str]]]:
            The folded record, and the action, part and feature of each row.
    """
    rows: list[tuple] = []
    folded = hc._fold_local_records(
        'm01',
        [(key, f'id-{key}', features) for key, features in records],
        records[0][0] if head is None else head,
        rows,
    )
    return folded, [
        (action, key, feature) for action, _, key, _, feature, *_ in rows
    ]


def use(
    occupancy: str | None = None,
    units: int | None = None,
    group: str | None = None,
    **others: object,
) -> dict[str, Any]:
    """
    Return a local record's features.

    Args:
        occupancy (str, optional):
            Its occupancy class.
        units (int, optional):
            Its unit count.
        group (str, optional):
            Its occupancy group.
        **others:
            Further features.

    Returns:
        dict[str, Any]:
            The features given, without those left as ``None``.
    """
    features = {
        OCCUPANCY_KEY: occupancy,
        UNITS_KEY: units,
        OCCUPANCY_GROUP_KEY: group,
        **others,
    }
    return {key: value for key, value in features.items() if value is not None}


class TestFold:
    """The folded record of a merged footprint's local records."""

    def test_two_housing_classes_with_counts(self) -> None:
        """A RES1 head and a RES3A tower sum units and keep no occupancy class."""
        folded, rows = fold(
            ('a', use('RES1', 1, **{YEAR_BUILT_KEY: 1990, STORIES_KEY: 2})),
            ('b', use('RES3A', 2, **{STORIES_KEY: 5, BUILDING_TYPE_KEY: 'W'})),
        )
        assert folded == {
            UNITS_KEY: 3,
            STORIES_KEY: 5,
            YEAR_BUILT_KEY: 1990,
            BUILDING_TYPE_KEY: 'W',
        }
        assert sorted(rows) == [
            ('set_aside', 'a', STORIES_KEY),
            ('set_aside', 'a', OCCUPANCY_KEY),
            ('set_aside', 'b', OCCUPANCY_KEY),
        ]

    @pytest.mark.parametrize(
        ('lower', 'upper', 'kept', 'aside'),
        [
            # A nonresidential head under apartments: the head's group goes.
            (
                use(group='NONRESIDENTIAL'),
                use('RES3A', 2),
                use('RES3A', 2),
                [OCCUPANCY_GROUP_KEY],
            ),
            # A hotel podium under apartments: the hotel's rooms go.
            (use('RES4', 120), use('RES3C', 8), use('RES3C', 8), [OCCUPANCY_KEY]),
            (use('COM1'), use('RES6', 30), use('RES6', 30), [OCCUPANCY_KEY]),
        ],
    )
    def test_lower_tier(
        self,
        lower: dict[str, Any],
        upper: dict[str, Any],
        kept: dict[str, Any],
        aside: list[str],
    ) -> None:
        """The records of a lower tier lose their use values and keep the rest."""
        folded, rows = fold(
            ('head', {**lower, YEAR_BUILT_KEY: 1960, BUILDING_TYPE_KEY: 'C'}),
            ('tower', upper),
        )
        assert folded == {**kept, YEAR_BUILT_KEY: 1960, BUILDING_TYPE_KEY: 'C'}
        expected = [*aside, UNITS_KEY] if UNITS_KEY in lower else aside
        assert sorted(rows) == sorted(('lower_tier', 'head', f) for f in expected)

    @pytest.mark.parametrize(
        ('first', 'second', 'kept', 'aside'),
        [
            (
                use('RES4', 40),
                use('RES6', 30),
                use('RES4', 70),
                [('b', OCCUPANCY_KEY)],
            ),
            (use('COM1'), use('EDU1'), use('COM1'), [('b', OCCUPANCY_KEY)]),
            (use('RES1', 1), use('RES1'), use('RES1'), [('a', UNITS_KEY)]),
            (use('RES1', 1), use('RES3'), use('RES1', 1), [('b', OCCUPANCY_KEY)]),
            (
                use('RES3'),
                use('RES1', 1),
                use('RES3'),
                [('b', OCCUPANCY_KEY), ('b', UNITS_KEY)],
            ),
            (
                use(group='RES5', units=10),
                use(group='RES6', units=20),
                use(group='RES5', units=30),
                [('b', OCCUPANCY_GROUP_KEY)],
            ),
            (
                use(group='RES5'),
                use(group='RES6'),
                use(group='RES5'),
                [('b', OCCUPANCY_GROUP_KEY)],
            ),
            (
                use(group='NONRESIDENTIAL'),
                use('COM1'),
                use('COM1'),
                [('a', OCCUPANCY_GROUP_KEY)],
            ),
        ],
    )
    def test_one_tier(
        self,
        first: dict[str, Any],
        second: dict[str, Any],
        kept: dict[str, Any],
        aside: list[tuple[str, str]],
    ) -> None:
        """Within one tier, a shared value or the lead's is kept."""
        folded, rows = fold(('a', first), ('b', second))
        assert folded == kept
        assert sorted(rows) == sorted(('set_aside', *row) for row in aside)

    @pytest.mark.parametrize(
        ('first', 'second', 'kept'),
        [
            (use('RES1', 1), use('RES1', 1), {UNITS_KEY: 2}),
            (use('RES2', 1), use('RES2', 1), {UNITS_KEY: 2}),
            (use('RES2'), use(units=5), {UNITS_KEY: 6}),
            (
                use('RES1', 1),
                use(group='HOUSING', units=2),
                {UNITS_KEY: 3, OCCUPANCY_GROUP_KEY: 'HOUSING'},
            ),
            (
                use('RES3B', 3, **{UNITS_IS_MINIMUM_KEY: True}),
                use('RES3B', 4),
                {UNITS_KEY: 7, UNITS_IS_MINIMUM_KEY: True},
            ),
        ],
    )
    def test_sum_outside_the_class(
        self, first: dict[str, Any], second: dict[str, Any], kept: dict[str, Any]
    ) -> None:
        """A shared occupancy class gives way to a sum outside its range."""
        folded, rows = fold(('a', first), ('b', second))
        assert folded == kept
        assert {action for action, _, _ in rows} == {'class_from_count'}
        assert {feature for _, _, feature in rows} == {OCCUPANCY_KEY}

    def test_flagged_sum_inside_the_class(self) -> None:
        """A shared occupancy class stays where a flagged sum is within its range."""
        folded, rows = fold(
            ('a', use('RES3C', 3, **{UNITS_IS_MINIMUM_KEY: True})),
            ('b', use('RES3C', 5, **{UNITS_IS_MINIMUM_KEY: False})),
        )
        assert folded == use('RES3C', 8, **{UNITS_IS_MINIMUM_KEY: True})
        assert rows == []

    def test_records_without_use(self) -> None:
        """Members without a use keep the head's, with the largest story count."""
        folded, rows = fold(
            ('head', use('RES3D', 12, **{STORIES_KEY: 3, YEAR_BUILT_KEY: 1970})),
            ('t1', {STORIES_KEY: 9}),
            ('t2', {STORIES_KEY: 6}),
        )
        assert folded == use('RES3D', 12, **{STORIES_KEY: 9, YEAR_BUILT_KEY: 1970})
        assert sorted(rows) == [
            ('set_aside', 'head', STORIES_KEY),
            ('set_aside', 't2', STORIES_KEY),
        ]

    def test_story_count_of_a_member(self) -> None:
        """A head without a story count takes a member's."""
        folded, rows = fold(('head', use('RES4', 120)), ('tower', {STORIES_KEY: 5}))
        assert folded == use('RES4', 120, **{STORIES_KEY: 5})
        assert rows == []

    def test_head_not_the_largest(self) -> None:
        """The head's values are kept, also where another part is larger."""
        folded, _ = fold(
            ('big', use('RES1', 1, **{YEAR_BUILT_KEY: 1950})),
            ('small', use('RES3', **{YEAR_BUILT_KEY: 2001})),
            head='small',
        )
        assert folded == use('RES3', **{YEAR_BUILT_KEY: 2001})

    def test_statuses(self) -> None:
        """A status comes with its value, and a sum takes the shared status."""
        folded, rows = fold(
            (
                'a',
                use(
                    group='HOUSING',
                    units=2,
                    NumberOfUnitsStatus='observed',
                    YearBuilt=1950,
                    YearBuiltStatus='observed',
                ),
            ),
            (
                'b',
                use(
                    group='HOUSING',
                    units=2,
                    NumberOfUnitsStatus='imputed',
                    YearBuilt=1980,
                    YearBuiltStatus='imputed',
                ),
            ),
        )
        assert folded == use(
            group='HOUSING',
            units=4,
            NumberOfUnitsStatus='derived',
            YearBuilt=1950,
            YearBuiltStatus='observed',
        )
        assert sorted(rows) == [
            ('set_aside', 'b', YEAR_BUILT_KEY),
            ('set_aside', 'b', 'YearBuiltStatus'),
        ]


def overture(inputs: CompilerInputs) -> CompilerInputs:
    """
    Make every footprint of the study area an Overture footprint.

    Args:
        inputs (CompilerInputs):
            The study area, which is changed.

    Returns:
        CompilerInputs:
            The same study area.
    """
    for asset_id, asset in inputs.footprints.inventory.items():
        asset.features.update(
            {FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER, OVERTURE_ID_KEY: asset_id}
        )
    return inputs


def add_footprint(
    inputs: CompilerInputs, asset_id: str, ring: list[list[float]], height: float
) -> None:
    """
    Add an Overture footprint with a height to the study area.

    Args:
        inputs (CompilerInputs):
            The study area, which is changed.
        asset_id (str):
            The footprint's key and Overture id.
        ring (list[list[float]]):
            Its outline.
        height (float):
            Its height in feet.
    """
    features = {
        'type': 'building',
        FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER,
        OVERTURE_ID_KEY: asset_id,
        HEIGHT_KEY: height,
        SOURCES_KEY: OSM,
    }
    inputs.footprints.add_asset(asset_id, Asset(asset_id, ring, features))


def compile_merged(inputs: CompilerInputs) -> CompilationResult:
    """
    Compile a study area in one world with the stacked merge.

    Args:
        inputs (CompilerInputs):
            The study area.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    return HazusEQInventoryCompiler(
        seismic_zone='4',
        seed=SEED,
        n_worlds=1,
        projected_crs=METRIC_CRS,
        merge_stacked=True,
    ).compile(inputs)


def by_polygon(records: dict[str, tuple[list, dict[str, Any]]]) -> CompilerInputs:
    """
    Return the study area of Overture footprints with a local inventory by polygon.

    Args:
        records (dict[str, tuple[list, dict[str, Any]]]):
            The polygon and the features of each record, by its id.

    Returns:
        CompilerInputs:
            The study area's data with that local inventory.
    """
    local = AssetInventory()
    for asset_id, (coordinates, features) in records.items():
        local.add_asset(asset_id, Asset(asset_id, coordinates, dict(features)))
    return overture(build_inputs())._replace(local=local, local_polygons=True)


# Two towers on the podium p01, as Overture footprints, and the local records of the
# podium, the first tower and c02 by their outlines, with ids that are not geohashes.
X, Y, SIDE, HEIGHT = FOOTPRINTS['p01'][:4]
TOWERS = {
    't01': (square(X + 2, Y + 2, 9), HEIGHT + 68.0),
    't02': (square(X + 13, Y + 13, 9), HEIGHT + 100.0),
}
PODIUM = {
    'podium-1': (
        square(X, Y, SIDE),
        use('RES1', 1, **{STORIES_KEY: 2, YEAR_BUILT_KEY: 1990}),
    ),
    'tower-1': (TOWERS['t01'][0], use('RES3A', 2, **{STORIES_KEY: 5})),
    'school-1': (square(*FOOTPRINTS['c02'][:3]), use('EDU1')),
}


@pytest.fixture(scope='module')
def podium() -> CompilationResult:
    """
    Compile the podium and its towers with their local records.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    inputs = by_polygon(PODIUM)
    add_footprint(inputs, 't01', *TOWERS['t01'])
    return compile_merged(inputs)


class TestCompileWithLocal:
    """A compilation with the stacked merge and a local inventory."""

    def test_records_fold_into_the_merged_footprint(
        self, podium: CompilationResult
    ) -> None:
        """The podium's and the tower's records become one, read by units."""
        records = podium.logs['local_records'].set_index('local_id')
        merged = records.loc['podium-1', 'asset_id']
        assert records.loc['tower-1', 'asset_id'] == merged
        assert list(records.loc[['podium-1', 'tower-1'], 'joined_asset_id']) == [
            'podium-1',
            'tower-1',
        ]
        assert records.loc['school-1', 'asset_id'] == 'school-1'
        local = podium.freeze.read('s1.2_local').inventory
        assert set(local) == {merged, 'school-1'}
        assert local[merged].features == {
            UNITS_KEY: 3,
            STORIES_KEY: 5,
            YEAR_BUILT_KEY: 1990,
        }
        spine = podium.freeze.read('s1.2_footprints').inventory
        assert spine[merged].features[LOCAL_ASSET_ID_KEY] == 'podium-1;tower-1'
        count_class = podium.freeze.read('s2.2_count_class').inventory
        assert count_class[merged].features[OCCUPANCY_KEY] == 'RES3B'
        output = podium.inventory.get_world_realization(0).inventory[merged]
        assert output.features[UNITS_KEY] == 3
        assert output.features[STORIES_KEY] == 5

    def test_fold_log_and_notice(self, podium: CompilationResult) -> None:
        """The log names each value set aside, and a notice counts them."""
        fold = podium.logs['stacked_local_fold']
        assert list(fold.columns) == list(hc._FOLD_COLUMNS)
        merged = podium.logs['local_records'].set_index('local_id').loc['podium-1']
        assert set(fold['asset_id']) == {merged['asset_id']}
        assert set(fold['action']) == {'set_aside'}
        assert sorted(zip(fold['local_id'], fold['feature'], fold['kept'])) == [
            ('podium-1', STORIES_KEY, '5'),
            ('podium-1', OCCUPANCY_KEY, None),
            ('tower-1', OCCUPANCY_KEY, None),
        ]
        (notice,) = [
            n
            for n in podium.report.summary()['notices']
            if 'stacked_local_fold' in n
        ]
        for words in ('2 local record(s)', '3 local value(s) not kept'):
            assert words in notice
        assert 'of them' not in notice

    def test_story_count_of_a_part_from_its_record(
        self, podium: CompilationResult
    ) -> None:
        """A part's floor count is the local story count its record states."""
        merged = podium.logs['local_records'].set_index('local_id').loc['podium-1']
        floors = podium.logs['stacked_floors']
        rows = floors[floors['asset_id'] == merged['asset_id']]
        assert list(rows['floors'])[:2] == [2, 5]

    def test_part_above_the_local_story_count(self) -> None:
        """A part above the local story count is capped at it."""
        inputs = by_polygon({'tower-1': (TOWERS['t01'][0], {STORIES_KEY: 5})})
        for asset_id, (ring, height) in TOWERS.items():
            add_footprint(inputs, asset_id, ring, height)
        result = compile_merged(inputs)
        fold = result.logs['stacked_local_fold']
        (capped,) = fold.itertuples(index=False)
        stories = StoriesFromHeightInferer(length_unit='ft').stories_of(
            inputs.footprints.inventory['t02'].features
        )
        assert stories > 5
        assert (capped.action, capped.input_asset_id, capped.local_id) == (
            'capped',
            't02',
            None,
        )
        assert (capped.value, capped.kept) == (str(stories), '5')
        merged = result.logs['local_records']['asset_id'].iloc[0]
        floors = result.logs['stacked_floors']
        assert max(floors.loc[floors['asset_id'] == merged, 'floors']) == stories
        output = result.inventory.get_world_realization(0).inventory[merged]
        assert output.features[STORIES_KEY] == 5
        # s6.2 counts four floors over the outline, the fifth over the towers and
        # none above the local story count.
        whole, towers, _ = floors.loc[floors['asset_id'] == merged, 'area_sqft']
        areas = result.freeze.read(hc.STAGE_S6_2_GROSS_AREA).get_world_realization(0)
        area = areas.inventory[merged].features[GROSS_AREA_KEY]
        assert math.isclose(area, 4 * whole + towers)

    def test_records_of_two_tiers(self) -> None:
        """A nonresidential head under apartments loses its occupancy group."""
        inputs = by_polygon(
            {
                'podium-1': (
                    square(X, Y, SIDE),
                    use(group='NONRESIDENTIAL', **{BUILDING_TYPE_KEY: 'C'}),
                ),
                'tower-1': (TOWERS['t01'][0], use('RES3A', 2)),
            }
        )
        add_footprint(inputs, 't01', *TOWERS['t01'])
        result = compile_merged(inputs)
        fold = result.logs['stacked_local_fold']
        assert list(zip(fold['action'], fold['feature'])) == [
            ('lower_tier', OCCUPANCY_GROUP_KEY)
        ]
        merged = fold['asset_id'].iloc[0]
        local = result.freeze.read('s1.2_local').inventory[merged].features
        assert local == use('RES3A', 2, **{BUILDING_TYPE_KEY: 'C'})
        assert result.freeze.read('s1.2_footprints').inventory.keys() >= {merged}
        (notice,) = [
            n
            for n in result.report.summary()['notices']
            if 'stacked_local_fold' in n
        ]
        assert '1 of them' in notice
        assert 'ranks below' in notice

    def test_polygons_that_pass_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cut pieces, a remainder and a polygon with its own height pass through."""
        real = StackedFootprintMerge.merge
        calls = []

        def spied(
            self: StackedFootprintMerge, *args: object, **kwargs: object
        ) -> StackedMergeResult:
            calls.append(kwargs)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(StackedFootprintMerge, 'merge', spied)
        piece = {
            FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER,
            OVERTURE_ID_KEY: 'p01',
            FOOTPRINT_EDIT_KEY: 'cut_by_parcel',
        }
        x, y, side = FOOTPRINTS['h01'][:3]
        inputs = by_polygon(
            {
                'piece-1': (square(X, Y, 12.5), piece),
                'piece-2': (square(X + 12.5, Y + 12.5, 12.5), piece),
                'lidar-1': (
                    square(x, y, side),
                    {HEIGHT_KEY: 4.0, 'height_source': 'sbfo_1.1_roof_mean'},
                ),
            }
        )
        result = compile_merged(inputs)
        spine = result.freeze.read('s1.2_footprints').inventory
        remainders = {
            a
            for a, asset in spine.items()
            if asset.features.get(FOOTPRINT_EDIT_KEY) == REMAINDER_EDIT
        }
        assert remainders
        ((options),) = calls
        assert options['keep_keys'] is True
        assert set(options['pass_through']) == {
            'piece-1',
            'piece-2',
            'lidar-1',
            *remainders,
        }
        assert {'piece-1', 'piece-2', 'lidar-1'} <= set(spine)
        assert spine['piece-1'].features[FOOTPRINT_EDIT_KEY] == 'cut_by_parcel'

    def test_merge_refuses_another_footprint(self) -> None:
        """A footprint neither Overture's nor local is refused by the merge."""
        inputs = by_polygon({})
        inputs.footprints.inventory['h01'].features[FOOTPRINT_PROVIDER_KEY] = 'osm'
        with pytest.raises(ValueError, match='not an Overture footprint'):
            compile_merged(inputs)

    def test_folded_record_without_footprint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A folded record whose merged footprint is missing stops the run."""
        real = StackedFootprintMerge.merge

        def losing(
            self: StackedFootprintMerge, *args: object, **kwargs: object
        ) -> StackedMergeResult:
            result = real(self, *args, **kwargs)
            result.inventory.inventory.pop('school-1')
            return result

        monkeypatch.setattr(StackedFootprintMerge, 'merge', losing)
        with pytest.raises(RuntimeError, match='without a footprint: school-1'):
            compile_merged(by_polygon(PODIUM))


class TestCompileById:
    """A compilation with the stacked merge and a local inventory read by id."""

    def test_records_keep_their_keys_and_follow_a_copy(self) -> None:
        """Records outside a stack keep their keys; one on a dropped copy moves."""
        inputs = overture(build_inputs())
        # c01b is a second drawing of c01, which the merge drops.
        add_footprint(inputs, 'c01b', square(50.5, 100, 20), FOOTPRINTS['c01'][3])
        inputs.local.add_asset(
            'c01b',
            Asset('c01b', square(50.5, 100, 20), {YEAR_BUILT_KEY: 1971}),
        )
        result = compile_merged(inputs)
        records = result.logs['local_records'].set_index('local_id')
        assert records.loc['c01b', 'asset_id'] == 'c01'
        assert (records.drop('c01b')['asset_id'] == records.drop('c01b').index).all()
        local = result.freeze.read('s1.2_local').inventory
        assert set(local) == set(LOCAL)
        assert local['c01'].features == {**LOCAL['c01'], YEAR_BUILT_KEY: 1971}
        assert LOCAL_ASSET_ID_KEY not in (
            result.freeze.read('s1.2_footprints').inventory['c01'].features
        )
        assert result.logs['stacked_local_fold'].empty
