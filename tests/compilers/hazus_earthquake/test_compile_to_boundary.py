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


"""Tests of the Hazus earthquake inventory compiler around a boundary."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest import mock

import pandas as pd
import pytest
import shapely
from shapely.geometry import shape

from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilationResult,
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    BUILDING_TYPE_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    STRUCTURE_TYPE_KEY,
    YEAR_BUILT_KEY,
)
from brails.inferers.acs_unit_budget.acs_unit_budget import (
    GAP_BIN_WITHOUT_BUILDING,
    GAP_COLUMNS,
    GAP_MOBILE_HOME_SHORTFALL,
    GAP_UNITS_CLIPPED,
    GAP_UNITS_OVER_CAPACITY,
    ACSUnitBudget,
)
from brails.inferers.hazus_inferer_earthquake.hazus_rulesets import (
    get_hazus_occ_type_mapping,
)
from brails.inferers.hazus_inferer_earthquake.hazus_table_completion import (
    get_completed_weights,
    get_fill_routes,
)
from brails.types.asset_inventory import AssetInventory
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    BG_EAST,
    BG_FAR,
    BG_WEST,
    FOOTPRINTS,
    METRIC_CRS,
    SEED,
    build_inputs,
    in_state,
    lonlat,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# A place inside the western block group, in meters east and north of the fixture
# origin, and the width of the area compiled around it.
PLACE = ((-40, -40), (190, -40), (190, 240), (-40, 240))
BUFFER_M = 2000.0

# The keys of the summary and of its settings after a compilation without a boundary,
# in order.
SUMMARY_KEYS = [
    'seed',
    'settings',
    'worlds',
    'manifest_stages',
    'timings',
    'actions',
    'exclusions',
    'assets_excluded',
    'notices',
    'coverage',
    'schema_check',
    'story_counts',
    'local',
    'unit_maximum',
]
SETTINGS_KEYS = [
    'study_area',
    'footprint_release',
    'height_unit',
    'n_worlds',
    'worlds',
    'state',
    'seismic_zone',
    'design_level_method',
    'join_cap_m',
    'projected_crs',
    'imputer_options',
    'budget_options',
    'sampler_options',
    'merge_stacked',
    'min_unit_area_sqft',
    'local_overlap_share',
]


pytestmark = pytest.mark.usefixtures('no_network')


def place_polygon(corners: tuple[tuple[float, float], ...]) -> shapely.Polygon:
    """
    Return a polygon of the fixture area in longitude and latitude.

    Args:
        corners (tuple[tuple[float, float], ...]):
            The corners in meters east and north of the fixture origin.

    Returns:
        shapely.Polygon:
            The polygon in EPSG:4326.
    """
    return shapely.Polygon([lonlat(x, y) for x, y in corners])


@pytest.fixture(scope='module')
def study_area() -> CompilerInputs:
    """
    Return the study area with every input given, which no test may change.

    Returns:
        CompilerInputs:
            The study area's data.
    """
    return build_inputs()


@pytest.fixture(scope='module')
def around_place(study_area: CompilerInputs) -> CompilerInputs:
    """
    Return the study area cut to the place widened by the donor cap, with the place.

    Args:
        study_area (CompilerInputs):
            The study area's data, from the ``study_area`` fixture.

    Returns:
        CompilerInputs:
            The footprints within 2,000 m of the place, every footprint but the one 3
            km away, with the other inputs as given and the place as boundary.
    """
    footprints = AssetInventory()
    footprints.inventory = {
        asset_id: asset
        for asset_id, asset in study_area.footprints.inventory.items()
        if FOOTPRINTS[asset_id][0] < PLACE[1][0] + BUFFER_M
    }
    return study_area._replace(
        footprints=footprints,
        boundary=place_polygon(PLACE),
        buffer_m=BUFFER_M,
        boundary_record={'provider': 'polygon'},
    )


def compile_with(inputs: CompilerInputs) -> CompilationResult:
    """
    Compile three worlds of the inputs at the fixture seed and CRS.

    Args:
        inputs (CompilerInputs):
            The study area's data.

    Returns:
        CompilationResult:
            The result of the compilation.
    """
    compiler = HazusEQInventoryCompiler(
        seismic_zone='4', seed=SEED, n_worlds=3, projected_crs=METRIC_CRS
    )
    return compiler.compile(inputs)


@pytest.fixture(scope='module')
def whole(study_area: CompilerInputs) -> CompilationResult:
    """
    Return the compilation of the study area without a boundary.

    Args:
        study_area (CompilerInputs):
            The study area's data, from the ``study_area`` fixture.

    Returns:
        CompilationResult:
            The result, which no test may change.
    """
    return compile_with(study_area)


@pytest.fixture(scope='module')
def place(around_place: CompilerInputs) -> CompilationResult:
    """
    Return the compilation of the area around the place, with the place as boundary.

    Args:
        around_place (CompilerInputs):
            The area's data, from the ``around_place`` fixture.

    Returns:
        CompilationResult:
            The result, which no test may change.
    """
    return compile_with(around_place)


def read_files(stem: Path) -> dict[str, object]:
    """
    Read the files a write saved under a stem, the GeoJSON without its date.

    Args:
        stem (Path):
            The path of the GeoJSON without its suffix.

    Returns:
        dict[str, object]:
            The GeoJSON's features, the summary, and the exclusion rows.
    """
    geojson = json.loads(stem.with_suffix('.geojson').read_text(encoding='utf-8'))
    return {
        'features': geojson['features'],
        'summary': json.loads(
            stem.with_name(f'{stem.name}_report_summary.json').read_text(
                encoding='utf-8'
            )
        ),
        'exclusions': pd.read_parquet(
            stem.with_name(f'{stem.name}_report_exclusions.parquet')
        ),
    }


class TestInside:
    """The result and the written files hold the buildings inside the boundary."""

    def test_inside_values_as_compiled_without_cut(
        self, whole: CompilationResult, place: CompilationResult
    ) -> None:
        """Compiled over the place widened by the cap, the place keeps its values."""
        inside = place.inventory.inventory
        assert inside
        for asset_id, asset in inside.items():
            assert asset.features == whole.inventory.inventory[asset_id].features
        for frame in ('records', 'exclusions'):
            expected, got = (
                getattr(result.report, frame) for result in (whole, place)
            )
            pd.testing.assert_frame_equal(
                got[got['asset_id'].isin(inside)].reset_index(drop=True),
                expected[expected['asset_id'].isin(inside)].reset_index(drop=True),
            )

    def test_result_holds_inside_and_area(self, place: CompilationResult) -> None:
        """The result holds the area and, as its inventory, the buildings inside."""
        area = place.area_inventory.inventory
        assert set(place.inventory.inventory) == set(area) & place.boundary_assets
        assert set(area) - place.boundary_assets
        assert all(
            place.inventory.inventory[a] is area[a]
            for a in place.inventory.inventory
        )
        assert place.inventory.n_pw == place.area_inventory.n_pw == 3
        assert place.boundary_assets == {
            a for a, (x, y, *_) in FOOTPRINTS.items() if x < PLACE[1][0] and y < 240
        }
        summary = place.report.summary()
        assert shape(summary['settings']['boundary']).equals(place_polygon(PLACE))
        assert summary['settings']['buffer_m'] == BUFFER_M
        assert summary['settings']['boundary_record'] == {'provider': 'polygon'}
        spine = len(place.freeze.read('s1.2_footprints').inventory)
        inside = len(place.boundary_assets)
        assert summary['boundary'] == {
            'footprints': spine,
            'inside': inside,
            'outside': spine - inside,
        }
        # l02 and u08, which fail the schema in every world, lie outside.
        refused = summary['schema_check']['excluded_by_world']
        assert refused == {0: 0, 1: 0, 2: 0}
        outside = place.report.summary(keep_outside=True)['schema_check']
        assert outside['excluded_by_world'] == {0: 2, 1: 2, 2: 2}
        exclusions = place.report.exclusions
        inside_rows = exclusions['asset_id'].isin(place.boundary_assets)
        assert not inside_rows.all()
        assert summary['exclusions']['total'] == inside_rows.sum()
        assert place.report.summary(keep_outside=True)['exclusions']['total'] == len(
            exclusions
        )

    def test_write_saves_inside(
        self, place: CompilationResult, tmp_path: Path
    ) -> None:
        """A write saves the buildings inside and their rows, keep_outside all."""
        place.write(tmp_path / 'place.geojson')
        place.write(tmp_path / 'area.geojson', keep_outside=True)
        written = read_files(tmp_path / 'place')
        area = read_files(tmp_path / 'area')

        assert written['features'] == [
            feature
            for feature in area['features']
            if feature['id'] in place.boundary_assets
        ]
        assert len(written['features']) < len(area['features'])
        pd.testing.assert_frame_equal(
            written['exclusions'],
            area['exclusions'][
                area['exclusions']['asset_id'].isin(place.boundary_assets)
            ].reset_index(drop=True),
        )
        assert not area['exclusions']['asset_id'].isin(place.boundary_assets).all()
        for files, keep_outside in ((written, False), (area, True)):
            assert files['summary'] == json.loads(
                json.dumps(
                    place.report.summary(keep_outside=keep_outside), default=str
                )
            )

    def test_missing_default_outside_does_not_block_write(
        self,
        around_place: CompilerInputs,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A default missing around the boundary refuses only the area's file."""
        assemble = HazusEQInventoryCompiler._assemble_output

        def assemble_lacking(
            compiler: HazusEQInventoryCompiler, world: int, *args: object
        ) -> list[tuple]:
            return [
                *assemble(compiler, world, *args),
                ('r01', world, YEAR_BUILT_KEY),
            ]

        monkeypatch.setattr(
            HazusEQInventoryCompiler, '_assemble_output', assemble_lacking
        )
        lacking = compile_with(around_place)
        assert 'r01' not in lacking.boundary_assets

        assert (
            '3 default value(s) that apply to compiled buildings are missing, 0 of '
            'them of buildings inside the boundary; the log missing_defaults names '
            'them, and write refuses a file that holds them.'
        ) in lacking.report.summary()['notices']
        lacking.write(tmp_path / 'place.geojson')
        assert (tmp_path / 'place.geojson').is_file()
        with pytest.raises(RuntimeError, match='lack 3 default value'):
            lacking.write(tmp_path / 'area.geojson', keep_outside=True)
        assert not (tmp_path / 'area.geojson').exists()


class TestRefusalsAndNotices:
    """A boundary that holds no footprint is refused, and a narrow area noted."""

    def test_no_footprint_inside_refused_before_s2_2(
        self, around_place: CompilerInputs
    ) -> None:
        """A boundary without a footprint inside stops the run right after s1.2."""
        empty = around_place._replace(
            boundary=place_polygon(((1000, 0), (1100, 0), (1100, 100), (1000, 100)))
        )
        with (
            mock.patch.object(
                HazusEQInventoryCompiler, '_join_nsi_to_footprints'
            ) as join,
            pytest.raises(ValueError, match='None of the 50 footprints lies inside'),
        ):
            compile_with(empty)
        join.assert_not_called()

    def test_invalid_boundary_repaired(
        self, around_place: CompilerInputs, place: CompilationResult
    ) -> None:
        """An invalid boundary keeps inside the buildings of its repair."""
        # A hole outside the shell, which the repair turns into a second polygon.
        hole = ((210, 90), (360, 90), (360, 160), (210, 160))
        invalid = shapely.Polygon(
            place_polygon(PLACE).exterior.coords,
            [place_polygon(hole).exterior.coords],
        )
        assert not invalid.is_valid
        repaired = compile_with(around_place._replace(boundary=invalid))

        in_hole = {
            a
            for a, (x, y, side, *_) in FOOTPRINTS.items()
            if 210 < x + side / 2 < 360 and 90 < y + side / 2 < 160
        }
        assert in_hole
        assert repaired.boundary_assets == place.boundary_assets | in_hole

    def test_boundary_not_a_polygon_refused(
        self, around_place: CompilerInputs
    ) -> None:
        """A boundary that is not a polygon is refused."""
        with pytest.raises(TypeError, match='Polygon or MultiPolygon, not Point'):
            compile_with(around_place._replace(boundary=shapely.Point(lonlat(0, 0))))

    @pytest.mark.parametrize(
        ('buffer_m', 'width'), [(None, 'of unknown width'), (100.0, '100 m wide')]
    )
    def test_narrow_area_noted(
        self,
        around_place: CompilerInputs,
        place: CompilationResult,
        buffer_m: float | None,
        width: str,
    ) -> None:
        """An area narrower than the donor cap, or of unknown width, is noted."""
        notice = (
            f'The area around the boundary is {width}, and the donor cap is 2000 m'
        )
        result = compile_with(around_place._replace(buffer_m=buffer_m))
        assert any(n.startswith(notice) for n in result.report.summary()['notices'])
        assert not any(
            n.startswith('The area around')
            for n in place.report.summary()['notices']
        )


def test_without_boundary_writes_as_with_keep_outside(
    whole: CompilationResult, tmp_path: Path
) -> None:
    """Without a boundary, summary keys stay and keep_outside changes no file."""
    assert whole.area_inventory is whole.inventory
    assert whole.boundary_assets is None
    summary = whole.report.summary()
    assert list(summary) == SUMMARY_KEYS
    assert list(summary['settings']) == SETTINGS_KEYS
    whole.write(tmp_path / 'default.geojson')
    whole.write(tmp_path / 'outside.geojson', keep_outside=True)
    for suffix in ('.geojson', '_report_summary.json', '_manifest.json'):
        default, outside = (
            [
                line
                for line in (tmp_path / f'{name}{suffix}')
                .read_text('utf-8')
                .split('\n')
                if '"generated"' not in line
            ]
            for name in ('default', 'outside')
        )
        assert default == outside
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / 'default_report_exclusions.parquet'),
        pd.read_parquet(tmp_path / 'outside_report_exclusions.parquet'),
    )


@pytest.mark.parametrize('zone', ['0', '1', '2A', '2B', '3', '4', '9'])
@pytest.mark.parametrize('state', [None, 'California', 'Oregon', 'Texas'])
def test_state_and_zone_accepted_where_their_table_holds_them(
    study_area: CompilerInputs, state: str | None, zone: str
) -> None:
    """A state and zone are accepted where their design level table holds them."""
    # California's design level table holds zones 3 and 4, that of other states zones
    # 0 to 4. A compiler without a state takes California from the block groups.
    accepted = {
        None: {'3', '4'},
        'California': {'3', '4'},
        'Oregon': {'0', '1', '2A', '2B', '3', '4'},
        'Texas': {'0', '1', '2A', '2B', '3', '4'},
    }[state]
    arguments = {} if state is None else {'state': state}
    code = {'Oregon': '41', 'Texas': '48'}.get(state)
    area = study_area if code is None else in_state(study_area, code)
    if zone not in accepted:
        with pytest.raises(ValueError, match='zone'):
            HazusEQInventoryCompiler(
                seed=SEED, n_worlds=1, seismic_zone=zone, **arguments
            ).compile(area)
        return
    result = HazusEQInventoryCompiler(
        seed=SEED,
        n_worlds=1,
        projected_crs=METRIC_CRS,
        seismic_zone=zone,
        **arguments,
    ).compile(area)
    settings = result.report.summary()['settings']
    assert (settings['state'], settings['seismic_zone']) == (
        state or 'California',
        zone,
    )


# A study area of each region outside the West Coast and the zone it is compiled at.
OUTSIDE_THE_WEST = [
    ('05', 'Arkansas', '3', 'Mid-West'),
    ('25', 'Massachusetts', '2A', 'East Coast'),
]


def _outside_the_west(code: str) -> CompilerInputs:
    """
    Return the study area moved to a state outside the West Coast, with changes.

    The NSI point of ``c05`` gives a one-story wood COM10, whose low-rise cell gives
    wood weight only in the within-type splits of the Mid-West and East Coast. The
    NSI point of ``h01`` and the local record of ``h04`` give a steel RES1.

    Args:
        code (str):
            The two-digit code of the state.

    Returns:
        CompilerInputs:
            The changed study area.
    """
    inputs = build_inputs()
    inputs.nsi_points.inventory[28].features.update(
        {OCCUPANCY_KEY: 'COM10', BUILDING_TYPE_KEY: 'W', STORIES_KEY: 1}
    )
    inputs.nsi_points.inventory[1].features[BUILDING_TYPE_KEY] = 'S'
    inputs.local.inventory['h04'].features[BUILDING_TYPE_KEY] = 'S'
    return in_state(inputs, code)


@pytest.mark.parametrize(('code', 'state', 'zone', 'region'), OUTSIDE_THE_WEST)
def test_study_area_outside_the_west_coast_draws_from_its_region(
    code: str, state: str, zone: str, region: str
) -> None:
    """A wood COM10 draws W2, and a five-story school draws from the filled cell."""
    result = HazusEQInventoryCompiler(
        seed=SEED,
        n_worlds=2,
        projected_crs=METRIC_CRS,
        seismic_zone=zone,
    ).compile(_outside_the_west(code))
    settings = result.report.summary()['settings']
    assert (settings['state'], settings['seismic_zone']) == (state, zone)
    inventory = result.inventory.inventory
    # The West Coast gives a wood COM10 no structure type, so NSI's W would be
    # withheld and the building would draw a type of another building type.
    assert inventory['c05'].features[STRUCTURE_TYPE_KEY] == 'W2'
    assert ('EDU1', 'mid_rise', '') in get_fill_routes(region)
    types = get_hazus_occ_type_mapping()[0][region]['mid_rise']
    row = get_completed_weights(region)['EDU1']['mid_rise']
    drawn = inventory['c02'].features[STRUCTURE_TYPE_KEY]
    assert set(drawn if isinstance(drawn, list) else [drawn]) <= {
        name for name, weight in zip(types, row) if weight > 0
    }


@pytest.mark.parametrize(('code', 'state', 'zone', 'region'), OUTSIDE_THE_WEST)
def test_steel_home_outside_the_west_coast_is_withheld_from_nsi_excluded_if_local(
    code: str, state: str, zone: str, region: str
) -> None:
    """NSI's steel type of a home is withheld; a local one excludes the home."""
    result = HazusEQInventoryCompiler(
        seed=SEED,
        n_worlds=2,
        projected_crs=METRIC_CRS,
        seismic_zone=zone,
    ).compile(_outside_the_west(code))
    assert result.report.summary()['settings']['state'] == state
    records = result.report.records
    withheld = records[
        (records['asset_id'] == 'h01') & (records['action'] == 'withheld')
    ]
    assert sorted(withheld['world']) == [0, 1]
    assert set(zip(withheld['feature'], withheld['old'], withheld['source'])) == {
        (BUILDING_TYPE_KEY, 'S', 'nsi')
    }
    drawn = result.inventory.inventory['h01'].features[STRUCTURE_TYPE_KEY]
    region_types = get_hazus_occ_type_mapping()[0][region]['RES1']
    assert set(drawn if isinstance(drawn, list) else [drawn]) <= set(region_types)
    exclusions = result.report.exclusions
    excluded = exclusions[exclusions['asset_id'].isin(['h01', 'h04'])]
    assert sorted(zip(excluded['asset_id'], excluded['world'])) == [
        ('h04', 0),
        ('h04', 1),
    ]
    assert set(excluded['stage']) == {'s5.1_structure_type'}
    assert set(excluded['category']) == {'conflict'}


@pytest.mark.parametrize(
    'state', [None, 'U.S. Virgin Islands', 'United States Virgin Islands']
)
def test_study_area_in_the_virgin_islands_compiles(
    study_area: CompilerInputs, state: str | None
) -> None:
    """Either name of the Virgin Islands passes the state check with given tables."""
    result = HazusEQInventoryCompiler(
        seed=SEED,
        n_worlds=1,
        projected_crs=METRIC_CRS,
        seismic_zone='3',
        state=state,
    ).compile(in_state(study_area, '78'))
    assert result.report.summary()['settings']['state'] == 'U.S. Virgin Islands'


def test_study_area_without_nsi_points_stops_at_the_join(
    study_area: CompilerInputs,
) -> None:
    """A study area in Puerto Rico without NSI points stops at the join."""
    area = in_state(study_area, '72')._replace(nsi_points=AssetInventory())
    with pytest.raises(ValueError, match='The inputs hold no NSI point'):
        HazusEQInventoryCompiler(
            seed=SEED, n_worlds=1, projected_crs=METRIC_CRS, seismic_zone='3'
        ).compile(area)


def test_study_area_in_the_northern_mariana_islands_refused(
    study_area: CompilerInputs,
) -> None:
    """The Northern Mariana Islands lack a RES1 row in two eras and are refused."""
    with pytest.raises(
        ValueError, match='RES1 tables holds a row for Northern Mariana Islands'
    ):
        HazusEQInventoryCompiler(
            seed=SEED, n_worlds=1, projected_crs=METRIC_CRS, seismic_zone='3'
        ).compile(in_state(study_area, '69'))


@pytest.mark.parametrize('merge_stacked', [False, True])
def test_merge_stacked_of_compiler_applies(
    study_area: CompilerInputs,
    merge_stacked: bool,  # noqa: FBT001
) -> None:
    """merge_stacked given to the compiler applies whatever the inputs say."""
    compiler = HazusEQInventoryCompiler(
        seismic_zone='4',
        seed=SEED,
        n_worlds=1,
        projected_crs=METRIC_CRS,
        merge_stacked=merge_stacked,
    )
    if merge_stacked:
        with pytest.raises(ValueError, match='not an Overture footprint'):
            compiler.compile(study_area)
        return
    result = compiler.compile(study_area)
    assert result.report.summary()['settings']['merge_stacked'] is False


def test_defaults_compile_as_their_values(
    study_area: CompilerInputs, whole: CompilationResult
) -> None:
    """A compiler without a state compiles stateless inputs in California."""
    given = HazusEQInventoryCompiler(
        seed=SEED,
        n_worlds=3,
        projected_crs=METRIC_CRS,
        state='California',
        seismic_zone='4',
        merge_stacked=False,
    ).compile(study_area)

    assert {a: asset.features for a, asset in whole.inventory.inventory.items()} == {
        a: asset.features for a, asset in given.inventory.inventory.items()
    }
    for frame in ('records', 'exclusions'):
        pd.testing.assert_frame_equal(
            getattr(whole.report, frame), getattr(given.report, frame)
        )
    assert {
        key: value
        for key, value in whole.report.summary().items()
        if key != 'timings'
    } == {
        key: value
        for key, value in given.report.summary().items()
        if key != 'timings'
    }


class TestBudgetGapsNotice:
    """The notice of the unit budget's gaps says whether they concern the place."""

    @pytest.mark.parametrize(
        ('ids', 'inside', 'words'),
        [
            (
                ('d01', 'r01'),
                'r01',
                ('1 holds footprints inside the boundary', '13 of these housing'),
            ),
            (('d01', 'n01'), 'n01', ('None of these block groups',)),
        ],
    )
    def test_block_groups_inside_the_boundary(
        self,
        study_area: CompilerInputs,
        ids: tuple[str, ...],
        inside: str,
        words: tuple[str, ...],
    ) -> None:
        """The notice counts the block groups of the gaps with buildings inside."""
        footprints = AssetInventory()
        for asset_id in ids:
            footprints.add_asset(asset_id, study_area.footprints.inventory[asset_id])
        x, y = FOOTPRINTS[inside][:2]
        boundary = place_polygon(
            ((x - 20, y - 20), (x + 20, y - 20), (x + 20, y + 20), (x - 20, y + 20))
        )
        result = compile_with(
            study_area._replace(
                footprints=footprints,
                local=None,
                boundary=boundary,
                boundary_record={'provider': 'polygon'},
            )
        )
        notices = result.report.summary()['notices']
        (notice,) = [n for n in notices if 'budget_gaps' in n]
        for word in words:
            assert word in notice

    @pytest.mark.parametrize(
        ('ids', 'edit', 'present', 'absent'),
        [
            (
                # The block group inside the boundary loses no unit.
                ('d01', 'r01'),
                lambda gaps: gaps[
                    ~(
                        (gaps['block_group'] == BG_EAST)
                        & gaps['kind'].isin(
                            [GAP_BIN_WITHOUT_BUILDING, GAP_MOBILE_HOME_SHORTFALL]
                        )
                    )
                ],
                (
                    '25 housing units',
                    '25 of the buildings',
                    '1 holds footprints inside the boundary',
                ),
                ('of these housing units',),
            ),
            (
                # No block group loses a unit.
                ('d01', 'r01'),
                lambda gaps: gaps[
                    ~gaps['kind'].isin(
                        [
                            GAP_BIN_WITHOUT_BUILDING,
                            GAP_MOBILE_HOME_SHORTFALL,
                            GAP_UNITS_CLIPPED,
                            GAP_UNITS_OVER_CAPACITY,
                        ]
                    )
                ],
                ('2 block groups', '25 of the buildings', 'inside the boundary'),
                ('found no footprint to hold', 'fewer housing units'),
            ),
            (
                # Clipped units count; a block group without a shortfall does not.
                ('d01', 'r01'),
                lambda gaps: pd.concat(
                    [
                        gaps,
                        pd.DataFrame(
                            [
                                (BG_WEST, '5-9', GAP_UNITS_CLIPPED, 0, 5.0),
                                (BG_FAR, '5-9', GAP_BIN_WITHOUT_BUILDING, 0, 7.0),
                            ],
                            columns=list(GAP_COLUMNS),
                        ),
                    ],
                    ignore_index=True,
                ),
                ('2 block groups', '43 housing units'),
                (),
            ),
        ],
    )
    def test_units_lost_by_kind_and_block_group(
        self,
        study_area: CompilerInputs,
        ids: tuple[str, ...],
        edit: Callable[[pd.DataFrame], pd.DataFrame],
        present: tuple[str, ...],
        absent: tuple[str, ...],
    ) -> None:
        """The notice counts the units the gaps leave out, and prints no zero."""
        footprints = AssetInventory()
        for asset_id in ids:
            footprints.add_asset(asset_id, study_area.footprints.inventory[asset_id])
        x, y = FOOTPRINTS['r01'][:2]
        boundary = place_polygon(
            ((x - 20, y - 20), (x + 20, y - 20), (x + 20, y + 20), (x - 20, y + 20))
        )
        allocate = ACSUnitBudget.allocate

        def edited(budget: ACSUnitBudget, *args: object, **kwargs: object) -> object:
            result = allocate(budget, *args, **kwargs)
            return result._replace(gaps=edit(result.gaps))

        with mock.patch.object(ACSUnitBudget, 'allocate', edited):
            result = compile_with(
                study_area._replace(
                    footprints=footprints,
                    local=None,
                    boundary=boundary,
                    boundary_record={'provider': 'polygon'},
                )
            )
        notices = result.report.summary()['notices']
        (notice,) = [n for n in notices if 'budget_gaps' in n]
        for words in present:
            assert words in notice
        for words in (*absent, ' 0 '):
            assert words not in notice
