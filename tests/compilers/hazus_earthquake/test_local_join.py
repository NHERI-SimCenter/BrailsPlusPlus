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


"""Tests of the join of local polygons with the footprints."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import pytest

from brails.compilers.compilation_report import CompilationReport
from brails.compilers.hazus_earthquake import hazus_eq_inventory_compiler as hc
from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    REMAINDER_EDIT,
    CompilationResult,
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    FOOTPRINT_DATASETS_KEY,
    FOOTPRINT_EDIT_KEY,
    FOOTPRINT_PROVIDER_KEY,
    FOOTPRINT_RELEASE_KEY,
    LOCAL_ASSET_ID_KEY,
    LOCAL_HEIGHT_KEY,
    LOCAL_HEIGHT_SOURCE_KEY,
)
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    CLASS_KEY,
    HEIGHT_KEY,
    NUM_FLOORS_KEY,
    OVERTURE_ID_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory
from brails.utils.asset_id import assign_asset_ids
from brails.utils.unit_converter import UNIT_TO_METER
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    METRIC_CRS,
    OSM,
    RELEASE,
    SEED,
    build_inputs,
    lonlat,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

COMPILER = HazusEQInventoryCompiler(
    seismic_zone='4', seed=SEED, n_worlds=1, projected_crs=METRIC_CRS
)


def rectangle(x: float, y: float, width: float, height: float) -> list[list[float]]:
    """
    Return a closed rectangular ring with its lower left corner at a position.

    Args:
        x (float):
            Meters east of the fixture origin.
        y (float):
            Meters north of it.
        width (float):
            The extent east in meters.
        height (float):
            The extent north in meters.

    Returns:
        list[list[float]]:
            The ring's longitude and latitude pairs.
    """
    corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    return [lonlat(cx, cy) for cx, cy in [*corners, (x, y)]]


def with_polygons(
    records: dict[str, tuple[list, dict[str, Any]]],
) -> CompilerInputs:
    """
    Return the study area with a local inventory read by polygon.

    Args:
        records (dict[str, tuple[list, dict[str, Any]]]):
            The polygon and the features of each record, by its id.

    Returns:
        CompilerInputs:
            The study area's data with that local inventory and ``local_polygons``.
    """
    local = AssetInventory()
    for asset_id, (coordinates, features) in records.items():
        local.add_asset(asset_id, Asset(asset_id, coordinates, dict(features)))
    return build_inputs()._replace(local=local, local_polygons=True)


def give_p01_an_overture_id(inputs: CompilerInputs) -> CompilerInputs:
    """
    Give the footprint p01 an Overture id and an Overture building class.

    Args:
        inputs (CompilerInputs):
            The study area, which is changed.

    Returns:
        CompilerInputs:
            The same study area.
    """
    features = inputs.footprints.inventory['p01'].features
    features[OVERTURE_ID_KEY] = 'ov-p01'
    features[CLASS_KEY] = 'apartments'
    return inputs


def spine_of(result: CompilationResult) -> dict[str, dict[str, Any]]:
    """
    Return the features of each footprint of s1.2_footprints, by asset id.

    Args:
        result (CompilationResult):
            The compilation whose s1.2_footprints stage is read.

    Returns:
        dict[str, dict[str, Any]]:
            The features of the joined footprints as s1.2 froze them.
    """
    spine = result.freeze.read('s1.2_footprints').inventory
    return {asset_id: asset.features for asset_id, asset in spine.items()}


# The two halves of p01, a square of 25 m at (10, 100), as pieces of a cut outline.
PIECE = {FOOTPRINT_PROVIDER_KEY: OVERTURE_PROVIDER, OVERTURE_ID_KEY: 'ov-p01'}
HALVES = {
    'k01': (rectangle(10, 100, 12.5, 25), PIECE),
    'k02': (rectangle(22.5, 100, 12.5, 25), PIECE),
}


def test_fixture_by_id() -> None:
    """Read by id, each record keeps its id and is logged, and nothing is joined."""
    result = COMPILER.compile(build_inputs())
    records = result.logs['local_records']
    assert list(records['local_id']) == list(build_inputs().local.inventory)
    assert (records['asset_id'] == records['local_id']).all()
    assert (records['reading'] == 'id').all()
    assert records['matched_by'].isna().all()
    assert not records['rekeyed'].any()
    assert 'local_overlaps' not in result.logs


def test_fixture_by_polygon() -> None:
    """Read by polygon, the fixture joins by outline and compiles as read by id."""
    by_id = COMPILER.compile(build_inputs())
    by_polygon = COMPILER.compile(build_inputs()._replace(local_polygons=True))
    records = by_polygon.logs['local_records']
    assert (records['matched_by'] == 'outline').all()
    assert (records['asset_id'] == records['local_id']).all()
    assert (records['footprint_id'] == records['local_id']).all()
    expected = by_id.inventory.inventory
    compiled = by_polygon.inventory.inventory
    assert set(compiled) == set(expected)
    for asset_id, asset in compiled.items():
        features = dict(asset.features)
        assert features.pop(LOCAL_ASSET_ID_KEY, asset_id) == asset_id
        assert features == expected[asset_id].features


def test_cut_in_two_pieces() -> None:
    """The pieces of a cut outline replace it and take its height and provenance."""
    result = COMPILER.compile(give_p01_an_overture_id(with_polygons(HALVES)))
    overlaps = result.logs['local_overlaps'].set_index('asset_id')
    assert overlaps.loc['p01', 'removed_by'] == 'overture_id'
    assert overlaps.loc['p01', 'remainder_ids'] is None
    spine = spine_of(result)
    assert 'p01' not in spine
    for piece in HALVES:
        features = spine[piece]
        assert features[HEIGHT_KEY] == 52.0
        assert features[CLASS_KEY] == 'apartments'
        assert features[SOURCES_KEY] == OSM
        assert features[FOOTPRINT_PROVIDER_KEY] == OVERTURE_PROVIDER
        assert features[LOCAL_ASSET_ID_KEY] == piece
    stories = result.logs['stories'].set_index('asset_id')
    assert (stories.loc[list(HALVES), 'diagnosis'] == 'OK').all()
    records = result.logs['local_records'].set_index('local_id')
    assert list(records['matched_by']) == ['overture_id', 'overture_id']
    assert list(records['asset_id']) == list(HALVES)


def test_uncovered_piece_returns() -> None:
    """A part of a cut outline no piece covers returns where it reaches 450 sq ft."""
    pieces = {
        'k01': (rectangle(10, 99, 10, 27), PIECE),
        'k02': (rectangle(21.5, 99, 8.5, 27), PIECE),
    }
    result = COMPILER.compile(give_p01_an_overture_id(with_polygons(pieces)))
    # The pieces reach past p01's edges north and south. The strip from 30 to 35 m
    # returns; the one from 20 to 21.5 m is too small.
    spine = result.freeze.read('s1.2_footprints').inventory
    (remainder,) = (
        set(spine) - set(build_inputs().footprints.inventory) - set(pieces)
    )
    features = spine[remainder].features
    assert features[FOOTPRINT_EDIT_KEY] == REMAINDER_EDIT
    assert features[OVERTURE_ID_KEY] == 'ov-p01'
    assert features[HEIGHT_KEY] == 52.0
    coordinates = spine[remainder].coordinates
    assert remainder == assign_asset_ids([coordinates]).ids[0]
    assert math.isclose(
        AssetInventory.centroid_and_plan_area(coordinates)[2], 125, rel_tol=1e-2
    )
    row = result.logs['local_overlaps'].set_index('asset_id').loc['p01']
    assert row['remainder_ids'] == remainder
    assert math.isclose(
        row['uncovered_sqft'], 6.5 * 25 / UNIT_TO_METER['ft'] ** 2, rel_tol=1e-2
    )
    assert any(
        '1 part(s) of footprints removed by their Overture id returned' in notice
        for notice in result.report.summary()['notices']
    )


def test_piece_inside_its_outline() -> None:
    """A part of a cut outline that surrounds its piece does not return."""
    result = COMPILER.compile(
        give_p01_an_overture_id(with_polygons({'k01': (square(20, 110, 5), PIECE)}))
    )
    row = result.logs['local_overlaps'].set_index('asset_id').loc['p01']
    assert row['removed_by'] == 'overture_id'
    assert row['remainder_ids'] is None
    assert math.isclose(
        row['uncovered_sqft'], 600 / UNIT_TO_METER['ft'] ** 2, rel_tol=1e-2
    )
    spine = result.freeze.read('s1.2_footprints').inventory
    assert set(spine) - set(build_inputs().footprints.inventory) == {'k01'}
    assert any(
        '1 such part(s) of 450 sq ft or more surround a local polygon' in notice
        for notice in result.report.summary()['notices']
    )


def test_sliver_around_its_piece() -> None:
    """A thin part around a piece is left out without a notice of a part."""
    # The outline of p01 is redrawn 3 cm larger all round the piece k01.
    piece = rectangle(10.03, 100.03, 24.94, 24.94)
    result = COMPILER.compile(
        give_p01_an_overture_id(with_polygons({'k01': (piece, PIECE)}))
    )
    row = result.logs['local_overlaps'].set_index('asset_id').loc['p01']
    assert row['removed_by'] == 'overture_id'
    assert row['remainder_ids'] is None
    assert not any(
        'surround a local polygon' in notice
        for notice in result.report.summary()['notices']
    )


def test_vector_features_kept() -> None:
    """The joined footprints and local records keep their vector features."""
    inputs = with_polygons({'z01': (square(100, 40, 5), {})})
    inputs.footprints.vector_features = [*inputs.footprints.vector_features, 'Extra']
    inputs.local.vector_features = [*inputs.local.vector_features, 'Other']
    report = CompilationReport(
        SEED, stages=hc.REPORT_STAGES, exclusion_categories=hc.EXCLUSION_CATEGORIES
    )
    joined = COMPILER._join_local(inputs, report, {})
    assert 'Extra' in joined.footprints.vector_features
    assert 'Other' in joined.local.vector_features


def test_multipolygon_record() -> None:
    """A record of two parts joins the footprints both parts cover."""
    parts = [square(10, 10, 11), square(30, 10, 11)]
    result = COMPILER.compile(with_polygons({'z01': (parts, {})}))
    overlaps = result.logs['local_overlaps'].set_index('asset_id')
    assert list(overlaps.loc[['h01', 'h02'], 'removed_by']) == ['overlap'] * 2
    features = spine_of(result)['z01']
    assert math.isclose(
        features['PlanArea'], 2 * 121 / UNIT_TO_METER['ft'] ** 2, rel_tol=1e-2
    )


@pytest.mark.parametrize(
    ('polygons', 'share', 'removed'),
    [
        ([rectangle(14.4, 10, 11, 11)], 0.5, True),
        ([rectangle(16.6, 10, 11, 11)], 0.5, False),
        ([rectangle(16.6, 10, 11, 11)], 0.3, True),
        ([rectangle(10, 10, 3.3, 11), rectangle(17.7, 10, 3.3, 11)], 0.5, True),
    ],
)
def test_overlap_share(polygons: list, share: float, *, removed: bool) -> None:
    """A footprint is removed where the local polygons cover more than the share."""
    inputs = with_polygons({f'z0{n}': (ring, {}) for n, ring in enumerate(polygons)})
    result = HazusEQInventoryCompiler(
        seismic_zone='4',
        seed=SEED,
        n_worlds=1,
        projected_crs=METRIC_CRS,
        local_overlap_share=share,
    ).compile(inputs)
    row = result.logs['local_overlaps'].set_index('asset_id').loc['h01']
    covered = 0.4 if not removed or share == 0.3 else 0.6
    assert math.isclose(row['covered_share'], covered, abs_tol=0.01)
    assert row['removed_by'] == ('overlap' if removed else None)
    assert ('h01' in spine_of(result)) is not removed


@pytest.mark.parametrize(
    ('share', 'error', 'words'),
    [
        (True, TypeError, 'must be a number'),
        ('0.5', TypeError, 'must be a number'),
        (-0.1, ValueError, 'below 0.75'),
        (0.75, ValueError, 'below 0.75'),
        (0.9, ValueError, 'below 0.75'),
        (Fraction(4, 5), ValueError, 'below 0.75'),
    ],
)
def test_overlap_share_refused(share: object, error: type, words: str) -> None:
    """A share that is not a number from 0 to below COPY_IOU is refused."""
    with pytest.raises(error, match=words):
        HazusEQInventoryCompiler(seismic_zone='4', local_overlap_share=share)


def test_overture_id_not_touched() -> None:
    """An Overture id whose footprint the polygon does not touch joins nothing."""
    inputs = give_p01_an_overture_id(
        with_polygons({'z01': (square(100, 40, 5), PIECE)})
    )
    result = COMPILER.compile(inputs)
    row = result.logs['local_overlaps'].set_index('asset_id').loc['p01']
    assert row['removed_by'] is None
    assert row['covered_share'] == 0.0
    assert 'p01' in spine_of(result)
    assert any(
        'name an Overture id whose footprint they do not touch' in notice
        for notice in result.report.summary()['notices']
    )


def test_local_height_kept_apart() -> None:
    """A record's own height is kept as LocalHeight, in place of its footprint's."""
    features = {HEIGHT_KEY: 7.0, 'height_source': 'sbfo_1.1_roof_mean'}
    inputs = with_polygons({'h01': (square(10, 10, 11), features)})
    inputs.footprints.inventory['h01'].features.update(
        {NUM_FLOORS_KEY: 1, 'min_height': 0.0}
    )
    result = COMPILER.compile(inputs)
    local = result.freeze.read('s1.2_local').inventory['h01'].features
    assert local[LOCAL_HEIGHT_KEY] == 7.0
    assert local[LOCAL_HEIGHT_SOURCE_KEY] == 'sbfo_1.1_roof_mean'
    assert HEIGHT_KEY not in local
    spine = spine_of(result)['h01']
    assert not {HEIGHT_KEY, NUM_FLOORS_KEY, 'min_height', SOURCES_KEY} & set(spine)


def test_providers() -> None:
    """A polygon names its own provider, or local where nothing names one."""
    inputs = with_polygons(
        {
            'h02': (square(30, 10, 11), {FOOTPRINT_PROVIDER_KEY: 'dogami'}),
            'z01': (square(100, 40, 5), {}),
        }
    )
    result = COMPILER.compile(inputs)
    spine = spine_of(result)
    assert spine['h02'][FOOTPRINT_PROVIDER_KEY] == 'dogami'
    assert spine['z01'][FOOTPRINT_PROVIDER_KEY] == 'local'
    assert spine['z01']['type'] == 'building'
    # h02 takes its footprint's height, which no scale of dogami reads.
    stories = result.logs['stories'].set_index('asset_id')
    assert 'no scale' in stories.loc['h02', 'detail']


def test_footprint_release() -> None:
    """A local polygon keeps its release and datasets; another release is noted."""
    features = {
        FOOTPRINT_RELEASE_KEY: 'overture_2025-01-01.0',
        FOOTPRINT_DATASETS_KEY: 'A city survey',
    }
    result = COMPILER.compile(with_polygons({'h03': (square(50, 10, 11), features)}))
    spine = spine_of(result)
    assert spine['h03'][FOOTPRINT_RELEASE_KEY] == 'overture_2025-01-01.0'
    assert spine['h03'][FOOTPRINT_DATASETS_KEY] == 'A city survey'
    assert spine['h01'][FOOTPRINT_RELEASE_KEY] == f'overture_{RELEASE}'
    assert spine['h01'][FOOTPRINT_DATASETS_KEY] == 'OpenStreetMap'
    assert any(
        'footprint release(s) overture_2025-01-01.0' in notice
        for notice in result.report.summary()['notices']
    )


def test_record_id_held_by_a_kept_footprint() -> None:
    """The record gets a new asset id and keeps its own id as LocalAssetId."""
    result = COMPILER.compile(with_polygons({'h01': (square(100, 40, 5), {})}))
    record = result.logs['local_records'].set_index('local_id').loc['h01']
    assert record['rekeyed']
    spine = spine_of(result)
    assert 'h01' in spine
    assert spine[record['asset_id']][LOCAL_ASSET_ID_KEY] == 'h01'
    assert any(
        '1 local record(s) were given a new asset id' in notice
        for notice in result.report.summary()['notices']
    )


def test_new_id_avoids_a_kept_ranked_id() -> None:
    """A new id differs from a kept footprint's id of the same cell and area."""
    # Three outlines of 100 square meters around one point share a geohash and an
    # area. The footprints tall and box are ranked by assign_asset_ids, the record
    # z01 of tall's outline removes tall, and the record of the outline wide, whose
    # id box holds, is ranked where box is.
    tall = rectangle(99, 0, 2, 50)
    box = rectangle(95, 20, 10, 10)
    wide = rectangle(75, 24, 50, 2)
    tall_id, box_id = assign_asset_ids([tall, box]).ids
    assert assign_asset_ids([box, tall, wide]).ids[2] == box_id
    inputs = with_polygons({'z01': (tall, {}), box_id: (wide, {})})
    for asset_id, ring in ((tall_id, tall), (box_id, box)):
        inputs.footprints.add_asset(
            asset_id, Asset(asset_id, ring, {FOOTPRINT_PROVIDER_KEY: 'osm'})
        )
    result = COMPILER.compile(inputs)
    records = result.logs['local_records'].set_index('local_id')
    spine = spine_of(result)
    assert records.loc['z01', 'footprint_id'] == tall_id
    assert box_id in spine
    assert records.loc[box_id, 'rekeyed']
    assert records.loc[box_id, 'asset_id'] not in {box_id, 'z01'}


def test_equal_outlines_refused() -> None:
    """Two local polygons with equal outlines are refused."""
    inputs = with_polygons(
        {'z01': (square(100, 40, 5), {}), 'z02': (square(100, 40, 5), {})}
    )
    with pytest.raises(ValueError, match=r'share their outline.*\(z01, z02\)'):
        COMPILER.compile(inputs)


def test_inputs_not_modified() -> None:
    """A compilation that joins local polygons leaves its inputs as they were."""
    inputs = give_p01_an_overture_id(with_polygons(HALVES))
    COMPILER.compile(inputs)
    fresh = give_p01_an_overture_id(with_polygons(HALVES))
    for name in ('footprints', 'local'):
        given = getattr(inputs, name).get_geojson()['features']
        assert given == getattr(fresh, name).get_geojson()['features']


def test_without_local_inventory() -> None:
    """Without a local inventory, no local log and no overlap share is recorded."""
    # A footprint that holds LocalAssetId, as one read back from a compiled
    # inventory does, takes the release of the run.
    inputs = build_inputs()._replace(local=None)
    features = inputs.footprints.inventory['h01'].features
    features.update({LOCAL_ASSET_ID_KEY: 'h01', FOOTPRINT_RELEASE_KEY: 'older'})
    result = COMPILER.compile(inputs)
    assert not {'local_records', 'local_overlaps'} & set(result.logs)
    assert spine_of(result)['h01'][FOOTPRINT_RELEASE_KEY] == f'overture_{RELEASE}'
    assert 'local_overlap_share' not in result.report.summary()['settings']
    summary = COMPILER.compile(build_inputs()).report.summary()
    assert summary['settings']['local_overlap_share'] == 0.5
    assert 's1.1_local_join' in {entry['stage'] for entry in summary['timings']}
