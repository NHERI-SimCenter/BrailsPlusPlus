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


"""Tests of the story counts that s2.3 derives from local heights."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilationResult,
    CompilerInputs,
    HazusEQInventoryCompiler,
)
from brails.constants import SOURCE_STRING_KEY, STORIES_KEY
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import HEIGHT_KEY
from brails.types.asset_inventory import (
    HAZUS_EQ_SOURCE_FEATURES,
    Asset,
    AssetInventory,
)
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    FOOTPRINTS,
    METRIC_CRS,
    SEED,
    build_inputs,
    square,
)

pytestmark = pytest.mark.usefixtures('no_network')

STORIES_CODE = HAZUS_EQ_SOURCE_FEATURES.index(STORIES_KEY)
SBFO = 'sbfo_1.1_roof_mean'

# Local records by the footprint whose outline they repeat. u02 has no NSI point,
# and h05, h07, h08 and h04 an NSI house of one story, h04's raised to 6 below.
RECORDS: dict[str, dict[str, Any]] = {
    'u02': {HEIGHT_KEY: 6.0, 'height_source': SBFO},
    'h05': {HEIGHT_KEY: 6.0, 'height_source': SBFO},
    'h04': {HEIGHT_KEY: 6.0, 'height_source': SBFO},
    'h07': {HEIGHT_KEY: 6.0, 'height_source': SBFO, STORIES_KEY: 1},
    'h08': {HEIGHT_KEY: 10.0, 'height_source': SBFO},
    'w01': {HEIGHT_KEY: 6.0, 'height_source': 'my_lidar'},
    'w03': {HEIGHT_KEY: 6.0, 'height_source': 'overture'},
    'u04': {HEIGHT_KEY: 6.0},
}


def with_heights(records: dict[str, dict[str, Any]] = RECORDS) -> CompilerInputs:
    """
    Return the study area with local records, read by polygon.

    Args:
        records (dict[str, dict[str, Any]]):
            The local records by the footprint whose outline they repeat. Defaults
            to RECORDS.

    Returns:
        CompilerInputs:
            The study area's data, with an NSI story count of 6 on h04's house.
    """
    inputs = build_inputs()
    inputs.nsi_points.inventory[4].features[STORIES_KEY] = 6
    local = AssetInventory()
    for asset_id, features in records.items():
        ring = square(*FOOTPRINTS[asset_id][:3])
        local.add_asset(asset_id, Asset(asset_id, ring, dict(features)))
    return inputs._replace(local=local, local_polygons=True)


def compile_once(inputs: CompilerInputs) -> CompilationResult:
    """
    Compile a study area in one world.

    Args:
        inputs (CompilerInputs):
            The study area.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    return HazusEQInventoryCompiler(
        seismic_zone='4', seed=SEED, n_worlds=1, projected_crs=METRIC_CRS
    ).compile(inputs)


@pytest.fixture(scope='module')
def heights() -> CompilationResult:
    """
    Compile the study area with its local heights.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    return compile_once(with_heights())


def test_story_counts_of_local_heights(heights: CompilationResult) -> None:
    """A local height gives a story count where its record states none."""
    output = heights.inventory.get_world_realization(0).inventory
    for asset_id in ('u02', 'h05', 'h04'):
        features = output[asset_id].features
        assert features[STORIES_KEY] == 2, asset_id
        assert features[SOURCE_STRING_KEY][STORIES_CODE] == 'R'
    # A stated local story count stays.
    assert output['h07'].features[STORIES_KEY] == 1
    assert output['h07'].features[SOURCE_STRING_KEY][STORIES_CODE] == 'L'
    # A height above the scale's maximum gives none, and NSI's story count stays.
    assert output['h08'].features[STORIES_KEY] == 1
    assert output['h08'].features[SOURCE_STRING_KEY][STORIES_CODE] == 'N'
    # An Overture height leaves a RES1's NSI story count of four or fewer.
    assert output['h02'].features[STORIES_KEY] == 1


def test_log_local_heights(heights: CompilationResult) -> None:
    """The log names each local height, what it gives and what became of it."""
    log = heights.logs['local_heights'].set_index('asset_id')
    assert list(log.columns) == [
        'local_height_m',
        'height_source',
        'diagnosis',
        'detail',
        'stories',
        'written',
        'replaced',
    ]
    assert set(log.index) == set(RECORDS)
    assert log.loc[['u02', 'h05', 'h04'], 'written'].all()
    assert log.loc['u02', 'replaced'] is None
    assert list(log.loc[['h05', 'h04'], 'replaced']) == ['nsi', 'nsi']
    assert (log.loc['h07', 'stories'], log.loc['h07', 'written']) == (2, False)
    assert log.loc['h07', 'replaced'] is None
    for asset_id, words in (
        ('h08', 'trusted maximum'),
        ('w01', "'my_lidar'"),
        ('w03', 'height source'),
        ('u04', 'no footprint_provider'),
    ):
        row = log.loc[asset_id]
        assert row['stories'] is None, asset_id
        assert not row['written']
        assert words in row['detail'], asset_id
    assert log.loc['u04', 'height_source'] is None


def test_nsi_story_count_replaced(heights: CompilationResult) -> None:
    """A local height replaces NSI's story count on a RES1, also one above four."""
    withheld = heights.freeze.read('s2.3_withheld').inventory
    assert {'h05', 'h04'} <= set(withheld)
    rows = heights.report.records
    rows = rows[
        (rows['stage'] == 's2.3_rank_story_counts') & (rows['action'] == 'withheld')
    ]
    by_asset = rows.set_index('asset_id')
    for asset_id, old in (('h05', 1), ('h04', 6)):
        row = by_asset.loc[asset_id]
        assert (row['old'], row['new']) == (str(old), '2')
        assert 'local height' in row['reason']
    summary = heights.report.summary()
    assert summary['story_counts']['nsi_res1_above_limit']['buildings'] == 0
    assert not any('more than 4' in n for n in summary['notices'])
    (notice,) = [n for n in summary['notices'] if n.startswith('Local heights')]
    for words in ('3 local record(s)', "2 of them in place of NSI's", '4 hold'):
        assert words in notice


def test_notice_where_every_height_gives_a_story_count() -> None:
    """Where every local height gives a story count, the notice gives no reason."""
    result = compile_once(with_heights({a: RECORDS[a] for a in ('u02', 'h05')}))
    notices = result.report.summary()['notices']
    (notice,) = [n for n in notices if n.startswith('Local heights')]
    assert '2 local record(s)' in notice
    assert 'reason' not in notice


def test_story_counts_before_the_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """For the join, a stated story count comes before a local height's."""
    compiler_class = HazusEQInventoryCompiler
    infer = compiler_class._infer_story_counts
    rank = compiler_class._rank_story_counts
    seen = {}

    def inferred(*args: object) -> object:
        seen['inferer'] = args[-1]
        return infer(*args)

    def ranked(compiler: object, sources: object, *args: object) -> object:
        seen['after'] = infer(compiler, sources, {}, seen['inferer'])
        seen['before'] = args[-1]
        return rank(compiler, sources, *args)

    monkeypatch.setattr(compiler_class, '_infer_story_counts', inferred)
    monkeypatch.setattr(compiler_class, '_rank_story_counts', ranked)
    compile_once(with_heights())
    before, after = seen['before'], seen['after']
    assert before.height_story_counts == after.height_story_counts
    pd.testing.assert_frame_equal(before.local_heights, after.local_heights)
    counts = before.story_counts_for_join
    assert (counts['u02'], counts['h07'], counts['h02']) == (2, 1, 2)
    assert not {'h08', 'w01', 'u04'} & set(counts)


def test_without_local_heights() -> None:
    """local_heights is empty without heights, absent without a local inventory."""
    by_id = compile_once(build_inputs())
    assert by_id.logs['local_heights'].empty
    assert (
        'local_heights' not in compile_once(build_inputs()._replace(local=None)).logs
    )
