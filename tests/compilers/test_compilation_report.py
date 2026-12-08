# Copyright (c) 2025 The Regents of the University of California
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

"""Tests for the compilation report."""

from __future__ import annotations

import functools
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import brails.compilers
from brails.compilers.compilation_report import (
    DROPPED_CATEGORY,
    EXCLUSION_COLUMNS,
    EXCLUSION_DTYPES,
    LOCAL_RECORD_COLUMNS,
    LOCAL_VALUE_COLUMNS,
    RECORD_COLUMNS,
    RECORD_DTYPES,
    STORY_COUNT_RES1_COLUMNS,
    UNIT_MAXIMUM_LOCAL_CUT_COLUMNS,
    UNIT_MAXIMUM_NO_ROOM_COLUMNS,
    UNIT_MAXIMUM_NSI_CUT_COLUMNS,
    UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS,
    CompilationReport,
)
from brails.constants import (
    BLOCK_GROUP_KEY,
    BUILDING_TYPE_KEY,
    DESIGN_LEVEL_KEY,
    STORIES_KEY,
    STRUCTURE_TYPE_KEY,
    YEAR_BUILT_KEY,
)
from brails.types.asset_inventory import SOURCE_CODES
from brails.utils import Importer

if TYPE_CHECKING:
    from pathlib import Path

# The steps and categories of a compiler, for the tests to record under.
STAGES = ('allocate', 'sample', 'screen', 'resolve', 'redraw', 'adjust', 'validate')
CATEGORIES = (
    'missing_input',
    'unsupported',
    'conflict',
    'no_plausible_value',
    'fails_schema',
)

# A report with those steps and categories.
new_report = functools.partial(
    CompilationReport, stages=STAGES, exclusion_categories=CATEGORIES
)


def test_a_recorded_action_appears_in_the_records() -> None:
    """A recorded action is one row carrying every field it was given."""
    report = new_report(11)
    report.record_action(
        'a',
        BUILDING_TYPE_KEY,
        stage='resolve',
        action='withheld',
        world=2,
        old='M',
        source='nsi',
        reason='the structure type cell holds no masonry type',
    )

    frame = report.records

    assert list(frame.columns) == list(RECORD_COLUMNS)
    assert frame.iloc[0].to_dict() == {
        'asset_id': 'a',
        'world': 2,
        'stage': 'resolve',
        'action': 'withheld',
        'feature': BUILDING_TYPE_KEY,
        'old': 'M',
        'new': None,
        'source': 'nsi',
        'reason': 'the structure type cell holds no masonry type',
    }


def test_values_are_recorded_as_text() -> None:
    """Old and new values are kept as text, None as None."""
    report = new_report(11)
    report.record_action(
        'a',
        STORIES_KEY,
        stage='redraw',
        action='redrawn',
        world=0,
        old=7,
        new=2,
    )
    report.record_action(
        'b', BUILDING_TYPE_KEY, stage='resolve', action='withheld', world=0
    )

    frame = report.records

    assert list(frame['old']) == ['7', None]
    assert list(frame['new']) == ['2', None]


@pytest.mark.parametrize('stage', STAGES)
def test_every_stage_is_accepted(stage: str) -> None:
    """An action row accepts each report stage the compiler names."""
    report = new_report(11)
    report.record_action('a', STORIES_KEY, stage=stage, action='withheld', world=0)

    assert list(report.records['stage']) == [stage]


@pytest.mark.parametrize('source', list(SOURCE_CODES))
def test_every_source_label_is_accepted(source: str) -> None:
    """An action row's source takes each label of the source string's codes."""
    report = new_report(11)
    report.record_action(
        'a',
        YEAR_BUILT_KEY,
        stage='sample',
        action='derived',
        world=0,
        source=source,
    )

    assert list(report.records['source']) == [source]


@pytest.mark.parametrize(
    ('arguments', 'message', 'named', 'listed'),
    [
        (
            {'stage': 'guessing', 'action': 'withheld'},
            'stage',
            'guessing',
            'allocate',
        ),
        (
            {'stage': 'sample', 'action': 'held'},
            'action',
            'held',
            'restored',
        ),
        (
            {'stage': 'sample', 'action': 'withheld', 'source': 'N'},
            'source',
            'N',
            'imputed',
        ),
    ],
)
def test_a_value_outside_its_set_is_refused(
    arguments: dict[str, str], message: str, named: str, listed: str
) -> None:
    """An unknown stage, action or source raises and names the valid values."""
    report = new_report(11)

    with pytest.raises(ValueError, match=f'not a recognized {message}') as raised:
        report.record_action('a', YEAR_BUILT_KEY, world=0, **arguments)

    assert repr(named) in str(raised.value)
    assert listed in str(raised.value)
    assert report.records.empty


def test_an_unknown_exclusion_category_is_refused() -> None:
    """An unknown category raises and the error names the valid ones."""
    report = new_report(11)

    with pytest.raises(
        ValueError, match='not a recognized exclusion category'
    ) as raised:
        report.record_exclusion('a', world=0, stage='screen', category='bad_data')

    assert 'bad_data' in str(raised.value)
    assert 'dropped' in str(raised.value)
    assert report.exclusions.empty


def test_the_compiler_gives_the_stages_and_categories() -> None:
    """A report accepts the stages and categories it was given, and DROPPED_CATEGORY."""
    report = CompilationReport(11, stages=('sort',), exclusion_categories=('odd',))
    report.record_exclusion('a', world=0, stage='sort', category='odd')
    report.record_exclusion('b', world=0, stage='sort', category=DROPPED_CATEGORY)

    assert report.stages == ('sort',)
    assert report.exclusion_categories == ('odd', DROPPED_CATEGORY)
    assert list(report.exclusions['category']) == ['odd', DROPPED_CATEGORY]
    with pytest.raises(ValueError, match='not a recognized stage'):
        report.record_action(
            'a',
            YEAR_BUILT_KEY,
            stage='sample',
            action='derived',
            world=0,
        )
    with pytest.raises(ValueError, match='not a recognized exclusion category'):
        report.record_exclusion('a', world=0, stage='sort', category='conflict')
    with pytest.raises(ValueError, match='accepted by every report'):
        CompilationReport(
            11, stages=('sort',), exclusion_categories=('odd', DROPPED_CATEGORY)
        )
    with pytest.raises(TypeError):
        CompilationReport(11)


@pytest.mark.parametrize(
    ('stages', 'categories', 'error', 'message'),
    [
        ('sort', ('odd',), TypeError, 'stages must be a sequence of names'),
        (('sort',), 'odd', TypeError, 'exclusion_categories must be a sequence'),
        (('sort', 'sort'), ('odd',), ValueError, 'stages names a value twice'),
        (('sort',), ('odd', 'odd'), ValueError, 'categories names a value twice'),
    ],
)
def test_names_given_as_a_string_or_twice_are_refused(
    stages: object, categories: object, error: type[Exception], message: str
) -> None:
    """A string in place of a sequence of names, or a name given twice, raises."""
    with pytest.raises(error, match=message):
        CompilationReport(11, stages=stages, exclusion_categories=categories)


def test_a_record_needs_a_world() -> None:
    """An action or an exclusion recorded without a world is refused."""
    report = new_report(11)

    with pytest.raises(TypeError, match='world'):
        report.record_action('a', YEAR_BUILT_KEY, stage='sample', action='derived')
    with pytest.raises(TypeError, match='world'):
        report.record_exclusion('a', stage='screen', category='unsupported')


def test_worlds_outside_the_run_are_refused() -> None:
    """A world that is negative, a bool, not an integer or past the count raises."""
    report = new_report(11)
    with pytest.raises(ValueError, match='cannot be negative'):
        report.record_action(
            'a',
            YEAR_BUILT_KEY,
            stage='sample',
            action='derived',
            world=-1,
        )
    with pytest.raises(TypeError):
        report.record_exclusion(
            'a', world=1.5, stage='screen', category='unsupported'
        )
    with pytest.raises(TypeError, match='must be an integer, not True'):
        report.summary(worlds=[True])
    report.record_exclusion('a', world=4, stage='screen', category='unsupported')
    with pytest.raises(ValueError, match='World 4 is already recorded'):
        report.set_world_count(3)
    with pytest.raises(TypeError):
        report.set_world_count(5.5)
    with pytest.raises(ValueError, match='at least 1'):
        report.set_world_count(0)

    report.set_world_count(5)

    with pytest.raises(
        ValueError, match='World 5 is outside the 5 worlds of the run, 0 to 4'
    ):
        report.record_exclusion('a', world=5, stage='screen', category='unsupported')
    with pytest.raises(ValueError, match='World 7 is outside'):
        report.summary(worlds=(7,))
    with pytest.raises(ValueError, match='World 7 is outside'):
        report.set_timing('s5.1_structure', 1.0, world=7)
    assert len(report.exclusions) == 1


def test_a_numpy_seed_is_kept_as_an_integer() -> None:
    """A seed given as a numpy integer is summarized as a Python integer."""
    report = new_report(np.int64(5))

    assert json.dumps(report.summary()['seed']) == '5'


def test_every_exclusion_row_carries_its_world() -> None:
    """Each exclusion row holds the world it was recorded for, as an integer."""
    report = new_report(11)
    report.record_exclusion('a', world=0, stage='allocate', category='dropped')
    report.record_exclusion('a', world=1, stage='allocate', category='dropped')
    report.record_exclusion('b', world=1, stage='resolve', category='conflict')

    frame = report.exclusions

    assert list(frame.columns) == list(EXCLUSION_COLUMNS)
    assert list(frame['world']) == [0, 1, 1]
    assert frame['world'].dtype == 'int64'


def test_an_empty_report_carries_the_columns_and_dtypes() -> None:
    """Frames of a report holding nothing keep their columns and dtypes."""
    report = new_report(11)

    assert report.records.dtypes.to_dict() == RECORD_DTYPES
    assert report.exclusions.dtypes.to_dict() == EXCLUSION_DTYPES


def test_the_records_frame_is_a_copy() -> None:
    """Changing the returned frame of action rows leaves the report alone."""
    report = new_report(11)
    report.record_action(
        'a', YEAR_BUILT_KEY, stage='sample', action='derived', world=0
    )

    frame = report.records
    frame.loc[0, 'feature'] = STRUCTURE_TYPE_KEY

    assert report.records.loc[0, 'feature'] == YEAR_BUILT_KEY


def test_the_summary_counts_actions_and_exclusions() -> None:
    """The summary counts actions, and exclusion rows per world and category."""
    report = new_report(11)
    report.record_action(
        'a', BUILDING_TYPE_KEY, stage='resolve', action='withheld', world=0
    )
    report.record_action(
        'a', BUILDING_TYPE_KEY, stage='resolve', action='restored', world=0
    )
    report.record_action(
        'b', DESIGN_LEVEL_KEY, stage='adjust', action='derived', world=1
    )
    report.record_exclusion(
        'c', world=1, stage='resolve', category='conflict', diagnosis='infeasible'
    )
    report.record_exclusion(
        'a', world=1, stage='screen', category='unsupported', diagnosis='unsupported'
    )
    report.record_exclusion(
        'a', world=0, stage='screen', category='unsupported', diagnosis='unsupported'
    )

    summary = report.summary()

    assert summary['actions'] == {
        'by_action': {'withheld': 1, 'restored': 1, 'derived': 1},
        'by_feature': {BUILDING_TYPE_KEY: 2, DESIGN_LEVEL_KEY: 1},
    }
    assert summary['exclusions'] == {
        'by_category': {'unsupported': 2, 'conflict': 1},
        'by_diagnosis': {'unsupported': 2, 'infeasible': 1},
        'by_world': {0: {'unsupported': 1}, 1: {'unsupported': 1, 'conflict': 1}},
        'total': 3,
    }
    assert summary['assets_excluded']['total'] == 2
    # The counts are keyed in sorted order, whatever the recording order.
    assert list(summary['actions']['by_action']) == [
        'derived',
        'restored',
        'withheld',
    ]
    assert list(summary['exclusions']['by_category']) == ['conflict', 'unsupported']
    assert list(summary['exclusions']['by_world']) == [0, 1]
    assert list(summary['exclusions']['by_world'][1]) == ['conflict', 'unsupported']


def test_assets_excluded_in_every_world_and_in_some_are_separated() -> None:
    """An asset excluded in every world is told apart from one excluded in some."""
    report = new_report(11)
    report.set_world_count(3)
    for world in range(3):
        report.record_exclusion(
            'a', world=world, stage='validate', category='fails_schema'
        )
        # A dropped footprint is in the group 'dropped', not 'every' or 'some'.
        report.record_exclusion(
            'd', world=world, stage='allocate', category='dropped'
        )
    report.record_exclusion('b', world=1, stage='screen', category='unsupported')
    # Asset 'c' has two rows in world 1, which count as one world.
    report.record_exclusion('c', world=1, stage='screen', category='missing_input')
    report.record_exclusion('c', world=1, stage='resolve', category='conflict')
    report.record_exclusion('c', world=2, stage='validate', category='fails_schema')

    groups = report.exclusion_groups()

    assert list(groups.columns) == [*EXCLUSION_COLUMNS, 'group']
    assert groups.groupby('asset_id')['group'].unique().map(list).to_dict() == {
        'a': ['every'],
        'b': ['some'],
        'c': ['some'],
        'd': ['dropped'],
    }
    assert list(groups.loc[groups['asset_id'] == 'c', 'world']) == [1, 1, 2]
    assert report.summary()['assets_excluded'] == {
        'total': 4,
        'dropped': 1,
        'every': 1,
        'some': 2,
    }

    # The groups are taken over the selected worlds, so a world written alone puts
    # every asset it excluded in 'every'.
    alone = report.exclusion_groups(worlds=(1,))
    assert set(alone.loc[alone['asset_id'] != 'd', 'group']) == {'every'}
    assert report.summary(worlds=(1,))['assets_excluded'] == {
        'total': 4,
        'dropped': 1,
        'every': 3,
        'some': 0,
    }


def test_the_groups_need_a_known_world_set() -> None:
    """Without a world count or a selection the groups are not counted."""
    report = new_report(11)
    report.record_exclusion('a', world=0, stage='screen', category='unsupported')

    assert report.summary()['assets_excluded'] == {
        'total': 1,
        'dropped': 0,
        'every': None,
        'some': None,
    }
    assert report.summary()['worlds'] == {'computed': None, 'written': None}
    with pytest.raises(ValueError, match='worlds are unknown'):
        report.exclusion_groups()


def test_the_summary_holds_timings_worlds_and_stages() -> None:
    """Seconds per stage and world, the world numbers and the stage order."""
    report = new_report(11)
    report.set_world_count(6)
    report.set_manifest_stages(['s1.2_footprints', 's2.2_nsi_join', 's4.1_view'])
    report.set_timing('s1.2_footprints', 1.5)
    report.set_timing('s5.1_structure', 3.0, world=0)
    report.set_timing('s5.1_structure', 2.0, world=1)
    report.set_timing('s5.1_structure', 2.5, world=0)
    report.set_timing('manifest', 0.25)

    summary = report.summary(worlds=(5, 2))

    assert summary['timings'] == [
        {'stage': 's1.2_footprints', 'world': None, 'seconds': 1.5},
        {'stage': 's5.1_structure', 'world': 0, 'seconds': 2.5},
        {'stage': 's5.1_structure', 'world': 1, 'seconds': 2.0},
        {'stage': 'manifest', 'world': None, 'seconds': 0.25},
    ]
    assert summary['worlds'] == {'computed': 6, 'written': [2, 5]}
    assert summary['manifest_stages'] == [
        's1.2_footprints',
        's2.2_nsi_join',
        's4.1_view',
    ]
    assert report.summary()['worlds']['written'] == [0, 1, 2, 3, 4, 5]


def test_save_writes_the_files_it_documents(tmp_path: Path) -> None:
    """The action rows, the exclusion rows and the summary read back as recorded."""
    report = new_report(11, settings={'n_worlds': 2})
    report.set_world_count(2)
    report.record_action(
        'a',
        STORIES_KEY,
        stage='redraw',
        action='redrawn',
        world=1,
        old=7,
        new=2,
        source='imputed',
    )
    report.record_exclusion(
        'b',
        world=0,
        stage='resolve',
        category='conflict',
        diagnosis='infeasible',
        detail='no structure type left to draw',
        resolvable_by=(YEAR_BUILT_KEY, BUILDING_TYPE_KEY),
    )
    report.record_exclusion(
        'c', world=1, stage='screen', category='no_plausible_value'
    )
    report.note('two observed features disagree on asset b')
    report.set_coverage({BLOCK_GROUP_KEY: 1.0})
    report.set_schema_check('passed')
    report.set_timing('s2.2_nsi_join', 4.0)

    report.save(tmp_path / 'run' / 'report.parquet')

    written = tmp_path / 'run'
    records = pd.read_parquet(written / 'report.parquet')
    pd.testing.assert_frame_equal(records, report.records, check_dtype=False)
    exclusions = pd.read_parquet(written / 'report_exclusions.parquet')
    assert list(exclusions.columns) == list(EXCLUSION_COLUMNS)
    assert list(exclusions['world']) == [0, 1]
    # Parquet gives the tuple back as an array.
    assert list(exclusions['resolvable_by'].iloc[0]) == [
        YEAR_BUILT_KEY,
        BUILDING_TYPE_KEY,
    ]
    assert list(exclusions['resolvable_by'].iloc[1]) == []
    summary = json.loads(
        (written / 'report_summary.json').read_text(encoding='utf-8')
    )
    assert summary == json.loads(json.dumps(report.summary()))
    assert summary['settings'] == {'n_worlds': 2}
    assert summary['notices'] == ['two observed features disagree on asset b']
    assert summary['coverage'] == {BLOCK_GROUP_KEY: 1.0}
    assert summary['schema_check'] == 'passed'
    assert summary['exclusions']['by_world'] == {
        '0': {'conflict': 1},
        '1': {'no_plausible_value': 1},
    }


def test_save_keeps_the_rows_of_the_selected_worlds(tmp_path: Path) -> None:
    """A selection of worlds writes their rows only, and a summary of them."""
    report = new_report(11)
    report.set_world_count(4)
    for world in range(4):
        report.record_action(
            'a',
            BUILDING_TYPE_KEY,
            stage='resolve',
            action='withheld',
            world=world,
        )
        report.record_exclusion(
            'b', world=world, stage='allocate', category='dropped'
        )
    report.record_exclusion('c', world=1, stage='screen', category='unsupported')

    report.save(tmp_path / 'report.parquet', worlds=(3, 1))

    records = pd.read_parquet(tmp_path / 'report.parquet')
    exclusions = pd.read_parquet(tmp_path / 'report_exclusions.parquet')
    summary = json.loads((tmp_path / 'report_summary.json').read_text('utf-8'))
    assert list(records['world']) == [1, 3]
    assert list(zip(exclusions['asset_id'], exclusions['world'])) == [
        ('b', 1),
        ('b', 3),
        ('c', 1),
    ]
    assert summary['worlds'] == {'computed': 4, 'written': [1, 3]}
    assert summary['actions']['by_action'] == {'withheld': 2}
    assert summary['exclusions'] == {
        'by_category': {'dropped': 2, 'unsupported': 1},
        'by_diagnosis': {'': 3},
        'by_world': {'1': {'dropped': 1, 'unsupported': 1}, '3': {'dropped': 1}},
        'total': 3,
    }
    assert summary['assets_excluded'] == {
        'total': 2,
        'dropped': 1,
        'every': 0,
        'some': 1,
    }


def test_a_boundary_keeps_the_rows_inside(tmp_path: Path) -> None:
    """set_boundary makes the report read the rows inside, unless keep_outside."""
    report = new_report(11)
    report.set_world_count(2)
    for asset_id in ('a', 'b'):
        report.record_action(
            asset_id, STORIES_KEY, stage='redraw', action='redrawn', world=0
        )
    report.record_exclusion('a', world=1, stage='screen', category='unsupported')
    report.record_exclusion('c', world=0, stage='allocate', category='dropped')
    report.record_exclusion('c', world=1, stage='allocate', category='dropped')
    whole = report.summary()
    report.set_boundary(['a', 'd'], footprints=4)

    report.save(tmp_path / 'report.parquet')

    assert list(report.exclusion_groups()['asset_id']) == ['a']
    assert len(report.exclusion_groups(keep_outside=True)) == 3
    assert len(report.records) == 2
    summary = report.summary()
    assert summary['actions']['by_action'] == {'redrawn': 1}
    assert summary['assets_excluded'] == {
        'total': 1,
        'dropped': 0,
        'every': 0,
        'some': 1,
    }
    assert summary['boundary'] == {'footprints': 4, 'inside': 2, 'outside': 2}
    assert summary['notices'] == [
        'The actions, exclusions and schema check count the 2 assets inside the '
        'boundary. The counts in the notices cover the whole area compiled unless a '
        'notice names the inside.'
    ]
    outside = report.summary(keep_outside=True)
    assert outside.pop('boundary') == summary['boundary']
    assert outside == whole
    records = pd.read_parquet(tmp_path / 'report.parquet')
    exclusions = pd.read_parquet(tmp_path / 'report_exclusions.parquet')
    assert list(records['asset_id']) == ['a']
    assert list(exclusions['asset_id']) == ['a']
    assert json.loads(
        (tmp_path / 'report_summary.json').read_text('utf-8')
    ) == json.loads(json.dumps(summary))


def test_schema_refusals_counted_of_the_assets_read() -> None:
    """The schema check counts the refusals inside, or all with keep_outside."""
    report = new_report(11)
    report.set_world_count(2)
    refused = pd.DataFrame({'asset_id': ['a', 'b', 'a'], 'world': [0, 0, 1]})
    report.set_schema_check({'dataset': 'd'}, refused=refused)

    assert report.summary()['schema_check'] == {
        'dataset': 'd',
        'excluded_by_world': {0: 2, 1: 1},
    }
    report.set_boundary(['a'], footprints=2)
    assert report.summary()['schema_check']['excluded_by_world'] == {0: 1, 1: 1}
    assert report.summary(keep_outside=True)['schema_check'][
        'excluded_by_world'
    ] == {
        0: 2,
        1: 1,
    }
    with pytest.raises(ValueError, match='fewer than the 1 assets'):
        report.set_boundary(['a'], footprints=0)


def test_story_counts_in_the_summary(tmp_path: Path) -> None:
    """The story counts changed are held as given, and the RES1 buildings as read."""
    report = new_report(11)
    report.set_world_count(1)
    report.set_boundary(['a', 'b'], footprints=3)
    assert 'story_counts' not in report.summary()
    report.set_story_counts(
        {'nsi': {'floored': 2}, 'footprint': {'floored': 1, 'missing': np.int64(3)}},
        4,
        pd.DataFrame(
            {'asset_id': ['a', 'b', 'c'], 'from_height': [True, False, True]}
        ),
    )
    assert report.summary()['story_counts'] == {
        'changed_at_entry': {
            'footprint': {'floored': 1, 'missing': 3},
            'nsi': {'floored': 2, 'missing': 0},
        },
        'nsi_res1_above_limit': {'limit': 4, 'buildings': 2, 'from_height': 1},
    }
    outside = report.summary(keep_outside=True)['story_counts']
    assert outside['nsi_res1_above_limit'] == {
        'limit': 4,
        'buildings': 3,
        'from_height': 2,
    }
    report.save(tmp_path / 'report.parquet')
    saved = json.loads(
        (tmp_path / 'report_summary.json').read_text(encoding='utf-8')
    )
    assert saved['story_counts'] == report.summary()['story_counts']


@pytest.mark.parametrize(
    ('changed', 'columns', 'words'),
    [
        ({'nsi': {'drawn': 1}}, STORY_COUNT_RES1_COLUMNS, 'kinds'),
        ({'nsi': {'floored': -1}}, STORY_COUNT_RES1_COLUMNS, 'whole number'),
        ({'nsi': {'missing': 1.5}}, STORY_COUNT_RES1_COLUMNS, 'whole number'),
        ({'nsi': {'floored': 1}}, ['asset_id'], 'from_height'),
    ],
)
def test_story_counts_refused(changed: dict, columns: list[str], words: str) -> None:
    """An unknown kind, a count that is not whole and a short frame are refused."""
    frame = pd.DataFrame(columns=list(columns))
    with pytest.raises(ValueError, match=words):
        new_report(11).set_story_counts(changed, 4, frame)


def test_save_without_actions_writes_the_other_two_files(tmp_path: Path) -> None:
    """Without the action rows, the exclusions and the summary are written alone."""
    report = new_report(11)
    report.set_world_count(1)
    report.record_exclusion('c', world=0, stage='screen', category='conflict')

    report.save(tmp_path / 'report.parquet', actions=False)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'report_exclusions.parquet',
        'report_summary.json',
    ]
    assert list(
        pd.read_parquet(tmp_path / 'report_exclusions.parquet')['asset_id']
    ) == ['c']


def test_an_empty_report_saves(tmp_path: Path) -> None:
    """A report holding nothing saves, with the columns of its frames."""
    report = new_report(11)

    report.save(tmp_path / 'empty.parquet')

    assert list(pd.read_parquet(tmp_path / 'empty.parquet').columns) == list(
        RECORD_COLUMNS
    )
    assert pd.read_parquet(tmp_path / 'empty_exclusions.parquet').empty


@pytest.fixture
def local_report() -> CompilationReport:
    """
    Return a report of two worlds holding six local records.

    Returns:
        CompilationReport:
            The report, after ``set_local``.
    """
    report = new_report(11)
    report.set_world_count(2)
    # c is dropped, d excluded in world 1 only and e in both.
    for world in (0, 1):
        report.record_exclusion(
            'c', world=world, stage='allocate', category='dropped', detail='small'
        )
        report.record_exclusion(
            'e', world=world, stage='validate', category='fails_schema'
        )
    report.record_exclusion('d', world=1, stage='screen', category='unsupported')
    # Per record: its asset, match, rekeyed, occupancy group, states_use, claim and
    # masked_nsi, then its tier and units in worlds 0 and 1. L1 and L2 share a merged
    # asset; L3 is a claim in world 1 only.
    rows = {
        'L1': ('a', 'outline', False, None, True, (False, False), False),
        'L2': ('a', 'overture_id', True, None, True, (False, False), True),
        'L3': ('b', 'none', False, 'NONRESIDENTIAL', False, (False, True), False),
        'L4': (
            'c',
            'outline',
            False,
            'NONRESIDENTIAL',
            False,
            (False, False),
            False,
        ),
        'L5': ('d', 'outline', False, 'RES4', True, (False, False), False),
        'L6': ('e', 'outline', False, 'HOUSING', True, (False, False), False),
    }
    outcomes = {
        'L1': (('housing', 4), ('housing', 4)),
        'L2': (('housing', 4), ('housing', 4)),
        'L3': (('housing', 2), ('nonresidential', None)),
        'L4': ((None, None), (None, None)),
        'L5': (('lodging', 120), ('lodging', 120)),
        'L6': (('housing', 1), ('housing', 1)),
    }
    records = pd.DataFrame(
        [
            {
                'asset_id': asset_id,
                'local_id': local_id,
                'world': world,
                'match': match,
                'rekeyed': rekeyed,
                'occupancy_group': group,
                'states_use': states_use,
                'claim': claim[world],
                'masked_nsi': masked,
                'tier': outcomes[local_id][world][0],
                'units': outcomes[local_id][world][1],
            }
            for local_id, (
                asset_id,
                match,
                rekeyed,
                group,
                states_use,
                claim,
                masked,
            ) in rows.items()
            for world in (0, 1)
        ],
        dtype=object,
    )
    values = pd.DataFrame(
        [
            ('L1', 'a', 'OccupancyClass', False, False, 'equal'),
            ('L2', 'a', 'OccupancyClass', True, False, 'differs'),
            ('L5', 'd', 'OccupancyClass', False, False, None),
            ('L1', 'a', 'NumberOfUnits', False, True, None),
            ('L4', 'c', 'NumberOfStories', False, False, None),
            ('L3', 'b', 'NumberOfStories', False, False, 'differs'),
        ],
        columns=['local_id', 'asset_id', 'feature', 'set_aside', 'withheld', 'nsi'],
    )
    nsi = pd.DataFrame(
        [
            (1, 'a', 'compatible', True, 2.0),
            (2, 'a', 'compatible', True, None),
            (3, 'b', 'masked', True, 3.5),
            (4, None, 'unlinked', False, 1.0),
            (5, 'f', 'compatible', False, 1.0),
        ],
        columns=['fd_id', 'asset_id', 'placement', 'local', 'units'],
    )
    # Each local height is on an asset of one record; z holds no record.
    heights = pd.DataFrame(
        [
            ('d', 'sbfo', 2, False, None),
            ('b', 'sbfo', 1, True, 'nsi'),
            ('e', 'sbfo', None, False, None),
            ('z', 'sbfo', 1, True, None),
        ],
        columns=['asset_id', 'height_source', 'stories', 'written', 'replaced'],
    )
    report.set_local(
        records,
        values,
        sources=[{'source': 'city', 'kept': 6, 'outside': 0}],
        footprints={
            'kept': 5,
            'outline': 1,
            'overture_id': 1,
            'overlap': 0,
            'remainders': 0,
        },
        nsi=nsi,
        heights=heights,
    )
    return report


def test_the_local_section_counts_the_local_records(
    local_report: CompilationReport,
) -> None:
    """set_local gives the summary a local section with every count it documents."""
    local = local_report.summary()['local']
    assert local == {
        'sources': [{'source': 'city', 'kept': 6, 'outside': 0}],
        'footprints': {
            'kept': 5,
            'removed': {'outline': 1, 'overture_id': 1, 'overlap': 0},
            'remainders': 0,
        },
        'nsi': {
            'compatible': {'points': 3, 'units': 3.0},
            'compatible_local': {'points': 2, 'units': 2.0},
            'masked': {'points': 1, 'units': 3.5},
            'unlinked': {'points': 1, 'units': 1.0},
        },
        'records': 6,
        'match': {'none': 1, 'outline': 4, 'overture_id': 1},
        'rekeyed': 1,
        'claims': 1,
        'masked_nsi': 1,
        'states_no_use': 2,
        'excluded': {
            'every': 1,
            'some': 1,
            'by_stage': {
                'screen': {'unsupported': 1},
                'validate': {'fails_schema': 1},
            },
        },
        'by_group': {
            'HOUSING': {
                'records': 1,
                'by_world': {
                    world: {
                        'housing': 1,
                        'lodging': 0,
                        'none': 0,
                        'nonresidential': 0,
                    }
                    for world in (0, 1)
                },
            },
            'NONRESIDENTIAL': {
                'records': 2,
                'by_world': {
                    0: {'housing': 1, 'lodging': 0, 'none': 1, 'nonresidential': 0},
                    1: {'housing': 0, 'lodging': 0, 'none': 1, 'nonresidential': 1},
                },
            },
            'RES4': {
                'records': 1,
                'by_world': {
                    world: {
                        'housing': 0,
                        'lodging': 1,
                        'none': 0,
                        'nonresidential': 0,
                    }
                    for world in (0, 1)
                },
            },
        },
        # The building of L1 and L2 counts once, d's only in world 0, where it is
        # not excluded, and e's in neither.
        'units': {
            0: {'housing': 6.0, 'lodging': 120.0},
            1: {'housing': 4.0, 'lodging': 0.0},
        },
        'heights': {'given': 3, 'stories': 2, 'written': 1, 'replaced_nsi': 1},
        'values': {
            'NumberOfStories': {
                'given': 2,
                'kept': 1,
                'dropped': 1,
                'set_aside': 0,
                'withheld': 0,
                'nsi_equal': 0,
                'nsi_differs': 1,
            },
            'NumberOfUnits': {
                'given': 1,
                'kept': 0,
                'dropped': 0,
                'set_aside': 0,
                'withheld': 1,
                'nsi_equal': 0,
                'nsi_differs': 0,
            },
            'OccupancyClass': {
                'given': 3,
                'kept': 2,
                'dropped': 0,
                'set_aside': 1,
                'withheld': 0,
                'nsi_equal': 1,
                'nsi_differs': 1,
            },
        },
    }


def test_the_local_section_follows_the_selection(
    local_report: CompilationReport, tmp_path: Path
) -> None:
    """The local section counts the assets and worlds read, and save writes it."""
    whole = local_report.summary()['local']
    first = local_report.summary(worlds=[0])['local']
    assert first['claims'] == 0
    assert list(first['units']) == [0]
    assert list(first['by_group']['NONRESIDENTIAL']['by_world']) == [0]
    assert first['excluded']['every'] == 1
    assert first['excluded']['some'] == 0
    assert local_report.summary(worlds=[1])['local']['claims'] == 1

    local_report.set_boundary(['a', 'b', 'c'], footprints=6)
    inside = local_report.summary()['local']
    assert inside['records'] == 4
    assert inside['excluded'] == {'every': 0, 'some': 0, 'by_stage': {}}
    assert inside['units'][0] == {'housing': 6.0, 'lodging': 0.0}
    assert inside['nsi'] == whole['nsi']
    assert local_report.summary(keep_outside=True)['local'] == whole

    local_report.save(tmp_path / 'report.parquet')
    saved = json.loads((tmp_path / 'report_summary.json').read_text('utf-8'))
    assert saved['local'] == json.loads(json.dumps(inside))


def test_the_local_section_needs_set_local_and_its_columns() -> None:
    """Only set_local gives a local section, and a frame lacking a column raises."""
    report = new_report(11)
    report.set_world_count(2)
    assert 'local' not in report.summary()
    records = pd.DataFrame(columns=list(LOCAL_RECORD_COLUMNS[:6]))
    with pytest.raises(
        ValueError, match=r"records lacks the columns \['states_use'"
    ):
        report.set_local(records, pd.DataFrame())
    full = pd.DataFrame(columns=list(LOCAL_RECORD_COLUMNS))
    with pytest.raises(ValueError, match=r"values lacks the columns \['local_id'"):
        report.set_local(full, pd.DataFrame())
    report.set_local(full, pd.DataFrame(columns=list(LOCAL_VALUE_COLUMNS)))
    local = report.summary()['local']
    assert local['records'] == 0
    assert local['footprints'] == {}
    assert local['units'] == {
        0: {'housing': 0.0, 'lodging': 0.0},
        1: {'housing': 0.0, 'lodging': 0.0},
    }
    assert local['nsi']['unlinked'] == {'points': 0, 'units': 0.0}
    assert local['values'] == {}


def test_set_local_refuses_values_and_counts_it_does_not_know() -> None:
    """A value outside a column's values, or footprints without a count, raises."""
    report = new_report(11)
    report.set_world_count(1)
    row = dict.fromkeys(LOCAL_RECORD_COLUMNS)
    row.update(asset_id='a', local_id='L1', world=0, match='id')
    values = pd.DataFrame(columns=list(LOCAL_VALUE_COLUMNS))
    with pytest.raises(
        ValueError, match=r"tier of the frame records holds \['home'"
    ):
        report.set_local(pd.DataFrame([{**row, 'tier': 'home'}]), values)
    with pytest.raises(
        ValueError, match=r"footprints lacks the counts \['remainders'"
    ):
        report.set_local(
            pd.DataFrame([row]),
            values,
            footprints={'kept': 1, 'outline': 0, 'overture_id': 0, 'overlap': 0},
        )
    # A flag that a merge leaves missing reads as false.
    report.set_local(
        pd.DataFrame([{**row, 'claim': np.nan, 'rekeyed': np.nan}]), values
    )
    local = report.summary()['local']
    assert (local['claims'], local['rekeyed']) == (0, 0)


def unit_maximum_frames() -> dict[str, pd.DataFrame]:
    """
    Return the four frames of ``set_unit_maximum`` for a run of two worlds.

    Returns:
        dict[str, pandas.DataFrame]:
            The frames, by the name of the argument that takes each.
    """
    # n1, n2 and n4 are cut in every world, n3 in world 1 only and n5 in world 0
    # only; n2 and n4 become RES1.
    nsi_cut = pd.DataFrame(
        [
            ('n1', None, 10, 3, 'RES3D', 'RES3B'),
            ('n2', None, 3, 1, 'RES3B', 'RES1'),
            ('n3', 1, 4, 2, 'RES3B', 'RES3A'),
            ('n4', None, 2, 1, 'RES3A', 'RES1'),
            ('n5', 0, 4, 2, 'RES3B', 'RES3A'),
        ],
        columns=list(UNIT_MAXIMUM_NSI_CUT_COLUMNS),
    )
    # L1's unit count is cut in both worlds, L2's in world 1 only, and L3's
    # occupancy class is lowered in both.
    local_cut = pd.DataFrame(
        [
            ('a', 'L1', 0, 'NumberOfUnits', 8, 4, 4),
            ('a', 'L1', 1, 'NumberOfUnits', 8, 4, 4),
            ('b', 'L2', 1, 'NumberOfUnits', 6, 2, 2),
            ('c', 'L3', 0, 'OccupancyClass', 'RES3C', 'RES3A', 2),
            ('c', 'L3', 1, 'OccupancyClass', 'RES3C', 'RES3A', 2),
        ],
        columns=list(UNIT_MAXIMUM_LOCAL_CUT_COLUMNS),
    )
    no_room = pd.DataFrame([(7, 6.0)], columns=list(UNIT_MAXIMUM_NO_ROOM_COLUMNS))
    over_capacity = pd.DataFrame(
        [
            ('bg1', 0, '5-9', 4.0),
            ('bg1', 0, '2', 2.0),
            ('bg1', 1, '5-9', 4.0),
            ('bg2', 1, '10-19', 12.0),
        ],
        columns=list(UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS),
    )
    return {
        'nsi_cut': nsi_cut,
        'local_cut': local_cut,
        'no_room': no_room,
        'over_capacity': over_capacity,
    }


def unit_maximum_notice(summary: dict) -> str | None:
    """
    Return the notice of the unit maximum among a summary's notices.

    Args:
        summary (dict):
            A summary of :meth:`CompilationReport.summary`.

    Returns:
        str or None:
            The notice, or ``None`` where the summary holds none.
    """
    found = [n for n in summary['notices'] if n.startswith('Unit counts above')]
    return found[0] if found else None


def test_the_unit_maximum_in_the_summary(tmp_path: Path) -> None:
    """Counts are per world read, no_room once; set_boundary limits only the cuts."""
    report = new_report(11)
    report.set_world_count(2)
    assert 'unit_maximum' not in report.summary()
    report.set_unit_maximum(300, **unit_maximum_frames())
    whole = report.summary()['unit_maximum']
    assert whole == {
        'min_unit_area_sqft': 300.0,
        'nsi_cut': {
            world: {'buildings': 4, 'units_removed': 12.0, 'res1': 2}
            for world in (0, 1)
        },
        'local_cut': {
            0: {
                'NumberOfUnits': {'records': 1, 'units_removed': 4.0},
                'OccupancyClass': {'records': 1, 'units_held': 2.0},
            },
            1: {
                'NumberOfUnits': {'records': 2, 'units_removed': 8.0},
                'OccupancyClass': {'records': 1, 'units_held': 2.0},
            },
        },
        'no_room': {'points': 1, 'units': 6.0},
        'over_capacity': {
            0: {'units': 6.0, 'block_groups': 1, 'by_block_group': {'bg1': 6.0}},
            1: {
                'units': 16.0,
                'block_groups': 2,
                'by_block_group': {'bg1': 4.0, 'bg2': 12.0},
            },
        },
    }
    second = report.summary(worlds=[1])['unit_maximum']
    assert [list(second[key]) for key in ('nsi_cut', 'local_cut')] == [[1], [1]]
    assert second['over_capacity'] == {1: whole['over_capacity'][1]}

    report.set_boundary(['a', 'b', 'n1', 'n2', 'n3'], footprints=8)
    inside = report.summary()['unit_maximum']
    assert inside['nsi_cut'] == {
        0: {'buildings': 2, 'units_removed': 9.0, 'res1': 1},
        1: {'buildings': 3, 'units_removed': 11.0, 'res1': 1},
    }
    assert inside['local_cut'][1]['OccupancyClass'] == {
        'records': 0,
        'units_held': 0.0,
    }
    assert inside['no_room'] == whole['no_room']
    assert inside['over_capacity'] == whole['over_capacity']
    assert report.summary(keep_outside=True)['unit_maximum'] == whole

    report.save(tmp_path / 'report.parquet')
    saved = json.loads((tmp_path / 'report_summary.json').read_text('utf-8'))
    assert saved['unit_maximum'] == json.loads(json.dumps(inside))


def test_the_unit_maximum_notice_gives_the_worlds() -> None:
    """The notice gives a range where the worlds differ, or the one world read."""
    report = new_report(11)
    report.set_world_count(2)
    report.set_unit_maximum(300, **unit_maximum_frames())
    # The notice counts the whole area, whatever the boundary.
    report.set_boundary(['a'], footprints=8)
    both = unit_maximum_notice(report.summary())
    assert both.startswith(
        "Unit counts above what a building's gross area holds at 300"
    )
    assert 'lost 12 NSI housing units to the cut' in both
    assert 'became RES1. ' in both
    assert '1 to 2 local unit counts lost 4 to 8 housing units' in both
    assert 'and 1 local occupancy class was lowered (the range over the 2' in both
    assert '1 NSI point with 6 housing units' in both
    assert '6 to 16 housing units in 1 to 2 block groups' in both
    assert 'Units cut or left unlinked return' in both
    first = unit_maximum_notice(report.summary(worlds=[1]))
    assert 'became RES1 (world 1).' in first
    assert '2 local unit counts lost 8 housing units' in first
    frames = {
        **unit_maximum_frames(),
        'no_room': unit_maximum_frames()['no_room'][:0],
    }
    report.set_unit_maximum(300, **frames)
    assert 'Units cut return' in unit_maximum_notice(report.summary())


def test_no_unit_maximum_notice_where_every_count_is_zero() -> None:
    """With nothing cut or left unplaced, the counts are 0 and there is no notice."""
    report = new_report(11)
    report.set_world_count(1)
    frames = {name: frame.iloc[:0] for name, frame in unit_maximum_frames().items()}
    report.set_unit_maximum(300, **frames)
    summary = report.summary()
    assert summary['unit_maximum']['nsi_cut'] == {
        0: {'buildings': 0, 'units_removed': 0.0, 'res1': 0}
    }
    assert summary['unit_maximum']['no_room'] == {'points': 0, 'units': 0.0}
    assert unit_maximum_notice(summary) is None
    frames['no_room'] = unit_maximum_frames()['no_room']
    report.set_unit_maximum(300, **frames)
    notice = unit_maximum_notice(report.summary())
    assert 'with 6 housing units stays unlinked' in notice
    assert 'stays unlinked for lack of room. Units cut' in notice
    assert not any(words in notice for words in ('lost', 'local', 'units in'))


@pytest.mark.parametrize(
    ('name', 'frame', 'words'),
    [
        (
            'nsi_cut',
            pd.DataFrame(columns=list(UNIT_MAXIMUM_NSI_CUT_COLUMNS[:4])),
            r"nsi_cut lacks the columns \['class_before', 'class_after'\]",
        ),
        (
            'over_capacity',
            pd.DataFrame(columns=['block_group', 'units']),
            r"over_capacity lacks the columns \['world', 'bin'\]",
        ),
        (
            'local_cut',
            pd.DataFrame(
                [('a', 'L1', 0, 'NumberOfStories', 3, 2, 4)],
                columns=list(UNIT_MAXIMUM_LOCAL_CUT_COLUMNS),
            ),
            r"feature of the frame local_cut holds \['NumberOfStories'\]",
        ),
    ],
)
def test_set_unit_maximum_refuses_a_frame_it_cannot_count(
    name: str, frame: pd.DataFrame, words: str
) -> None:
    """A frame without its columns, or a feature that no cut lowers, is refused."""
    frames = {**unit_maximum_frames(), name: frame}
    report = new_report(11)
    report.set_world_count(1)
    with pytest.raises(ValueError, match=words):
        report.set_unit_maximum(300, **frames)


@pytest.mark.parametrize('limit', [0, -1.0, math.inf, math.nan, True, '300'])
def test_set_unit_maximum_refuses_a_limit(limit: object) -> None:
    """A min_unit_area_sqft that is not a finite number above zero is refused."""
    report = new_report(11)
    report.set_world_count(1)
    with pytest.raises(ValueError, match='finite number above zero'):
        report.set_unit_maximum(limit, **unit_maximum_frames())


def test_set_unit_maximum_needs_the_world_count() -> None:
    """The unit maximum is refused before the report holds a world count."""
    with pytest.raises(ValueError, match='no world count'):
        new_report(11).set_unit_maximum(300, **unit_maximum_frames())


def test_save_logs_writes_each_log_by_name(tmp_path: Path) -> None:
    """Each log is written under its name; a selection filters world columns."""
    report = new_report(11)
    per_world = pd.DataFrame({'asset_id': ['a', 'a', 'b'], 'world': [0, 1, 2]})
    once = pd.DataFrame({'asset_id': ['a', 'b'], 'tie': [True, False]})

    report.save_logs(
        tmp_path / 'logs', 'run', {'pair_redraw': per_world, 'ties': once}
    )
    report.save_logs(
        tmp_path / 'some',
        'run',
        {'pair_redraw': per_world, 'ties': once},
        worlds=(0, 2),
    )

    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / 'logs' / 'run_pair_redraw.parquet'), per_world
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / 'some' / 'run_ties.parquet'), once
    )
    assert list(
        pd.read_parquet(tmp_path / 'some' / 'run_pair_redraw.parquet')['world']
    ) == [0, 2]
    # A row without a world holds in every world, and a selection keeps it.
    cuts = pd.DataFrame(
        {'asset_id': ['a', 'b'], 'world': pd.array([None, 1], dtype='Int64')}
    )
    report.save_logs(tmp_path / 'cuts', 'run', {'unit_cut': cuts}, worlds=(0, 2))
    kept = pd.read_parquet(tmp_path / 'cuts' / 'run_unit_cut.parquet')
    assert list(kept['asset_id']) == ['a']


def test_save_logs_refuses_a_name_that_is_a_path(tmp_path: Path) -> None:
    """A log name holding a directory is refused before anything is written."""
    report = new_report(11)

    with pytest.raises(ValueError, match='plain file name'):
        report.save_logs(tmp_path / 'logs', 'run', {'../join': pd.DataFrame()})

    assert not (tmp_path / 'logs').exists()


@pytest.mark.parametrize('name', ['report', 'report_exclusions'])
def test_save_logs_refuses_the_report_file_names(tmp_path: Path, name: str) -> None:
    """A log named as one of the report's own files is refused."""
    report = new_report(11)

    with pytest.raises(ValueError, match='overwrite the files of a report'):
        report.save_logs(tmp_path, 'run', {name: pd.DataFrame({'world': [0]})})

    assert not (tmp_path / f'run_{name}.parquet').exists()


def test_discovered_and_exported() -> None:
    """The Importer finds the class, and the package exports it."""
    assert Importer().get_class('CompilationReport') is CompilationReport
    assert 'CompilationReport' in brails.compilers.__all__
    assert brails.compilers.CompilationReport is CompilationReport
