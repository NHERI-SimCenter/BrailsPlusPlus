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

"""Tests for the extended Hazus EQ rulesets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from brails.inferers.hazus_inferer_earthquake.hazus_rulesets import (
    WEST_COAST,
    get_hazus_general_type_membership,
    get_hazus_height_classes_by_type,
    get_hazus_occ_type_mapping,
    get_hazus_sampling_height_band,
    get_hazus_sampling_height_bands,
    get_hazus_state_region_mapping,
    get_hazus_story_count,
    get_hazus_within_type_splits,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

STRUCTURE_TYPES = [
    'W1',
    'W2',
    'S1',
    'S2',
    'S3',
    'S4',
    'S5',
    'C1',
    'C2',
    'C3',
    'PC1',
    'PC2',
    'RM1',
    'RM2',
    'URM',
    'MH',
]

FULL_GRID = {'Low-Rise': (1, 3), 'Mid-Rise': (4, 7), 'High-Rise': (8, None)}

BANDS = ('low_rise', 'mid_rise', 'high_rise')


def _walk_vectors(
    node: dict | list, band: str | None
) -> Iterator[tuple[str | None, list]]:
    """Yield (band, weight vector) leaves of a nested weights entry."""
    if isinstance(node, list):
        yield band, node
        return
    for key, child in node.items():
        yield from _walk_vectors(child, key if key in BANDS else band)


# ---------------------------------------------------------------------
# get_hazus_occ_type_mapping


def test_weight_vectors_align_with_their_type_lists() -> None:
    """Every weight vector is empty or as long as its band's type list."""
    type_lists, type_weights = get_hazus_occ_type_mapping()
    for region, occupancies in type_weights.items():
        for occupancy, entry in occupancies.items():
            start = 'RES1' if occupancy == 'RES1' else None
            for band, vector in _walk_vectors(entry, start):
                assert band is not None, (region, occupancy)
                expected = len(type_lists[region][band])
                assert len(vector) in (0, expected), (
                    region,
                    occupancy,
                    band,
                )


def test_a_row_printed_without_values_is_held_empty() -> None:
    """Every weight vector that is not empty carries weight."""
    _, type_weights = get_hazus_occ_type_mapping()
    for region, occupancies in type_weights.items():
        for occupancy, entry in occupancies.items():
            for band, vector in _walk_vectors(entry, None):
                assert not vector or sum(vector) > 0, (region, occupancy, band)
    for region in ('Mid-West', 'East Coast'):
        assert type_weights[region]['COM9']['mid_rise'] == []


# ---------------------------------------------------------------------
# get_hazus_sampling_height_bands


def test_sampling_bands_split_at_three_and_seven() -> None:
    """Pin the Appendix A bands: 1-3, 4-7, and 8 with no upper bound."""
    assert get_hazus_sampling_height_bands() == {
        'low_rise': (1, 3),
        'mid_rise': (4, 7),
        'high_rise': (8, None),
    }


def test_a_story_count_selects_its_story_band() -> None:
    """Three and four stories, and seven and eight, fall in adjacent bands."""
    assert get_hazus_sampling_height_band(3) == 'low_rise'
    assert get_hazus_sampling_height_band(4) == 'mid_rise'
    assert get_hazus_sampling_height_band(7) == 'mid_rise'
    assert get_hazus_sampling_height_band(8) == 'high_rise'
    with pytest.raises(ValueError, match='No story band'):
        get_hazus_sampling_height_band(0)


@pytest.mark.parametrize(('value', 'count'), [(10, 10), (10.0, 10), ('10', 10)])
def test_a_story_count_is_read_as_float_reads_it(value: object, count: int) -> None:
    """Numbers and numeric strings read as whole story counts."""
    assert get_hazus_story_count(value) == count


@pytest.mark.parametrize(
    ('value', 'error'),
    [
        ('ten', TypeError),
        (None, TypeError),
        (0, ValueError),
        (9.5, ValueError),
        (float('nan'), ValueError),
    ],
)
def test_an_unusable_story_count_raises(value: object, error: type) -> None:
    """A value float cannot read, or no whole count of one or more, raises."""
    with pytest.raises(error):
        get_hazus_story_count(value)


def test_sampling_band_names_key_the_weight_tables() -> None:
    """Every band name indexes the type lists of every region group."""
    type_lists, _ = get_hazus_occ_type_mapping()
    for region_lists in type_lists.values():
        for band in get_hazus_sampling_height_bands():
            assert band in region_lists


# ---------------------------------------------------------------------
# get_hazus_height_classes_by_type


def test_height_class_map_covers_every_structure_type() -> None:
    """The Table 5-1 map has exactly the 16 Hazus structure types."""
    assert set(get_hazus_height_classes_by_type()) == set(STRUCTURE_TYPES)


def test_height_free_types_have_no_height_class() -> None:
    """W1, W2, S3, PC1, and MH carry no height class."""
    height_free = {
        name
        for name, classes in get_hazus_height_classes_by_type().items()
        if classes is None
    }
    assert height_free == {'W1', 'W2', 'S3', 'PC1', 'MH'}


def test_urm_splits_at_two_stories() -> None:
    """URM is Low-Rise through 2 stories and Mid-Rise from 3 up."""
    assert get_hazus_height_classes_by_type()['URM'] == {
        'Low-Rise': (1, 2),
        'Mid-Rise': (3, None),
    }


def test_rm1_mid_rise_absorbs_taller_buildings() -> None:
    """RM1 has no High-Rise class; Mid-Rise runs from 4 stories up."""
    assert get_hazus_height_classes_by_type()['RM1'] == {
        'Low-Rise': (1, 3),
        'Mid-Rise': (4, None),
    }


def test_remaining_types_use_the_full_grid() -> None:
    """All other classed types split at 1-3, 4-7, and 8 and up."""
    height_classes = get_hazus_height_classes_by_type()
    for name in ['S1', 'S2', 'S4', 'S5', 'C1', 'C2', 'C3', 'PC2', 'RM2']:
        assert height_classes[name] == FULL_GRID


def test_height_class_bands_are_contiguous_from_one() -> None:
    """Each classed type covers every story count from 1 with no gaps."""
    for classes in get_hazus_height_classes_by_type().values():
        if classes is None:
            continue
        bands = list(classes.values())
        assert bands[0][0] == 1
        for lower, upper in zip(bands, bands[1:]):
            assert upper[0] == lower[1] + 1
        assert bands[-1][1] is None


def test_full_grid_entries_do_not_alias() -> None:
    """Mutating one type's class dict leaves the other types intact."""
    height_classes = get_hazus_height_classes_by_type()
    height_classes['S1']['Low-Rise'] = (0, 0)
    assert height_classes['S2']['Low-Rise'] == (1, 3)


# ---------------------------------------------------------------------
# get_hazus_general_type_membership


def test_membership_matches_the_contract() -> None:
    """Pin the general class members, with precast under C."""
    assert get_hazus_general_type_membership() == {
        'W': ['W1', 'W2'],
        'S': ['S1', 'S2', 'S3', 'S4', 'S5'],
        'C': ['C1', 'C2', 'C3', 'PC1', 'PC2'],
        'M': ['RM1', 'RM2', 'URM'],
        'MH': ['MH'],
    }


def test_membership_partitions_the_structure_types() -> None:
    """The general classes cover all 16 types with no overlap."""
    membership = get_hazus_general_type_membership()
    members = [name for group in membership.values() for name in group]
    assert sorted(members) == sorted(STRUCTURE_TYPES)
    assert len(members) == len(set(members))


def test_type_lists_stay_within_the_structure_types() -> None:
    """Every type in the Appendix A row sets is a known structure type."""
    type_lists, _ = get_hazus_occ_type_mapping()
    for region_lists in type_lists.values():
        for row in region_lists.values():
            assert set(row) <= set(STRUCTURE_TYPES)


# ---------------------------------------------------------------------
# get_hazus_within_type_splits

REGIONS = (WEST_COAST, 'Mid-West', 'East Coast')


def _split_cells(region: str = WEST_COAST) -> Iterator[tuple[str, str, str, dict]]:
    """Yield (occupancy class, story band, era, split) for each split of a region."""
    for occupancy, bands in get_hazus_within_type_splits()[region].items():
        for band, eras in bands.items():
            for era, split in eras.items():
                yield occupancy, band, era, split


@pytest.mark.parametrize('region', REGIONS)
def test_within_type_splits_cover_only_building_types_without_weight(
    region: str,
) -> None:
    """A building type with a split outside RES1 has no weight in its printed row."""
    type_lists, type_weights = get_hazus_occ_type_mapping()
    membership = get_hazus_general_type_membership()
    for occupancy, band, era, split in _split_cells(region):
        if occupancy == 'RES1':
            continue
        cell = type_weights[region][occupancy][band]
        row = dict(zip(type_lists[region][band], cell[era] if era else cell))
        assert row, (occupancy, band, era)
        assert set(split) <= set(row)
        for members in membership.values():
            listed = [name for name in members if name in split]
            if not listed:
                continue
            assert sum(row[name] for name in listed) == 0, (occupancy, band, era)
            assert set(listed) == set(members) & set(row)
            assert sum(split[name] for name in listed) == 100


def test_industrial_wood_without_weight_splits_to_w2() -> None:
    """The low-rise industrial cells without wood weight print W2 100 within wood."""
    wood = {
        (occupancy, band, era): split
        for occupancy, band, era, split in _split_cells()
        if set(split) & {'W1', 'W2'}
    }
    assert wood == {
        ('IND3', 'low_rise', '1950_to_1970'): {'W1': 0, 'W2': 100},
        ('IND4', 'low_rise', '1950_to_1970'): {'W1': 0, 'W2': 100},
        ('IND5', 'low_rise', '1950_to_1970'): {'W1': 0, 'W2': 100},
        ('IND5', 'low_rise', 'pre_1950'): {'W1': 0, 'W2': 100},
    }


def test_res1_splits_concrete_to_c2_in_every_era() -> None:
    """The RES1 split gives C2 100 in each era, where California gives C2 none."""
    type_lists, type_weights = get_hazus_occ_type_mapping()
    position = type_lists['West Coast']['RES1'].index('C2')
    splits = get_hazus_within_type_splits()[WEST_COAST]['RES1']
    assert splits == {
        '': {era: {'C2': 100} for era in ('pre_1950', '1950_to_1970', 'post_1970')}
    }
    for era in splits['']:
        assert type_weights['West Coast']['RES1'][era]['California'][position] == 0


def test_the_within_type_splits_number_36() -> None:
    """36 splits are held, and none for GOV2 steel."""
    membership = get_hazus_general_type_membership()
    held = {
        (occupancy, band, era, building_type)
        for occupancy, band, era, split in _split_cells()
        for building_type, members in membership.items()
        if set(members) & set(split)
    }
    assert len(held) == 36
    assert ('GOV2', 'low_rise', '1950_to_1970', 'S') not in held
    splits = get_hazus_within_type_splits()[WEST_COAST]
    mid_rise = splits['IND4']['mid_rise']['1950_to_1970']
    assert {name: mid_rise[name] for name in ('S1', 'S2', 'S4', 'S5')} == {
        'S1': 36,
        'S2': 18,
        'S4': 46,
        'S5': 0,
    }
    assert {name: mid_rise[name] for name in ('RM1', 'RM2', 'URM')} == {
        'RM1': 75,
        'RM2': 25,
        'URM': 0,
    }
    assert splits['RES6']['low_rise']['post_1970']['S4'] == 50
    for era in ('pre_1950', '1950_to_1970', 'post_1970'):
        assert splits['EDU2']['high_rise'][era] == {'RM2': 100}


@pytest.mark.parametrize(('region', 'count'), [('Mid-West', 21), ('East Coast', 2)])
def test_the_one_era_regions_hold_their_splits_under_one_era(
    region: str, count: int
) -> None:
    """The Mid-West holds 21 splits and the East Coast 2, under the era ``''``."""
    membership = get_hazus_general_type_membership()
    held = {
        (occupancy, band, building_type)
        for occupancy, band, era, split in _split_cells(region)
        if era == ''
        for building_type, members in membership.items()
        if set(members) & set(split)
    }
    assert len(held) == count
    assert len(list(_split_cells(region))) == len({cell[:2] for cell in held})
    assert {cell for cell in held if cell[0] == 'RES1'} == (
        {('RES1', '', 'C'), ('RES1', '', 'M')}
        if region == 'Mid-West'
        else {('RES1', '', 'C')}
    )


def test_spot_values_of_the_mid_west_and_east_coast_splits() -> None:
    """Spot values of Tables A-11 to A-14 of the 7.0 edition."""
    splits = get_hazus_within_type_splits()
    mid_west, east_coast = splits['Mid-West'], splits['East Coast']
    for occupancy in ('RES3', 'RES4', 'RES5', 'RES6'):
        low_rise = mid_west[occupancy]['low_rise']['']
        assert {name: low_rise[name] for name in ('S1', 'S2', 'S3', 'S4', 'S5')} == {
            'S1': 7,
            'S2': 13,
            'S3': 37,
            'S4': 20,
            'S5': 23,
        }
    assert mid_west['RES6']['low_rise']['']['PC1'] == 49
    assert 'C1' not in mid_west['RES5']['low_rise']['']
    assert mid_west['COM10']['mid_rise'][''] == {'RM1': 0, 'RM2': 20, 'URM': 80}
    assert mid_west['RES5']['high_rise'][''] == {
        'S1': 15,
        'S2': 65,
        'S4': 20,
        'S5': 0,
        'RM2': 100,
    }
    assert east_coast['COM10'] == {'low_rise': {'': {'W1': 0, 'W2': 100}}}


@pytest.mark.parametrize('region', ['Mid-West', 'East Coast'])
def test_a_one_era_res1_split_serves_every_state_without_the_building_type(
    region: str,
) -> None:
    """C2 100 for concrete, and URM 100 for masonry where Texas gives URM none."""
    type_lists, type_weights = get_hazus_occ_type_mapping()
    types = type_lists[region]['RES1']
    split = get_hazus_within_type_splits()[region]['RES1']['']['']
    without = {
        name: sorted(
            state
            for state, row in type_weights[region]['RES1'].items()
            if row[types.index(name)] == 0
        )
        for name in ('C2', 'URM')
    }
    assert types == ['W1', 'C2', 'URM']
    assert split == ({'C2': 100, 'URM': 100} if without['URM'] else {'C2': 100})
    assert without['URM'] == (['Texas'] if region == 'Mid-West' else [])
    assert len(without['C2']) == (16 if region == 'Mid-West' else 14)


# ---------------------------------------------------------------------
# get_hazus_state_region_mapping


def test_res1_weight_states_have_region_mappings() -> None:
    """Every state in the RES1 weight tables has a region mapping."""
    _, type_weights = get_hazus_occ_type_mapping()
    mapped = set(get_hazus_state_region_mapping())
    for region, occupancies in type_weights.items():
        res1 = occupancies['RES1']
        if region == 'West Coast':
            states = {name for era in res1.values() for name in era}
        else:
            states = set(res1)
        missing = states - mapped
        assert not missing, (region, sorted(missing))
