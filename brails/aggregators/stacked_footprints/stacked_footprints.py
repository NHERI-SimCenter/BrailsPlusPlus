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

"""
Merge the stacked Overture footprints of one building into one asset.

.. autosummary::

      StackedFootprintMerge
      StackedMergeResult
"""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon

from brails.constants import DEFAULT_UNITS, FOOTPRINT_PROVIDER_KEY
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    CLASS_KEY,
    HEIGHT_KEY,
    HEIGHT_PROPERTY,
    NUM_FLOORS_KEY,
    OVERTURE_ID_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
    SOURCES_SEPARATOR,
)
from brails.types.asset_inventory import Asset, AssetInventory, is_missing_value
from brails.utils.asset_id import assign_asset_ids, assign_free_ranked_id
from brails.utils.geo_tools import GeoTools
from brails.utils.unit_converter import UNIT_TO_METER, UnitConverter

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

# The thresholds and the stacking signal are described in README.rst.
NEST_MIN = 0.9  # share of the smaller footprint inside the larger
COPY_IOU = 0.75  # intersection over union of two drawings of one building
PART_TALLER_M = 3.0  # meters, compared after conversion from the length unit
ROOF_CLASS = 'roof'

PART_IDS_FEATURE = 'overture_part_ids'
PART_IDS_SEPARATOR = ';'
# An entry of the Overture scraper's sources string whose property is the height.
_HEIGHT_ENTRY = re.compile(
    rf'(?:^|, )property: {re.escape(HEIGHT_PROPERTY)}(?:, |$)'
)

RULE_STACKED = 'stacked'
RULE_COPY = 'copy'

PARTS_COLUMNS = (
    'asset_id',
    'rule',
    'head_overture_id',
    'overture_id',
    'input_asset_id',
    'is_head',
    'plan_area_m2',
    'height',
    'num_floors',
    'class',
    'merged_height',
    'merged_num_floors',
)


class StackedMergeResult(NamedTuple):
    """
    The merged inventory and the record of its merges.

    Attributes:
        inventory (AssetInventory):
            A new inventory of the footprints that remain, keyed by
            :func:`~brails.utils.asset_id.assign_asset_ids` over them. With
            ``keep_keys``, only the merged assets of rule :data:`RULE_STACKED` take
            new ids, and every other footprint keeps its input key.
        parts (pandas.DataFrame):
            One row per footprint of a merged group, its head included, with columns
            :data:`PARTS_COLUMNS`: the key in ``inventory`` of the asset the
            footprint is part of, the rule that merged the group
            (:data:`RULE_STACKED` or :data:`RULE_COPY`), the ``overture_id`` of the
            group's head and of the footprint, the footprint's key in the input
            inventory, whether it is the head, its plan area in square meters, its
            own height, floor count and class, and the height and floor count of the
            asset it is part of. Heights are in the merge's length unit, and a
            missing value is NaN. The rows are ordered by asset key, rule, head
            first, then ``overture_id``.
        id_log (list[dict]):
            The collision log of ``assign_asset_ids`` over the footprints that
            remain, or with ``keep_keys`` over the merged assets, with ``position``
            counting the assets of the input inventory in its order. With
            ``keep_keys``, a merged asset whose id a kept key holds has a further
            entry, of :func:`~brails.utils.asset_id.assign_free_ranked_id`, which
            names the id it takes instead. The entries are in ascending
            ``position``.
    """

    inventory: AssetInventory
    parts: pd.DataFrame
    id_log: list[dict[str, Any]]


class StackedFootprintMerge:
    """
    Merge the stacked Overture footprints of one building into one asset.

    :meth:`merge` keeps one of the footprints that copy each other, merges a nested
    footprint that shows Overture's stacking signal into the top of its nest, and
    re-keys the footprints that remain, or with ``keep_keys`` the merged assets
    alone, with :func:`~brails.utils.asset_id.assign_asset_ids`. A group's head is
    the top footprint of a nest or, for a set of copies, the copy it keeps. A merged
    asset holds the union of its parts, the largest ``height`` and ``num_floors``
    over them, the members' ``overture_id`` values under :data:`PART_IDS_FEATURE`,
    the ``sources`` entries of its parts with the height entries of the tallest part
    alone, and the other features of its head.

    A footprint in no collision set of either keying keeps the key the Overture
    scraper gave it, and the merge leaves no footprint below an area floor the
    scraper applied. The merge reads Overture footprints, and returns an asset that
    ``pass_through`` names with its coordinates and features unchanged.
    ``README.rst`` states the method, where the thresholds come from and what the
    rule leaves unmerged.
    """

    def __init__(self, *, length_unit: str = DEFAULT_UNITS['length']) -> None:
        """
        Configure the merge.

        Args:
            length_unit (str, optional):
                The unit of the inventory's heights, which the Overture scraper
                writes in its length unit. Defaults to the length unit of
                :data:`brails.constants.DEFAULT_UNITS`.

        Raises:
            ValueError:
                If ``length_unit`` is not a length unit.
        """
        unit = UnitConverter.normalize_unit(length_unit)
        if unit not in UNIT_TO_METER:
            msg = (
                f'{length_unit!r} is not a length unit; use one of '
                f'{sorted(UNIT_TO_METER)}.'
            )
            raise ValueError(msg)
        self.length_unit = length_unit
        self._taller = PART_TALLER_M / UNIT_TO_METER[unit]

    def merge(  # noqa: C901
        self,
        inventory: AssetInventory,
        *,
        pass_through: Collection[str] = (),
        keep_keys: bool = False,
    ) -> StackedMergeResult:
        """
        Merge the stacked footprints of an inventory and key the result.

        Args:
            inventory (AssetInventory):
                Overture footprints of one possible world keyed by string, as the
                Overture footprint scraper builds them under the ``'geohash'`` id
                scheme. It is not modified.
            pass_through (Collection[str], optional):
                Keys of assets that join no pair and are returned with their
                coordinates and features unchanged, such as footprints from another
                provider. Without ``keep_keys`` they are re-keyed with the other
                footprints that remain, and two that share an outline and hold no
                ``overture_id`` take their ids in input order. The default names
                none.
            keep_keys (bool, optional):
                Whether every footprint that is not merged keeps its input key. Only
                the merged assets of rule :data:`RULE_STACKED` then take the ids of
                ``assign_asset_ids`` over them, and one whose id a kept key holds
                takes the id of :func:`~brails.utils.asset_id.assign_free_ranked_id`
                instead. The default re-keys every footprint that remains.

        Returns:
            StackedMergeResult:
                The merged inventory, its parts and its id log.

        Raises:
            TypeError:
                If ``pass_through`` is a string.
            ValueError:
                If the inventory holds more than one possible world, an asset key is
                not a string, ``pass_through`` names a key the inventory lacks, an
                asset it does not name lacks ``footprint_provider``
                :data:`~brails.scrapers.overture_maps_scraper.overture_maps_scraper.OVERTURE_PROVIDER`
                or an ``overture_id``, or a footprint is not a polygon with area.
        """
        if isinstance(pass_through, str):
            msg = (
                'pass_through is a collection of asset keys, not the string '
                f'{pass_through!r}.'
            )
            raise TypeError(msg)
        through = set(pass_through)
        missing = sorted(map(str, through - set(inventory.inventory)))
        if missing:
            msg = (
                f'pass_through names {len(missing)} key(s) the inventory lacks, '
                f'such as {", ".join(missing[:10])}.'
            )
            raise ValueError(msg)
        keys, features, polygons = _footprints(inventory, through)
        # An asset of pass_through may hold no overture_id.
        ids = [
            None
            if is_missing_value(asset_features.get(OVERTURE_ID_KEY))
            else str(asset_features[OVERTURE_ID_KEY])
            for asset_features in features
        ]
        geometries = np.array(polygons, dtype=object)
        area = shapely.area(geometries)

        taking = np.array(
            [position for position, key in enumerate(keys) if key not in through],
            dtype=int,
        )
        pairs = [
            (int(taking[big]), int(taking[small]), iou, share)
            for big, small, iou, share in _pairs(
                geometries[taking], area[taking], [ids[p] for p in taking]
            )
        ]
        copies = _copy_keepers(pairs, features, area, ids)
        groups = self._stacked_groups(pairs, copies, features, area, ids)

        # The position of the asset each merged-away footprint is part of.
        home = {
            member: head for head, members in groups.items() for member in members
        }
        for dropped, keeper in copies.items():
            home[dropped] = home.get(keeper, keeper)
        kept = [position for position in range(len(keys)) if position not in home]
        coordinates = []
        kept_features = []
        for position in kept:
            if position in groups:
                parts = [position, *groups[position]]
                union = shapely.union_all(geometries[parts])
                coordinates.append(GeoTools.geometry_to_list_of_lists(union))
                kept_features.append(self._merged_features(parts, features, ids))
            else:
                coordinates.append(
                    copy.deepcopy(inventory.inventory[keys[position]].coordinates)
                )
                kept_features.append(copy.deepcopy(features[position]))

        keyed = [
            position for position in kept if not keep_keys or position in groups
        ]
        new_key = {
            position: keys[position] for position in kept if position not in keyed
        }
        coordinates_of = dict(zip(kept, coordinates))
        result = assign_asset_ids(
            [coordinates_of[position] for position in keyed],
            tiebreak=[ids[position] for position in keyed],
        )
        id_log = [
            {**entry, 'position': keyed[entry['position']]} for entry in result.log
        ]
        kept_keys = set(new_key.values())
        held = kept_keys | set(result.ids)
        # In ascending id, so that the ranks do not depend on the input order.
        for index in sorted(range(len(keyed)), key=result.ids.__getitem__):
            key = result.ids[index]
            if key in kept_keys:
                entry = assign_free_ranked_id(coordinates_of[keyed[index]], held)
                id_log.append({**entry, 'position': keyed[index]})
                key = entry['id']
                held.add(key)
            new_key[keyed[index]] = key
        id_log.sort(key=lambda entry: entry['position'])
        merged_inventory = AssetInventory(vector_features=inventory.vector_features)
        for position, asset_coordinates, asset_features in zip(
            kept, coordinates, kept_features
        ):
            key = new_key[position]
            merged_inventory.add_asset(
                key, Asset(key, asset_coordinates, asset_features)
            )

        # The groups of the parts table: each head, its rule and its parts.
        tables = [
            (head, RULE_STACKED, [head, *members])
            for head, members in groups.items()
        ]
        copy_sets: dict[int, list[int]] = {}
        for dropped, keeper in copies.items():
            copy_sets.setdefault(keeper, [keeper]).append(dropped)
        tables.extend(
            (keeper, RULE_COPY, parts) for keeper, parts in copy_sets.items()
        )
        rows = []
        for head, rule, parts in tables:
            for part in parts:
                asset_id = new_key[home.get(part, part)]
                asset_features = merged_inventory.inventory[asset_id].features
                rows.append(
                    {
                        'asset_id': asset_id,
                        'rule': rule,
                        'head_overture_id': ids[head],
                        'overture_id': ids[part],
                        'input_asset_id': keys[part],
                        'is_head': part == head,
                        'plan_area_m2': AssetInventory.centroid_and_plan_area(
                            inventory.inventory[keys[part]].coordinates
                        )[2],
                        'height': features[part].get(HEIGHT_KEY, np.nan),
                        'num_floors': features[part].get(NUM_FLOORS_KEY, np.nan),
                        'class': features[part].get(CLASS_KEY),
                        'merged_height': asset_features.get(HEIGHT_KEY, np.nan),
                        'merged_num_floors': asset_features.get(
                            NUM_FLOORS_KEY, np.nan
                        ),
                    }
                )
        parts_table = pd.DataFrame(rows, columns=list(PARTS_COLUMNS))
        parts_table = parts_table.sort_values(
            ['asset_id', 'rule', 'is_head', 'overture_id'],
            ascending=[True, True, False, True],
            ignore_index=True,
        )
        return StackedMergeResult(merged_inventory, parts_table, id_log)

    def _stacked_groups(
        self,
        pairs: list[tuple[int, int, float, float]],
        copies: Mapping[int, int],
        features: Sequence[Mapping[str, Any]],
        area: np.ndarray,
        ids: Sequence[str],
    ) -> dict[int, list[int]]:
        """
        Find each nest's head and the members that merge into it.

        Args:
            pairs (list[tuple[int, int, float, float]]):
                The pairs :func:`_pairs` returns.
            copies (Mapping[int, int]):
                The dropped copies, which take no part.
            features (Sequence[Mapping[str, Any]]):
                The features of each footprint.
            area (numpy.ndarray):
                The planar area of each footprint.
            ids (Sequence[str]):
                The ``overture_id`` of each footprint.

        Returns:
            dict[int, list[int]]:
                Each head's position to the positions of its members, in ascending
                order of ``overture_id``. A head with no member that shows the signal
                is absent.
        """
        container: dict[int, int] = {}
        for big, small, iou, share in pairs:
            if (
                iou >= COPY_IOU
                or share < NEST_MIN
                or big in copies
                or small in copies
            ):
                continue
            current = container.get(small)
            if current is None or (-area[big], ids[big]) < (
                -area[current],
                ids[current],
            ):
                container[small] = big

        groups: dict[int, list[int]] = {}
        for small in sorted(container, key=ids.__getitem__):
            top = container[small]
            # A container is larger than the footprint it holds, so the climb ends at
            # the top of the nest.
            while top in container:
                top = container[top]
            small_height = features[small].get(HEIGHT_KEY)
            top_height = features[top].get(HEIGHT_KEY)
            taller = not is_missing_value(small_height) and (
                is_missing_value(top_height)
                or small_height > top_height + self._taller
            )
            roof = ROOF_CLASS in (
                features[small].get(CLASS_KEY),
                features[top].get(CLASS_KEY),
            )
            if taller or roof:
                groups.setdefault(top, []).append(small)
        return groups

    @staticmethod
    def _merged_features(
        parts: Sequence[int],
        features: Sequence[Mapping[str, Any]],
        ids: Sequence[str],
    ) -> dict[str, Any]:
        """
        Combine the features of a head and its members.

        Args:
            parts (Sequence[int]):
                The head's position, then its members' in ascending order of
                ``overture_id``.
            features (Sequence[Mapping[str, Any]]):
                The features of each footprint.
            ids (Sequence[str]):
                The ``overture_id`` of each footprint.

        Returns:
            dict[str, Any]:
                The merged asset's features.
        """
        head, *members = parts
        merged = copy.deepcopy(features[head])
        merged[PART_IDS_FEATURE] = PART_IDS_SEPARATOR.join(
            sorted(ids[member] for member in members)
        )
        for key in (HEIGHT_KEY, NUM_FLOORS_KEY, SOURCES_KEY):
            merged.pop(key, None)

        # The first of the tallest parts, the head before its members.
        tallest = max(
            (
                part
                for part in parts
                if not is_missing_value(features[part].get(HEIGHT_KEY))
            ),
            key=lambda part: features[part][HEIGHT_KEY],
            default=None,
        )
        if tallest is not None:
            merged[HEIGHT_KEY] = features[tallest][HEIGHT_KEY]
        floor_counts = [
            features[part][NUM_FLOORS_KEY]
            for part in parts
            if not is_missing_value(features[part].get(NUM_FLOORS_KEY))
        ]
        if floor_counts:
            merged[NUM_FLOORS_KEY] = max(floor_counts)

        # The stories inferer takes the height's source from the first entry whose
        # property is the height, wherever it stands, so only the tallest part keeps
        # such entries.
        entries = []
        for part in dict.fromkeys(p for p in (tallest, *parts) if p is not None):
            value = features[part].get(SOURCES_KEY)
            if isinstance(value, str) and not is_missing_value(value):
                entries.extend(
                    entry
                    for entry in value.split(SOURCES_SEPARATOR)
                    if part == tallest or not _HEIGHT_ENTRY.search(entry)
                )
        if entries:
            merged[SOURCES_KEY] = SOURCES_SEPARATOR.join(entries)
        return merged


def _pairs(
    geometries: np.ndarray, area: np.ndarray, ids: Sequence[str]
) -> list[tuple[int, int, float, float]]:
    """
    Find the footprint pairs that are copies or nested.

    Args:
        geometries (numpy.ndarray):
            The footprints as shapely polygons in EPSG:4326.
        area (numpy.ndarray):
            Their planar areas, in square degrees.
        ids (Sequence[str]):
            Their ``overture_id`` values.

    Returns:
        list[tuple[int, int, float, float]]:
            For each pair whose intersection over union is at least :data:`COPY_IOU`
            or whose intersection covers at least :data:`NEST_MIN` of the smaller
            footprint: the position of the larger and of the smaller footprint, ties
            of area going to the lower id as the larger, the intersection over union,
            and the share of the smaller footprint inside the larger.
    """
    first, second = shapely.STRtree(geometries).query(
        geometries, predicate='intersects'
    )
    ordered = first < second
    first, second = first[ordered], second[ordered]
    # Each pair in overture_id order, so that its ratios, which can differ in the
    # last bits with the order of the intersection, do not depend on the input order.
    names = np.array(ids, dtype=object)
    swap = names[first] > names[second]
    first, second = np.where(swap, second, first), np.where(swap, first, second)
    # Either kind of pair needs an intersection of at least the lower threshold times
    # the smaller area. The overlap of the bounding boxes bounds the intersection, so
    # footprints that only touch are not intersected.
    bounds = shapely.bounds(geometries)
    width = np.minimum(bounds[first, 2], bounds[second, 2]) - np.maximum(
        bounds[first, 0], bounds[second, 0]
    )
    height = np.minimum(bounds[first, 3], bounds[second, 3]) - np.maximum(
        bounds[first, 1], bounds[second, 1]
    )
    smaller = np.minimum(area[first], area[second])
    candidate = np.clip(width, 0, None) * np.clip(height, 0, None) >= (
        min(COPY_IOU, NEST_MIN) * smaller
    )
    first, second, smaller = first[candidate], second[candidate], smaller[candidate]
    shared = shapely.area(
        shapely.intersection(geometries[first], geometries[second])
    )
    iou = shared / (area[first] + area[second] - shared)
    share = shared / smaller
    paired = (iou >= COPY_IOU) | (share >= NEST_MIN)

    pairs = []
    for one, other, ratio, inside in zip(
        first[paired], second[paired], iou[paired], share[paired]
    ):
        one_is_larger = area[one] > area[other] or (
            area[one] == area[other] and ids[one] <= ids[other]
        )
        big, small = (one, other) if one_is_larger else (other, one)
        pairs.append((int(big), int(small), float(ratio), float(inside)))
    return pairs


def _copy_keepers(
    pairs: list[tuple[int, int, float, float]],
    features: Sequence[Mapping[str, Any]],
    area: np.ndarray,
    ids: Sequence[str],
) -> dict[int, int]:
    """
    Choose the footprint each connected set of copies keeps.

    Args:
        pairs (list[tuple[int, int, float, float]]):
            The pairs :func:`_pairs` returns.
        features (Sequence[Mapping[str, Any]]):
            The features of each footprint.
        area (numpy.ndarray):
            The planar area of each footprint.
        ids (Sequence[str]):
            The ``overture_id`` of each footprint.

    Returns:
        dict[int, int]:
            The position of each dropped copy to that of its set's keeper.
    """
    sets: dict[int, frozenset[int]] = {}
    for big, small, iou, _ in pairs:
        if iou >= COPY_IOU:
            joined = sets.get(big, frozenset({big})) | sets.get(
                small, frozenset({small})
            )
            sets.update(dict.fromkeys(joined, joined))
    dropped = {}
    for members in set(sets.values()):
        keeper, *others = sorted(
            members,
            key=lambda position: (
                is_missing_value(features[position].get(HEIGHT_KEY)),
                -area[position],
                ids[position],
            ),
        )
        dropped.update(dict.fromkeys(others, keeper))
    return dropped


def _footprints(
    inventory: AssetInventory, through: Collection[str]
) -> tuple[list[str], list[Mapping[str, Any]], list[Polygon | MultiPolygon]]:
    """
    Check an inventory the merge takes and read its footprints.

    Args:
        inventory (AssetInventory):
            The inventory passed to :meth:`StackedFootprintMerge.merge`.
        through (Collection[str]):
            The keys of ``pass_through``, whose assets need not be Overture
            footprints.

    Returns:
        tuple[list[str], list[Mapping[str, Any]], list[Polygon | MultiPolygon]]:
            The asset keys in the inventory's order, and each asset's features and
            footprint polygon.

    Raises:
        ValueError:
            On any of the conditions :meth:`StackedFootprintMerge.merge` lists.
    """
    if inventory.n_pw != 1:
        msg = (
            f'The inventory holds {inventory.n_pw} possible worlds; the '
            'merge takes footprints of one.'
        )
        raise ValueError(msg)
    keys = list(inventory.inventory)
    features = []
    polygons = []
    for key in keys:
        asset = inventory.inventory[key]
        if not isinstance(key, str):
            msg = (
                f'The asset key {key!r} is not a string. The merge re-keys '
                'by geohash and takes string keys, as the geohash id scheme '
                'writes them.'
            )
            raise ValueError(msg)  # noqa: TRY004
        provider = asset.features.get(FOOTPRINT_PROVIDER_KEY)
        if key not in through and (
            provider != OVERTURE_PROVIDER
            or is_missing_value(asset.features.get(OVERTURE_ID_KEY))
        ):
            msg = (
                f'The asset {key!r} is not an Overture footprint: the merge '
                f'needs {FOOTPRINT_PROVIDER_KEY} {OVERTURE_PROVIDER!r} '
                f'and an {OVERTURE_ID_KEY}.'
            )
            raise ValueError(msg)
        geometry = asset.get_geometry()
        if not isinstance(geometry, (Polygon, MultiPolygon)) or not geometry.area:
            msg = f'The footprint of asset {key!r} is not a polygon with area.'
            raise ValueError(msg)
        features.append(asset.features)
        polygons.append(geometry)
    return keys, features, polygons
