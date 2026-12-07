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
Join NSI points to building footprints.

Every NSI point is either linked to one footprint or returned as unlinked, never
dropped.

.. autosummary::

      NSIFootprintJoin
      NSIJoinResult
"""

from __future__ import annotations

import copy
import math
import secrets
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from brails.constants import (
    GROSS_AREA_KEY,
    OCCUPANCY_KEY,
    REPLACEMENT_COST_KEY,
    STORIES_KEY,
    UNITS_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory, is_missing_value
from brails.utils.deterministic_sampling import asset_key_digest, keyed_uniforms
from brails.utils.geo_tools import GeoTools
from brails.utils.metric_crs import meter_crs
from brails.utils.unit_count_rules import (
    COUNTED_FAMILIES,
    HOUSING_CLASSES,
    HOUSING_GROUP,
    NONRESIDENTIAL_GROUP,
    RES3_CLASSES,
    are_valid_floor_rows,
    count_band,
    fit_to_capacity,
    gross_area,
    occupancy_tier,
    point_class,
    stated_number,
    unit_capacity,
    unit_contribution,
    unit_range,
    whole_number,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Sequence

    from pyproj import CRS

# Purpose label of the walk order's keyed uniform. Renaming it moves every walk order
# and therefore every link the walk makes.
WALK_PURPOSE = 'nsi_footprint_walk'

# World of the walk order's keyed uniform.
WALK_WORLD = 0

# Default distance cap of the walk in meters.
DEFAULT_CAP_M = 15.0

# Walk groups (see walk_group).
GROUP_SINGLE = 'single'
GROUP_MULTI_FAMILY = 'multi_family'
GROUP_NON_RESIDENTIAL = 'non_residential'
GROUPS = (GROUP_SINGLE, GROUP_MULTI_FAMILY, GROUP_NON_RESIDENTIAL)
SINGLE_CLASSES = ('RES1', 'RES2')

BRANCH_INSIDE = 'inside'
BRANCH_WALK_TO_EMPTY = 'walk_to_empty'
BRANCH_WALK_TO_SHARED = 'walk_to_shared'
REASON_NO_FOOTPRINT = 'no_footprint_within_cap'
REASON_REFUSED = 'refused'
REASON_NO_ROOM = 'no_room_within_cap'
STACKED_OUTSIDE = 'stacked_outside_footprints'
BRANCH_COUNT_ROWS = (
    BRANCH_INSIDE,
    BRANCH_WALK_TO_EMPTY,
    BRANCH_WALK_TO_SHARED,
    f'unlinked_{REASON_NO_FOOTPRINT}',
    f'unlinked_{REASON_REFUSED}',
    f'unlinked_{REASON_NO_ROOM}',
    STACKED_OUTSIDE,
)
ALL_GROUPS = 'all'

REACH_INSIDE = 'inside'
REACH_WALK = 'walk'

# The feature that states how the join read a footprint's unit count, and its values.
UNITS_STATUS_KEY = 'NumberOfUnitsStatus'
STATUS_COUNTED = 'counted'
STATUS_MIDPOINT_FILLED = 'midpoint_filled'
STATUS_NONE = 'none'
STATUS_OUTSIDE_LOCAL_CLASS = 'outside_local_class'
STATUS_CUT = 'cut_to_capacity'

LINK_COLUMNS = ('fd_id', 'asset_id', 'branch', 'distance_m', 'walk_position')
UNLINKED_COLUMNS = (
    'fd_id',
    OCCUPANCY_KEY,
    'point_class',
    UNITS_KEY,
    'units',
    'cbfips',
    'x',
    'y',
    'reason',
)
MASKED_COLUMNS = ('fd_id', 'asset_id', 'local_occupancy')
CUT_COLUMNS = (
    'asset_id',
    'class_before',
    'units_before',
    'capacity',
    'class_after',
    'units_after',
    'written',
)

# NSI fields the join reads that keep their NSI names.
ID_FIELD = 'fd_id'
BLOCK_FIELD = 'cbfips'

# Values _preview lists before counting the rest.
_PREVIEW = 10


class NSIJoinResult(NamedTuple):
    """
    The footprints' NSI values and the record of every point's link.

    Attributes:
        observed (AssetInventory):
            One asset per footprint that received a point, in ascending asset id,
            with the footprint's geometry and the values its NSI records state.
        derived (AssetInventory):
            One asset per footprint for which the join computed a value, in
            ascending asset id, with the footprint's geometry.
        links (pandas.DataFrame):
            One row per linked point, in ascending ``fd_id``, with the columns in
            :data:`LINK_COLUMNS`. ``walk_position`` is missing for a point linked
            inside its footprint.
        unlinked (pandas.DataFrame):
            One row per point no footprint took, in ascending ``fd_id``, with the
            columns in :data:`UNLINKED_COLUMNS`.
        branch_counts (pandas.DataFrame):
            Points by branch (rows :data:`BRANCH_COUNT_ROWS`) and by walk group
            (columns :data:`GROUPS` and ``'all'``).
        seed (int):
            The seed of the walk order.
        crs (pyproj.CRS):
            The projected coordinate reference system of the distances.
        masked (pandas.DataFrame):
            One row per masked point, in ascending ``fd_id``, with the columns in
            :data:`MASKED_COLUMNS`. Empty without ``local_occupancy``.
        cut (pandas.DataFrame):
            One row per footprint whose units the join cut to its capacity, in
            ascending asset id, with the columns in :data:`CUT_COLUMNS`: the
            occupancy class and unit count before and after the cut, the capacity,
            and whether the join wrote the cut unit count. Empty without
            ``min_unit_area_sqft``.
    """

    observed: AssetInventory
    derived: AssetInventory
    links: pd.DataFrame
    unlinked: pd.DataFrame
    branch_counts: pd.DataFrame
    seed: int
    crs: CRS
    masked: pd.DataFrame
    cut: pd.DataFrame


def _ordering_key(value: object) -> tuple[int, float, str, str]:
    """
    Build a sort key that orders identifiers of mixed types.

    Args:
        value (object):
            An identifier value.

    Returns:
        tuple[int, float, str, str]:
            A key comparable against every other key this function returns.
    """
    text = str(value)
    type_name = type(value).__name__
    if value is None:
        return (2, 0.0, text, type_name)
    try:
        number = float(value)
    except OverflowError:
        return (2, 0.0, text, type_name)
    except (TypeError, ValueError):
        return (1, 0.0, text, type_name)
    if not math.isfinite(number):
        return (2, 0.0, text, type_name)
    return (0, number, text, type_name)


def parse_occupancy_class(occupancy_class: object) -> str | None:
    """
    Parse an NSI point's occupancy class to the occupancy class the join reads.

    Args:
        occupancy_class (object):
            An ``OccupancyClass`` such as ``'RES1'``, ``'RES3A'`` or ``'COM1'``.

    Returns:
        str or None:
            The part before the first hyphen in upper case, with a bare ``RES3`` read
            as ``RES3A``; None where it is not a string or is blank.
    """
    if not isinstance(occupancy_class, str):
        return None
    head = occupancy_class.split('-')[0].strip().upper()
    if head == 'RES3':
        return 'RES3A'
    return head or None


def walk_group(classified: str) -> str:
    """
    Return the walk group of a class after the count rule.

    Args:
        classified (str):
            A class from :func:`~brails.utils.unit_count_rules.point_class`.

    Returns:
        str:
            ``'single'`` for RES1 and RES2, ``'multi_family'`` for RES3A to RES3F,
            and ``'non_residential'`` for every other class, RES4 to RES6 included.
    """
    if classified in SINGLE_CLASSES:
        return GROUP_SINGLE
    if classified in RES3_CLASSES:
        return GROUP_MULTI_FAMILY
    return GROUP_NON_RESIDENTIAL


def _preview(values: Iterable[object]) -> str:
    """
    List the leading values and count the rest.

    Args:
        values (Iterable[object]):
            The values to name.

    Returns:
        str:
            The leading values, comma separated, and the number not shown.
    """
    values = list(values)
    shown = ', '.join(str(value) for value in values[:_PREVIEW])
    more = len(values) - _PREVIEW
    return f'{shown} and {more} more' if more > 0 else shown


def _check_local_occupancy(
    local_occupancy: Mapping[Hashable, str] | None, footprint_ids: list[Any]
) -> Mapping[Hashable, str]:
    """
    Check the local occupancy values a join receives.

    Args:
        local_occupancy (Mapping[Hashable, str] or None):
            The argument of :meth:`NSIFootprintJoin.join`.
        footprint_ids (list):
            The asset ids of the footprints, against which the keys are checked.

    Returns:
        Mapping[Hashable, str]:
            ``local_occupancy``, or an empty mapping where it is None.

    Raises:
        TypeError:
            If ``local_occupancy`` is neither None nor a mapping.
        ValueError:
            If ``local_occupancy`` names an id that no footprint has, or holds a
            value that is not a string or is blank.
    """
    if local_occupancy is None:
        return {}
    if not isinstance(local_occupancy, Mapping):
        msg = (
            'local_occupancy must be a mapping of footprint ids to occupancy '
            'classes or occupancy groups, not '
            f'{type(local_occupancy).__name__}.'
        )
        raise TypeError(msg)
    known = set(footprint_ids)
    unknown = [key for key in local_occupancy if key not in known]
    if unknown:
        msg = (
            f'local_occupancy names {len(unknown)} id(s) that no footprint has: '
            f'{_preview(unknown)}.'
        )
        raise ValueError(msg)
    bad = [
        key
        for key, value in local_occupancy.items()
        if not isinstance(value, str) or not value.strip()
    ]
    if bad:
        msg = (
            f'local_occupancy gives {len(bad)} footprint(s) a value that is not a '
            f'string or is blank: {_preview(bad)}.'
        )
        raise ValueError(msg)
    return local_occupancy


def _check_capacity_inputs(
    min_unit_area_sqft: float | None,
    footprint_ids: list[Any],
    records: list[_Point],
    inputs: dict[str, Mapping[Hashable, Any] | None],
) -> None:
    """
    Check the inputs of the capacity a join receives.

    Args:
        min_unit_area_sqft (float or None):
            The join's least gross area per housing unit.
        footprint_ids (list):
            The asset ids of the footprints, against which the keys are checked.
        records (list[_Point]):
            The points, whose story counts are checked.
        inputs (dict):
            ``local_units``, ``stories``, ``plan_areas`` and ``floors`` by name, as
            :meth:`NSIFootprintJoin.join` receives them.

    Raises:
        TypeError, ValueError:
            As :meth:`NSIFootprintJoin.join` raises for these inputs.
    """
    given = [name for name, mapping in inputs.items() if mapping is not None]
    if min_unit_area_sqft is None:
        if given:
            msg = (
                'The join computes no capacity without min_unit_area_sqft, and so '
                f'takes no {", ".join(given)}.'
            )
            raise ValueError(msg)
        return
    if inputs['plan_areas'] is None:
        msg = (
            'The join computes a capacity with min_unit_area_sqft, and so needs '
            'plan_areas.'
        )
        raise ValueError(msg)
    known = set(footprint_ids)
    for name in given:
        if not isinstance(inputs[name], Mapping):
            msg = (
                f'{name} must be a mapping of footprint ids, not '
                f'{type(inputs[name]).__name__}.'
            )
            raise TypeError(msg)
        unknown = [key for key in inputs[name] if key not in known]
        if unknown:
            msg = (
                f'{name} names {len(unknown)} id(s) that no footprint has: '
                f'{_preview(unknown)}.'
            )
            raise ValueError(msg)
    for name, holds, what in (
        (
            'local_units',
            lambda value: stated_number(value) is not None and value > 0,
            'a unit count that is not a finite number above zero',
        ),
        (
            'plan_areas',
            lambda value: stated_number(value) is not None and value > 0,
            'a plan area that is not a finite number above zero',
        ),
        (
            'stories',
            lambda value: (whole_number(value) or 0) >= 1,
            'a story count that is not a whole number of one or more',
        ),
        (
            'floors',
            are_valid_floor_rows,
            'rows that are not a sequence of pairs of a floor count and a plan '
            'area, the floor counts whole numbers of one or more in ascending '
            'order and the plan areas numbers above zero',
        ),
    ):
        mapping = inputs[name] or {}
        bad = [key for key, value in mapping.items() if not holds(value)]
        if bad:
            msg = (
                f'{name} gives {len(bad)} footprint(s) {what}: {_preview(bad)} '
                f'({bad[0]} has {mapping[bad[0]]!r}).'
            )
            raise ValueError(msg)
    bad = [
        record.fd_id
        for record in records
        if not is_missing_value(record.features.get(STORIES_KEY))
        and (whole_number(record.features[STORIES_KEY]) or 0) < 1
    ]
    if bad:
        msg = (
            f'{len(bad)} NSI point(s) hold a {STORIES_KEY} that is not a whole '
            f'number of one or more: {_preview(bad)}.'
        )
        raise ValueError(msg)


class _Point(NamedTuple):
    """One NSI record as the join reads it."""

    fd_id: Any
    features: dict[str, Any]
    x: float
    y: float
    nsi_class: str
    point_class: str
    group: str
    units: float | int | None
    filled: bool
    tier: int


class NSIFootprintJoin:
    """
    Join NSI points to footprints, one footprint per point at most.

    A point goes to the footprint that covers it, or else walks to the nearest
    footprint within ``cap_m`` that accepts it, and a point that no footprint takes
    is returned as unlinked. Each footprint that receives a point takes the values
    of one governing record and the units of its housing records. A footprint that
    ``local_occupancy`` names takes values only from the points of the tier of its
    value. With ``min_unit_area_sqft``, a walking multi-family point joins only a
    footprint with room for its units, and the units of a footprint above its
    capacity are cut. The result is the same in every possible world. ``README.rst``
    beside this module states the method.

    To import the :class:`NSIFootprintJoin` class, use:

    .. code-block:: python

        from brails.aggregators import NSIFootprintJoin
    """

    def __init__(
        self,
        cap_m: float = DEFAULT_CAP_M,
        seed: int | None = None,
        projected_crs: object = None,
        min_unit_area_sqft: float | None = None,
    ) -> None:
        """
        Initialize the join's cap, seed, distance CRS and ``min_unit_area_sqft``.

        Args:
            cap_m (float):
                The walk's distance cap in meters, from a point to a footprint's
                edge, inclusive. One value for every point.
            seed (int, optional):
                The seed of the walk order. When None, a seed is drawn from system
                entropy and recorded on :attr:`seed`.
            projected_crs (object, optional):
                A projected CRS in meters, in any form ``pyproj`` accepts, for areas
                and distances. Web Mercator (EPSG:3857) is refused. When None, a UTM
                zone is estimated from the footprints on each call and returned in
                the result.
            min_unit_area_sqft (float, optional):
                The least gross area per housing unit in square feet, with which the
                join computes a capacity for each footprint, lets a walking
                multi-family point join only a footprint with room for its units,
                and cuts the units above it. When None, the join computes no
                capacity.

        Raises:
            ValueError:
                If ``cap_m`` is negative or not a finite number, ``projected_crs``
                is not a projected CRS in meters or is Web Mercator, or
                ``min_unit_area_sqft`` is neither None nor a finite number above
                zero.
            TypeError:
                If ``seed`` is neither None nor an integer.
        """
        cap = stated_number(cap_m)
        if cap is None or cap < 0:
            raise ValueError(
                f'cap_m must be a finite number of meters >= 0: {cap_m!r}'
            )
        if min_unit_area_sqft is not None and (
            stated_number(min_unit_area_sqft) is None or min_unit_area_sqft <= 0
        ):
            msg = (
                'min_unit_area_sqft must be a finite number of square feet above '
                f'zero, not {min_unit_area_sqft!r}.'
            )
            raise ValueError(msg)
        if seed is None:
            seed = secrets.randbits(64)
        elif isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError(f'seed must be an integer or None: {seed!r}')
        self.cap_m = float(cap)
        self.seed = int(seed)
        self.projected_crs = (
            None if projected_crs is None else meter_crs(projected_crs)
        )
        self.min_unit_area_sqft = min_unit_area_sqft

    def walk_uniforms(self, fd_ids: Sequence[Any]) -> np.ndarray:
        """
        Return the walk-order uniform of each point.

        Args:
            fd_ids (Sequence[Any]):
                The points' ``fd_id`` values.

        Returns:
            numpy.ndarray:
                One uniform per id, in the order given. A point's uniform depends on
                its id and the seed only.
        """
        return keyed_uniforms(
            asset_key_digest(fd_ids),
            seed=self.seed,
            purpose=WALK_PURPOSE,
            world=WALK_WORLD,
        )

    def join(  # noqa: C901
        self,
        footprints: AssetInventory,
        points: AssetInventory,
        *,
        local_occupancy: Mapping[Hashable, str] | None = None,
        local_units: Mapping[Hashable, float] | None = None,
        stories: Mapping[Hashable, float] | None = None,
        plan_areas: Mapping[Hashable, float] | None = None,
        floors: Mapping[Hashable, Sequence[tuple[float, float]]] | None = None,
    ) -> NSIJoinResult:
        """
        Join NSI points to footprints.

        Args:
            footprints (AssetInventory):
                Polygon assets in EPSG:4326, keyed by asset id.
            points (AssetInventory):
                NSI point assets keyed by ``fd_id``, with features under SimCenter
                names, as
                :func:`~brails.scrapers.nsi_parser.nsi_conventions.to_simcenter`
                gives them. BRAILS is compatible with the records of the NSI 2026
                Base only.
            local_occupancy (Mapping[Hashable, str], optional):
                By footprint id, a known occupancy class, or the occupancy group
                ``HOUSING`` or ``NONRESIDENTIAL`` where the occupancy class is not
                known. A footprint it does not name is joined by its points alone.
            local_units (Mapping[Hashable, float], optional):
                By footprint id, a unit count the caller holds, which counts
                against the footprint's room in place of the units of the points
                inside it. The join does not cut the units of such a footprint.
            stories (Mapping[Hashable, float], optional):
                By footprint id, a story count, a whole number of one or more, from
                which the capacity is computed in place of the governing record's
                ``NumberOfStories``.
            plan_areas (Mapping[Hashable, float], optional):
                By footprint id, the plan area in square feet from which the
                capacity is computed; required with ``min_unit_area_sqft``. A
                footprint it does not name has no capacity.
            floors (Mapping[Hashable, Sequence[tuple[float, float]]], optional):
                By footprint id of a building of stacked footprints, its rows of
                floor count and plan area in square feet, as
                :func:`~brails.utils.unit_count_rules.gross_area` reads them.

        Returns:
            NSIJoinResult:
                The footprints' NSI values and the record of every link.

        Raises:
            TypeError:
                If either input is not an ``AssetInventory``, ``local_occupancy``
                is neither None nor a mapping, ``local_units``, ``stories``,
                ``plan_areas`` or ``floors`` is given with ``min_unit_area_sqft``
                and is not a mapping.
            ValueError:
                If either inventory is empty, a footprint is not a polygon, a point
                is not a single point, a point has no parseable ``OccupancyClass``,
                the points hold values per possible world, or ``local_occupancy``
                names an id that no footprint has or holds a value that is not a
                string or is blank. Also if ``local_units``, ``stories``,
                ``plan_areas`` or ``floors`` is given without
                ``min_unit_area_sqft``, ``plan_areas`` is missing with it, one of
                them names an id that no footprint has, a value of ``stories`` is
                not a whole number of one or more, a point's ``NumberOfStories`` is
                neither missing nor such a number, a value of ``local_units`` or
                ``plan_areas`` is not a finite number above zero, or
                :func:`~brails.utils.unit_count_rules.are_valid_floor_rows` refuses
                a footprint's rows in ``floors``.
        """
        footprint_ids, polygons = self._read_footprints(footprints)
        records = self._read_points(points)
        local = _check_local_occupancy(local_occupancy, footprint_ids)
        _check_capacity_inputs(
            self.min_unit_area_sqft,
            footprint_ids,
            records,
            {
                'local_units': local_units,
                'stories': stories,
                'plan_areas': plan_areas,
                'floors': floors,
            },
        )
        tiers = {
            index: occupancy_tier(local[asset_id])
            for index, asset_id in enumerate(footprint_ids)
            if asset_id in local
        }
        barred = {
            tier: {index for index, named in tiers.items() if named != tier}
            for tier in {record.tier for record in records}
        }
        # A local housing occupancy class, not the points' class, decides acceptance.
        local_single = {
            index: local[asset_id] in SINGLE_CLASSES
            for index, asset_id in enumerate(footprint_ids)
            if local.get(asset_id) in HOUSING_CLASSES
        }

        crs = (
            self.projected_crs
            if self.projected_crs is not None
            else gpd.GeoSeries(polygons, crs='EPSG:4326').estimate_utm_crs()
        )
        polygons_m = np.asarray(
            gpd.GeoSeries(polygons, crs='EPSG:4326').to_crs(crs).array,
            dtype=object,
        )
        point_geoms = shapely.points(
            [record.x for record in records], [record.y for record in records]
        )
        points_m = np.asarray(
            gpd.GeoSeries(point_geoms, crs='EPSG:4326').to_crs(crs).array,
            dtype=object,
        )
        # rank of each footprint id in canonical id order
        order = sorted(
            range(len(footprint_ids)),
            key=lambda index: _ordering_key(footprint_ids[index]),
        )
        footprint_rank = np.empty(len(footprint_ids), dtype=np.int64)
        footprint_rank[order] = np.arange(len(footprint_ids))

        inside = self._inside_pass(
            polygons, polygons_m, point_geoms, points_m, footprint_rank
        )
        masked = {
            point_index
            for point_index, footprint_index in inside.items()
            if footprint_index in barred[records[point_index].tier]
        }
        received: dict[int, list[tuple[int, str]]] = {}
        admitted: dict[int, list[tuple[int, str]]] = {}
        links: list[dict[str, Any]] = []
        for point_index, footprint_index in sorted(inside.items()):
            received.setdefault(footprint_index, []).append(
                (point_index, BRANCH_INSIDE)
            )
            if point_index not in masked:
                admitted.setdefault(footprint_index, []).append(
                    (point_index, BRANCH_INSIDE)
                )
            links.append(
                {
                    'fd_id': records[point_index].fd_id,
                    'asset_id': footprint_ids[footprint_index],
                    'branch': BRANCH_INSIDE,
                    'distance_m': 0.0,
                    'walk_position': None,
                }
            )

        held_single = np.zeros(len(footprint_ids), dtype=bool)
        for footprint_index, arrivals in admitted.items():
            held_single[footprint_index] = _holds_single(arrivals, records)

        walkers = [index for index in range(len(records)) if index not in inside]
        candidates = self._candidates(walkers, points_m, polygons_m, footprint_rank)
        uniforms = self.walk_uniforms([records[index].fd_id for index in walkers])
        order = sorted(
            range(len(walkers)),
            key=lambda k: (uniforms[k], _ordering_key(records[walkers[k]].fd_id)),
        )

        unlinked: list[tuple[int, str]] = []
        for position, k in enumerate(order):
            point_index = walkers[k]
            group = records[point_index].group
            options = candidates.get(point_index, [])
            reason = REASON_REFUSED if options else REASON_NO_FOOTPRINT
            for footprint_index, distance in options:
                if footprint_index in barred[records[point_index].tier]:
                    continue
                held = footprint_index in admitted
                closed = (
                    local_single[footprint_index]
                    if footprint_index in local_single
                    else held_single[footprint_index] or group == GROUP_SINGLE
                )
                if held and closed:
                    continue
                if self.min_unit_area_sqft is not None and not self._has_room(
                    point_index,
                    footprint_ids[footprint_index],
                    admitted.get(footprint_index, []),
                    records,
                    local_units,
                    stories,
                    plan_areas,
                    floors,
                ):
                    reason = REASON_NO_ROOM
                    continue
                branch = (
                    BRANCH_WALK_TO_SHARED
                    if footprint_index in received
                    else BRANCH_WALK_TO_EMPTY
                )
                received.setdefault(footprint_index, []).append(
                    (point_index, branch)
                )
                arrivals = admitted.setdefault(footprint_index, [])
                arrivals.append((point_index, branch))
                held_single[footprint_index] = _holds_single(arrivals, records)
                links.append(
                    {
                        'fd_id': records[point_index].fd_id,
                        'asset_id': footprint_ids[footprint_index],
                        'branch': branch,
                        'distance_m': distance,
                        'walk_position': position,
                    }
                )
                break
            else:
                unlinked.append((point_index, reason))

        if len(links) + len(unlinked) != len(records):
            raise RuntimeError(
                f'The join accounted for {len(links) + len(unlinked)} of '
                f'{len(records)} points.'
            )

        capacities = {}
        if self.min_unit_area_sqft is not None:
            # The capacity of each footprint whose units the join can cut, from its
            # story count in stories, or else from that of the governing record of
            # the points it holds after the walk.
            for footprint_index, kept in admitted.items():
                asset_id = footprint_ids[footprint_index]
                if (
                    asset_id in (local_units or {})
                    or local.get(asset_id) == 'RES2'
                    or _unit_total([records[index] for index, _ in kept]) is None
                ):
                    continue
                capacity = self._read_capacity(
                    asset_id, kept, records, stories, plan_areas, floors
                )
                if capacity is not None:
                    capacities[footprint_index] = capacity
        observed, derived, cut = self._per_footprint(
            footprints,
            footprint_ids,
            received,
            admitted,
            records,
            local,
            capacities,
        )
        # links table, sorted by fd_id
        rows = sorted(links, key=lambda row: _ordering_key(row['fd_id']))
        links_frame = pd.DataFrame(rows, columns=list(LINK_COLUMNS))
        links_frame['distance_m'] = links_frame['distance_m'].astype(float)
        links_frame['walk_position'] = pd.array(
            [row['walk_position'] for row in rows], dtype='Int64'
        )
        return NSIJoinResult(
            observed=observed,
            derived=derived,
            links=links_frame,
            unlinked=_unlinked_frame(unlinked, records),
            branch_counts=_branch_counts(links, unlinked, records, inside),
            seed=self.seed,
            crs=crs,
            masked=pd.DataFrame(
                [
                    {
                        'fd_id': records[index].fd_id,
                        'asset_id': footprint_ids[inside[index]],
                        'local_occupancy': local[footprint_ids[inside[index]]],
                    }
                    for index in sorted(
                        masked, key=lambda index: _ordering_key(records[index].fd_id)
                    )
                ],
                columns=list(MASKED_COLUMNS),
            ),
            cut=pd.DataFrame(cut, columns=list(CUT_COLUMNS)),
        )

    @staticmethod
    def _read_footprints(
        footprints: AssetInventory,
    ) -> tuple[list[Any], np.ndarray]:
        """
        Read the footprints' ids and polygons.

        Args:
            footprints (AssetInventory):
                Polygon assets in EPSG:4326.

        Returns:
            tuple[list, numpy.ndarray]:
                The asset ids in inventory order and one shapely polygon or
                multipolygon per id.

        Raises:
            TypeError:
                If the input is not an ``AssetInventory``.
            ValueError:
                If it is empty or an asset is not a polygon.
        """
        if not isinstance(footprints, AssetInventory):
            raise TypeError(
                'footprints must be an AssetInventory, not '
                f'{type(footprints).__name__}.'
            )
        if not footprints.inventory:
            raise ValueError('The footprint inventory is empty.')
        ids = list(footprints.inventory)
        geometries = []
        bad = []
        for asset_id in ids:
            coordinates = footprints.inventory[asset_id].coordinates
            try:
                geometry = GeoTools.list_of_lists_to_geometry(coordinates)
            except (ValueError, TypeError):
                geometry = None
            if geometry is None or geometry.geom_type not in (
                'Polygon',
                'MultiPolygon',
            ):
                bad.append(asset_id)
            geometries.append(geometry)
        if bad:
            raise ValueError(
                f'{len(bad)} footprint(s) are not polygons: {_preview(bad)}.'
            )
        return ids, np.asarray(geometries, dtype=object)

    @staticmethod
    def _read_points(points: AssetInventory) -> list[_Point]:
        """
        Read and classify the NSI points.

        Args:
            points (AssetInventory):
                NSI point assets keyed by ``fd_id``.

        Returns:
            list[_Point]:
                One record per point, in inventory order.

        Raises:
            TypeError:
                If the input is not an ``AssetInventory``.
            ValueError:
                If it is empty, holds values per possible world, or has a point that
                is not a single coordinate or has no parseable ``OccupancyClass``.
        """
        if not isinstance(points, AssetInventory):
            raise TypeError(
                f'points must be an AssetInventory, not {type(points).__name__}.'
            )
        if not points.inventory:
            raise ValueError('The point inventory is empty.')
        if points.n_pw != 1:
            raise ValueError(
                f'The point inventory holds {points.n_pw} possible worlds. The '
                'join reads one NSI record per point and does not support '
                'values per world.'
            )
        records = []
        not_points = []
        no_class = []
        for fd_id, asset in points.inventory.items():
            coordinates = asset.coordinates
            if (
                len(coordinates) != 1
                or len(coordinates[0]) != 2  # noqa: PLR2004
                or stated_number(coordinates[0][0]) is None
                or stated_number(coordinates[0][1]) is None
            ):
                not_points.append(fd_id)
                continue
            features = asset.features
            nsi_class = parse_occupancy_class(features.get(OCCUPANCY_KEY))
            if nsi_class is None:
                no_class.append(fd_id)
                continue
            units, filled = unit_contribution(nsi_class, features.get(UNITS_KEY))
            classified = point_class(nsi_class, units)
            records.append(
                _Point(
                    fd_id=fd_id,
                    features=features,
                    x=float(coordinates[0][0]),
                    y=float(coordinates[0][1]),
                    nsi_class=nsi_class,
                    point_class=classified,
                    group=walk_group(classified),
                    units=units,
                    filled=filled,
                    tier=occupancy_tier(classified),
                )
            )
        if not_points:
            raise ValueError(
                f'{len(not_points)} NSI asset(s) are not single points: '
                f'{_preview(not_points)}.'
            )
        if no_class:
            raise ValueError(
                f'{len(no_class)} NSI point(s) carry no parseable '
                f'{OCCUPANCY_KEY}: {_preview(no_class)}; to_simcenter of '
                'brails.scrapers.nsi_parser.nsi_conventions renames the fields of '
                "points that still carry NSI's own names."
            )
        return records

    @staticmethod
    def _inside_pass(
        polygons: np.ndarray,
        polygons_m: np.ndarray,
        point_geoms: np.ndarray,
        points_m: np.ndarray,
        footprint_rank: np.ndarray,
    ) -> dict[int, int]:
        """
        Assign every point that a footprint covers.

        Args:
            polygons (numpy.ndarray):
                The footprints in EPSG:4326.
            polygons_m (numpy.ndarray):
                The footprints in the projected CRS.
            point_geoms (numpy.ndarray):
                The points in EPSG:4326.
            points_m (numpy.ndarray):
                The points in the projected CRS.
            footprint_rank (numpy.ndarray):
                Each footprint's rank in ascending asset id.

        Returns:
            dict[int, int]:
                The footprint index of each point inside one, by point index.
        """
        tree = shapely.STRtree(polygons)
        point_index, footprint_index = tree.query(
            point_geoms, predicate='intersects'
        )
        if point_index.size == 0:
            return {}
        hits = pd.DataFrame(
            {
                'point': point_index,
                'footprint': footprint_index,
                'area': shapely.area(polygons_m[footprint_index]),
                'centroid_distance': shapely.distance(
                    shapely.centroid(polygons_m[footprint_index]),
                    points_m[point_index],
                ),
                'rank': footprint_rank[footprint_index],
            }
        )
        hits = hits.sort_values(
            ['point', 'area', 'centroid_distance', 'rank'], kind='mergesort'
        ).drop_duplicates('point')
        return dict(zip(hits['point'].tolist(), hits['footprint'].tolist()))

    def _candidates(
        self,
        walkers: list[int],
        points_m: np.ndarray,
        polygons_m: np.ndarray,
        footprint_rank: np.ndarray,
    ) -> dict[int, list[tuple[int, float]]]:
        """
        List the footprints within the cap of each walking point.

        Args:
            walkers (list[int]):
                Indices of the points outside every footprint.
            points_m (numpy.ndarray):
                The points in the projected CRS.
            polygons_m (numpy.ndarray):
                The footprints in the projected CRS.
            footprint_rank (numpy.ndarray):
                Each footprint's rank in ascending asset id.

        Returns:
            dict[int, list[tuple[int, float]]]:
                By point index, the footprints within the cap as
                ``(footprint index, distance in meters)``, nearest first, ties by
                asset id. A point with none is absent.
        """
        if not walkers:
            return {}
        walker_array = np.asarray(walkers)
        tree = shapely.STRtree(polygons_m)
        query_index, footprint_index = tree.query(
            points_m[walker_array], predicate='dwithin', distance=self.cap_m
        )
        if query_index.size == 0:
            return {}
        pairs = pd.DataFrame(
            {
                'point': walker_array[query_index],
                'footprint': footprint_index,
                'distance': shapely.distance(
                    points_m[walker_array[query_index]], polygons_m[footprint_index]
                ),
                'rank': footprint_rank[footprint_index],
            }
        )
        pairs = pairs[pairs['distance'] <= self.cap_m].sort_values(
            ['point', 'distance', 'rank'], kind='mergesort'
        )
        candidates: dict[int, list[tuple[int, float]]] = {}
        for point, footprint, distance in zip(
            pairs['point'].tolist(),
            pairs['footprint'].tolist(),
            pairs['distance'].tolist(),
        ):
            candidates.setdefault(point, []).append((footprint, distance))
        return candidates

    def _read_capacity(
        self,
        asset_id: Hashable,
        arrivals: list[tuple[int, str]],
        records: list[_Point],
        stories: Mapping[Hashable, float] | None,
        plan_areas: Mapping[Hashable, float],
        floors: Mapping[Hashable, Sequence[tuple[float, float]]] | None,
    ) -> int | None:
        """
        Read a footprint's capacity on the governing record of the given points.

        Args:
            asset_id (Hashable):
                The footprint's id.
            arrivals (list):
                The points read as the footprint's, as ``(point index, branch)``.
            records (list[_Point]):
                The join's points, which ``arrivals`` indexes.
            stories (Mapping[Hashable, float] or None):
                The argument of :meth:`join`.
            plan_areas (Mapping[Hashable, float]):
                The argument of :meth:`join`.
            floors (Mapping[Hashable, Sequence[tuple[float, float]]] or None):
                The argument of :meth:`join`.

        Returns:
            int or None:
                The housing units the footprint's gross area holds at
                ``min_unit_area_sqft`` per unit, None where it has no plan area or
                no story count.
        """
        story_count = (stories or {}).get(
            asset_id,
            records[_governing(arrivals, records)].features.get(STORIES_KEY),
        )
        if asset_id not in plan_areas or is_missing_value(story_count):
            return None
        area = gross_area(
            plan_areas[asset_id], story_count, (floors or {}).get(asset_id, ())
        )
        return unit_capacity(area, self.min_unit_area_sqft)

    def _has_room(
        self,
        point_index: int,
        asset_id: Hashable,
        arrivals: list[tuple[int, str]],
        records: list[_Point],
        local_units: Mapping[Hashable, float] | None,
        stories: Mapping[Hashable, float] | None,
        plan_areas: Mapping[Hashable, float],
        floors: Mapping[Hashable, Sequence[tuple[float, float]]] | None,
    ) -> bool:
        """
        Tell whether a footprint has room for a walking point.

        Args:
            point_index (int):
                The index in ``records`` of the walking point.
            asset_id (Hashable):
                The footprint's id.
            arrivals (list):
                The footprint's admitted points, as ``(point index, branch)``.
            records (list[_Point]):
                The join's points, which ``point_index`` and ``arrivals`` index.
            local_units (Mapping[Hashable, float] or None):
                The argument of :meth:`join`.
            stories (Mapping[Hashable, float] or None):
                The argument of :meth:`join`.
            plan_areas (Mapping[Hashable, float]):
                The argument of :meth:`join`.
            floors (Mapping[Hashable, Sequence[tuple[float, float]]] or None):
                The argument of :meth:`join`.

        Returns:
            bool:
                False where the point is multi-family and the footprint's capacity,
                read with the point joined, less the units the footprint holds is
                below the point's units; True otherwise. A footprint that
                ``local_units`` names holds its count there in place of the units of
                the points inside it.
        """
        record = records[point_index]
        if record.group != GROUP_MULTI_FAMILY:
            return True
        capacity = self._read_capacity(
            asset_id,
            [*arrivals, (point_index, BRANCH_WALK_TO_SHARED)],
            records,
            stories,
            plan_areas,
            floors,
        )
        if capacity is None:
            return True
        if asset_id in (local_units or {}):
            walked = [
                records[index]
                for index, branch in arrivals
                if branch != BRANCH_INSIDE
            ]
            held = local_units[asset_id] + (_unit_total(walked) or 0)
        else:
            held = _unit_total([records[index] for index, _ in arrivals]) or 0
        return capacity - held >= record.units

    @staticmethod
    def _per_footprint(
        footprints: AssetInventory,
        footprint_ids: list[Any],
        received: dict[int, list[tuple[int, str]]],
        admitted: dict[int, list[tuple[int, str]]],
        records: list[_Point],
        local: Mapping[Hashable, str],
        capacities: Mapping[int, int],
    ) -> tuple[AssetInventory, AssetInventory, list[dict[str, Any]]]:
        """
        Build the observed and derived values of each receiving footprint.

        Args:
            footprints (AssetInventory):
                The footprint inventory, for its geometry.
            footprint_ids (list):
                The footprint ids by index.
            received (dict):
                By footprint index, its points as ``(point index, branch)``.
            admitted (dict):
                By footprint index, its points that are not masked, in the form of
                ``received``.
            records (list[_Point]):
                The points.
            local (Mapping[Hashable, str]):
                The local occupancy class or occupancy group by footprint id.
            capacities (Mapping[int, int]):
                By footprint index, the capacity of each footprint the join can cut.

        Returns:
            tuple[AssetInventory, AssetInventory, list[dict]]:
                The observed and the derived inventory, in ascending asset id, and
                the rows of the result's ``cut``.
        """
        observed = AssetInventory()
        derived = AssetInventory()
        cut = []
        for footprint_index in sorted(
            received, key=lambda index: _ordering_key(footprint_ids[index])
        ):
            asset_id = footprint_ids[footprint_index]
            arrivals = received[footprint_index]
            kept = admitted.get(footprint_index, [])
            governing = _governing(kept or arrivals, records)
            features, extra, row = _footprint_values(
                arrivals,
                kept,
                governing,
                records,
                local.get(asset_id),
                capacities.get(footprint_index),
            )
            if row is not None:
                cut.append({'asset_id': asset_id, **row})
            coordinates = footprints.inventory[asset_id].coordinates
            observed.add_asset(
                asset_id, Asset(asset_id, copy.deepcopy(coordinates), features)
            )
            if extra:
                derived.add_asset(
                    asset_id, Asset(asset_id, copy.deepcopy(coordinates), extra)
                )
        return observed, derived, cut


def _governing(arrivals: list[tuple[int, str]], records: list[_Point]) -> int:
    """
    Choose the governing record of a footprint by the governing key.

    Args:
        arrivals (list):
            The footprint's points as ``(point index, branch)``.
        records (list[_Point]):
            The points.

    Returns:
        int:
            The index of the point that ranks first by :func:`_governing_key`. The
            order of arrival plays no part.
    """
    return min(
        (index for index, _ in arrivals),
        key=lambda index: _governing_key(records[index]),
    )


def _governing_key(record: _Point) -> tuple[int, bool, bool, float, tuple]:
    """
    Build the key that ranks a footprint's records for governance.

    Args:
        record (_Point):
            One received point.

    Returns:
        tuple:
            The record's tier, whether it is RES2, whether its gross area is
            missing, its negated gross area and its fd_id; the lowest key governs.
    """
    area = stated_number(record.features.get(GROSS_AREA_KEY))
    return (
        occupancy_tier(record.nsi_class),
        record.nsi_class == 'RES2',
        area is None,
        0.0 if area is None else -float(area),
        _ordering_key(record.fd_id),
    )


def _unit_total(members: list[_Point]) -> float | int | None:
    """
    Sum the units of a footprint's housing records.

    Args:
        members (list[_Point]):
            The footprint's points.

    Returns:
        float or int or None:
            The sum of their contributions, or None where none of them is a housing
            record.
    """
    housing = [member.units for member in members if member.units is not None]
    return sum(housing) if housing else None


def _footprint_class(lead: _Point, units: float | None) -> tuple[str, bool]:
    """
    Return a footprint's occupancy class and whether the count band set it.

    Args:
        lead (_Point):
            The footprint's governing record.
        units (float or None):
            The footprint's units (:func:`_unit_total`).

    Returns:
        tuple[str, bool]:
            The count band of ``units`` and True where the governing record's
            occupancy class, RES3A to RES3F counted as RES3, is in
            :data:`~brails.utils.unit_count_rules.COUNTED_FAMILIES`, or is RES2 and
            ``units`` is above one; otherwise the governing record's occupancy class
            and False.
    """
    # RES3A to RES3F count as RES3
    family = 'RES3' if lead.nsi_class in RES3_CLASSES else lead.nsi_class
    if units is not None and (
        family in COUNTED_FAMILIES or (family == 'RES2' and units > 1)
    ):
        return count_band(units), True
    return lead.nsi_class, False


def _holds_single(arrivals: list[tuple[int, str]], records: list[_Point]) -> bool:
    """
    Tell whether the class a footprint takes from its points is single.

    Args:
        arrivals (list):
            The footprint's points as ``(point index, branch)``.
        records (list[_Point]):
            The points.

    Returns:
        bool:
            Whether the footprint's class is in :data:`SINGLE_CLASSES`.
    """
    lead = records[_governing(arrivals, records)]
    units = _unit_total([records[index] for index, _ in arrivals])
    return _footprint_class(lead, units)[0] in SINGLE_CLASSES


def _footprint_values(  # noqa: C901
    arrivals: list[tuple[int, str]],
    admitted: list[tuple[int, str]],
    governing: int,
    records: list[_Point],
    local_value: str | None,
    capacity: int | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """
    Compute a footprint's observed and derived features and its cut.

    Args:
        arrivals (list):
            The footprint's points as ``(point index, branch)``.
        admitted (list):
            The arrivals that are not masked.
        governing (int):
            The index of the governing point.
        records (list[_Point]):
            The points.
        local_value (str or None):
            The footprint's value of ``local_occupancy``, None where it has none.
        capacity (int or None):
            The footprint's capacity, None where it has none or the join does not
            cut its units.

    Returns:
        tuple[dict, dict, dict or None]:
            The observed and the derived features, and the footprint's row of the
            result's ``cut``, None where its units are not cut.
    """
    members = [records[index] for index, _ in admitted]
    lead = records[governing]

    observed = dict(lead.features)
    for name in (
        'Longitude',
        'Latitude',
        GROSS_AREA_KEY,
        REPLACEMENT_COST_KEY,
        UNITS_KEY,
        ID_FIELD,
    ):
        observed.pop(name, None)
    nsi_label = observed.pop(OCCUPANCY_KEY, None)
    if not members:
        observed = {}
    if nsi_label is not None:
        observed['NSIOccupancyClass'] = nsi_label
    derived: dict[str, Any] = {}

    units = _unit_total(members)
    filled = any(member.filled for member in members)
    cut = None
    if capacity is not None and units is not None and units > max(capacity, 1):
        footprint_class = _footprint_class(lead, units)[0]
        class_after, units_after = fit_to_capacity(footprint_class, units, capacity)
        cut = {
            'class_before': footprint_class,
            'units_before': units,
            'capacity': capacity,
            'class_after': class_after,
            'units_after': units_after,
        }
    count = units if cut is None else cut['units_after']
    # the range of a local housing occupancy class or of the group HOUSING
    low, high = (
        unit_range(local_value)
        if local_value in (*HOUSING_CLASSES, HOUSING_GROUP)
        else (None, None)
    )
    if units is None:
        observed[UNITS_STATUS_KEY] = STATUS_NONE
    elif low is not None and (
        filled or not low <= count <= (math.inf if high is None else high)
    ):
        observed[UNITS_STATUS_KEY] = STATUS_OUTSIDE_LOCAL_CLASS
    elif cut is not None:
        observed[UNITS_STATUS_KEY] = STATUS_CUT
        derived[UNITS_KEY] = count
    elif filled:
        observed[UNITS_STATUS_KEY] = STATUS_MIDPOINT_FILLED
        derived[UNITS_KEY] = float(units)
    else:
        observed[UNITS_STATUS_KEY] = STATUS_COUNTED
        observed[UNITS_KEY] = units
    if cut is not None:
        cut['written'] = observed[UNITS_STATUS_KEY] == STATUS_CUT

    if members and local_value in (None, HOUSING_GROUP, NONRESIDENTIAL_GROUP):
        footprint_class, banded = _footprint_class(lead, units)
        if cut is not None:
            derived[OCCUPANCY_KEY] = cut['class_after']
        elif banded:
            derived[OCCUPANCY_KEY] = footprint_class
        else:
            observed[OCCUPANCY_KEY] = footprint_class

    for name in (GROSS_AREA_KEY, REPLACEMENT_COST_KEY):
        stated = [
            value
            for value in (
                stated_number(member.features.get(name)) for member in members
            )
            if value is not None
        ]
        if len(stated) == 1:
            observed[name] = stated[0]
        elif len(stated) > 1:
            derived[name] = float(sum(stated))

    observed['NSIGoverningRecord'] = lead.fd_id
    observed['NSIRecords'] = ';'.join(
        str(fd_id)
        for fd_id in sorted(
            (records[index].fd_id for index, _ in arrivals), key=_ordering_key
        )
    )
    observed['NSIReach'] = (
        REACH_INSIDE
        if any(branch == BRANCH_INSIDE for _, branch in admitted or arrivals)
        else REACH_WALK
    )
    return observed, derived, cut


def _unlinked_frame(
    unlinked: list[tuple[int, str]], records: list[_Point]
) -> pd.DataFrame:
    """
    Tabulate the unlinked points in ascending ``fd_id``.

    Args:
        unlinked (list[tuple[int, str]]):
            ``(point index, reason)`` per unlinked point.
        records (list[_Point]):
            The points.

    Returns:
        pandas.DataFrame:
            The columns of :data:`UNLINKED_COLUMNS`.
    """
    rows = []
    for index, reason in unlinked:
        record = records[index]
        rows.append(
            {
                'fd_id': record.fd_id,
                OCCUPANCY_KEY: record.features.get(OCCUPANCY_KEY),
                'point_class': record.point_class,
                UNITS_KEY: record.features.get(UNITS_KEY),
                'units': np.nan if record.units is None else float(record.units),
                'cbfips': record.features.get(BLOCK_FIELD),
                'x': record.x,
                'y': record.y,
                'reason': reason,
            }
        )
    rows.sort(key=lambda row: _ordering_key(row['fd_id']))
    return pd.DataFrame(rows, columns=list(UNLINKED_COLUMNS))


def _branch_counts(
    links: list[dict[str, Any]],
    unlinked: list[tuple[int, str]],
    records: list[_Point],
    inside: dict[int, int],
) -> pd.DataFrame:
    """
    Count the points by branch and walk group.

    Args:
        links (list[dict]):
            One entry per linked point.
        unlinked (list[tuple[int, str]]):
            ``(point index, reason)`` per unlinked point.
        records (list[_Point]):
            The points.
        inside (dict[int, int]):
            The footprint of each point inside one.

    Returns:
        pandas.DataFrame:
            Rows :data:`BRANCH_COUNT_ROWS`, columns :data:`GROUPS` and ``'all'``.
    """
    counts = pd.DataFrame(
        0, index=list(BRANCH_COUNT_ROWS), columns=[*GROUPS, ALL_GROUPS]
    )
    group_of = {record.fd_id: record.group for record in records}
    for row in links:
        counts.loc[row['branch'], group_of[row['fd_id']]] += 1
    for index, reason in unlinked:
        counts.loc[f'unlinked_{reason}', records[index].group] += 1

    at_coordinate: dict[tuple[float, float], int] = {}
    for record in records:
        key = (record.x, record.y)
        at_coordinate[key] = at_coordinate.get(key, 0) + 1
    for index, record in enumerate(records):
        if index not in inside and at_coordinate[(record.x, record.y)] > 1:
            counts.loc[STACKED_OUTSIDE, record.group] += 1

    counts[ALL_GROUPS] = counts[list(GROUPS)].sum(axis=1)
    counts.index.name = 'branch'
    return counts
