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
Complete the Appendix A structure type tables of each Hazus region group.

The section "The completed West Coast tables" of the README beside this module states
what the completion rests on.

.. autosummary::

      CellFill
      is_implausible
      get_fill_routes
      get_completed_weights
"""

from __future__ import annotations

from copy import deepcopy
from types import MappingProxyType
from typing import NamedTuple

from brails.inferers.hazus_inferer_earthquake.hazus_rulesets import (
    UNREINFORCED_MASONRY_TYPES,
    WEST_COAST,
    get_hazus_general_type_membership,
    get_hazus_occ_type_mapping,
    get_hazus_sampling_height_band,
    get_hazus_sampling_height_bands,
    get_hazus_unreinforced_design_levels,
)

# The least share of its weight a source row must keep to pass a route.
HALF_MASS = 0.5

ROUTE_ADJACENT_ERA = 'adjacent_era'
ROUTE_BAND_BELOW = 'band_below'
ROUTE_FALLBACK = 'fallback'

_BANDS = tuple(get_hazus_sampling_height_bands())
_LOWEST_BAND = _BANDS[0]
_HIGHEST_BAND = _BANDS[-1]

# The types a route sets aside when it measures a source row's kept mass, by region
# group: UNREINFORCED_MASONRY_TYPES where the region admits them at Pre-Code alone,
# and none where it admits them at a later design level too.
_SET_ASIDE = MappingProxyType(
    {
        region: UNREINFORCED_MASONRY_TYPES if levels == ('Pre-Code',) else ()
        for region, levels in get_hazus_unreinforced_design_levels().items()
    }
)

# Occupancy classes treated as implausible above low-rise, and those treated as
# implausible at high-rise.
_IMPLAUSIBLE_ABOVE_LOW_RISE = ('RES2', 'AGR1')
_IMPLAUSIBLE_AT_HIGH_RISE = (
    'IND1',
    'IND2',
    'IND3',
    'IND4',
    'IND6',
    'EDU1',
    'GOV2',
    'REL1',
)

# The occupancy class and story band pairs treated as implausible in every region.
IMPLAUSIBLE_PAIRS = frozenset(
    {
        (occupancy, band)
        for occupancy in _IMPLAUSIBLE_ABOVE_LOW_RISE
        for band in _BANDS
        if band != _LOWEST_BAND
    }
    | {(occupancy, _HIGHEST_BAND) for occupancy in _IMPLAUSIBLE_AT_HIGH_RISE}
)


class CellFill(NamedTuple):
    """
    How one empty cell is filled.

    Attributes:
        route (str):
            ``ROUTE_ADJACENT_ERA``, ``ROUTE_BAND_BELOW`` or ``ROUTE_FALLBACK``.
        source (tuple):
            The source cell as ``(occupancy, band, era)``, or for the fallback the
            ``(band, era)`` whose printed rows it combines. The era is ``''`` in the
            Mid-West and East Coast tables, which have one era.
        kept_mass (float | None):
            The share of the source row's weight left on the target story band's type
            list without the types the region sets aside (on the West Coast,
            ``UNREINFORCED_MASONRY_TYPES``, elsewhere none), or None for a fallback.
    """

    route: str
    source: tuple
    kept_mass: float | None


def is_implausible(occupancy: str, stories: int) -> bool:
    """
    Say whether an occupancy class and story count form an implausible pair.

    Args:
        occupancy (str):
            Occupancy class as the Appendix A tables key it.
        stories (int):
            Story count, one or more.

    Returns:
        bool:
            True where ``occupancy`` and the story band of ``stories`` form a pair in
            ``IMPLAUSIBLE_PAIRS``.

    Raises:
        ValueError:
            If no story band covers the count.
    """
    return (
        occupancy,
        get_hazus_sampling_height_band(stories),
    ) in IMPLAUSIBLE_PAIRS


def get_fill_routes(region: str) -> dict[tuple[str, str, str], CellFill]:
    """
    Return the route that fills each empty cell of a region group's tables.

    A cell takes the first of the two routes below whose source keeps at least
    ``HALF_MASS`` of its weight on the target story band's type list without the
    types the region sets aside, and otherwise the fallback. The West Coast sets
    ``UNREINFORCED_MASONRY_TYPES`` aside, since it admits them at Pre-Code alone; the
    Mid-West and East Coast, which admit them at Low-Code too, set none aside. Cells
    of ``IMPLAUSIBLE_PAIRS`` are filled but never serve as sources, in every region.

    1. ``ROUTE_ADJACENT_ERA``: the same occupancy and story band in the neighboring
       era, the later one where both are sources. The Mid-West and East Coast tables
       have one era, so this route has no source there.
    2. ``ROUTE_BAND_BELOW``: the same occupancy and era one story band down.
    3. ``ROUTE_FALLBACK``: the printed rows of the story band and era, combined
       within each general building type (``_fallback_row``).

    Args:
        region (str):
            Region group, as ``get_hazus_occ_type_mapping`` keys its tables.

    Returns:
        dict[tuple[str, str, str], CellFill]:
            One entry per cell of occupancy class, story band and era the tables
            print no row for, keyed ``(occupancy, band, era)``, with the era ``''``
            in the Mid-West and East Coast tables.

    Raises:
        KeyError:
            If ``region`` is not a region group of the tables.
    """
    type_lists, weights = _tables(region)
    # blank cells of the printed tables, RES1 excluded
    empty_cells = [
        (occupancy, band, era)
        for occupancy, bands in weights.items()
        if occupancy != 'RES1'
        for band in _BANDS
        for era in bands[band]
        # an empty row is a cell the table leaves blank
        if not bands[band][era]
    ]
    return {
        cell: _fill_route(cell, type_lists, weights, _SET_ASIDE[region])
        for cell in empty_cells
    }


def get_completed_weights(region: str) -> dict:
    """
    Return a region group's weights with every empty cell filled.

    The nesting is that of the region's entry of the weights
    ``get_hazus_occ_type_mapping`` returns, with an era level on the West Coast only,
    and each filled row aligns with its story band's type list there. Printed rows,
    RES1 included, are returned unchanged.

    Args:
        region (str):
            Region group, as ``get_hazus_occ_type_mapping`` keys its tables.

    Returns:
        dict:
            Occupancy class to story band (to era, on the West Coast) to a weight
            list, which sums to 100 for a filled cell.

    Raises:
        KeyError:
            If ``region`` is not a region group of the tables.
    """
    type_lists, weights = _tables(region)
    # The fills are written into a copy, so that no filled row becomes a source or a
    # fallback input for another cell.
    completed = deepcopy(get_hazus_occ_type_mapping()[1][region])
    for cell, fill in get_fill_routes(region).items():
        occupancy, band, era = cell
        if fill.route == ROUTE_FALLBACK:
            row = _fallback_row(band, era, type_lists, weights)
        else:
            # the source cell's weights on this band's types
            source_occupancy, source_band, source_era = fill.source
            by_type = dict(
                zip(
                    type_lists[source_band],
                    weights[source_occupancy][source_band][source_era],
                )
            )
            row = [float(by_type.get(t, 0)) for t in type_lists[band]]
            total = sum(row)
            row = [100.0 * weight / total for weight in row]
        if era:
            completed[occupancy][band][era] = row
        else:
            # a table of one era holds the row under its story band
            completed[occupancy][band] = row
    return completed


def _tables(region: str) -> tuple[dict, dict]:
    """
    Return a region group's type lists and weights, every non-RES1 row under an era.

    Only the West Coast tables are stratified by era. The rows of the Mid-West and
    East Coast tables are each held under the one era ``''``, so that the routes
    read every region alike.

    Args:
        region (str):
            Region group, as ``get_hazus_occ_type_mapping`` keys its tables.

    Returns:
        tuple[dict, dict]:
            Story band to structure type list, and occupancy class to story band to
            era to the printed weights. RES1 is held as the transcription holds it.

    Raises:
        KeyError:
            If ``region`` is not a region group of the tables.
    """
    type_lists, weights = get_hazus_occ_type_mapping()
    if region == WEST_COAST:
        return type_lists[region], weights[region]
    by_era = {
        occupancy: (
            bands
            if occupancy == 'RES1'
            else {band: {'': row} for band, row in bands.items()}
        )
        for occupancy, bands in weights[region].items()
    }
    return type_lists[region], by_era


def _is_source(weights: dict, cell: tuple[str, str, str]) -> bool:
    """
    Say whether a cell may serve as a source for a fill.

    Args:
        weights (dict):
            The region's weights, every non-RES1 row under an era (``_tables``).
        cell (tuple[str, str, str]):
            ``(occupancy, band, era)``.

    Returns:
        bool:
            True where the cell is printed and its occupancy and story band are not
            in ``IMPLAUSIBLE_PAIRS``.
    """
    occupancy, band, era = cell
    return (occupancy, band) not in IMPLAUSIBLE_PAIRS and bool(
        weights[occupancy][band][era]
    )


def _kept_mass(
    source: tuple[str, str, str],
    target_band: str,
    type_lists: dict,
    weights: dict,
    set_aside: tuple[str, ...],
) -> float:
    """
    Measure the share of a source row a target story band can use.

    Args:
        source (tuple[str, str, str]):
            The source cell.
        target_band (str):
            The story band of the cell being filled.
        type_lists (dict):
            The region's type lists.
        weights (dict):
            The region's weights, every non-RES1 row under an era.
        set_aside (tuple[str, ...]):
            The structure types the region sets aside.

    Returns:
        float:
            The source row's weight on the target story band's type list without
            ``set_aside``, over its total weight.
    """
    occupancy, band, era = source
    row = weights[occupancy][band][era]
    usable = set(type_lists[target_band]) - set(set_aside)
    kept = sum(
        weight
        for structure_type, weight in zip(type_lists[band], row)
        if structure_type in usable
    )
    return kept / sum(row)


def _route_candidates(
    cell: tuple[str, str, str],
    type_lists: dict,
    weights: dict,
    set_aside: tuple[str, ...],
) -> list[tuple[str, tuple[str, str, str], float]]:
    """
    List the source each of the first two routes offers a cell.

    Args:
        cell (tuple[str, str, str]):
            The empty cell.
        type_lists (dict):
            The region's type lists.
        weights (dict):
            The region's weights, every non-RES1 row under an era.
        set_aside (tuple[str, ...]):
            The structure types the region sets aside.

    Returns:
        list[tuple[str, tuple[str, str, str], float]]:
            ``(route, source, kept_mass)`` for each route that has a source, in route
            order.
    """
    occupancy, band, era = cell
    # the eras of the cell's table, oldest first; one era has no neighbor
    eras = tuple(weights[occupancy][band])
    position = eras.index(era)
    band_position = _BANDS.index(band)
    # The later era neighbor comes first, so it wins where both are sources.
    offered = [
        (ROUTE_ADJACENT_ERA, (occupancy, band, eras[index]))
        for index in (position + 1, position - 1)
        if 0 <= index < len(eras)
    ]
    if band_position > 0:
        offered.append(
            (ROUTE_BAND_BELOW, (occupancy, _BANDS[band_position - 1], era))
        )
    chosen: dict[str, tuple[str, str, str]] = {}
    for route, source in offered:
        if route not in chosen and _is_source(weights, source):
            chosen[route] = source
    return [
        (route, source, _kept_mass(source, band, type_lists, weights, set_aside))
        for route, source in chosen.items()
    ]


def _fill_route(
    cell: tuple[str, str, str],
    type_lists: dict,
    weights: dict,
    set_aside: tuple[str, ...],
) -> CellFill:
    """
    Choose the route that fills one empty cell.

    Args:
        cell (tuple[str, str, str]):
            The empty cell.
        type_lists (dict):
            The region's type lists.
        weights (dict):
            The region's weights, every non-RES1 row under an era.
        set_aside (tuple[str, ...]):
            The structure types the region sets aside.

    Returns:
        CellFill:
            The first route whose source keeps at least ``HALF_MASS``, or the
            fallback.
    """
    _, band, era = cell
    return next(
        (
            CellFill(route, source, kept_mass)
            for route, source, kept_mass in _route_candidates(
                cell, type_lists, weights, set_aside
            )
            if kept_mass >= HALF_MASS
        ),
        CellFill(ROUTE_FALLBACK, (band, era), None),
    )


def _fallback_inputs(band: str, era: str, weights: dict) -> dict[str, list]:
    """
    Return the printed rows the fallback of a story band and era combines.

    Args:
        band (str):
            The story band of the cell being filled.
        era (str):
            The era of the cell being filled.
        weights (dict):
            The region's weights, every non-RES1 row under an era.

    Returns:
        dict[str, list]:
            Occupancy class to its printed row, for every non-RES1 class whose row of
            the story band and era is a source.
    """
    return {
        occupancy: bands[band][era]
        for occupancy, bands in sorted(weights.items())
        if occupancy != 'RES1' and _is_source(weights, (occupancy, band, era))
    }


def _fallback_row(
    band: str, era: str, type_lists: dict, weights: dict
) -> list[float]:
    """
    Combine the printed rows of a story band and era within each general type.

    The inputs are the rows of ``_fallback_inputs``. Each general type of
    ``get_hazus_general_type_membership`` receives the mean share of the input rows'
    weight on its members of the story band's type list, split among those members by
    their mean share within the general type over the rows that hold weight in it.

    Args:
        band (str):
            The story band of the cell being filled.
        era (str):
            The era of the cell being filled.
        type_lists (dict):
            The region's type lists.
        weights (dict):
            The region's weights, every non-RES1 row under an era.

    Returns:
        list[float]:
            Weights aligned with the story band's type list, summing to 100.
    """
    types = type_lists[band]
    rows = list(_fallback_inputs(band, era, weights).values())
    stored = dict.fromkeys(types, 0.0)
    for members in get_hazus_general_type_membership().values():
        positions = [i for i, t in enumerate(types) if t in members]
        if not positions:
            continue
        holding = [row for row in rows if sum(row[i] for i in positions) > 0]
        if not holding:
            continue
        share = sum(sum(row[i] for i in positions) / sum(row) for row in rows)
        share /= len(rows)
        for i in positions:
            conditional = sum(
                row[i] / sum(row[j] for j in positions) for row in holding
            ) / len(holding)
            stored[types[i]] = 100.0 * share * conditional
    return [stored[t] for t in types]
