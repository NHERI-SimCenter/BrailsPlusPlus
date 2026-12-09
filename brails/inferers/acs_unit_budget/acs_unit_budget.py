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
Allocate a block group's census housing units to footprints without unit counts.

.. autosummary::

      ACSUnitBudget
      UnitBudgetResult
      UnitClaim
"""

from __future__ import annotations

import math
import secrets
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from brails.constants import (
    AREA_FROM_CALLER,
    AREA_FROM_GROSS_AREA,
    AREA_FROM_PLAN_AREA,
    AREA_FROM_STORIES,
    BLOCK_GROUP_KEY,
    DEFAULT_MIN_AREA_SQFT,
    EARTH_RADIUS_M,
    GEOGRAPHIC_CRS,
    GEOID_LENGTH,
    GROSS_AREA_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    UNITS_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory, is_missing_value
from brails.utils.deterministic_sampling import asset_key_digest, keyed_uniforms
from brails.utils.source_updates import WITHHELD_COLUMNS
from brails.utils.unit_converter import UNIT_TO_METER
from brails.utils.unit_count_rules import (
    MIN_UNIT_AREA_SQFT,
    UNIT_COUNT_CLASSES,
    UNIT_MIDPOINTS,
    WHOLE_UNIT_MIDPOINTS,
    stated_number,
    unit_capacity,
    unit_contribution,
    unit_range,
    whole_number,
)
from brails.utils.world_values import collapse_realizations

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Mapping, Sequence

    from brails.imputers.observed_donor_imputer.observed_donor_imputer import (
        ObservedDonorImputer,
    )

# Purpose label of the per-world order in which dwellings receive bins.
PURPOSE_UNIT_BUDGET = 'unit_budget'

# The B25024 size bins, by label, with the table lines each sums. The table
# and the Hazus occupancy classes the bins take: README.md beside this module, "The
# census table and the occupancy classes".
B25024_BINS = {
    '1': ('002', '003'),
    '2': ('004',),
    '3-4': ('005',),
    '5-9': ('006',),
    '10-19': ('007',),
    '20-49': ('008',),
    '50+': ('009',),
}

# The Hazus occupancy class of each bin. The unit ranges of the B25024 bins are the
# count bands of the Hazus occupancy classes (COUNT_BANDS), so a bin's range is its
# occupancy class's band.
BIN_CLASSES = {
    '1': 'RES1',
    '2': 'RES3A',
    '3-4': 'RES3B',
    '5-9': 'RES3C',
    '10-19': 'RES3D',
    '20-49': 'RES3E',
    '50+': 'RES3F',
}

BIN_OF_CLASS = {occupancy: label for label, occupancy in BIN_CLASSES.items()}

# The B25024 line of mobile homes. Line 011, boat, RV, van, is not used.
MOBILE_HOME_BIN = '010'

# Labels of the mobile-home bin and of the sum of the size bins in the diagnostic and
# the gaps.
MOBILE_HOME_LABEL = 'mobile_home'
TOTAL_LABEL = 'total'

MOBILE_HOME_CLASS = 'RES2'
MOBILE_HOME_UNITS = 1

# The occupancy class of a reached footprint the mobile-home rule may reclassify.
RELABEL_CLASS = 'RES1'

# The table name and the block-group column of the B25024 table.
B25024_TABLE = 'B25024'
GEOID_COLUMN = 'geoid'

# The default distance in meters to a mobile-home park point within which a footprint
# may become a mobile home.
DEFAULT_MH_PARK_RADIUS_M = 300.0

# Under drop_without_acs, a small target in a block group without census counts is
# dropped when its residential probability is below this.
DROP_PROBABILITY = 0.5

# Outcomes of the log.
OUTCOME_MOBILE_HOME = 'mobile_home'
OUTCOME_RELABELED = 'relabeled'
OUTCOME_DWELLING = 'dwelling'
OUTCOME_DROPPED = 'dropped'
OUTCOME_NONRESIDENTIAL = 'nonresidential'
OUTCOME_NO_ACS = 'no_acs'
OUTCOME_CLAIM = 'claim'

# Kinds of budget gap. A candidate shortfall without a bin counts the buildings
# beyond the number of candidates, and one with a bin the buildings of that bin no
# remaining candidate can hold. Units clipped are those of a bin beyond its
# buildings' range, and units over capacity those its dwellings' capacities cannot
# hold. Units beyond the census are those the claims hold outside the census count.
GAP_NO_ACS = 'no_acs'
GAP_MOBILE_HOME_SHORTFALL = 'mobile_home_shortfall'
GAP_CANDIDATE_SHORTFALL = 'candidate_shortfall'
GAP_BUILDINGS_WITHOUT_UNITS = 'buildings_without_units'
GAP_BIN_WITHOUT_BUILDING = 'bin_without_building'
GAP_UNITS_CLIPPED = 'units_clipped'
GAP_UNITS_OVER_CAPACITY = 'units_over_capacity'
GAP_UNITS_BEYOND_CENSUS = 'units_beyond_census'

LOG_COLUMNS = (
    'asset_id',
    'block_group',
    'reached',
    'outcome',
    'probability',
    'rank',
    'plan_area_sqft',
    'gross_area_source',
    'stories',
    'capacity',
    'mh_park_distance_m',
    'priority',
)
GAP_COLUMNS = ('block_group', 'bin', 'kind', 'count', 'units')
DIAGNOSTIC_COLUMNS = (
    'block_group',
    'world',
    'bin',
    'estimate',
    'margin',
    'reached_units',
    'generated_units',
    'reserved_units',
    'beyond_units',
    'total_units',
    'lower',
    'upper',
    'outside',
)


class UnitClaim(NamedTuple):
    """
    The occupancy classes and least unit count a caller gives a claimed footprint.

    The section "Claims" of the README beside this module states what the budget does
    with a claim.

    Attributes:
        classes (tuple[str, ...]):
            The occupancy classes the footprint may take: values of
            :data:`BIN_CLASSES`, or :data:`MOBILE_HOME_CLASS` alone.
        least (int):
            The fewest units the footprint may hold, at least 1, and 1 for a claim of
            :data:`MOBILE_HOME_CLASS`, which holds one unit. Defaults to 1.
    """

    classes: tuple[str, ...]
    least: int = 1


def _claim_units(
    claim: UnitClaim, occupancy: str, capacity: int
) -> tuple[int, int, int]:
    """
    Return a claim's least unit count, cap and units beyond the census.

    The section "Claims" of the README beside this module defines the three.

    Args:
        claim (UnitClaim):
            The occupancy classes and least unit count a caller gives the footprint.
        occupancy (str):
            The occupancy class of :data:`BIN_CLASSES` the claim takes.
        capacity (int):
            The whole number of units the footprint's gross area holds.

    Returns:
        tuple[int, int, int]:
            The least unit count, the cap and the units beyond the census.
    """
    low, high = unit_range(occupancy)
    least = max(claim.least, low)
    top = capacity if high is None else min(capacity, high)
    beyond = min(WHOLE_UNIT_MIDPOINTS[occupancy], capacity)
    return least, max(least, top), max(least, beyond)


def _class_of_fewest_units(classes: tuple[str, ...]) -> str:
    """
    Return the occupancy class of a claim whose least unit count is lowest.

    Args:
        classes (tuple[str, ...]):
            The occupancy classes of :data:`BIN_CLASSES` a claim may take.

    Returns:
        str:
            The first of them in the order of their least unit counts.
    """
    return min(classes, key=lambda c: unit_range(c)[0])


class UnitBudgetResult(NamedTuple):
    """
    The result of :meth:`ACSUnitBudget.allocate`.

    Attributes:
        imputed (AssetInventory):
            :data:`~brails.constants.OCCUPANCY_KEY` and
            :data:`~brails.constants.UNITS_KEY` of each dwelling, mobile home and
            claim, and the occupancy class alone of each reached footprint made a
            mobile home, in every possible world, stored by
            :func:`~brails.utils.world_values.collapse_realizations`. A claim whose
            footprint already holds its single occupancy class is given its unit
            count only.
        withheld (pandas.DataFrame):
            The occupancy class of each reached footprint made a mobile home, which
            the caller removes from its source, with the columns of
            :data:`~brails.utils.source_updates.WITHHELD_COLUMNS`, as
            :func:`~brails.utils.source_updates.apply_to_sources` takes them.
        residential (dict[Hashable, bool]):
            The residential status of each target the budget decided and of each
            claim: true for dwellings, mobile homes and claims, false for the
            targets passed on as nonresidential.
        dropped (tuple):
            The targets dropped, in ascending order of the id as a string.
        nonresidential (tuple):
            The targets passed on as nonresidential, in the same order.
        diagnostic (pandas.DataFrame):
            One row per block group with census counts, world and bin, the
            mobile-home bin and :data:`TOTAL_LABEL` included, with the columns of
            :data:`DIAGNOSTIC_COLUMNS`: the units the reached footprints hold
            (``reached_units``), those placed on dwellings (``generated_units``) and
            on the claims within and beyond the census (``reserved_units``,
            ``beyond_units``), their sum (``total_units``), and whether it lies
            beyond the census count (``estimate``) less and plus
            :attr:`ACSUnitBudget.moe_factor` times the margin (``lower``, ``upper``,
            ``outside``).
        gaps (pandas.DataFrame):
            What the budget could not place, and the block groups without census
            counts, with the columns of :data:`GAP_COLUMNS`. ``count`` holds
            buildings, or targets for :data:`GAP_NO_ACS`, or claims for
            :data:`GAP_UNITS_BEYOND_CENSUS`, and ``units`` holds units. Each of the
            two is the largest over the worlds.
        log (pandas.DataFrame):
            One row per target, per reached footprint made a mobile home and per
            claim, with the columns of :data:`LOG_COLUMNS`: its outcome, its
            residential probability and rank, its plan area, where its gross area
            comes from, the story count that multiplied the plan area (NaN where none
            did), its capacity, its distance to a mobile-home park point, and whether
            it is a target of ``priority``.
        seed (int):
            The seed of the per-world order.
    """

    imputed: AssetInventory
    withheld: pd.DataFrame
    residential: dict
    dropped: tuple
    nonresidential: tuple
    diagnostic: pd.DataFrame
    gaps: pd.DataFrame
    log: pd.DataFrame
    seed: int


class _BudgetRow(NamedTuple):
    """
    The B25024 counts of one block group.

    Attributes:
        estimate (dict[str, float]):
            The census count per bin label and :data:`MOBILE_HOME_LABEL`.
        margin (dict[str, float]):
            The margin of error per label, zero where negative or missing.
    """

    estimate: dict
    margin: dict


class _BudgetSite(NamedTuple):
    """
    Where an asset is and how large it is.

    Attributes:
        area_m2 (float):
            Plan area in square meters, zero without area.
        block_group (str | None):
            The block-group GEOID.
        mh_park_m (float):
            Distance to the nearest mobile-home park point in meters, infinite
            without area or mobile-home park points.
        gross_m2 (float):
            The gross area in square meters.
        capacity (int):
            The whole number of units the gross area holds.
        gross_source (str):
            Where the gross area comes from:
            :data:`~brails.constants.AREA_FROM_CALLER`,
            :data:`~brails.constants.AREA_FROM_GROSS_AREA`,
            :data:`~brails.constants.AREA_FROM_STORIES` or
            :data:`~brails.constants.AREA_FROM_PLAN_AREA`.
        stories (float):
            The story count that multiplied the plan area, NaN where none did.
    """

    area_m2: float
    block_group: str | None
    mh_park_m: float
    gross_m2: float
    capacity: int
    gross_source: str
    stories: float


class _BudgetGroup(NamedTuple):
    """
    One block group with its counts and footprints.

    Attributes:
        geoid (str | None):
            The GEOID.
        row (_BudgetRow | None):
            Its counts, ``None`` without census counts.
        target_ids (list):
            Its targets, in ascending order of the id as a string.
        reached_ids (list):
            Its reached footprints, in the same order.
    """

    geoid: str | None
    row: _BudgetRow | None
    target_ids: list
    reached_ids: list


class _BudgetCall(NamedTuple):
    """
    The inputs of one :meth:`ACSUnitBudget.allocate` call.

    Attributes:
        reached (AssetInventory):
            The reached footprints.
        target_sites (dict):
            The targets' sites.
        reached_sites (dict):
            The reached footprints' sites.
        chances (dict):
            The targets' residential probabilities.
        relabel_sources (Mapping | None):
            As :meth:`ACSUnitBudget.allocate` takes it.
        claims (dict):
            The claims per reached footprint, their occupancy classes without
            repeats.
        drawn (dict):
            The claims other than those of :data:`MOBILE_HOME_CLASS`, which take
            their units in a size bin.
        priority (frozenset):
            The targets ranked ahead of every other.
        nonresidential (frozenset):
            The targets that never become dwellings or mobile homes.
        state (_BudgetAllocation):
            The allocation being built.
    """

    reached: AssetInventory
    target_sites: dict
    reached_sites: dict
    chances: dict
    relabel_sources: Mapping | None
    claims: dict
    drawn: dict
    priority: frozenset
    nonresidential: frozenset
    state: _BudgetAllocation


class ACSUnitBudget:
    """
    Allocate each block group's census housing units to footprints of unknown use.

    The census table B25024 counts a block group's housing units by the number of
    units in their building. :meth:`allocate` subtracts the units of the reached
    footprints from these counts and places the rest on the targets and the claims
    (:class:`UnitClaim`). In each possible world it makes some targets
    :data:`MOBILE_HOME_CLASS` mobile homes and others dwellings with an occupancy
    class of :data:`BIN_CLASSES`, drops the small targets left and passes the others
    on as nonresidential. No dwelling holds more units than its capacity, the units
    its gross area holds at :attr:`min_unit_area_sqft` square feet per unit, and no
    claim more than its capacity or its least unit count, whichever is larger. A
    caller may give the gross areas of footprints, which then replace the areas the
    budget reads from their features. The README beside this module states the
    method, the tables and the defaults.

    The counts are those of the whole block group, so the footprints of a block group
    must be passed whole.

    Every constructor argument is stored as an attribute of the same name, the table
    and the mobile-home park points as given. ``seed`` holds the seed used, never
    ``None``.
    """

    def __init__(
        self,
        b25024: pd.DataFrame,
        mh_park_points: Any,  # noqa: ANN401
        *,
        imputer: ObservedDonorImputer,
        seed: int | None = None,
        threshold_sqft: float = 1000.0,
        mh_park_radius_m: float = DEFAULT_MH_PARK_RADIUS_M,
        moe_factor: float = 2.0,
        min_unit_area_sqft: float = MIN_UNIT_AREA_SQFT,
        drop_without_acs: bool = False,
        per_bin: bool = False,
        mh_min_area_sqft: float = DEFAULT_MIN_AREA_SQFT,
        mh_max_area_sqft: float | None = 4000.0,
        warn_gaps: bool = True,
    ) -> None:
        """
        Configure the budget.

        Args:
            b25024 (pandas.DataFrame):
                B25024 at block group, with a :data:`GEOID_COLUMN` column of GEOIDs
                as strings of digits and the estimate and margin columns of lines 2
                to 10 named as the Census API names them, such as ``B25024_002E`` and
                ``B25024_002M``. A block group with a negative or missing estimate on
                any of these lines has no census counts.
            mh_park_points (Any):
                The mobile-home park points: a GeoDataFrame or GeoSeries of points,
                whose missing CRS is read as longitude and latitude, or an array of
                longitude and latitude pairs.
            imputer (ObservedDonorImputer):
                The imputer whose residential probability ranks the candidates, with
                the default status.
            seed (int, optional):
                The seed. ``None`` draws one from system entropy.
            threshold_sqft (float, optional):
                The plan area in square feet under which a target neither a mobile
                home nor a dwelling is dropped.
            mh_park_radius_m (float, optional):
                The distance to a mobile-home park point in meters within which a
                footprint may become a mobile home, and within which no footprint
                that could become a mobile home is dropped.
            moe_factor (float, optional):
                The multiple of the margin of error that bounds the diagnostic.
            min_unit_area_sqft (float, optional):
                The gross area in square feet a housing unit needs, which sets each
                footprint's capacity.
            drop_without_acs (bool, optional):
                Whether, in a block group without census counts, a target under the
                threshold, beyond the mobile-home park radius and with a residential
                probability below :data:`DROP_PROBABILITY` is dropped.
            per_bin (bool, optional):
                Whether each bin's residual stands on its own instead of sharing the
                block group's total deficit.
            mh_min_area_sqft (float, optional):
                The least plan area in square feet of a footprint that may become a
                mobile home.
            mh_max_area_sqft (float | None, optional):
                The greatest plan area in square feet of a footprint that may become
                a mobile home. ``None`` sets no greatest area.
            warn_gaps (bool, optional):
                Whether :meth:`allocate` warns where buildings found no footprint
                able to hold them, units found no dwelling with room or claims hold
                units beyond the census. The gaps are recorded either way.

        Raises:
            ValueError:
                If a threshold, radius, factor or ``mh_min_area_sqft`` is negative,
                ``mh_max_area_sqft`` is below ``mh_min_area_sqft``, the gross area
                per unit is not a finite number above zero, the table lacks a
                column, holds a GEOID that is not a string of
                :data:`~brails.constants.GEOID_LENGTH` digits or repeats one, a
                mobile-home park geometry is not a point, or a mobile-home park array
                is not of longitude and latitude pairs, or ``imputer`` reads a status
                other than the residential occupancy classes, its default.
        """
        status = (imputer.status_key, set(imputer.status_values))
        if status != (OCCUPANCY_KEY, set(UNIT_COUNT_CLASSES)):
            msg = (
                'The budget ranks dwellings by the residential probability and '
                f'needs an imputer whose status is {OCCUPANCY_KEY} among '
                f'{UNIT_COUNT_CLASSES}.'
            )
            raise ValueError(msg)
        if min(threshold_sqft, mh_park_radius_m, moe_factor, mh_min_area_sqft) < 0:
            msg = (
                'threshold_sqft, mh_park_radius_m, moe_factor and mh_min_area_sqft '
                'must not be negative.'
            )
            raise ValueError(msg)
        if mh_max_area_sqft is not None and mh_max_area_sqft < mh_min_area_sqft:
            msg = (
                f'mh_max_area_sqft ({mh_max_area_sqft}) must not be below '
                f'mh_min_area_sqft ({mh_min_area_sqft}).'
            )
            raise ValueError(msg)
        # Refuses a min_unit_area_sqft that is not a finite number above zero.
        unit_capacity(None, min_unit_area_sqft)
        self.b25024 = b25024
        self.mh_park_points = mh_park_points
        self.imputer = imputer
        self.seed = secrets.randbits(64) if seed is None else int(seed)
        self.threshold_sqft = float(threshold_sqft)
        self.mh_park_radius_m = float(mh_park_radius_m)
        self.moe_factor = float(moe_factor)
        self.min_unit_area_sqft = float(min_unit_area_sqft)
        self.drop_without_acs = bool(drop_without_acs)
        self.per_bin = bool(per_bin)
        self.mh_min_area_sqft = float(mh_min_area_sqft)
        self.mh_max_area_sqft = (
            None if mh_max_area_sqft is None else float(mh_max_area_sqft)
        )
        self.warn_gaps = bool(warn_gaps)
        self._rows = _read_b25024(b25024)
        mh_parks = _mh_park_lonlat(mh_park_points)
        self._mh_park_tree = (
            BallTree(np.radians(mh_parks[:, ::-1]), metric='haversine')
            if len(mh_parks)
            else None
        )

    def allocate(  # noqa: C901
        self,
        targets: AssetInventory,
        reached: AssetInventory,
        *,
        n_worlds: int = 1,
        relabel_sources: Mapping[Hashable, str] | None = None,
        claims: Mapping[Hashable, UnitClaim] | None = None,
        priority: Collection[Hashable] = (),
        nonresidential: Collection[Hashable] = (),
        world: int | None = None,
        gross_areas: Mapping[Hashable, float] | None = None,
    ) -> UnitBudgetResult:
        """
        Allocate the budgets of the block groups the footprints lie in.

        Args:
            targets (AssetInventory):
                The unreached footprints, with one possible world, each holding
                :data:`~brails.constants.BLOCK_GROUP_KEY`. Not modified.
            reached (AssetInventory):
                The reached footprints with their occupancy class and unit count, or
                a claim, with one possible world, each holding
                :data:`~brails.constants.BLOCK_GROUP_KEY`. They are also the
                imputer's donors. A footprint's units are counted as
                :func:`~brails.utils.unit_count_rules.unit_contribution` counts a
                record's. Not modified.
            n_worlds (int, optional):
                The number of possible worlds. Defaults to 1.
            relabel_sources (Mapping[Hashable, str], optional):
                The reached footprints the mobile-home rule may reclassify, each with
                the label of the source holding its occupancy class, which the
                withheld row names. Only those of occupancy class
                :data:`RELABEL_CLASS` are eligible. ``None``, the default, admits
                none.
            claims (Mapping[Hashable, UnitClaim], optional):
                The reached footprints whose unit counts, and possibly occupancy
                classes, the budget sets, each with its claim. ``None``, the default,
                names none.
            priority (Collection[Hashable], optional):
                The targets ranked ahead of every other target for a dwelling.
                Empty by default.
            nonresidential (Collection[Hashable], optional):
                The targets that never become dwellings or mobile homes, which are
                passed on as nonresidential and never dropped. Empty by default.
            world (int, optional):
                The index of a single world for the call to compute alone, with
                ``n_worlds`` left at 1. The imputed values, the withheld rows, the
                residential status, the dropped and passed-on targets, the log and
                the diagnostic rows are then those of that world in a call over more
                worlds, and the gaps are that world's alone. The diagnostic rows
                carry this index in their column ``world``. ``None``, the default,
                computes worlds 0 to ``n_worlds - 1``.
            gross_areas (Mapping[Hashable, float], optional):
                The gross areas in square feet of footprints of either inventory,
                which replace the areas read from their features, for their capacity
                and for their weight in each world's order. ``None``, the default,
                names none.

        Returns:
            UnitBudgetResult:
                The allocation.

        Raises:
            ValueError:
                If ``n_worlds`` is not a whole number of one or more, ``world`` is
                not a whole number of zero or more or is given with ``n_worlds``
                other than 1, an inventory holds more than one possible world, the
                two inventories share an asset, ``gross_areas`` names an asset of
                neither inventory or gives an area that is not a finite number above
                zero, a claim names an asset that is not a reached footprint, a
                claim's occupancy classes are neither values of :data:`BIN_CLASSES`
                nor :data:`MOBILE_HOME_CLASS` alone, a claim's ``least`` is not an
                integer of at least 1, a :data:`MOBILE_HOME_CLASS` claim's ``least``
                is above 1, ``priority`` or ``nonresidential`` names an asset that is
                not a target, ``priority`` and ``nonresidential`` share an asset, or
                a footprint's coordinates are not a footprint
                :meth:`AssetInventory.has_area` reads.

        Warns:
            UserWarning:
                Once, if buildings found no footprint able to hold them, units found
                no dwelling with room or claims hold units beyond the census, unless
                the budget was built with ``warn_gaps=False``.
        """
        count = whole_number(n_worlds)
        if count is None or count < 1:
            msg = (
                f'n_worlds must be a whole number of one or more, not {n_worlds!r}.'
            )
            raise ValueError(msg)
        if world is not None:
            index = whole_number(world)
            if index is None or index < 0:
                msg = f'world must be a whole number of zero or more, not {world!r}.'
                raise ValueError(msg)
            if count != 1:
                msg = (
                    'A call for one world computes that world alone, so n_worlds '
                    f'must be 1, not {n_worlds}.'
                )
                raise ValueError(msg)
            world = index
        n_worlds = count
        for name, inventory in (('targets', targets), ('reached', reached)):
            if inventory.n_pw != 1:
                msg = f'The {name} inventory must hold one possible world.'
                raise ValueError(msg)
        shared = sorted(set(targets.inventory) & set(reached.inventory), key=str)
        if shared:
            msg = f'Targets and reached footprints share assets: {shared[:10]}.'
            raise ValueError(msg)
        given = dict(claims or {})
        unknown = sorted((a for a in given if a not in reached.inventory), key=str)
        if unknown:
            msg = (
                'Claims name assets that are not reached footprints: '
                f'{unknown[:10]}.'
            )
            raise ValueError(msg)
        # drawn: the claims other than mobile homes, which take a size bin's units.
        claims, drawn = {}, {}
        for asset_id, claim in given.items():
            classes = tuple(dict.fromkeys(claim.classes))
            mobile = classes == (MOBILE_HOME_CLASS,)
            if not classes or not (
                mobile or set(classes) <= set(BIN_CLASSES.values())
            ):
                msg = (
                    f'The claim of {asset_id!r} holds the occupancy classes '
                    f'{classes}. A claim holds occupancy classes of BIN_CLASSES, or '
                    f'{MOBILE_HOME_CLASS} alone.'
                )
                raise ValueError(msg)
            least = claim.least
            integer = isinstance(least, (int, np.integer)) and not isinstance(
                least, bool
            )
            if not integer or least < 1:
                reason = (
                    'below 1'
                    if integer
                    else f'of type {type(least).__name__}, not an integer'
                )
                msg = (
                    f'The claim of {asset_id!r} has the least unit count {least!r}, '
                    f'{reason}.'
                )
                raise ValueError(msg)
            if mobile and least > MOBILE_HOME_UNITS:
                msg = (
                    f'The claim of {asset_id!r} names a mobile home '
                    f'({MOBILE_HOME_CLASS}), which holds one unit, but its least '
                    f'unit count is {least}.'
                )
                raise ValueError(msg)
            claims[asset_id] = UnitClaim(classes, int(least))
            if not mobile:
                drawn[asset_id] = claims[asset_id]
        priority, nonresidential = frozenset(priority), frozenset(nonresidential)
        for name, named in (
            ('priority', priority),
            ('nonresidential', nonresidential),
        ):
            unknown = sorted(
                (a for a in named if a not in targets.inventory), key=str
            )
            if unknown:
                msg = f'{name} names assets that are not targets: {unknown[:10]}.'
                raise ValueError(msg)
        both = sorted(priority & nonresidential, key=str)
        if both:
            msg = f'priority and nonresidential share assets: {both[:10]}.'
            raise ValueError(msg)
        areas = dict(gross_areas or {})
        unknown = sorted(
            (
                a
                for a in areas
                if a not in targets.inventory and a not in reached.inventory
            ),
            key=str,
        )
        if unknown:
            msg = (
                'gross_areas names assets that are neither targets nor reached '
                f'footprints: {unknown[:10]}.'
            )
            raise ValueError(msg)
        for asset_id, area in areas.items():
            if stated_number(area) is None or area <= 0:
                msg = (
                    f'The gross area given for {asset_id!r} is {area!r}, not a '
                    'finite number above zero.'
                )
                raise ValueError(msg)

        target_sites = self._sites(targets, areas)
        call = _BudgetCall(
            reached,
            target_sites,
            self._sites(reached, areas),
            self._chances(targets, reached, target_sites, claims, nonresidential),
            relabel_sources,
            claims,
            drawn,
            priority,
            nonresidential,
            _BudgetAllocation(n_worlds, 0 if world is None else int(world)),
        )
        for group in self._groups(call):
            self._settle_claims(call, group)
            if group.row is None:
                self._no_budget(call, group)
                continue
            mobile = self._mobile_homes(call, group)
            reached_units, residual = self._bin_residuals(call, group, mobile)
            candidates = self._candidates(call, group, mobile)
            buildings, dwellings, held, fallback = self._buildings(
                call, group, residual, candidates
            )
            placed = self._assign(
                call, group, dwellings, buildings, held, fallback, residual
            )
            self._settle(call, group, mobile, candidates)
            self._diagnose_bins(call, group, reached_units, placed)

        gaps = call.state.gaps
        over = [g for g in gaps if g['kind'] == GAP_UNITS_OVER_CAPACITY]
        short = [g for g in gaps if g['kind'] == GAP_CANDIDATE_SHORTFALL]
        beyond = [g for g in gaps if g['kind'] == GAP_UNITS_BEYOND_CENSUS]
        sentences = []
        if over or short:
            buildings = sum(g['count'] for g in short)
            units = sum(g['units'] for g in over)
            sentences.append(
                f'In {len({g["block_group"] for g in over + short})} of the block '
                f'groups, {buildings} building{"s" * (buildings != 1)} found no '
                f'footprint able to hold {"them" if buildings != 1 else "it"} '
                f'and up to {units} unit{"s" * (units != 1)} found no dwelling of '
                "their bin with room, as the result's gaps record under "
                f'{GAP_CANDIDATE_SHORTFALL} and {GAP_UNITS_OVER_CAPACITY}.'
            )
        if beyond:
            count = sum(g['count'] for g in beyond)
            groups = len({g['block_group'] for g in beyond})
            units = sum(g['units'] for g in beyond)
            sentences.append(
                f'In {groups} block group{"s" * (groups != 1)}, {count} claimed '
                f'footprint{"s" * (count != 1)} hold{"s" * (count == 1)} {units} '
                f'unit{"s" * (units != 1)} beyond the census counts of the size '
                "bins, as the result's gaps record under "
                f'{GAP_UNITS_BEYOND_CENSUS}.'
            )
        if self.warn_gaps and sentences:
            warnings.warn(' '.join(sentences), stacklevel=2)
        return call.state.result(targets, reached, self.seed, priority)

    # ------------------------------------------------------------------
    # Inputs

    def _sites(
        self, inventory: AssetInventory, gross_areas: Mapping[Hashable, float]
    ) -> dict[Hashable, _BudgetSite]:
        """
        Locate and measure every asset.

        The measures are the plan area, the capacity at :attr:`min_unit_area_sqft`
        per unit and the distance to the nearest mobile-home park point.

        Args:
            inventory (AssetInventory):
                The assets.
            gross_areas (Mapping[Hashable, float]):
                The gross areas in square feet the caller gives, which replace the
                areas read from the assets' features, for the capacity and for the
                weight in each world's order.

        Returns:
            dict[Hashable, _BudgetSite]:
                The site per asset.

        Raises:
            ValueError:
                If an asset's coordinates are not a footprint
                :meth:`AssetInventory.has_area` reads.
        """
        ids, lonlat, sites = [], [], {}
        for asset_id, asset in inventory.inventory.items():
            block_group = asset.features.get(BLOCK_GROUP_KEY)
            if not isinstance(block_group, str) or is_missing_value(block_group):
                block_group = None
            try:
                with_area = AssetInventory.has_area(asset.coordinates)
            except ValueError as error:
                msg = f'Asset {asset_id!r} has no readable footprint: {error}'
                raise ValueError(msg) from error
            area = 0.0
            if with_area:
                lon, lat, area = AssetInventory.centroid_and_plan_area(
                    asset.coordinates
                )
                ids.append(asset_id)
                lonlat.append((lat, lon))
            # The gross area: GrossArea, else plan area times stories, else plan
            # area, each where a positive finite number is held.
            held = {
                key: float(value)
                for key in (GROSS_AREA_KEY, STORIES_KEY)
                if (value := stated_number(asset.features.get(key))) is not None
                and value > 0
            }
            stories = None if GROSS_AREA_KEY in held else held.get(STORIES_KEY)
            gross_sqft = held.get(
                GROSS_AREA_KEY, area / UNIT_TO_METER['ft'] ** 2 * (stories or 1.0)
            )
            source = (
                AREA_FROM_GROSS_AREA
                if GROSS_AREA_KEY in held
                else AREA_FROM_PLAN_AREA
                if stories is None
                else AREA_FROM_STORIES
            )
            if asset_id in gross_areas:
                stories, gross_sqft = None, float(gross_areas[asset_id])
                source = AREA_FROM_CALLER
            sites[asset_id] = _BudgetSite(
                area,
                block_group,
                math.inf,
                gross_sqft * UNIT_TO_METER['ft'] ** 2,
                unit_capacity(gross_sqft, self.min_unit_area_sqft) or 0,
                source,
                math.nan if stories is None else stories,
            )
        if ids and self._mh_park_tree is not None:
            radians, _ = self._mh_park_tree.query(np.radians(lonlat), k=1)
            for asset_id, distance in zip(ids, radians[:, 0] * EARTH_RADIUS_M):
                sites[asset_id] = sites[asset_id]._replace(mh_park_m=float(distance))
        return sites

    def _chances(
        self,
        targets: AssetInventory,
        reached: AssetInventory,
        sites: Mapping[Hashable, _BudgetSite],
        claims: Mapping[Hashable, UnitClaim],
        nonresidential: frozenset,
    ) -> dict[Hashable, float]:
        """
        Compute the residential probability of every target that may need it.

        Args:
            targets (AssetInventory):
                The targets.
            reached (AssetInventory):
                The reached footprints, which are the donors, except the claims
                whose footprint holds no occupancy class of
                :data:`~brails.utils.unit_count_rules.UNIT_COUNT_CLASSES`, such as a
                bare ``RES3``.
            sites (Mapping[Hashable, _BudgetSite]):
                The targets' sites.
            claims (Mapping[Hashable, UnitClaim]):
                The claims per reached footprint.
            nonresidential (frozenset):
                The targets that never become dwellings, which need no probability.

        Returns:
            dict[Hashable, float]:
                The probability per target with area in a block group with census
                counts, and, with :attr:`drop_without_acs`, per small target in one
                without, except the targets of ``nonresidential``.
        """
        wanted = [
            asset_id
            for asset_id, site in sites.items()
            if site.area_m2 > 0
            and asset_id not in nonresidential
            and (
                site.block_group in self._rows
                or (self.drop_without_acs and self._is_small(site))
            )
        ]
        if not wanted:
            return {}
        donors = reached
        if claims:
            donors = AssetInventory(vector_features=reached.vector_features)
            for asset_id, asset in reached.inventory.items():
                if (
                    asset_id not in claims
                    or asset.features.get(OCCUPANCY_KEY) in UNIT_COUNT_CLASSES
                ):
                    donors.add_asset(asset_id, asset)
        pool = self.imputer.pool(donors, targets)
        return self.imputer.status_probability(pool, sorted(wanted, key=str))

    def _groups(self, call: _BudgetCall) -> list[_BudgetGroup]:
        """
        Group the footprints by block group.

        Args:
            call (_BudgetCall):
                The call.

        Returns:
            list[_BudgetGroup]:
                Every block group holding a target or a claim, and every block group
                with census counts holding a reached footprint, in ascending order of
                the GEOID as a string.
        """
        members: dict[str | None, tuple[list, list]] = {}
        for asset_id in sorted(call.target_sites, key=str):
            geoid = call.target_sites[asset_id].block_group
            members.setdefault(geoid, ([], []))[0].append(asset_id)
        for asset_id in sorted(call.reached_sites, key=str):
            geoid = call.reached_sites[asset_id].block_group
            if geoid in members or geoid in self._rows or asset_id in call.claims:
                members.setdefault(geoid, ([], []))[1].append(asset_id)
        return [
            _BudgetGroup(
                geoid,
                self._rows.get(geoid) if geoid is not None else None,
                *members[geoid],
            )
            for geoid in sorted(members, key=str)
        ]

    # ------------------------------------------------------------------
    # Steps per block group

    @staticmethod
    def _settle_claims(call: _BudgetCall, group: _BudgetGroup) -> None:
        """
        Log a block group's claims and give each mobile-home claim its units.

        A claim is residential, and a :data:`MOBILE_HOME_CLASS` claim takes
        :data:`MOBILE_HOME_UNITS` in every world. A claim's occupancy class is not
        written where its footprint already holds the claim's single occupancy class.

        Args:
            call (_BudgetCall):
                The call, whose claims are read.
            group (_BudgetGroup):
                The block group, whose reached footprints are searched for claims.
        """
        state = call.state
        for asset_id in group.reached_ids:
            claim = call.claims.get(asset_id)
            if claim is None:
                continue
            held = call.reached.inventory[asset_id].features.get(OCCUPANCY_KEY)
            if len(claim.classes) == 1 and held == claim.classes[0]:
                state.class_kept.add(asset_id)
            if asset_id not in call.drawn:
                for world in range(state.n_worlds):
                    state.assign(
                        asset_id, world, MOBILE_HOME_CLASS, MOBILE_HOME_UNITS
                    )
            state.residential[asset_id] = True
            state.log_target(
                asset_id,
                call.reached_sites[asset_id],
                OUTCOME_CLAIM,
                math.nan,
                reached=True,
            )

    def _no_budget(self, call: _BudgetCall, group: _BudgetGroup) -> None:
        """
        Log the targets of a block group without census counts and place its claims.

        The section "Block groups without census counts" of the README beside this
        module states what becomes of them.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
        """
        state = call.state
        # The claims beyond the census per bin, which their gap rows count.
        beyond: dict[str, list[int]] = {}
        for asset_id in group.reached_ids:
            claim = call.drawn.get(asset_id)
            if claim is None:
                continue
            occupancy = _class_of_fewest_units(claim.classes)
            capacity = call.reached_sites[asset_id].capacity
            _, _, units = _claim_units(claim, occupancy, capacity)
            for world in range(state.n_worlds):
                state.assign(asset_id, world, occupancy, units)
            counted = beyond.setdefault(BIN_OF_CLASS[occupancy], [0, 0])
            counted[0] += 1
            counted[1] += units
        for b in B25024_BINS:
            if b in beyond:
                state.record_gap(group.geoid, b, GAP_UNITS_BEYOND_CENSUS, *beyond[b])
        left = 0
        for asset_id in group.target_ids:
            site = call.target_sites[asset_id]
            chance = call.chances.get(asset_id, math.nan)
            if asset_id in call.nonresidential:
                state.pass_on(asset_id, site, chance)
            elif (
                self.drop_without_acs
                and self._is_small(site)
                and chance < DROP_PROBABILITY
            ):
                state.drop(asset_id, site, chance)
            else:
                state.log_target(asset_id, site, OUTCOME_NO_ACS, chance)
                left += 1
        if group.target_ids:
            state.record_gap(group.geoid, None, GAP_NO_ACS, left, math.nan)

    def _mobile_homes(self, call: _BudgetCall, group: _BudgetGroup) -> set:
        """
        Place a block group's mobile homes and diagnose their bin.

        A target of ``nonresidential`` and a claim never become mobile homes, and a
        :data:`MOBILE_HOME_CLASS` claim counts :data:`MOBILE_HOME_UNITS` against the
        mobile-home bin.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.

        Returns:
            set:
                The targets and reached footprints made mobile homes.
        """
        reached_units = math.fsum(
            units
            for occupancy, units in map(
                self._class_and_units(call), group.reached_ids
            )
            if occupancy == MOBILE_HOME_CLASS
        )
        residual = math.floor(
            max(0.0, group.row.estimate[MOBILE_HOME_LABEL] - reached_units)
        )
        eligible = [
            (call.target_sites[a].mh_park_m, str(a), a, False)
            for a in group.target_ids
            if a not in call.nonresidential
            and call.target_sites[a].mh_park_m <= self.mh_park_radius_m
            and call.target_sites[a].capacity >= 1
            and self._fits_mobile_home(call.target_sites[a])
        ]
        relabel_sources = call.relabel_sources or {}
        for asset_id in group.reached_ids:
            if asset_id not in relabel_sources:
                continue
            occupancy, _ = self._class_and_units(call)(asset_id)
            site = call.reached_sites[asset_id]
            if (
                occupancy == RELABEL_CLASS
                and site.mh_park_m <= self.mh_park_radius_m
                and self._fits_mobile_home(site)
            ):
                eligible.append((site.mh_park_m, str(asset_id), asset_id, True))
        eligible.sort(key=lambda item: (item[0], item[1]))
        chosen = eligible[:residual]
        for _, _, asset_id, is_reached in chosen:
            if is_reached:
                call.state.add_relabeled(
                    asset_id,
                    call.reached_sites[asset_id],
                    relabel_sources[asset_id],
                    RELABEL_CLASS,
                )
            else:
                call.state.add_mobile_home(asset_id, call.target_sites[asset_id])
        if residual > len(chosen):
            short = residual - len(chosen)
            call.state.record_gap(
                group.geoid,
                MOBILE_HOME_LABEL,
                GAP_MOBILE_HOME_SHORTFALL,
                short,
                short,
            )
        row = group.row
        call.state.diagnose(
            group.geoid,
            MOBILE_HOME_LABEL,
            row.estimate[MOBILE_HOME_LABEL],
            row.margin[MOBILE_HOME_LABEL],
            reached_units,
            [(float(len(chosen) * MOBILE_HOME_UNITS), 0.0, 0.0)]
            * call.state.n_worlds,
            self.moe_factor,
        )
        return {asset_id for _, _, asset_id, _ in chosen}

    def _bin_residuals(
        self, call: _BudgetCall, group: _BudgetGroup, mobile: set
    ) -> tuple[dict[str, float], dict[str, float]]:
        """
        Compute each size bin's reached units and residual.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            mobile (set):
                The footprints made mobile homes, whose units do not count.

        Returns:
            tuple[dict[str, float], dict[str, float]]:
                The reached units and the residual per bin label, the residuals
                shared out of the total deficit unless :attr:`per_bin` is set.
        """
        reached_units = dict.fromkeys(B25024_BINS, 0.0)
        for asset_id in group.reached_ids:
            if asset_id in mobile:
                continue
            occupancy, units = self._class_and_units(call)(asset_id)
            if occupancy in BIN_OF_CLASS:
                reached_units[BIN_OF_CLASS[occupancy]] += units
        estimate = group.row.estimate
        residual = {b: max(0.0, estimate[b] - reached_units[b]) for b in B25024_BINS}
        if not self.per_bin:
            deficit = max(
                0.0,
                math.fsum(estimate[b] for b in B25024_BINS)
                - math.fsum(reached_units.values()),
            )
            if math.fsum(residual.values()) > deficit:
                whole = [math.floor(residual[b]) for b in B25024_BINS]
                shared = _apportion(whole, min(math.floor(deficit), sum(whole)))
                residual = dict(zip(B25024_BINS, map(float, shared)))
        return reached_units, residual

    def _candidates(
        self, call: _BudgetCall, group: _BudgetGroup, mobile: set
    ) -> list:
        """
        Rank the targets that may become dwellings.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            mobile (set):
                The footprints made mobile homes.

        Returns:
            list:
                The targets with area and a capacity of at least one unit that are
                neither mobile homes nor of ``nonresidential``: the targets of
                ``priority`` first, then by residential probability descending with
                NaN last, then plan area descending, then the id as a string.
        """
        candidates = [
            a
            for a in group.target_ids
            if a not in mobile
            and a not in call.nonresidential
            and call.target_sites[a].area_m2 > 0
            and call.target_sites[a].capacity >= 1
        ]

        def rank_key(asset_id: Hashable) -> tuple[bool, bool, float, float, str]:
            chance = call.chances.get(asset_id, math.nan)
            unknown = math.isnan(chance)
            area = call.target_sites[asset_id].area_m2
            return (
                asset_id not in call.priority,
                unknown,
                0.0 if unknown else -chance,
                -area,
                str(asset_id),
            )

        return sorted(candidates, key=rank_key)

    def _buildings(
        self,
        call: _BudgetCall,
        group: _BudgetGroup,
        residual: Mapping[str, float],
        candidates: list,
    ) -> tuple[dict[str, int], list, dict[str, list], dict[Hashable, str]]:
        """
        Decide each bin's buildings, hold its claims and reserve its dwellings.

        The section "Reserving the dwellings" of the README beside this module
        states the rules.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            residual (Mapping[str, float]):
                The residual per bin.
            candidates (list):
                The ranked candidates.

        Returns:
            tuple[dict[str, int], list, dict[str, list], dict[Hashable, str]]:
                The target buildings per bin label, the dwellings in the
                candidates' order, the claims each bin holds, and the fallback class
                of each claim no bin holds, all the same in every world.
        """
        labels = list(B25024_BINS)
        # The midpoints of the Hazus occupancy classes: README.md beside this
        # module, "The census table and the occupancy classes".
        needed = [residual[b] / UNIT_MIDPOINTS[BIN_CLASSES[b]] for b in labels]
        # half up, not round()'s half to even
        wanted = math.floor(math.fsum(needed) + 0.5)
        drawn = [a for a in group.reached_ids if a in call.drawn]
        total = min(wanted, len(candidates) + len(drawn))
        state = call.state
        if wanted > total:
            state.record_gap(
                group.geoid, None, GAP_CANDIDATE_SHORTFALL, wanted - total, math.nan
            )
        buildings = dict(zip(labels, _apportion(needed, total)))
        left, reserved = list(candidates), set()
        held: dict[str, list] = {}
        capacity_of = {a: call.reached_sites[a].capacity for a in drawn}
        for b in reversed(labels):
            occupancy = BIN_CLASSES[b]
            whole = math.floor(residual[b])
            low, high = unit_range(occupancy)
            taken = {a for claims in held.values() for a in claims}
            held[b] = [a for a in drawn if call.drawn[a].classes == (occupancy,)]
            options = sorted(
                (
                    a
                    for a in drawn
                    if a not in taken
                    and len(call.drawn[a].classes) > 1
                    and occupancy in call.drawn[a].classes
                    and capacity_of[a] >= low
                ),
                key=lambda a: (-capacity_of[a], str(a)),
            )
            leasts = [
                _claim_units(call.drawn[a], occupancy, capacity_of[a])[0]
                for a in held[b]
            ]
            for a in options:
                least = _claim_units(call.drawn[a], occupancy, capacity_of[a])[0]
                if sum(leasts) + least > whole:
                    break
                held[b].append(a)
                leasts.append(least)
            wanted_here = max(0, buildings[b] - len(held[b]))
            room = max(0, whole - sum(leasts))
            kept = min(wanted_here, room // low)
            if kept < wanted_here:
                state.record_gap(
                    group.geoid,
                    b,
                    GAP_BUILDINGS_WITHOUT_UNITS,
                    wanted_here - kept,
                    math.nan,
                )
            capacity = {a: call.target_sites[a].capacity for a in left}
            count = min(kept, sum(capacity[a] >= low for a in left))
            top = whole if high is None else high
            share = min(math.ceil(room / count), top) if count else low
            fit = [a for a in left if capacity[a] >= share]
            rest = [a for a in left if low <= capacity[a] < share]
            rest.sort(key=lambda a: (a not in call.priority, -capacity[a]))
            chosen = (fit + rest)[:count]
            if len(chosen) < kept:
                state.record_gap(
                    group.geoid,
                    b,
                    GAP_CANDIDATE_SHORTFALL,
                    kept - len(chosen),
                    math.nan,
                )
            buildings[b] = len(chosen)
            reserved.update(chosen)
            left = [a for a in left if a not in reserved]
            if not chosen and not held[b] and whole > 0:
                state.record_gap(group.geoid, b, GAP_BIN_WITHOUT_BUILDING, 0, whole)
        taken = {a for claims in held.values() for a in claims}
        fallback = {}
        for a in drawn:
            if a in taken:
                continue
            classes = call.drawn[a].classes
            fitting = [c for c in classes if unit_range(c)[0] <= capacity_of[a]]
            fallback[a] = (
                max(
                    fitting,
                    key=lambda c: (
                        group.row.estimate[BIN_OF_CLASS[c]] / UNIT_MIDPOINTS[c],
                        -unit_range(c)[0],
                    ),
                )
                if fitting
                else _class_of_fewest_units(classes)
            )
        return buildings, [a for a in candidates if a in reserved], held, fallback

    def _assign(  # noqa: C901
        self,
        call: _BudgetCall,
        group: _BudgetGroup,
        dwellings: list,
        buildings: Mapping[str, int],
        held: Mapping[str, list],
        fallback: Mapping[Hashable, str],
        residual: Mapping[str, float],
    ) -> list[dict[str, tuple[int, int, int]]]:
        """
        Give the dwellings and the claims their bins and units in every world.

        The section "Giving the units in each world" of the README beside this
        module states the rules.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            dwellings (list):
                The dwellings.
            buildings (Mapping[str, int]):
                The target buildings per bin.
            held (Mapping[str, list]):
                The claims each bin holds.
            fallback (Mapping[Hashable, str]):
                The fallback class of each claim no bin holds.
            residual (Mapping[str, float]):
                The residual per bin.

        Returns:
            list[dict[str, tuple[int, int, int]]]:
                Per world and bin label, the units placed on dwellings, the units of
                the claims the census served and the units of the claims beyond it.
        """
        state = call.state
        placed = [
            dict.fromkeys(B25024_BINS, (0, 0, 0)) for _ in range(state.n_worlds)
        ]
        claimed = [a for b in B25024_BINS for a in held[b]]
        capacity = np.array([call.target_sites[a].capacity for a in dwellings])
        claim_capacity = {
            a: call.reached_sites[a].capacity for a in [*claimed, *fallback]
        }
        orders = (
            (dwellings, call.target_sites, asset_key_digest(dwellings)),
            (claimed, call.reached_sites, asset_key_digest(claimed)),
        )
        unplaced = dict.fromkeys(B25024_BINS, 0)
        clipped = dict.fromkeys(B25024_BINS, 0)
        over = dict.fromkeys(B25024_BINS, 0)
        beyond_most = dict.fromkeys(B25024_BINS, (0, 0))
        for world, in_world in enumerate(placed):
            # Descending ln(u) / A draws each next footprint of the order with
            # probability proportional to its gross area A.
            score = {}
            for ids, sites, keys in orders:
                if not ids:
                    continue
                u = keyed_uniforms(
                    keys,
                    seed=self.seed,
                    purpose=PURPOSE_UNIT_BUDGET,
                    world=state.first_world + world,
                )
                areas = np.array([sites[a].gross_m2 for a in ids])
                with np.errstate(divide='ignore'):
                    score.update(zip(ids, np.log(u) / areas))
            free = sorted(
                range(len(dwellings)),
                key=lambda i: (-score[dwellings[i]], str(dwellings[i])),
            )
            beyond = {b: [0, 0] for b in B25024_BINS}
            for a, occupancy in fallback.items():
                units = _claim_units(call.drawn[a], occupancy, claim_capacity[a])[2]
                state.assign(a, world, occupancy, units)
                beyond[BIN_OF_CLASS[occupancy]][0] += 1
                beyond[BIN_OF_CLASS[occupancy]][1] += units
            for b in reversed(B25024_BINS):
                occupancy = BIN_CLASSES[b]
                low, high = unit_range(occupancy)
                whole = math.floor(residual[b])
                top = whole if high is None else high
                served, left = [], whole
                for a in sorted(held[b], key=lambda a: (-score[a], str(a))):
                    least, cap, value = _claim_units(
                        call.drawn[a], occupancy, claim_capacity[a]
                    )
                    if least <= left:
                        served.append((a, least, cap))
                        left -= least
                    else:
                        state.assign(a, world, occupancy, value)
                        beyond[b][0] += 1
                        beyond[b][1] += value
                count = buildings[b]
                left -= count * low
                bases = [least for _, least, _ in served] + [low] * count
                if held[b] and not bases:
                    # No claim or target building takes the residual.
                    unplaced[b] = max(unplaced[b], left)
                base, extra = divmod(left, len(bases)) if bases else (0, 0)
                parts = np.array(
                    [p + base + (i < extra) for i, p in enumerate(bases)], dtype=int
                )
                tops = np.array(
                    [max(least, top) for _, least, _ in served] + [top] * count,
                    dtype=int,
                )
                cut = np.minimum(parts, tops)
                clipped[b] = max(clipped[b], int(parts.sum() - cut.sum()))
                share = int(cut[len(served) :].max(initial=low))
                fit = [i for i in free if capacity[i] >= share]
                rest = [i for i in free if low <= capacity[i] < share]
                rest.sort(key=lambda i: -capacity[i])
                chosen = (fit + rest)[:count]
                # The reservation leaves every bin enough dwellings to hold it.
                assert len(chosen) == count, f'bin {b} lacks dwellings'
                free = [i for i in free if i not in set(chosen)]
                limit = np.array(
                    [cap for _, _, cap in served]
                    + list(np.minimum(capacity[chosen], top)),
                    dtype=int,
                )
                units = np.minimum(cut, limit)
                # Units above a cap move, in order, to the buildings with room.
                room = limit - units
                excess = int(cut.sum() - units.sum())
                units += np.clip(excess - (np.cumsum(room) - room), 0, room)
                over[b] = max(over[b], excess - int(room.sum()))
                for (a, _, _), n_units in zip(served, units):
                    state.assign(a, world, occupancy, int(n_units))
                for i, n_units in zip(chosen, units[len(served) :]):
                    state.assign(dwellings[i], world, occupancy, int(n_units))
                in_world[b] = (
                    int(units[len(served) :].sum()),
                    int(units[: len(served)].sum()),
                    beyond[b][1],
                )
            for b in B25024_BINS:
                beyond_most[b] = (
                    max(beyond_most[b][0], beyond[b][0]),
                    max(beyond_most[b][1], beyond[b][1]),
                )
        for kind, most in (
            (GAP_BIN_WITHOUT_BUILDING, unplaced),
            (GAP_UNITS_CLIPPED, clipped),
            (GAP_UNITS_OVER_CAPACITY, over),
        ):
            for b in B25024_BINS:
                if most[b] > 0:
                    state.record_gap(group.geoid, b, kind, 0, most[b])
        for b in B25024_BINS:
            if beyond_most[b][0] > 0:
                state.record_gap(
                    group.geoid, b, GAP_UNITS_BEYOND_CENSUS, *beyond_most[b]
                )
        return placed

    def _settle(
        self, call: _BudgetCall, group: _BudgetGroup, mobile: set, candidates: list
    ) -> None:
        """
        Log every target of a block group with census counts, dropping or passing on.

        A target of ``nonresidential`` is always passed on.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            mobile (set):
                The footprints made mobile homes.
            candidates (list):
                The ranked candidates.
        """
        state = call.state
        ranks = {a: i + 1 for i, a in enumerate(candidates)}
        for asset_id in group.target_ids:
            if asset_id in mobile:
                continue
            site = call.target_sites[asset_id]
            chance = call.chances.get(asset_id, math.nan)
            rank = ranks.get(asset_id)
            if asset_id in state.classes:
                state.log_target(asset_id, site, OUTCOME_DWELLING, chance, rank)
                state.residential[asset_id] = True
            elif self._is_small(site) and asset_id not in call.nonresidential:
                state.drop(asset_id, site, chance, rank)
            else:
                state.pass_on(asset_id, site, chance, rank)

    def _diagnose_bins(
        self,
        call: _BudgetCall,
        group: _BudgetGroup,
        reached_units: Mapping[str, float],
        placed: Sequence[Mapping[str, tuple[int, int, int]]],
    ) -> None:
        """
        Compare each size bin and their total with the census count.

        Args:
            call (_BudgetCall):
                The call.
            group (_BudgetGroup):
                The block group.
            reached_units (Mapping[str, float]):
                The reached units per bin.
            placed (Sequence[Mapping[str, tuple[int, int, int]]]):
                Per world and bin, the units placed on dwellings, the units of the
                claims the census served and the units of the claims beyond it.
        """
        row = group.row
        for b in B25024_BINS:
            call.state.diagnose(
                group.geoid,
                b,
                row.estimate[b],
                row.margin[b],
                reached_units[b],
                [tuple(map(float, in_world[b])) for in_world in placed],
                self.moe_factor,
            )
        call.state.diagnose(
            group.geoid,
            TOTAL_LABEL,
            math.fsum(row.estimate[b] for b in B25024_BINS),
            _sum_margin([row.margin[b] for b in B25024_BINS]),
            math.fsum(reached_units.values()),
            [
                tuple(float(sum(column)) for column in zip(*in_world.values()))
                for in_world in placed
            ],
            self.moe_factor,
        )

    # ------------------------------------------------------------------
    # Helpers

    @staticmethod
    def _class_and_units(call: _BudgetCall) -> Any:  # noqa: ANN401
        """
        Return a reader of a reached footprint's occupancy class and counted units.

        Args:
            call (_BudgetCall):
                The call.

        Returns:
            Any:
                A function of an asset id returning its occupancy class, ``None``
                where missing, and its units as
                :func:`~brails.utils.unit_count_rules.unit_contribution` counts them,
                zero for an occupancy class outside
                :data:`~brails.utils.unit_count_rules.UNIT_COUNT_CLASSES`. A
                :data:`MOBILE_HOME_CLASS` claim reads as that occupancy class and
                :data:`MOBILE_HOME_UNITS`, and any other claim as ``None`` and zero.
        """

        def read(asset_id: Hashable) -> tuple[str | None, float]:
            if asset_id in call.drawn:
                return None, 0.0
            if asset_id in call.claims:
                return MOBILE_HOME_CLASS, float(MOBILE_HOME_UNITS)
            features = call.reached.inventory[asset_id].features
            occupancy = features.get(OCCUPANCY_KEY)
            if not isinstance(occupancy, str) or is_missing_value(occupancy):
                return None, 0.0
            units, _ = unit_contribution(occupancy, features.get(UNITS_KEY))
            return occupancy, 0.0 if units is None else float(units)

        return read

    def _fits_mobile_home(self, site: _BudgetSite) -> bool:
        """
        Return whether a site's plan area lies within the bounds of a mobile home.

        Args:
            site (_BudgetSite):
                The footprint's measures, of which the plan area is read.

        Returns:
            bool:
                Whether its plan area in square feet is at least
                :attr:`mh_min_area_sqft` and at most :attr:`mh_max_area_sqft`, both
                bounds included.
        """
        area_sqft = site.area_m2 / UNIT_TO_METER['ft'] ** 2
        return self.mh_min_area_sqft <= area_sqft and (
            self.mh_max_area_sqft is None or area_sqft <= self.mh_max_area_sqft
        )

    def _is_small(self, site: _BudgetSite) -> bool:
        """
        Return whether a site is under the threshold and not exempted by a park.

        Args:
            site (_BudgetSite):
                The site.

        Returns:
            bool:
                Whether its plan area is under :attr:`threshold_sqft`, unless it lies
                within :attr:`mh_park_radius_m` of a mobile-home park point and its
                plan area is at least :attr:`mh_min_area_sqft`.
        """
        area_sqft = site.area_m2 / UNIT_TO_METER['ft'] ** 2
        return area_sqft < self.threshold_sqft and not (
            site.mh_park_m <= self.mh_park_radius_m
            and area_sqft >= self.mh_min_area_sqft
        )


class _BudgetAllocation:
    """
    The allocation under construction, shared by the steps of one call.

    Attributes:
        n_worlds (int):
            The number of worlds.
        first_world (int):
            The index of the first world, which keys its order and labels its
            diagnostic rows.
        classes (dict):
            Per asset given an occupancy class, the occupancy class per world.
        units (dict):
            Per asset given a unit count, the count per world.
        residential (dict):
            The residential status per target and claim.
        class_kept (set):
            The claims whose footprint already holds their occupancy class, whose
            occupancy class the result therefore does not write.

    The other attributes collect the rows and ids of the result's fields of the same
    names.
    """

    def __init__(self, n_worlds: int, first_world: int) -> None:
        """
        Start an empty allocation.

        Args:
            n_worlds (int):
                The number of worlds.
            first_world (int):
                The index the first world takes, which keys its order and labels its
                diagnostic rows.
        """
        self.n_worlds = n_worlds
        self.first_world = first_world
        self.class_kept: set = set()
        self.classes: dict[Hashable, list] = {}
        self.units: dict[Hashable, list] = {}
        self.residential: dict[Hashable, bool] = {}
        self.withheld: list[dict[str, Any]] = []
        self.dropped: list = []
        self.nonresidential: list = []
        self.log: list[dict[str, Any]] = []
        self.gaps: list[dict[str, Any]] = []
        self.diagnostic: list[dict[str, Any]] = []

    def assign(
        self, asset_id: Hashable, world: int, occupancy: str, units: int
    ) -> None:
        """
        Give a dwelling or a claim its occupancy class and units in one world.

        Args:
            asset_id (Hashable):
                The dwelling or the claim's footprint.
            world (int):
                The world.
            occupancy (str):
                The occupancy class.
            units (int):
                The unit count.
        """
        self.classes.setdefault(asset_id, [None] * self.n_worlds)[world] = occupancy
        self.units.setdefault(asset_id, [None] * self.n_worlds)[world] = units

    def add_mobile_home(self, asset_id: Hashable, site: _BudgetSite) -> None:
        """
        Make a target a mobile home in every world.

        Args:
            asset_id (Hashable):
                The target.
            site (_BudgetSite):
                Its site.
        """
        self.classes[asset_id] = [MOBILE_HOME_CLASS] * self.n_worlds
        self.units[asset_id] = [MOBILE_HOME_UNITS] * self.n_worlds
        self.residential[asset_id] = True
        self.log_target(asset_id, site, OUTCOME_MOBILE_HOME, math.nan)

    def add_relabeled(
        self, asset_id: Hashable, site: _BudgetSite, source: str, previous: str
    ) -> None:
        """
        Make a reached footprint a mobile home and withhold its occupancy class.

        Its unit count is left to its source.

        Args:
            asset_id (Hashable):
                The reached footprint.
            site (_BudgetSite):
                Its site.
            source (str):
                The label of the source holding its occupancy class.
            previous (str):
                The occupancy class withheld.
        """
        self.classes[asset_id] = [MOBILE_HOME_CLASS] * self.n_worlds
        self.withheld.append(
            dict(zip(WITHHELD_COLUMNS, (asset_id, OCCUPANCY_KEY, source, previous)))
        )
        self.log_target(asset_id, site, OUTCOME_RELABELED, math.nan, reached=True)

    def drop(
        self,
        asset_id: Hashable,
        site: _BudgetSite,
        chance: float,
        rank: int | None = None,
    ) -> None:
        """
        Drop a target.

        Args:
            asset_id (Hashable):
                The target.
            site (_BudgetSite):
                Its site.
            chance (float):
                Its residential probability.
            rank (int | None, optional):
                Its candidacy rank.
        """
        self.dropped.append(asset_id)
        self.log_target(asset_id, site, OUTCOME_DROPPED, chance, rank)

    def pass_on(
        self,
        asset_id: Hashable,
        site: _BudgetSite,
        chance: float,
        rank: int | None = None,
    ) -> None:
        """
        Pass a target on as nonresidential.

        Args:
            asset_id (Hashable):
                The target.
            site (_BudgetSite):
                Its site.
            chance (float):
                Its residential probability.
            rank (int | None, optional):
                Its candidacy rank.
        """
        self.nonresidential.append(asset_id)
        self.residential[asset_id] = False
        self.log_target(asset_id, site, OUTCOME_NONRESIDENTIAL, chance, rank)

    def log_target(
        self,
        asset_id: Hashable,
        site: _BudgetSite,
        outcome: str,
        chance: float,
        rank: int | None = None,
        *,
        reached: bool = False,
    ) -> None:
        """
        Record the outcome of one footprint.

        Args:
            asset_id (Hashable):
                The footprint.
            site (_BudgetSite):
                Its site.
            outcome (str):
                The outcome.
            chance (float):
                Its residential probability, NaN where not computed.
            rank (int | None, optional):
                Its candidacy rank.
            reached (bool, optional):
                Whether it is a reached footprint.
        """
        values = (
            asset_id,
            site.block_group,
            reached,
            outcome,
            chance,
            math.nan if rank is None else rank,
            site.area_m2 / UNIT_TO_METER['ft'] ** 2,
            site.gross_source,
            site.stories,
            site.capacity,
            site.mh_park_m,
        )
        # result() fills the last column, priority.
        self.log.append(dict(zip(LOG_COLUMNS[:-1], values)))

    def record_gap(
        self,
        block_group: str | None,
        label: str | None,
        kind: str,
        count: int,
        units: float,
    ) -> None:
        """
        Record a part of a budget left unplaced.

        Args:
            block_group (str | None):
                The block group.
            label (str | None):
                The bin, ``None`` for the whole block group.
            kind (str):
                The kind of gap.
            count (int):
                The buildings concerned, the targets for :data:`GAP_NO_ACS`, or the
                claims for :data:`GAP_UNITS_BEYOND_CENSUS`.
            units (float):
                The units concerned, NaN where not counted.
        """
        self.gaps.append(
            dict(zip(GAP_COLUMNS, (block_group, label, kind, count, units)))
        )

    def diagnose(
        self,
        block_group: str,
        label: str,
        estimate: float,
        margin: float,
        reached_units: float,
        placed: Sequence[tuple[float, float, float]],
        factor: float,
    ) -> None:
        """
        Compare one bin's units with the census count in every world.

        Args:
            block_group (str):
                The block group.
            label (str):
                The bin.
            estimate (float):
                The census count of the bin.
            margin (float):
                Its margin of error.
            reached_units (float):
                The units of the reached footprints of the bin.
            placed (Sequence[tuple[float, float, float]]):
                Per world, the units the budget placed in the bin on dwellings, on
                the claims the census served and on the claims beyond it.
            factor (float):
                The multiple of the margin.
        """
        lower = estimate - factor * margin
        upper = estimate + factor * margin
        for world, (generated, reserved, beyond) in enumerate(
            placed, start=self.first_world
        ):
            total = reached_units + generated + reserved + beyond
            values = (
                block_group,
                world,
                label,
                estimate,
                margin,
                reached_units,
                generated,
                reserved,
                beyond,
                total,
                lower,
                upper,
                bool(total < lower or total > upper),
            )
            self.diagnostic.append(dict(zip(DIAGNOSTIC_COLUMNS, values)))

    def result(
        self,
        targets: AssetInventory,
        reached: AssetInventory,
        seed: int,
        priority: frozenset,
    ) -> UnitBudgetResult:
        """
        Assemble the result.

        Args:
            targets (AssetInventory):
                The targets, for coordinates.
            reached (AssetInventory):
                The reached footprints, for coordinates.
            seed (int):
                The seed.
            priority (frozenset):
                The targets that rank first, which the log's column ``priority``
                marks.

        Returns:
            UnitBudgetResult:
                The allocation.
        """
        imputed = AssetInventory()
        for asset_id in sorted(self.classes, key=str):
            features = {}
            if asset_id not in self.class_kept:
                features[OCCUPANCY_KEY] = collapse_realizations(
                    self.classes[asset_id]
                )
            if asset_id in self.units:
                features[UNITS_KEY] = collapse_realizations(self.units[asset_id])
            holder = targets if asset_id in targets.inventory else reached
            coordinates = deepcopy(holder.inventory[asset_id].coordinates)
            imputed.add_asset(asset_id, Asset(asset_id, coordinates, features))
        imputed.n_pw = self.n_worlds
        gaps = pd.DataFrame(self.gaps, columns=list(GAP_COLUMNS))
        log = pd.DataFrame(self.log, columns=list(LOG_COLUMNS))
        log['priority'] = log['asset_id'].isin(priority)
        for column in ('block_group', 'bin'):
            values = gaps[column].astype(object)
            gaps[column] = values.where(values.notna(), None)
        return UnitBudgetResult(
            imputed,
            pd.DataFrame(self.withheld, columns=list(WITHHELD_COLUMNS)),
            dict(self.residential),
            tuple(sorted(self.dropped, key=str)),
            tuple(sorted(self.nonresidential, key=str)),
            pd.DataFrame(self.diagnostic, columns=list(DIAGNOSTIC_COLUMNS)),
            gaps,
            log,
            seed,
        )


def _read_b25024(table: pd.DataFrame) -> dict[str, _BudgetRow]:
    """
    Read the census counts of each block group that has them.

    A margin that is negative or missing reads as zero. The margin of a bin that sums
    two lines is :func:`_sum_margin` of theirs. A block group with a negative or
    missing estimate on any line read has no census counts.

    Args:
        table (pandas.DataFrame):
            The table, as :class:`ACSUnitBudget` takes it.

    Returns:
        dict[str, _BudgetRow]:
            The counts per GEOID.

    Raises:
        ValueError:
            If a column is missing, a GEOID is not a string of
            :data:`~brails.constants.GEOID_LENGTH` digits, or a GEOID repeats.
    """
    lines = dict(B25024_BINS)
    lines[MOBILE_HOME_LABEL] = (MOBILE_HOME_BIN,)
    columns = [GEOID_COLUMN] + [
        f'{B25024_TABLE}_{line}{kind}'
        for parts in lines.values()
        for line in parts
        for kind in 'EM'
    ]
    missing = [c for c in columns if c not in table.columns]
    if missing:
        msg = f'The B25024 table lacks the columns {missing}.'
        raise ValueError(msg)
    geoids = table[GEOID_COLUMN].tolist()
    malformed = [
        g
        for g in geoids
        if not (isinstance(g, str) and len(g) == GEOID_LENGTH and g.isdigit())
    ]
    if malformed:
        msg = (
            f'The B25024 table holds GEOIDs that are not strings of '
            f'{GEOID_LENGTH} digits, such as {malformed[:3]}. Read the table '
            f'with dtype=str for {GEOID_COLUMN!r}.'
        )
        raise ValueError(msg)
    repeated = sorted({g for g in geoids if geoids.count(g) > 1})
    if repeated:
        msg = f'The B25024 table repeats GEOIDs: {repeated[:10]}.'
        raise ValueError(msg)
    values = {
        c: pd.to_numeric(table[c], errors='coerce').to_numpy(dtype=float)
        for c in columns[1:]
    }
    rows = {}
    for i, geoid in enumerate(geoids):
        estimate, margin = {}, {}
        for label, parts in lines.items():
            estimates = [values[f'{B25024_TABLE}_{line}E'][i] for line in parts]
            if any(not e >= 0 for e in estimates):
                break
            estimate[label] = math.fsum(estimates)
            margin[label] = _sum_margin(
                [values[f'{B25024_TABLE}_{line}M'][i] for line in parts]
            )
        else:
            rows[geoid] = _BudgetRow(estimate, margin)
    return rows


def _sum_margin(margins: list[float]) -> float:
    """
    Return the margin of error of a sum of estimates.

    The margin is the root of the summed squared margins, a negative or missing
    margin counting as zero.

    Args:
        margins (list[float]):
            The margins of the summed estimates.

    Returns:
        float:
            The margin of the sum.
    """
    return math.sqrt(math.fsum(m * m for m in margins if m > 0))


def _mh_park_lonlat(points: Any) -> np.ndarray:  # noqa: ANN401
    """
    Read mobile-home park points as longitude and latitude.

    Args:
        points (Any):
            As :class:`ACSUnitBudget` takes them.

    Returns:
        numpy.ndarray:
            An array of shape ``(n, 2)``.

    Raises:
        ValueError:
            If a geometry is not a point, or an array is not of pairs.
    """
    geometry = getattr(points, 'geometry', None)
    if geometry is not None:
        if geometry.crs is not None:
            geometry = geometry.to_crs(GEOGRAPHIC_CRS)
        geometry = geometry[~geometry.is_empty & geometry.notna()]
        if not (geometry.geom_type == 'Point').all():
            msg = 'Every mobile-home park geometry must be a point.'
            raise ValueError(msg)
        return np.column_stack([geometry.x.to_numpy(), geometry.y.to_numpy()])
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.zeros((0, 2))
    # A two-dimensional array of longitude and latitude columns.
    if array.ndim != 2 or array.shape[1] != 2:  # noqa: PLR2004
        msg = 'Mobile-home park points must be longitude and latitude pairs.'
        raise ValueError(msg)
    return array


def _apportion(shares: list[float], total: int) -> list[int]:
    """
    Apportion a whole number to shares by largest remainders.

    Args:
        shares (list[float]):
            The shares, not negative.
        total (int):
            The number apportioned.

    Returns:
        list[int]:
            The parts, summing to ``total``, or zeros when every share is zero. Equal
            remainders go to the earlier share.
    """
    weight = math.fsum(shares)
    if total <= 0 or weight <= 0:
        return [0] * len(shares)
    quotas = [s * total / weight for s in shares]
    parts = [math.floor(q) for q in quotas]
    order = sorted(range(len(shares)), key=lambda i: (-(quotas[i] - parts[i]), i))
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    return parts
