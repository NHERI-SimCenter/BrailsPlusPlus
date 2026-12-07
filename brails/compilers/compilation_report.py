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


"""
Record what a compilation did to each asset in each world.

.. autosummary::

      CompilationReport
"""

from __future__ import annotations

import json
import numbers
import operator
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from brails.constants import OCCUPANCY_KEY, UNITS_KEY
from brails.types.asset_inventory import SOURCE_CODES

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

# What a step did to a feature: ``withheld``, a value kept out of a draw or removed
# from its source; ``restored``, a withheld value put back after a failed attempt;
# ``redrawn``, a value a new draw replaced; ``derived``, a value computed from other
# features of the asset. The README beside this module gives examples.
ACTIONS = ('withheld', 'restored', 'redrawn', 'derived')

# The exclusion category every report accepts besides its compiler's: a footprint a
# step removes in every world. The report counts these footprints in a group of their
# own, apart from the assets excluded in every world and from those excluded in some.
DROPPED_CATEGORY = 'dropped'

# The diagnosis of an exclusion that no component refused, where a step that keeps
# some assets and drops others did not keep the asset. No check returns it, so it is
# not one of the verdicts of :mod:`~brails.inferers.inference_diagnosis`.
DIAGNOSIS_NOT_SELECTED = 'not_selected'

# The exclusion categories the Hazus earthquake compiler and its resolution loop file
# under, besides DROPPED_CATEGORY. The section "Exclusion categories" of the
# compilers' README defines each.
MISSING_INPUT_CATEGORY = 'missing_input'
UNSUPPORTED_CATEGORY = 'unsupported'
CONFLICT_CATEGORY = 'conflict'
NO_PLAUSIBLE_VALUE_CATEGORY = 'no_plausible_value'
UNDETERMINED_CATEGORY = 'undetermined'
FAILS_SCHEMA_CATEGORY = 'fails_schema'

# The columns of the frame :attr:`CompilationReport.records` returns, in order, with
# the dtype each one carries. A report holding no rows carries these same dtypes.
RECORD_DTYPES = {
    'asset_id': 'object',
    'world': 'int64',
    'stage': 'object',
    'action': 'object',
    'feature': 'object',
    'old': 'object',
    'new': 'object',
    'source': 'object',
    'reason': 'object',
}

# The columns of the frame of action rows, in order.
RECORD_COLUMNS = tuple(RECORD_DTYPES)

# The columns of the frame :attr:`CompilationReport.exclusions` returns, in order,
# with the dtype each one carries.
EXCLUSION_DTYPES = {
    'asset_id': 'object',
    'world': 'int64',
    'stage': 'object',
    'category': 'object',
    'diagnosis': 'object',
    'detail': 'object',
    'resolvable_by': 'object',
}

# The columns of the exclusion frame, in order.
EXCLUSION_COLUMNS = tuple(EXCLUSION_DTYPES)

# What :meth:`CompilationReport.save` adds to the stem of its path for the file of
# exclusions.
EXCLUSIONS_SUFFIX = '_exclusions'

# The kinds of story count a compilation changes where it reads them: a story count
# read as the whole number below, and a value treated as missing.
STORY_COUNT_KINDS = ('floored', 'missing')

# The columns of the frame of the single-family buildings whose NSI story count above
# the limit was not used, of :meth:`CompilationReport.set_story_counts`.
STORY_COUNT_RES1_COLUMNS = ('asset_id', 'from_height')

# The columns of the frames :meth:`CompilationReport.set_local` takes: one row per
# local record and world, per local record and feature, per NSI point, and per asset
# with a local height. A flag column counts a row only where it holds True; a missing
# value counts as false.
LOCAL_RECORD_COLUMNS = (
    'asset_id',  # the asset the record reached
    'local_id',  # the record's id
    'world',
    'match',  # how the record found its footprint
    'rekeyed',  # flag: the record took a new id, a kept footprint holding its own
    'occupancy_group',  # where the record states no occupancy class, else None
    'states_use',  # flag: the record states a use
    'claim',  # flag: the unit budget holds the record as a claim in the world
    'masked_nsi',  # flag: an NSI point on the record's footprint was masked
    'tier',  # a LOCAL_TIER_* of the building's occupancy class, or None
    'units',  # the building's unit count in the world, or None
)
LOCAL_VALUE_COLUMNS = (
    'local_id',
    'asset_id',
    'feature',  # the feature of which the record holds a value
    'set_aside',  # flag: the stacked merge did not keep the value
    'withheld',  # flag: the compilation withheld the value
    'nsi',  # LOCAL_NSI_EQUAL or LOCAL_NSI_DIFFERS where NSI gives one, else None
)
LOCAL_NSI_COLUMNS = (
    'fd_id',
    'asset_id',  # the footprint the point is linked to, or None
    'placement',  # a LOCAL_PLACEMENT_*
    'local',  # flag: the footprint holds a local record
    'units',  # the point's housing units, or None for a point that is not housing
)
LOCAL_HEIGHT_COLUMNS = (
    'asset_id',
    'height_source',
    'stories',  # the story count the height gives, or None
    'written',  # flag: that story count became the building's
    'replaced',  # LOCAL_REPLACED_NSI where it replaced NSI's story count, else None
)

# The ways a footprint is removed for a local polygon, and the counts of footprints
# :meth:`CompilationReport.set_local` takes: those kept, those removed in each way,
# and the remainders of cut outlines.
LOCAL_REMOVED_BY = ('outline', 'overture_id', 'overlap')
LOCAL_FOOTPRINT_KEYS = ('kept', *LOCAL_REMOVED_BY, 'remainders')

# The values of the column tier of the local records, the tier of the occupancy class
# of the building a record reached in a world, by occupancy_tier of
# brails/utils/unit_count_rules.py.
LOCAL_TIER_HOUSING = 'housing'
LOCAL_TIER_LODGING = 'lodging'
LOCAL_TIER_NONRESIDENTIAL = 'nonresidential'

# The values of the column placement of the NSI points: linked to a footprint of the
# same tier, by occupancy_tier of brails/utils/unit_count_rules.py, or without a
# local use, masked by a local footprint of another tier, or linked to no footprint.
LOCAL_PLACEMENT_COMPATIBLE = 'compatible'
LOCAL_PLACEMENT_MASKED = 'masked'
LOCAL_PLACEMENT_UNLINKED = 'unlinked'

# The values of the column nsi of the local values: NSI's value of the feature on the
# same building equals the local value or differs from it.
LOCAL_NSI_EQUAL = 'equal'
LOCAL_NSI_DIFFERS = 'differs'

# The value of the column replaced of the local heights where the story count of the
# height replaced NSI's.
LOCAL_REPLACED_NSI = 'nsi'

# The columns of the frames :meth:`CompilationReport.set_unit_maximum` takes: one row
# per cut of a building's NSI unit count, per local record, world and feature a cut
# lowered, per NSI point a caller reports as left unlinked for lack of room, and per
# block group, world and size bin whose housing units no building had room for. A row
# whose world is missing holds in every world.
UNIT_MAXIMUM_NSI_CUT_COLUMNS = (
    'asset_id',
    'world',
    'units_before',
    'units_after',
    'class_before',  # the building's occupancy class before the cut
    'class_after',
)
UNIT_MAXIMUM_LOCAL_CUT_COLUMNS = (
    'asset_id',
    'local_id',  # the record's id
    'world',
    'feature',  # one of UNIT_MAXIMUM_LOCAL_FEATURES
    'before',  # the record's value before the cut
    'after',
    'units',  # the building's unit count in the world after the compilation
)
UNIT_MAXIMUM_NO_ROOM_COLUMNS = ('fd_id', 'units')
UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS = ('block_group', 'world', 'bin', 'units')

# The features of a local record that a cut lowers.
UNIT_MAXIMUM_LOCAL_FEATURES = (UNITS_KEY, OCCUPANCY_KEY)


def _check_in_set(value: str, valid: Collection[str], kind: str) -> str:
    """
    Check a recorded value against the closed set it comes from.

    Args:
        value (str):
            The value to check.
        valid (Collection[str]):
            The values the set holds.
        kind (str):
            What the set names, for the error message.

    Returns:
        str:
            ``value``, unchanged.

    Raises:
        ValueError:
            If the value is outside the set.
    """
    if value not in valid:
        raise ValueError(
            f'{value!r} is not a recognized {kind}. Valid values: {list(valid)}.'
        )
    return value


def _select_world_rows(frame: pd.DataFrame, world: int) -> pd.DataFrame:
    """
    Keep the rows that hold in one world: those of the world and those without one.

    Args:
        frame (pandas.DataFrame):
            Rows with a ``world`` column, missing where a row holds in every world.
        world (int):
            The world whose rows are kept.

    Returns:
        pandas.DataFrame:
            The rows of ``frame`` that hold in ``world``.
    """
    return frame[frame['world'].isna() | (frame['world'] == world)]


class CompilationReport:
    """
    Record what a compilation did to each asset, world by world.

    A report holds one row per action taken on a feature and one row per asset
    excluded from a world, with the run's timings, notices, input coverage, schema
    check, the story counts it changed and, after :meth:`set_local`, what became of
    the records of a local inventory. After :meth:`set_unit_maximum`, it also holds
    what a least gross area of a housing unit cut and left unplaced. The section
    "The compilation report" of the README beside this module states what the rows
    hold and what :meth:`summary` counts.

    A row names one of the steps the compiler gave the constructor, and an exclusion
    one of its categories. Its action must be one of :data:`ACTIONS` and its source a
    key of :data:`~brails.types.asset_inventory.SOURCE_CODES`. A value outside its
    set is refused. Asset ids must be all strings or all integers, or :meth:`save`
    fails. After :meth:`set_world_count`, a world outside ``range(count)`` is refused
    when recorded or selected.

    Attributes:
        stages (tuple[str, ...]):
            The names of the compiler's steps, in the order given. They are not the
            names of frozen stages.
        exclusion_categories (tuple[str, ...]):
            The compiler's categories, in the order given, followed by
            :data:`DROPPED_CATEGORY`.
    """

    def __init__(
        self,
        seed: int,
        *,
        stages: Iterable[str],
        exclusion_categories: Iterable[str],
        settings: Mapping[str, object] | None = None,
    ) -> None:
        """
        Initialize an empty report for a compiler's steps and categories.

        Args:
            seed (int):
                The seed the run drew from. A run is repeated by passing this value
                back.
            stages (Iterable[str]):
                The names of the compiler's steps, one of which every action and
                exclusion names, each once.
            exclusion_categories (Iterable[str]):
                The reasons the compiler files exclusions under, each once, besides
                :data:`DROPPED_CATEGORY`, which every report accepts.
            settings (Mapping[str, object] or None):
                The settings the run resolved, echoed into :meth:`summary`. ``None``
                records no settings.

        Raises:
            TypeError:
                If ``seed`` is not an integer, or ``stages`` or
                ``exclusion_categories`` is a string.
            ValueError:
                If ``stages`` or ``exclusion_categories`` names one value twice, or
                ``exclusion_categories`` holds :data:`DROPPED_CATEGORY`.
        """
        self.seed = operator.index(seed)
        named = {}
        for argument, given in (
            ('stages', stages),
            ('exclusion_categories', exclusion_categories),
        ):
            if isinstance(given, str):
                msg = f'{argument} must be a sequence of names, not a string.'
                raise TypeError(msg)
            names = tuple(given)
            if len(set(names)) < len(names):
                msg = f'{argument} names a value twice: {list(names)}.'
                raise ValueError(msg)
            named[argument] = names
        self.stages = named['stages']
        categories = named['exclusion_categories']
        if DROPPED_CATEGORY in categories:
            msg = (
                f'{DROPPED_CATEGORY!r} is accepted by every report and must not '
                'be listed in exclusion_categories.'
            )
            raise ValueError(msg)
        # Every category the report accepts, the compiler's and its own.
        self.exclusion_categories = (*categories, DROPPED_CATEGORY)
        self.settings: dict[str, object] = dict(settings or {})
        self._rows: list[tuple] = []
        self._exclusion_rows: list[tuple] = []
        self._notices: list[str] = []
        self._coverage: dict[str, float] = {}
        self._schema_check: object = None
        self._schema_refusals: pd.DataFrame | None = None
        self._story_counts: tuple | None = None
        self._local: dict[str, object] | None = None
        self._unit_maximum: dict[str, object] | None = None
        self._timings: dict[tuple[str, int | None], float] = {}
        self._computed: int | None = None
        self._manifest_stages: list[str] = []
        self._inside: frozenset[str | int] | None = None
        self._footprints = 0

    def record_action(
        self,
        asset_id: str | int,
        feature: str,
        *,
        stage: str,
        action: str,
        world: int,
        old: object = None,
        new: object = None,
        source: str | None = None,
        reason: str = '',
    ) -> None:
        """
        Record one action taken on one feature of one asset.

        Args:
            asset_id (str or int):
                The asset the action was taken on.
            feature (str):
                The feature the action was taken on.
            stage (str):
                The step that took the action, one of the names in :attr:`stages`.
            action (str):
                What was done to the feature, one of :data:`ACTIONS`.
            world (int):
                The index of the world the action was taken in.
            old (object):
                The value the feature held. ``None`` records no value; any other
                value, NaN included, is recorded as its text.
            new (object):
                The value the feature holds after the action, recorded as ``old`` is.
            source (str or None):
                The source the action concerns, a key of
                :data:`~brails.types.asset_inventory.SOURCE_CODES`: the source a
                withheld value was held by, or the one ``new`` was written to.
                ``None`` records no source.
            reason (str):
                What prompted the action, in words.

        Raises:
            TypeError:
                If ``world`` is not an integer.
            ValueError:
                If the stage, the action or the source is outside its set, or the
                world is outside the run's worlds.
        """
        self._rows.append(
            (
                asset_id,
                self._checked_world(world),
                _check_in_set(stage, self.stages, 'stage'),
                _check_in_set(action, ACTIONS, 'action'),
                feature,
                None if old is None else str(old),
                None if new is None else str(new),
                None
                if source is None
                else _check_in_set(source, SOURCE_CODES, 'source'),
                reason,
            )
        )

    def record_exclusion(
        self,
        asset_id: str | int,
        *,
        world: int,
        stage: str,
        category: str,
        diagnosis: str = '',
        detail: str = '',
        resolvable_by: Iterable[str] = (),
    ) -> None:
        """
        Record that an asset left the inventory of one world.

        An asset that leaves several worlds has one row per world.

        Args:
            asset_id (str or int):
                The id of the excluded asset.
            world (int):
                The index of the world it was excluded from.
            stage (str):
                The step that excluded it, one of the names in :attr:`stages`.
            category (str):
                Why it was excluded, one of :attr:`exclusion_categories`.
            diagnosis (str):
                What happened, one of the verdicts of
                :mod:`~brails.inferers.inference_diagnosis`, such as
                ``'infeasible'``, or :data:`DIAGNOSIS_NOT_SELECTED`. It is the
                verdict a check returned, where an inferer, a sampler or the composed
                screen refused the asset. Where a component refused it without a
                verdict, such as a schema validator or an imputer's outcome, the
                compiler names the verdict that describes the refusal. Where no
                component refused it, the compiler gives the verdict or label that
                describes what happened. Defaults to ``''``, for a compiler that
                gives none.
            detail (str):
                What happened, in words.
            resolvable_by (Iterable[str]):
                The ``resolvable_by`` of the refusal's diagnosis
                (:data:`~brails.inferers.inference_diagnosis.DIAGNOSIS_COLUMNS`).

        Raises:
            TypeError:
                If ``world`` is not an integer.
            ValueError:
                If the stage or the category is outside its set, or the world is
                outside the run's worlds.
        """
        self._exclusion_rows.append(
            (
                asset_id,
                self._checked_world(world),
                _check_in_set(stage, self.stages, 'stage'),
                _check_in_set(
                    category, self.exclusion_categories, 'exclusion category'
                ),
                diagnosis,
                detail,
                tuple(resolvable_by),
            )
        )

    def note(self, text: str) -> None:
        """
        Record a notice about the run, such as a count of missing default values.

        Args:
            text (str):
                The notice, as :meth:`summary` lists it.
        """
        self._notices.append(text)

    def set_coverage(self, mapping: Mapping[str, float]) -> None:
        """
        Record how much of the inventory each driver covers.

        Args:
            mapping (Mapping[str, float]):
                Driver name to the fraction of assets that state it.
        """
        self._coverage = dict(mapping)

    def set_schema_check(
        self, verdict: object, *, refused: pd.DataFrame | None = None
    ) -> None:
        """
        Store the result of checking buildings against a loss model's input schema.

        An input schema states the features a damage and loss model reads and the
        values it accepts. :meth:`summary` returns the stored result as
        ``schema_check``.

        Args:
            verdict (object):
                The result of the check, stored as given, such as the schema's
                dataset and the number of buildings it refused in each world.
            refused (pandas.DataFrame, optional):
                The buildings the check refused, with an ``asset_id`` and a ``world``
                column. Given, the verdict is a mapping, to which :meth:`summary`
                adds ``excluded_by_world``: the number of the buildings it reads that
                the check refused in each world.
        """
        self._schema_check = verdict
        self._schema_refusals = refused

    def set_story_counts(
        self,
        changed: Mapping[str, Mapping[str, int]],
        nsi_res1_limit: int,
        nsi_res1_above_limit: pd.DataFrame,
    ) -> None:
        """
        Store the story counts the compilation changed where it read them.

        :meth:`summary` returns them as ``story_counts``.

        Args:
            changed (Mapping[str, Mapping[str, int]]):
                By source of the story counts, the number changed of each kind of
                :data:`STORY_COUNT_KINDS`. A kind left out counts 0.
            nsi_res1_limit (int):
                The largest NSI story count a single-family building (``RES1``)
                keeps.
            nsi_res1_above_limit (pandas.DataFrame):
                One row per building whose NSI story count above ``nsi_res1_limit``
                was not used, with the columns of :data:`STORY_COUNT_RES1_COLUMNS`.
                ``from_height`` is true where the building took the story count of
                its footprint height.

        Raises:
            TypeError:
                If ``nsi_res1_limit`` is not an integer; a bool counts as one.
            ValueError:
                If ``changed`` holds a kind outside :data:`STORY_COUNT_KINDS` or a
                count that is not a whole number of 0 or more, or
                ``nsi_res1_above_limit`` lacks one of its columns.
        """
        counts = {}
        for source, kinds in changed.items():
            unknown = sorted(set(kinds) - set(STORY_COUNT_KINDS))
            if unknown:
                msg = (
                    f'The story count kinds {unknown} of {source!r} are not among '
                    f'{STORY_COUNT_KINDS}.'
                )
                raise ValueError(msg)
            for kind, count in kinds.items():
                if (
                    isinstance(count, bool)
                    or not isinstance(count, numbers.Real)
                    or not float(count).is_integer()
                    or count < 0
                ):
                    msg = (
                        f'The count {count!r} of {kind!r} of {source!r} is not a '
                        'whole number of 0 or more.'
                    )
                    raise ValueError(msg)
            counts[source] = {
                kind: int(kinds.get(kind, 0)) for kind in STORY_COUNT_KINDS
            }
        missing = [
            c for c in STORY_COUNT_RES1_COLUMNS if c not in nsi_res1_above_limit
        ]
        if missing:
            msg = f'nsi_res1_above_limit lacks the column(s) {missing}.'
            raise ValueError(msg)
        self._story_counts = (
            dict(sorted(counts.items())),
            operator.index(nsi_res1_limit),
            nsi_res1_above_limit[list(STORY_COUNT_RES1_COLUMNS)].copy(),
        )

    def set_local(
        self,
        records: pd.DataFrame,
        values: pd.DataFrame,
        *,
        sources: Sequence[Mapping[str, object]] = (),
        footprints: Mapping[str, int] | None = None,
        nsi: pd.DataFrame | None = None,
        heights: pd.DataFrame | None = None,
    ) -> None:
        """
        Store what became of the records of a local inventory.

        :meth:`summary` then counts them as ``local``, over the assets and worlds it
        reads, as the section "The summary" of the README beside this module states.
        The units of a building count in a world only where it is not excluded there.

        Args:
            records (pandas.DataFrame):
                One row per local record and world, with the columns of
                :data:`LOCAL_RECORD_COLUMNS`.
            values (pandas.DataFrame):
                One row per local record and feature it holds a value of, with the
                columns of :data:`LOCAL_VALUE_COLUMNS`.
            sources (Sequence[Mapping[str, object]], optional):
                One mapping per source of the local inventory, with ``source``, the
                source's name, ``kept``, its records in the area compiled, and
                ``outside``, its records read outside that area.
            footprints (Mapping[str, int], optional):
                The counts of footprints under the keys of
                :data:`LOCAL_FOOTPRINT_KEYS`. ``None`` or an empty mapping gives no
                counts.
            nsi (pandas.DataFrame, optional):
                One row per NSI point of the whole area compiled, with the columns of
                :data:`LOCAL_NSI_COLUMNS`. ``None`` gives no point.
            heights (pandas.DataFrame, optional):
                One row per asset that holds a local height, with the columns of
                :data:`LOCAL_HEIGHT_COLUMNS`. ``None`` gives no height.

        Raises:
            ValueError:
                If a frame lacks one of its columns, ``footprints`` lacks one of its
                counts, or ``tier``, ``nsi``, ``placement`` or ``replaced`` holds a
                value other than a missing one and those of its constants
                (:data:`LOCAL_TIER_HOUSING` and the like); the message names them.
        """
        frames = {}
        for name, frame, columns in (
            ('records', records, LOCAL_RECORD_COLUMNS),
            ('values', values, LOCAL_VALUE_COLUMNS),
            ('nsi', nsi, LOCAL_NSI_COLUMNS),
            ('heights', heights, LOCAL_HEIGHT_COLUMNS),
        ):
            if frame is None:
                frames[name] = pd.DataFrame(columns=list(columns), dtype=object)
                continue
            missing = [column for column in columns if column not in frame]
            if missing:
                msg = f'The frame {name} lacks the columns {missing}.'
                raise ValueError(msg)
            frames[name] = frame.copy()
        for name, column, allowed in (
            (
                'records',
                'tier',
                (LOCAL_TIER_HOUSING, LOCAL_TIER_LODGING, LOCAL_TIER_NONRESIDENTIAL),
            ),
            ('values', 'nsi', (LOCAL_NSI_EQUAL, LOCAL_NSI_DIFFERS)),
            (
                'nsi',
                'placement',
                (
                    LOCAL_PLACEMENT_COMPATIBLE,
                    LOCAL_PLACEMENT_MASKED,
                    LOCAL_PLACEMENT_UNLINKED,
                ),
            ),
            ('heights', 'replaced', (LOCAL_REPLACED_NSI,)),
        ):
            held = frames[name][column]
            other = sorted(set(held[held.notna()]) - set(allowed), key=str)
            if other:
                msg = (
                    f'The column {column} of the frame {name} holds {other}, which '
                    f'are not among {list(allowed)}.'
                )
                raise ValueError(msg)
        missing = [
            key for key in LOCAL_FOOTPRINT_KEYS if key not in (footprints or {})
        ]
        if footprints and missing:
            msg = f'footprints lacks the counts {missing}.'
            raise ValueError(msg)
        self._local = {
            **frames,
            'sources': [dict(source) for source in sources],
            'footprints': {
                key: operator.index(footprints[key]) for key in LOCAL_FOOTPRINT_KEYS
            }
            if footprints
            else {},
        }

    def set_unit_maximum(
        self,
        min_unit_area_sqft: float,
        nsi_cut: pd.DataFrame,
        local_cut: pd.DataFrame,
        no_room: pd.DataFrame,
        over_capacity: pd.DataFrame,
    ) -> None:
        """
        Store what a least gross area of a housing unit cut and left unplaced.

        :meth:`summary` then holds ``unit_maximum``, which counts the cuts over the
        assets it reads and the rest over the whole area compiled, in the worlds it
        reads, as the section "The summary" of the README beside this module states.
        Where a count is not zero, the summary adds a notice of the counts of the
        whole area.

        Args:
            min_unit_area_sqft (float):
                The least gross area of a housing unit, in square feet.
            nsi_cut (pandas.DataFrame):
                One row per cut of a building's NSI unit count to what its gross
                area holds, with the columns of
                :data:`UNIT_MAXIMUM_NSI_CUT_COLUMNS`.
            local_cut (pandas.DataFrame):
                One row per local record, world and feature that a cut lowered, with
                the columns of :data:`UNIT_MAXIMUM_LOCAL_CUT_COLUMNS`.
            no_room (pandas.DataFrame):
                One row per NSI point a caller reports as left unlinked for lack of
                room, with its housing units, in the columns of
                :data:`UNIT_MAXIMUM_NO_ROOM_COLUMNS`.
            over_capacity (pandas.DataFrame):
                One row per block group, world and size bin whose housing units no
                building had room for, with the columns of
                :data:`UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS`.

        Raises:
            ValueError:
                If the report holds no world count, if ``min_unit_area_sqft`` is
                not a finite number above zero, if a frame lacks one of its
                columns, or if ``feature`` of ``local_cut`` holds a value other
                than a missing one and those of
                :data:`UNIT_MAXIMUM_LOCAL_FEATURES`; the message names them.
        """
        if self._computed is None:
            msg = (
                'The unit maximum is counted per world, and the report holds no '
                'world count.'
            )
            raise ValueError(msg)
        if (
            isinstance(min_unit_area_sqft, bool)
            or not isinstance(min_unit_area_sqft, numbers.Real)
            or not 0 < min_unit_area_sqft < float('inf')
        ):
            msg = (
                'min_unit_area_sqft must be a finite number above zero, not '
                f'{min_unit_area_sqft!r}.'
            )
            raise ValueError(msg)
        frames = {}
        for name, frame, columns in (
            ('nsi_cut', nsi_cut, UNIT_MAXIMUM_NSI_CUT_COLUMNS),
            ('local_cut', local_cut, UNIT_MAXIMUM_LOCAL_CUT_COLUMNS),
            ('no_room', no_room, UNIT_MAXIMUM_NO_ROOM_COLUMNS),
            ('over_capacity', over_capacity, UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS),
        ):
            missing = [column for column in columns if column not in frame]
            if missing:
                msg = f'The frame {name} lacks the columns {missing}.'
                raise ValueError(msg)
            frames[name] = frame[list(columns)].copy()
        held = frames['local_cut']['feature']
        other = sorted(
            set(held[held.notna()]) - set(UNIT_MAXIMUM_LOCAL_FEATURES), key=str
        )
        if other:
            msg = (
                f'The column feature of the frame local_cut holds {other}, which '
                f'are not among {list(UNIT_MAXIMUM_LOCAL_FEATURES)}.'
            )
            raise ValueError(msg)
        self._unit_maximum = {
            'min_unit_area_sqft': float(min_unit_area_sqft),
            **frames,
        }

    def set_timing(
        self, stage: str, seconds: float, *, world: int | None = None
    ) -> None:
        """
        Record the seconds spent on one named piece of work, in one world or once.

        Setting the same name and world again replaces the earlier value.

        Args:
            stage (str):
                The caller's name for the timed part of the run, such as a frozen
                stage or the manifest. It is not checked against the names in
                :attr:`stages`.
            seconds (float):
                The wall-clock seconds spent.
            world (int or None):
                The world the seconds belong to. ``None`` for work done once for
                every world.

        Raises:
            TypeError:
                If ``world`` is neither ``None`` nor an integer.
            ValueError:
                If the world is outside the run's worlds.
        """
        key = (stage, None if world is None else self._checked_world(world))
        self._timings[key] = float(seconds)

    def set_world_count(self, count: int) -> None:
        """
        Record how many worlds the run computed.

        Args:
            count (int):
                The number of worlds, numbered 0 to ``count - 1``.

        Raises:
            TypeError:
                If ``count`` is not an integer.
            ValueError:
                If ``count`` is below one, or a world already recorded is not below
                it.
        """
        count = operator.index(count)
        if count < 1:
            raise ValueError(f'The world count must be at least 1, got {count}.')
        recorded = [row[1] for row in self._rows + self._exclusion_rows]
        recorded += [world for _, world in self._timings if world is not None]
        if recorded and max(recorded) >= count:
            raise ValueError(
                f'World {max(recorded)} is already recorded, outside a world '
                f'count of {count}.'
            )
        self._computed = count

    def set_boundary(self, inside: Iterable[str | int], footprints: int) -> None:
        """
        Name the assets inside a boundary, so that the report reads only their rows.

        After this call, :meth:`summary`, :meth:`save` and :meth:`exclusion_groups`
        read the rows of the assets inside unless given ``keep_outside``, and the
        summary counts the assets inside and around the boundary.

        Args:
            inside (Iterable[str or int]):
                The ids of the assets inside the boundary.
            footprints (int):
                The number of assets compiled, inside the boundary and around it.

        Raises:
            ValueError:
                If ``footprints`` is less than the number of assets inside.
        """
        inside = frozenset(inside)
        footprints = operator.index(footprints)
        if footprints < len(inside):
            msg = (
                f'footprints is {footprints}, fewer than the {len(inside)} assets '
                'inside the boundary.'
            )
            raise ValueError(msg)
        self._inside = inside
        self._footprints = footprints

    def set_manifest_stages(self, stages: Iterable[str]) -> None:
        """
        Record the run's stages in the order of its manifest.

        Args:
            stages (Iterable[str]):
                The names of the frozen stages, echoed into :meth:`summary`.
        """
        self._manifest_stages = list(stages)

    @property
    def records(self) -> pd.DataFrame:
        """
        Return the recorded actions of every world, one row each.

        Returns:
            pd.DataFrame:
                A frame with the columns of :data:`RECORD_COLUMNS`, in that order. A
                copy, so changing it leaves the report alone.
        """
        # Built as objects first, so that pandas keeps None as None.
        return pd.DataFrame(
            self._rows, columns=list(RECORD_COLUMNS), dtype=object
        ).astype(RECORD_DTYPES)

    @property
    def exclusions(self) -> pd.DataFrame:
        """
        Return the exclusions of every world, one row each.

        Returns:
            pd.DataFrame:
                A frame with the columns of :data:`EXCLUSION_COLUMNS`, in that order.
                A copy, so changing it leaves the report alone.
        """
        return pd.DataFrame(
            self._exclusion_rows, columns=list(EXCLUSION_COLUMNS), dtype=object
        ).astype(EXCLUSION_DTYPES)

    def exclusion_groups(
        self, *, worlds: Iterable[int] | None = None, keep_outside: bool = False
    ) -> pd.DataFrame:
        """
        Return the exclusion rows of the selected worlds, each with its group.

        A row of :data:`DROPPED_CATEGORY` is in the group ``'dropped'``. The other
        rows are grouped by asset: an asset is excluded in a world where it has at
        least one such row for that world, and its rows are in the group ``'every'``
        when that holds in every selected world, and in ``'some'`` otherwise.

        Args:
            worlds (Iterable[int] or None):
                The worlds to read. ``None`` reads the worlds counted by
                :meth:`set_world_count`.
            keep_outside (bool, optional):
                Whether to read the rows of the assets outside the boundary of
                :meth:`set_boundary` too. Defaults to ``False``.

        Returns:
            pd.DataFrame:
                The columns of :data:`EXCLUSION_COLUMNS` followed by ``group``,
                ``'dropped'``, ``'every'`` or ``'some'``. Rows are in the order they
                were recorded, so each asset's reason in each world is its own row.

        Raises:
            ValueError:
                If ``worlds`` is ``None`` and :meth:`set_world_count` has not been
                called, or a selected world is outside the run's worlds.
        """
        selected = self._selected_worlds(worlds)
        if selected is None:
            raise ValueError(
                'The worlds are unknown: pass worlds or call set_world_count first.'
            )
        frame = self._select_inside(self.exclusions, keep_outside=keep_outside)
        frame = frame[frame['world'].isin(selected)].reset_index(drop=True)
        dropped = frame['category'] == DROPPED_CATEGORY
        worlds_per_asset = (
            frame[~dropped].groupby('asset_id', sort=False)['world'].nunique()
        )
        frame['group'] = (
            frame['asset_id']
            .map(worlds_per_asset == len(selected))
            .map({True: 'every', False: 'some'})
            .astype('object')
        )
        frame.loc[dropped, 'group'] = 'dropped'
        return frame

    def summary(
        self, *, worlds: Iterable[int] | None = None, keep_outside: bool = False
    ) -> dict[str, object]:
        """
        Summarize the run as a plain dictionary.

        Args:
            worlds (Iterable[int] or None):
                The worlds whose actions and exclusions are counted. ``None`` counts
                every row. The timings are those of the whole run either way.
            keep_outside (bool, optional):
                Whether to count the actions, exclusions and schema refusals of the
                assets outside the boundary of :meth:`set_boundary` too. Defaults to
                ``False``.

        Returns:
            dict[str, object]:
                The summary. The section "The summary" of the README beside this
                module lists its keys. Counts are keyed in sorted order.

        Raises:
            ValueError:
                If a selected world is outside the run's worlds.
        """
        selected = self._selected_worlds(worlds)
        records, exclusions = (
            self._select_inside(frame, keep_outside=keep_outside)
            for frame in (self.records, self.exclusions)
        )
        if worlds is not None:
            records = records[records['world'].isin(selected)]
            exclusions = exclusions[exclusions['world'].isin(selected)]

        by_world: dict[int, dict[str, int]] = {}
        for (world, category), count in sorted(
            Counter(zip(exclusions['world'], exclusions['category'])).items()
        ):
            by_world.setdefault(int(world), {})[category] = count

        every = some = groups = None
        if selected is not None:
            groups = self.exclusion_groups(
                worlds=selected, keep_outside=keep_outside
            )
            grouped = groups.drop_duplicates(['asset_id', 'group'])['group']
            every = int((grouped == 'every').sum())
            some = int((grouped == 'some').sum())
        dropped = exclusions.loc[
            exclusions['category'] == DROPPED_CATEGORY, 'asset_id'
        ]

        notices = [*self._notices, *self._unit_maximum_notice(selected)]
        if self._inside is not None and not keep_outside:
            notices.append(
                'The actions, exclusions and schema check count the '
                f'{len(self._inside)} assets inside the boundary. The counts in the '
                'notices cover the whole area compiled unless a notice names the '
                'inside.'
            )
        schema_check = self._schema_check
        if self._schema_refusals is not None:
            refused = self._select_inside(
                self._schema_refusals, keep_outside=keep_outside
            )
            schema_check = {
                **schema_check,
                'excluded_by_world': {
                    world: int(
                        refused.loc[refused['world'] == world, 'asset_id'].nunique()
                    )
                    for world in range(self._computed or 0)
                },
            }
        summary = {
            'seed': self.seed,
            'settings': dict(self.settings),
            'worlds': {'computed': self._computed, 'written': selected},
            'manifest_stages': list(self._manifest_stages),
            'timings': [
                {'stage': stage, 'world': world, 'seconds': seconds}
                for (stage, world), seconds in self._timings.items()
            ],
            'actions': {
                'by_action': dict(sorted(Counter(records['action']).items())),
                'by_feature': dict(sorted(Counter(records['feature']).items())),
            },
            'exclusions': {
                'by_category': dict(sorted(Counter(exclusions['category']).items())),
                'by_diagnosis': dict(
                    sorted(Counter(exclusions['diagnosis']).items())
                ),
                'by_world': by_world,
                'total': len(exclusions),
            },
            'assets_excluded': {
                'total': int(exclusions['asset_id'].nunique()),
                'dropped': int(dropped.nunique()),
                'every': every,
                'some': some,
            },
            'notices': notices,
            'coverage': dict(self._coverage),
            'schema_check': schema_check,
        }
        if self._story_counts is not None:
            changed, limit, above = self._story_counts
            above = self._select_inside(above, keep_outside=keep_outside)
            summary['story_counts'] = {
                'changed_at_entry': {
                    source: dict(kinds) for source, kinds in changed.items()
                },
                'nsi_res1_above_limit': {
                    'limit': limit,
                    'buildings': int(above['asset_id'].nunique()),
                    'from_height': int(
                        above.loc[
                            above['from_height'].astype(bool), 'asset_id'
                        ].nunique()
                    ),
                },
            }
        if self._local is not None:
            summary['local'] = self._summarize_local(
                exclusions, groups, selected, keep_outside=keep_outside
            )
        if self._unit_maximum is not None:
            summary['unit_maximum'] = self._summarize_unit_maximum(
                selected, keep_outside=keep_outside
            )
        if self._inside is not None:
            summary['boundary'] = {
                'footprints': self._footprints,
                'inside': len(self._inside),
                'outside': self._footprints - len(self._inside),
            }
        return summary

    def save(
        self,
        path: str | Path,
        *,
        worlds: Iterable[int] | None = None,
        actions: bool = True,
        keep_outside: bool = False,
    ) -> None:
        """
        Write the report's rows and summary from one path.

        The action rows go to ``path`` as Parquet, and beside it the exclusions to
        the stem, :data:`EXCLUSIONS_SUFFIX` and the suffix of ``path``, and the
        summary to the stem and ``_summary.json``: given ``run/report.parquet``,
        ``run/report_exclusions.parquet`` and ``run/report_summary.json``. A summary
        value JSON cannot serialize is written as its text form. Without ``actions``,
        the file at ``path`` is not written, and the other two are written as named
        from it.

        Args:
            path (str or Path):
                Where the action rows go. Its parent directory is created if it is
                absent.
            worlds (Iterable[int] or None):
                The worlds whose rows are written, with the summary of
                :meth:`summary` for the same selection. ``None`` writes every row.
            actions (bool, optional):
                Whether to write the action rows. Defaults to ``True``.
            keep_outside (bool, optional):
                Whether to write and count the rows of the assets outside the
                boundary of :meth:`set_boundary` too. Defaults to ``False``.

        Raises:
            ValueError:
                If a selected world is outside the run's worlds.
        """
        path = Path(path)
        selected = None if worlds is None else self._selected_worlds(worlds)
        path.parent.mkdir(parents=True, exist_ok=True)

        exclusions = self._select_inside(self.exclusions, keep_outside=keep_outside)
        if selected is not None:
            exclusions = exclusions[exclusions['world'].isin(selected)]
        if actions:
            records = self._select_inside(self.records, keep_outside=keep_outside)
            if selected is not None:
                records = records[records['world'].isin(selected)]
            records.to_parquet(path, index=False)
        exclusions.to_parquet(
            path.with_name(f'{path.stem}{EXCLUSIONS_SUFFIX}{path.suffix}'),
            index=False,
        )
        path.with_name(f'{path.stem}_summary.json').write_text(
            json.dumps(
                self.summary(worlds=selected, keep_outside=keep_outside),
                indent=2,
                default=str,
            ),
            encoding='utf-8',
        )

    def save_logs(
        self,
        directory: str | Path,
        stem: str,
        logs: Mapping[str, pd.DataFrame],
        *,
        worlds: Iterable[int] | None = None,
    ) -> None:
        """
        Write each component log as Parquet, named after the log.

        Given the stem ``run`` and a log named ``join``, the file is
        ``<directory>/run_join.parquet``.

        Args:
            directory (str or Path):
                Where the logs go. It is created if it is absent.
            stem (str):
                The prefix of every file name.
            logs (Mapping[str, pd.DataFrame]):
                Log name to the log's frame.
            worlds (Iterable[int] or None):
                The worlds whose rows are written. A log with a ``world`` column
                keeps the rows of those worlds and the rows without a world, which
                hold in every world. A log without one is written whole,
                so a log that aggregates over worlds carries every computed world
                into a selection. ``None`` writes every row.

        Raises:
            ValueError:
                If a log name is empty, holds a path separator, or is ``report``,
                alone or followed by :data:`EXCLUSIONS_SUFFIX`, whose files would
                overwrite those of a report saved as ``<stem>_report.parquet`` in the
                same directory; or if a selected world is outside the run's worlds.
        """
        directory = Path(directory)
        bad = [name for name in logs if not name or Path(name).name != name]
        if bad:
            raise ValueError(f'Log names must be plain file name parts: {bad}.')
        taken = sorted({'report', f'report{EXCLUSIONS_SUFFIX}'}.intersection(logs))
        if taken:
            raise ValueError(
                f'Log names {taken} would overwrite the files of a report '
                f'saved as {stem}_report.parquet in the same directory; '
                'rename the logs.'
            )
        selected = None if worlds is None else self._selected_worlds(worlds)
        directory.mkdir(parents=True, exist_ok=True)
        for name, log in logs.items():
            kept = log
            if selected is not None and 'world' in log.columns:
                kept = log[log['world'].isin(selected) | log['world'].isna()]
            kept.to_parquet(directory / f'{stem}_{name}.parquet', index=False)

    def _summarize_local(
        self,
        exclusions: pd.DataFrame,
        groups: pd.DataFrame | None,
        selected: list[int] | None,
        *,
        keep_outside: bool,
    ) -> dict[str, object]:
        """
        Count what became of the local records, for the key ``local`` of the summary.

        Args:
            exclusions (pandas.DataFrame):
                The exclusion rows :meth:`summary` reads, of the assets and worlds it
                selected.
            groups (pandas.DataFrame or None):
                The rows of :meth:`exclusion_groups` for the same selection, or
                ``None`` where the worlds are not known.
            selected (list[int] or None):
                The worlds the summary reads, or ``None`` where they are not known.
            keep_outside (bool):
                Whether to count the records of the assets outside the boundary of
                :meth:`set_boundary` too.

        Returns:
            dict[str, object]:
                The counts the section "The summary" of the README beside this
                module lists under ``local``.
        """
        local = self._local
        records = self._select_inside(local['records'], keep_outside=keep_outside)
        if selected is not None:
            records = records[records['world'].isin(selected)]
        worlds = selected if selected is not None else sorted(set(records['world']))
        # One row per record, with each flag true where it holds in a world read.
        flags = ['rekeyed', 'claim', 'masked_nsi']
        counted = records.drop_duplicates('local_id')[
            ['local_id', 'asset_id', 'match', 'states_use']
        ].merge(
            records.assign(**{flag: records[flag].isin([True]) for flag in flags})
            .groupby('local_id', sort=False)[flags]
            .any()
            .reset_index(),
            on='local_id',
        )
        counted['states_use'] = counted['states_use'].isin([True])

        dropped = counted.merge(
            exclusions.loc[
                exclusions['category'] == DROPPED_CATEGORY, ['asset_id', 'detail']
            ].drop_duplicates(),
            on='asset_id',
        )
        excluded = counted.merge(
            exclusions.loc[
                exclusions['category'] != DROPPED_CATEGORY,
                ['asset_id', 'stage', 'category'],
            ].drop_duplicates(),
            on='asset_id',
        ).drop_duplicates(['local_id', 'stage', 'category'])
        by_stage: dict[str, dict[str, int]] = {}
        for (stage, category), count in sorted(
            Counter(zip(excluded['stage'], excluded['category'])).items()
        ):
            by_stage.setdefault(stage, {})[category] = count
        every = some = None
        if groups is not None:
            grouped = counted.merge(
                groups.loc[groups['group'] != 'dropped', ['asset_id', 'group']],
                on='asset_id',
            )
            every = int(
                grouped.loc[grouped['group'] == 'every', 'local_id'].nunique()
            )
            some = int(grouped.loc[grouped['group'] == 'some', 'local_id'].nunique())

        tiers = (
            LOCAL_TIER_HOUSING,
            LOCAL_TIER_LODGING,
            None,
            LOCAL_TIER_NONRESIDENTIAL,
        )
        by_group = {}
        for group, rows in records[records['occupancy_group'].notna()].groupby(
            'occupancy_group', sort=True
        ):
            by_group[group] = {
                'records': int(rows['local_id'].nunique()),
                'by_world': {
                    int(world): {
                        tier or 'none': int(
                            (
                                (rows['world'] == world)
                                & (
                                    rows['tier'].isna()
                                    if tier is None
                                    else rows['tier'] == tier
                                )
                            ).sum()
                        )
                        for tier in tiers
                    }
                    for world in worlds
                },
            }

        # Each building once per world, however many records reached it, where the
        # world's output holds it.
        excluded_in = set(zip(exclusions['asset_id'], exclusions['world']))
        buildings = records.drop_duplicates(['asset_id', 'world'])
        buildings = buildings[
            pd.Series(
                [
                    (asset_id, world) not in excluded_in
                    for asset_id, world in zip(
                        buildings['asset_id'], buildings['world']
                    )
                ],
                index=buildings.index,
                dtype=bool,
            )
        ]
        units = {
            int(world): {
                tier: float(
                    pd.to_numeric(
                        buildings.loc[
                            (buildings['world'] == world)
                            & (buildings['tier'] == tier),
                            'units',
                        ]
                    ).sum()
                )
                for tier in (LOCAL_TIER_HOUSING, LOCAL_TIER_LODGING)
            }
            for world in worlds
        }

        heights = counted[['local_id', 'asset_id']].merge(
            local['heights'], on='asset_id'
        )
        values = local['values'][
            local['values']['local_id'].isin(counted['local_id'])
        ]
        by_feature = {}
        for feature, rows in values.groupby('feature', sort=True):
            gone = rows['local_id'].isin(dropped['local_id'])
            aside = rows['set_aside'].isin([True])
            withheld = rows['withheld'].isin([True])
            by_feature[feature] = {
                'given': len(rows),
                'kept': int((~(gone | aside | withheld)).sum()),
                'dropped': int(gone.sum()),
                'set_aside': int(aside.sum()),
                'withheld': int(withheld.sum()),
                'nsi_equal': int((rows['nsi'] == LOCAL_NSI_EQUAL).sum()),
                'nsi_differs': int((rows['nsi'] == LOCAL_NSI_DIFFERS).sum()),
            }

        points = local['nsi']
        placement = points['placement']
        compatible = placement == LOCAL_PLACEMENT_COMPATIBLE
        nsi = {
            name: {
                'points': int(mask.sum()),
                'units': float(pd.to_numeric(points.loc[mask, 'units']).sum()),
            }
            for name, mask in (
                ('compatible', compatible),
                ('compatible_local', compatible & points['local'].isin([True])),
                ('masked', placement == LOCAL_PLACEMENT_MASKED),
                ('unlinked', placement == LOCAL_PLACEMENT_UNLINKED),
            )
        }
        footprints = local['footprints']
        return {
            'sources': [dict(source) for source in local['sources']],
            'footprints': {
                'kept': footprints['kept'],
                'removed': {key: footprints[key] for key in LOCAL_REMOVED_BY},
                'remainders': footprints['remainders'],
            }
            if footprints
            else {},
            'nsi': nsi,
            'records': len(counted),
            'match': dict(sorted(Counter(counted['match']).items())),
            'rekeyed': int(counted['rekeyed'].sum()),
            'claims': int(counted['claim'].sum()),
            'masked_nsi': int(counted['masked_nsi'].sum()),
            'states_no_use': int((~counted['states_use']).sum()),
            'excluded': {'every': every, 'some': some, 'by_stage': by_stage},
            'by_group': by_group,
            'units': units,
            'heights': {
                'given': int(heights['local_id'].nunique()),
                'stories': int(
                    heights.loc[heights['stories'].notna(), 'local_id'].nunique()
                ),
                'written': int(
                    heights.loc[
                        heights['written'].isin([True]), 'local_id'
                    ].nunique()
                ),
                'replaced_nsi': int(
                    heights.loc[
                        heights['replaced'] == LOCAL_REPLACED_NSI, 'local_id'
                    ].nunique()
                ),
            },
            'values': by_feature,
        }

    def _summarize_unit_maximum(
        self, selected: list[int] | None, *, keep_outside: bool
    ) -> dict[str, object]:
        """
        Count what the least gross area of a housing unit cut and left unplaced.

        Args:
            selected (list[int] or None):
                The worlds the summary reads, or ``None`` where they are not known;
                the worlds the frames name are read then.
            keep_outside (bool):
                Whether to count the cuts of the assets outside the boundary of
                :meth:`set_boundary` too.

        Returns:
            dict[str, object]:
                The counts the section "The summary" of the README beside this
                module lists under ``unit_maximum``.
        """
        held = self._unit_maximum
        nsi_cut, local_cut = (
            self._select_inside(held[name], keep_outside=keep_outside)
            for name in ('nsi_cut', 'local_cut')
        )
        over = held['over_capacity']
        worlds = selected
        if worlds is None:
            worlds = sorted(
                {
                    int(world)
                    for frame in (nsi_cut, local_cut, over)
                    for world in frame['world'].dropna()
                }
            )
        nsi_by_world, local_by_world, over_by_world = {}, {}, {}
        for world in worlds:
            cut = _select_world_rows(nsi_cut, world)
            res1 = (cut['class_after'] == 'RES1') & (cut['class_before'] != 'RES1')
            nsi_by_world[world] = {
                'buildings': int(cut['asset_id'].nunique()),
                'units_removed': float(
                    (
                        pd.to_numeric(cut['units_before'])
                        - pd.to_numeric(cut['units_after'])
                    ).sum()
                ),
                'res1': int(cut.loc[res1, 'asset_id'].nunique()),
            }
            local = _select_world_rows(local_cut, world)
            counts = local[local['feature'] == UNITS_KEY]
            classes = local[local['feature'] == OCCUPANCY_KEY]
            local_by_world[world] = {
                UNITS_KEY: {
                    'records': int(counts['local_id'].nunique()),
                    'units_removed': float(
                        (
                            pd.to_numeric(counts['before'])
                            - pd.to_numeric(counts['after'])
                        ).sum()
                    ),
                },
                OCCUPANCY_KEY: {
                    'records': int(classes['local_id'].nunique()),
                    'units_held': float(
                        pd.to_numeric(
                            classes.drop_duplicates('asset_id')['units']
                        ).sum()
                    ),
                },
            }
            gaps = _select_world_rows(over, world)
            by_block_group = (
                pd.to_numeric(gaps['units']).groupby(gaps['block_group']).sum()
            )
            by_block_group = by_block_group[by_block_group > 0]
            over_by_world[world] = {
                'units': float(by_block_group.sum()),
                'block_groups': len(by_block_group),
                'by_block_group': {
                    block_group: float(units)
                    for block_group, units in by_block_group.items()
                },
            }
        return {
            'min_unit_area_sqft': held['min_unit_area_sqft'],
            'nsi_cut': nsi_by_world,
            'local_cut': local_by_world,
            'no_room': {
                'points': len(held['no_room']),
                'units': float(pd.to_numeric(held['no_room']['units']).sum()),
            },
            'over_capacity': over_by_world,
        }

    def _unit_maximum_notice(self, selected: list[int] | None) -> list[str]:
        """
        Write the notice of what the least gross area of a housing unit cut.

        Args:
            selected (list[int] or None):
                The worlds the summary reads, or ``None`` where they are not known.

        Returns:
            list[str]:
                The notice, with the counts of the whole area compiled, or no notice
                before :meth:`set_unit_maximum` or where every count is 0.
        """
        if self._unit_maximum is None:
            return []
        counts = self._summarize_unit_maximum(selected, keep_outside=True)
        nsi, local, over = (
            counts[key] for key in ('nsi_cut', 'local_cut', 'over_capacity')
        )
        worlds = list(nsi)
        no_room = counts['no_room']
        sentences = []
        # Each sentence with its counts, one value per world read, and whether the
        # counts are kept per world. A sentence takes each count with the plural
        # suffix it needs.
        for write, values, by_world in (
            (
                lambda b, u, r: (
                    f'{b[0]} building{b[1]} lost {u[0]} NSI housing unit{u[1]} to '
                    f'the cut, and {r[0]} of them became RES1'
                ),
                [
                    [nsi[world][key] for world in worlds]
                    for key in ('buildings', 'units_removed', 'res1')
                ],
                True,
            ),
            (
                lambda n, u, c: (
                    f'{n[0]} local unit count{n[1]} lost {u[0]} housing unit{u[1]} '
                    f'to the cut, and {c[0]} local occupancy '
                    f'class{"es" if c[1] else ""} '
                    f'{"were" if c[1] else "was"} lowered'
                ),
                [
                    [local[world][feature][key] for world in worlds]
                    for feature, key in (
                        (UNITS_KEY, 'records'),
                        (UNITS_KEY, 'units_removed'),
                        (OCCUPANCY_KEY, 'records'),
                    )
                ],
                True,
            ),
            (
                lambda p, u: (
                    f'{p[0]} NSI point{p[1]} with {u[0]} housing unit{u[1]} '
                    f'{"stay" if p[1] else "stays"} unlinked for lack of room'
                ),
                [[no_room['points']], [no_room['units']]],
                False,
            ),
            (
                lambda u, g: (
                    f'{u[0]} housing unit{u[1]} in {g[0]} block group{g[1]} found '
                    'no building with room for them'
                ),
                [
                    [over[world][key] for world in worlds]
                    for key in ('units', 'block_groups')
                ],
                True,
            ),
        ):
            if not any(any(counted) for counted in values):
                continue
            clause = ''
            if by_world and any(min(v) != max(v) for v in values):
                clause = f' (the range over the {len(worlds)} selected worlds)'
            elif by_world and len(worlds) == 1:
                clause = f' (world {worlds[0]})'
            spans = [
                (
                    f'{min(v):g}'
                    if min(v) == max(v)
                    else f'{min(v):g} to {max(v):g}',
                    '' if min(v) == max(v) == 1 else 's',
                )
                for v in values
            ]
            sentences.append(write(*spans) + clause + '.')
        if not sentences:
            return []
        limit = counts['min_unit_area_sqft']
        unlinked = ' or left unlinked' if no_room['points'] else ''
        return [
            ' '.join(
                [
                    "Unit counts above what a building's gross area holds at "
                    f'{limit:g} square feet per housing unit are cut.',
                    *sentences,
                    f'Units cut{unlinked} return to the census counts that the unit '
                    'budget places, only as far as the census count of their size '
                    'bin goes and only where a building has room. The summary '
                    'counts the cuts by world, and the units no building could hold '
                    'by world and block group.',
                ]
            )
        ]

    def _select_inside(
        self, frame: pd.DataFrame, *, keep_outside: bool
    ) -> pd.DataFrame:
        """
        Keep the rows of the assets inside the boundary of :meth:`set_boundary`.

        Args:
            frame (pd.DataFrame):
                Action or exclusion rows, with an ``asset_id`` column.
            keep_outside (bool):
                Whether to keep the rows of the assets outside the boundary too.

        Returns:
            pd.DataFrame:
                ``frame`` itself without a boundary or with ``keep_outside``, and
                otherwise its rows of the assets inside.
        """
        if self._inside is None or keep_outside:
            return frame
        return frame[frame['asset_id'].isin(self._inside)]

    def _checked_world(self, world: int) -> int:
        """
        Check a world number against the run's worlds.

        Args:
            world (int):
                A world index to check.

        Returns:
            int:
                The world number as a Python integer.

        Raises:
            TypeError:
                If ``world`` is a bool or not an integer.
            ValueError:
                If ``world`` is negative, or not below the count given to
                :meth:`set_world_count`.
        """
        if isinstance(world, bool) or not hasattr(world, '__index__'):
            msg = f'A world number must be an integer, not {world!r}.'
            raise TypeError(msg)
        world = operator.index(world)
        if self._computed is not None and not 0 <= world < self._computed:
            raise ValueError(
                f'World {world} is outside the {self._computed} worlds of the '
                f'run, 0 to {self._computed - 1}.'
            )
        if world < 0:
            raise ValueError(f'A world number cannot be negative, got {world}.')
        return world

    def _selected_worlds(self, worlds: Iterable[int] | None) -> list[int] | None:
        """
        Resolve a selection of worlds against the run's worlds.

        Args:
            worlds (Iterable[int] or None):
                The caller's selection, or ``None``.

        Returns:
            list[int] or None:
                The distinct selected worlds in ascending order. Without a selection,
                every computed world, or ``None`` when :meth:`set_world_count` has
                not been called.

        Raises:
            TypeError:
                If a selected world is not an integer.
            ValueError:
                If a selected world is outside the run's worlds.
        """
        if worlds is not None:
            return sorted({self._checked_world(world) for world in worlds})
        if self._computed is None:
            return None
        return list(range(self._computed))

    def __repr__(self) -> str:
        """
        Summarize the report.

        Returns:
            str:
                The seed, the number of recorded actions, and the number of distinct
                excluded assets.
        """
        return (
            f'<CompilationReport seed={self.seed}: '
            f'{len(self._rows)} actions, '
            f'{len({row[0] for row in self._exclusion_rows})} assets excluded>'
        )
