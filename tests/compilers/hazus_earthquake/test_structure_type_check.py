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

"""Tests of the check that a draw leaves a local building type a structure type."""

from __future__ import annotations

from unittest import mock

import pytest

from brails.compilers.hazus_earthquake import hazus_eq_inventory_compiler as hc
from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilationResult,
    HazusEQInventoryCompiler,
)
from brails.constants import (
    BUILDING_TYPE_KEY,
    DESIGN_LEVEL_KEY,
    OCCUPANCY_KEY,
    STORIES_KEY,
    STRUCTURE_TYPE_KEY,
    YEAR_BUILT_KEY,
)
from brails.inferers.hazus_inferer_earthquake.hazus_eq_design_level_inferer import (
    HazusEQDesignLevelInferer,
)
from brails.inferers.hazus_inferer_earthquake.hazus_eq_structure_type_inferer import (
    HazusEQStructureTypeInferer,
)
from tests.compilers.hazus_earthquake.compiler_fixtures import (
    LOCAL,
    METRIC_CRS,
    SEED,
    build_inputs,
    local_records,
)

pytestmark = pytest.mark.usefixtures('no_network')

N_WORLDS = 3
# u04 draws its story count; MH on IND1 has a structure type at one to three stories
# only.
MH_ON_INDUSTRY = {OCCUPANCY_KEY: 'IND1', BUILDING_TYPE_KEY: 'MH'}


def compile_records(records: dict[str, dict], *, checked: bool) -> CompilationResult:
    """
    Compile the test area with the given local records.

    Args:
        records (dict[str, dict]):
            The features of each local record, by footprint id.
        checked (bool):
            Whether the draws keep the structure type check, which the test
            otherwise replaces with one that accepts every draw.

    Returns:
        CompilationResult:
            The compilation's result.
    """
    inputs = build_inputs()._replace(local=local_records(records))
    compiler = HazusEQInventoryCompiler(
        seismic_zone='4', seed=SEED, n_worlds=N_WORLDS, projected_crs=METRIC_CRS
    )
    if checked:
        return compiler.compile(inputs)
    with mock.patch.object(
        hc,
        '_make_structure_type_check',
        return_value=lambda asset_id, features: True,  # noqa: ARG005
    ):
        return compiler.compile(inputs)


def stories_of(result: CompilationResult, asset_id: str) -> list:
    """
    Return a building's story count in each world.

    Args:
        result (CompilationResult):
            The compilation to read.
        asset_id (str):
            The building's asset id.

    Returns:
        list:
            The story count of each world, in world order.
    """
    return [
        result.inventory.get_world_realization(world)
        .inventory[asset_id]
        .features.get(STORIES_KEY)
        for world in range(N_WORLDS)
    ]


def test_check_asks_the_inferer() -> None:
    """The check refuses only what the inferer says yields no structure type."""
    check = hc._make_structure_type_check(
        HazusEQStructureTypeInferer('California', complete_tables=True),
        HazusEQDesignLevelInferer('5.1', 'California', '4'),
        {'a': 'W', 'b': 'MH', 'm': 'M'},
    )
    assert check('a', {OCCUPANCY_KEY: 'COM1', STORIES_KEY: 1})
    assert not check('a', {OCCUPANCY_KEY: 'COM1', STORIES_KEY: 9})
    assert not check('a', {OCCUPANCY_KEY: 'RES2', STORIES_KEY: 1})
    assert check('b', {OCCUPANCY_KEY: 'IND1', STORIES_KEY: 2})
    assert not check('b', {OCCUPANCY_KEY: 'IND1', STORIES_KEY: 4})
    # Accepted: no local building type, a given structure type, no story count, or
    # a value the tables cannot read.
    assert check('c', {OCCUPANCY_KEY: 'COM1', STORIES_KEY: 9})
    assert check(
        'a', {OCCUPANCY_KEY: 'COM1', STORIES_KEY: 9, STRUCTURE_TYPE_KEY: 'W1'}
    )
    assert check('a', {OCCUPANCY_KEY: 'COM1'})
    assert check('a', {OCCUPANCY_KEY: 'XYZ1', STORIES_KEY: 9})
    # Masonry of 1945 on COM8 at 5 stories has no structure type at Moderate-Code,
    # the design level of that year, and some at Pre-Code or without a year.
    masonry = {OCCUPANCY_KEY: 'COM8', STORIES_KEY: 5}
    assert not check('m', {**masonry, YEAR_BUILT_KEY: 1945})
    assert check(
        'm', {**masonry, YEAR_BUILT_KEY: 1945, DESIGN_LEVEL_KEY: 'Pre-Code'}
    )
    assert check('m', masonry)


def test_check_reads_a_held_design_level_without_a_year() -> None:
    """Without a year, the check asks at the design level the building holds."""
    inferer = HazusEQStructureTypeInferer('California', complete_tables=True)
    with mock.patch.object(
        inferer, 'yields_structure_type', wraps=inferer.yields_structure_type
    ) as yields:
        check = hc._make_structure_type_check(
            inferer, HazusEQDesignLevelInferer('5.1', 'California', '4'), {'m': 'M'}
        )
        check(
            'm',
            {
                OCCUPANCY_KEY: 'COM8',
                STORIES_KEY: 5,
                DESIGN_LEVEL_KEY: 'Moderate-Code',
            },
        )
    assert yields.call_args.kwargs['year_built'] is None
    assert yields.call_args.kwargs['design_level'] == 'Moderate-Code'


def test_early_draw_refuses_a_count_without_a_structure_type() -> None:
    """A story count drawn for a local MH on IND1 without a structure type is refused."""
    records = {**LOCAL, 'u04': MH_ON_INDUSTRY}
    unchecked = stories_of(compile_records(records, checked=False), 'u04')
    checked = stories_of(compile_records(records, checked=True), 'u04')
    assert max(unchecked) > 3
    assert set(checked) <= {1, 2, 3}


def test_s4_1_and_s4_3_take_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The s4.1 copy and the s4.3 re-draw are refused where the check refuses."""
    redraw = mock.Mock(wraps=hc.PairRedraw)
    monkeypatch.setattr(hc, 'PairRedraw', redraw)
    real = hc.ObservedDonorImputer.impute_stage
    with mock.patch.object(
        hc.ObservedDonorImputer, 'impute_stage', autospec=True, side_effect=real
    ) as impute:
        compile_records({**LOCAL, 'u04': MH_ON_INDUSTRY}, checked=True)
    # The last call of the imputer is s4.1's.
    validate = impute.call_args.kwargs['validate']
    for check in (
        lambda features: validate('u04', 0, features),
        lambda features: redraw.call_args.kwargs['check']('u04', features),
    ):
        assert check({OCCUPANCY_KEY: 'IND1', STORIES_KEY: 2})
        assert not check({OCCUPANCY_KEY: 'IND1', STORIES_KEY: 4})


def test_without_a_local_building_type_unchanged() -> None:
    """Without a local building type, the check compiles as one that accepts all."""
    records = {
        asset_id: {k: v for k, v in features.items() if k != BUILDING_TYPE_KEY}
        for asset_id, features in LOCAL.items()
    }
    results = [
        compile_records(records, checked=checked) for checked in (False, True)
    ]
    for world in range(N_WORLDS):
        held = [
            {
                asset_id: asset.features
                for asset_id, asset in result.inventory.get_world_realization(
                    world
                ).inventory.items()
            }
            for result in results
        ]
        assert held[0] == held[1]
    for frame in ('records', 'exclusions'):
        rows = [getattr(result.report, frame).astype(str) for result in results]
        assert rows[0].equals(rows[1])
