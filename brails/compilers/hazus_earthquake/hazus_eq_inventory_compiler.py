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
Compile a Hazus earthquake building inventory over several possible worlds.

The section "Hazus earthquake inventory compiler" of the README beside this module
describes the run.

.. autosummary::

      HazusEQInventoryCompiler
      CompilerInputs
      CompilationResult
"""

from __future__ import annotations

import inspect
import json
import math
import numbers
import operator
import os
import re
import secrets
import time
import warnings
from collections import Counter
from collections.abc import Mapping
from copy import copy, deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping

from brails.aggregators.points_to_polygons.nsi_footprint_join import (
    REASON_NO_ROOM,
    STATUS_CUT,
    UNITS_STATUS_KEY,
    NSIFootprintJoin,
)
from brails.aggregators.stacked_footprints.stacked_footprints import (
    COPY_IOU,
    RULE_COPY,
    RULE_STACKED,
    StackedFootprintMerge,
)
from brails.compilers.compilation_report import (
    CONFLICT_CATEGORY,
    FAILS_SCHEMA_CATEGORY,
    LOCAL_HEIGHT_COLUMNS,
    LOCAL_NSI_COLUMNS,
    LOCAL_NSI_DIFFERS,
    LOCAL_NSI_EQUAL,
    LOCAL_PLACEMENT_COMPATIBLE,
    LOCAL_PLACEMENT_MASKED,
    LOCAL_PLACEMENT_UNLINKED,
    LOCAL_RECORD_COLUMNS,
    LOCAL_REMOVED_BY,
    LOCAL_TIER_HOUSING,
    LOCAL_TIER_LODGING,
    LOCAL_TIER_NONRESIDENTIAL,
    LOCAL_VALUE_COLUMNS,
    MISSING_INPUT_CATEGORY,
    NO_PLAUSIBLE_VALUE_CATEGORY,
    STORY_COUNT_RES1_COLUMNS,
    UNDETERMINED_CATEGORY,
    UNIT_MAXIMUM_LOCAL_CUT_COLUMNS,
    UNIT_MAXIMUM_NO_ROOM_COLUMNS,
    UNIT_MAXIMUM_NSI_CUT_COLUMNS,
    UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS,
    UNSUPPORTED_CATEGORY,
    CompilationReport,
)
from brails.compilers.hazus_earthquake.pair_redraw import PairRedraw
from brails.compilers.hazus_earthquake.resolution_loop import (
    STAGE_DESIGN_LEVEL,
    STAGE_RESOLUTION,
    STAGE_STRUCTURE_TYPE,
    ComposedScreen,
    ResolutionLoop,
)
from brails.compilers.source_composition import (
    _build_inventory,
    _select_assets,
    compose_source_parts,
)
from brails.constants import (
    AREA_FROM_PARTS,
    AREA_FROM_STORIES,
    BLOCK_GROUP_KEY,
    BUILDING_TYPE_KEY,
    DEFAULT_MIN_AREA_SQFT,
    DEFAULT_TIGER_VINTAGE,
    DEFAULT_UNITS,
    DESIGN_LEVEL_KEY,
    EXCLUDED_KEY,
    FOOTPRINT_DATASETS_KEY,
    FOOTPRINT_EDIT_KEY,
    FOOTPRINT_PROVIDER_KEY,
    FOOTPRINT_RELEASE_KEY,
    GEOGRAPHIC_CRS,
    GEOID_LENGTH,
    GROSS_AREA_KEY,
    HEIGHT_CLASS_KEY,
    IMPUTATION_DONOR_KEY,
    LOCAL_ASSET_ID_KEY,
    LOCAL_GROSS_AREA_KEY,
    LOCAL_HEIGHT_KEY,
    LOCAL_HEIGHT_SOURCE_KEY,
    NSI_GROSS_AREA_KEY,
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    PLAN_AREA_KEY,
    REPLACEMENT_COST_KEY,
    SOURCE_STRING_KEY,
    STORIES_FROM_HEIGHT_KEY,
    STORIES_KEY,
    STRUCTURE_TYPE_KEY,
    TRACT_GEOID_LENGTH,
    UNITS_IS_MINIMUM_KEY,
    UNITS_KEY,
    YEAR_BUILT_KEY,
)
from brails.imputers.observed_donor_imputer.donor_records import (
    LOG_COLUMNS,
    OUTCOME_NO_AREA,
    OUTCOME_NO_DONOR,
)
from brails.imputers.observed_donor_imputer.observed_donor_imputer import (
    DEFAULT_DONOR_CAP_M,
    ObservedDonorImputer,
    imputation_donors_from_log,
)
from brails.imputers.replacement_cost.replacement_cost_imputer import (
    OUTCOME_NO_CLASS,
    OUTCOME_VALUE_CODES,
    ReplacementCostImputer,
    footprint_gross_area,
)
from brails.imputers.residential_neighbor_year_sampler.residential_neighbor_year_sampler import (
    ResidentialNeighborYearSampler,
)
from brails.inferers.acs_unit_budget.acs_unit_budget import (
    BIN_CLASSES,
    DEFAULT_MH_PARK_RADIUS_M,
    GAP_BIN_WITHOUT_BUILDING,
    GAP_CANDIDATE_SHORTFALL,
    GAP_MOBILE_HOME_SHORTFALL,
    GAP_UNITS_BEYOND_CENSUS,
    GAP_UNITS_CLIPPED,
    GAP_UNITS_OVER_CAPACITY,
    GEOID_COLUMN,
    MOBILE_HOME_CLASS,
    OUTCOME_CLAIM,
    ACSUnitBudget,
    UnitBudgetResult,
    UnitClaim,
)
from brails.inferers.acs_year_built_sampler.acs_year_built_sampler import (
    B25034_BINS,
    B25127_CELLS,
    ACSYearBuiltSampler,
)
from brails.inferers.hazus_inferer_earthquake.hazus_eq_design_level_inferer import (
    GENERIC_DESIGN_LEVELS,
    HazusEQDesignLevelInferer,
    apply_w1_carveout,
)
from brails.inferers.hazus_inferer_earthquake.hazus_eq_height_class_inferer import (
    HazusEQHeightClassInferer,
)
from brails.inferers.hazus_inferer_earthquake.hazus_eq_structure_type_inferer import (
    HazusEQStructureTypeInferer,
)
from brails.inferers.hazus_inferer_earthquake.hazus_rulesets import (
    get_hazus_base_replacement_cost,
    get_hazus_general_type_membership,
    get_hazus_height_classes_by_type,
)
from brails.inferers.hazus_inferer_earthquake.hazus_table_completion import (
    is_implausible,
)
from brails.inferers.inference_diagnosis import (
    DIAGNOSIS_INFEASIBLE,
    DIAGNOSIS_INVALID,
    DIAGNOSIS_NO_DONOR,
    DIAGNOSIS_OK,
    DIAGNOSIS_UNSUPPORTED,
)
from brails.inferers.stories_from_height_inferer.stories_from_height_inferer import (
    StoriesFromHeightInferer,
    parse_sources,
)
from brails.scrapers.mobile_home_park_scraper.mobile_home_park_scraper import (
    MobileHomeParkScraper,
)
from brails.scrapers.nsi_parser.nsi_parser import NSI_Parser
from brails.scrapers.overture_maps_scraper.overture_maps_footprint_scraper import (
    OvertureMapsFootprintScraper,
)
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    HEIGHT_KEY,
    NUM_FLOORS_KEY,
    OVERTURE_ID_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
)
from brails.scrapers.us_census_scrapers.acs_table_scraper import (
    DEFAULT_ACS_VINTAGE,
    ACSTableScraper,
)
from brails.scrapers.us_census_scrapers.census_tract_scraper import (
    LEVEL_BLOCK_GROUP,
    LEVEL_TRACT,
    CensusTractScraper,
)
from brails.scrapers.us_census_scrapers.tiger_files import read_tiger_file
from brails.scrapers.us_census_scrapers.tiger_line_scraper import (
    STATE_NAME_COLUMN,
    TIGERLineScraper,
)
from brails.types.asset_inventory import (
    DEFAULT_VECTOR_FEATURES,
    HAZUS_EQ_SOURCE_FEATURES,
    SOURCE_CODES,
    SOURCE_LABELS,
    Asset,
    AssetInventory,
    is_missing_value,
    read_source_string,
)
from brails.types.census_boundary import STATES, CensusBoundary
from brails.types.geometry_region import GeometryRegion
from brails.utils.asset_id import (
    LATITUDE_RANGE,
    LONGITUDE_RANGE,
    assign_asset_ids,
    assign_free_ranked_id,
)
from brails.utils.region_filter import (
    filter_to_region,
    find_inside,
    read_boundary,
    reference_point,
    resolve_region,
)
from brails.utils.stage_freeze import StageFreeze
from brails.utils.unit_converter import UNIT_TO_METER
from brails.utils.unit_count_rules import (
    HOUSING_CLASSES,
    HOUSING_GROUP,
    LODGING_CLASSES,
    MIN_UNIT_AREA_SQFT,
    MULTI_FAMILY_CLASS,
    NONRESIDENTIAL_GROUP,
    OCCUPANCY_GROUPS,
    RES3_CLASSES,
    TIER_HOUSING,
    TIER_LODGING,
    TIER_NONRESIDENTIAL,
    UNIT_COUNT_CLASSES,
    WHOLE_UNIT_MIDPOINTS,
    compute_footprint_capacity,
    count_band,
    fit_to_capacity,
    gross_area,
    occupancy_tier,
    stated_number,
    unit_capacity,
    unit_contribution,
    unit_range,
)
from brails.utils.world_values import collapse_realizations
from brails.validators.schema_validator import SchemaValidator

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Hashable, Sequence

    from shapely.geometry.base import BaseGeometry

    from brails.aggregators.stacked_footprints.stacked_footprints import (
        StackedMergeResult,
    )
    from brails.types.region_boundary import RegionBoundary

# The number of possible worlds compiled by default.
DEFAULT_N_WORLDS = 10

# The source labels of a world's merge, highest precedence first.
PRECEDENCE = ('local', 'footprint', 'nsi', 'derived', 'imputed', 'drawn')

# The label of the footprints, the spine of every merge: a merged inventory holds the
# footprints' assets and geometries.
SPINE_LABEL = 'footprint'

# The features the compiler writes for values of its own, which a local inventory may
# not hold: its precedence would put them in place of the compiler's.
RESERVED_LOCAL_FEATURES = (
    BLOCK_GROUP_KEY,
    NSI_GROSS_AREA_KEY,
    SOURCE_STRING_KEY,
    LOCAL_GROSS_AREA_KEY,
    LOCAL_ASSET_ID_KEY,
    LOCAL_HEIGHT_KEY,
    LOCAL_HEIGHT_SOURCE_KEY,
)

# The share of a footprint's area above which the local polygons that cover it remove
# it. The README's section "s1.1_local_join" provides more details.
DEFAULT_LOCAL_OVERLAP_SHARE = 0.5

# The footprint provider of a local polygon for which neither its record nor the
# footprint whose features it takes names one.
LOCAL_PROVIDER = 'local'

# The FootprintEdit of a part of a footprint removed for its Overture id that no
# local polygon covers, which returns as a footprint of its own.
REMAINDER_EDIT = 'remainder_of_cut_outline'

# The properties a written building holds besides its id and its geometry, unless
# write is asked for more. Their choice is described in README.md.
DEFAULT_PROPERTIES = (
    OCCUPANCY_KEY,
    UNITS_KEY,
    STORIES_KEY,
    YEAR_BUILT_KEY,
    DESIGN_LEVEL_KEY,
    STRUCTURE_TYPE_KEY,
    HEIGHT_CLASS_KEY,
    REPLACEMENT_COST_KEY,
    BLOCK_GROUP_KEY,
    PLAN_AREA_KEY,
    GROSS_AREA_KEY,
    BUILDING_TYPE_KEY,
    SOURCE_STRING_KEY,
)

# The features whose local values the report's section local counts: the default
# properties but the two the compiler writes for itself.
LOCAL_REPORT_FEATURES = tuple(
    key
    for key in DEFAULT_PROPERTIES
    if key not in (BLOCK_GROUP_KEY, SOURCE_STRING_KEY)
)

# The value of write's extra_properties that writes every feature the compiled
# inventory holds.
ALL_PROPERTIES = 'all'

# The property the integer-id form of the file numbers its features within.
_TYPE_KEY = 'type'

# The provenance features of a local polygon, which its record gives over its
# footprint's; the height features a record's own height replaces; and the names
# under which a record's height and the source of that height are kept.
_LOCAL_PROVENANCE = (
    FOOTPRINT_PROVIDER_KEY,
    OVERTURE_ID_KEY,
    FOOTPRINT_RELEASE_KEY,
    FOOTPRINT_DATASETS_KEY,
    FOOTPRINT_EDIT_KEY,
    SOURCES_KEY,
    _TYPE_KEY,
)
_HEIGHT_FEATURES = (HEIGHT_KEY, NUM_FLOORS_KEY, 'min_height', SOURCES_KEY)
_LOCAL_HEIGHT_NAMES = {
    HEIGHT_KEY: LOCAL_HEIGHT_KEY,
    'height_source': LOCAL_HEIGHT_SOURCE_KEY,
}

# The reason of the report rows of an NSI story count that a local height replaces.
_LOCAL_HEIGHT_REASON = 'the local height gives the story count'

# The columns of the log unit_cut, one row per cut of a building's unit count or
# occupancy class to its capacity. The world is missing for a cut that holds in every
# world.
_UNIT_CUT_COLUMNS = (
    'asset_id',
    'world',
    'stage',
    'origin',  # 'nsi' or 'local'
    'class_before',
    'units_before',
    'capacity',
    'class_after',
    'units_after',
    'written',
)

_LOCAL_RECORDS_COLUMNS = (
    'local_id',
    'asset_id',
    'joined_asset_id',
    'reading',
    'footprint_id',
    'matched_by',
    'rekeyed',
)

# The features of a local record that state its use, which the stacked merge folds by
# the tier of that use, and the columns of the log stacked_local_fold.
_USE_FEATURES = (OCCUPANCY_KEY, OCCUPANCY_GROUP_KEY, UNITS_KEY, UNITS_IS_MINIMUM_KEY)
_FOLD_COLUMNS = (
    'action',
    'asset_id',
    'input_asset_id',
    'local_id',
    'feature',
    'value',
    'kept',
)

# The log naming each default property a compiled building lacks where it applies, as
# (asset id, world, property); write refuses a file it names.
MISSING_DEFAULTS_LOG = 'missing_defaults'

# Every log a run can hold, in the order of the labels of the steps that write them;
# the README, describing each of the eight not in every run, states when it is held.
# write without detailed removes a file at the stem under any of these names.
LOG_NAMES = (
    'local_records',
    'local_overlaps',
    'stacked_parts',
    'stacked_asset_ids',
    'stacked_floors',
    'stacked_local_fold',
    'footprint_ties',
    'story_count_corrections',
    'join_links',
    'join_unlinked',
    'join_branch_counts',
    'join_masked',
    'unit_cut',
    'stories',
    'story_draw',
    'local_heights',
    'budget',
    'budget_diagnostic',
    'budget_gaps',
    'budget_nonresidential',
    'imputer',
    'year_fit',
    'pair_redraw',
    'resolution',
    'neighbor_year',
    'nonresidential_resolution',
    'schema_check',
    'gross_area',
    'value',
    MISSING_DEFAULTS_LOG,
)

# The frozen stages, in the order they are frozen.
STAGE_S1_2_FOOTPRINTS = 's1.2_footprints'
STAGE_S1_2_LOCAL = 's1.2_local'
STAGE_S2_2_NSI_JOIN = 's2.2_nsi_join'
STAGE_S2_2_DERIVED = 's2.2_derived'
STAGE_S2_2_COUNT_CLASS = 's2.2_count_class'
STAGE_S2_2_GROUP_CLASS = 's2.2_group_class'
STAGE_S2_2_WITHHELD = 's2.2_withheld'
STAGE_S2_2_UNIT_CUT = 's2.2_unit_cut'
STAGE_S2_2_WITHHELD_JOIN = 's2.2_withheld_join'
STAGE_S2_3_RANK_STORY_COUNTS = 's2.3_rank_story_counts'
STAGE_S2_3_WITHHELD = 's2.3_withheld'
STAGE_S3_2_UNIT_CUT = 's3.2_unit_cut'
STAGE_S3_2_UNIT_WITHHELD = 's3.2_unit_withheld'
STAGE_S3_2_UNIT_WITHHELD_JOIN = 's3.2_unit_withheld_join'
STAGE_S3_3_UNIT_BUDGET = 's3.3_unit_budget'
STAGE_S3_1_STORY_DRAW = 's3.1_story_draw'
STAGE_S3_3_WITHHELD = 's3.3_withheld'
STAGE_S3_3_WITHHELD_JOIN = 's3.3_withheld_join'
STAGE_S4_1_IMPUTATION = 's4.1_imputation'
STAGE_S4_1_WITHHELD = 's4.1_withheld'
STAGE_S4_1_VIEW = 's4.1_view'
STAGE_S4_1_DONORS = 's4.1_donors'
STAGE_S4_2_RESIDENTIAL_YEAR = 's4.2_residential_year'
STAGE_S4_3_WITHHELD = 's4.3_withheld'
STAGE_S4_3_PAIR_REDRAW = 's4.3_pair_redraw'
STAGE_S4_3_DERIVED = 's4.3_derived'
STAGE_S5_1_STRUCTURE = 's5.1_structure'
STAGE_S5_1_DERIVED = 's5.1_derived'
STAGE_S5_1_VIEW = 's5.1_view'
STAGE_S5_2_NONRESIDENTIAL_YEAR = 's5.2_nonresidential_year'
STAGE_S5_3_NONRESIDENTIAL_STRUCTURE = 's5.3_nonresidential_structure'
STAGE_S5_3_DERIVED = 's5.3_derived'
STAGE_S6_2_WITHHELD_LOCAL = 's6.2_withheld_local'
STAGE_S6_2_WITHHELD_JOIN = 's6.2_withheld_join'
STAGE_S6_2_WITHHELD_FOOTPRINT = 's6.2_withheld_footprint'
STAGE_S6_3_WITHHELD = 's6.3_withheld'
STAGE_S6_4_WITHHELD = 's6.4_withheld'
STAGE_S6_4_WITHHELD_FOOTPRINT = 's6.4_withheld_footprint'
STAGE_S6_2_GROSS_AREA = 's6.2_gross_area'
STAGE_S6_3_REPLACEMENT_COST = 's6.3_replacement_cost'
STAGE_S6_4_BUILDING_TYPE = 's6.4_building_type'
STAGE_S7_1_OUTPUT = 's7.1_output'

# The stages the report records actions and exclusions under.
REPORT_STAGES = (
    's1.2_footprints',
    's2.2_nsi_join',
    's2.3_rank_story_counts',
    's3.2_unit_cut',
    's3.3_unit_budget',
    's4.1_imputation',
    's4.2_residential_year',
    's4.3_pair_redraw',
    's5.1_design_level',
    's5.1_resolution',
    's5.1_structure_type',
    's5.1_height_class',
    's5.1_carve_out',
    's5.2_nonresidential_year',
    's5.3_design_level',
    's5.3_resolution',
    's5.3_structure_type',
    's5.3_height_class',
    's5.3_carve_out',
    's6.1_schema_check',
    's6.3_replacement_cost',
    's6.4_building_type',
)

# The categories the run files an exclusion under. The section "Exclusion
# categories" of the compilers' README defines each.
EXCLUSION_CATEGORIES = (
    MISSING_INPUT_CATEGORY,
    UNSUPPORTED_CATEGORY,
    CONFLICT_CATEGORY,
    NO_PLAUSIBLE_VALUE_CATEGORY,
    UNDETERMINED_CATEGORY,
    FAILS_SCHEMA_CATEGORY,
)

# The Hazus input schema every compiled realization is checked against.
DLML_DATASET = 'seismic/building/portfolio/Hazus v5.1'

# The state and design level method whose table assumes Moderate-Code for a Pre-Code
# W1 building (Table C-10 of the Hazus 5.1 technical manual).
CARVE_OUT_STATE = 'California'
CARVE_OUT_METHOD = '5.1'

# The design level method a compiler applies by default.
DEFAULT_DESIGN_LEVEL_METHOD = '5.1'

# The census names of the territories that the Hazus region table names otherwise,
# with the table's names, under which the inferers receive them.
_HAZUS_STATE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        'Commonwealth of the Northern Mariana Islands': 'Northern Mariana Islands',
        'United States Virgin Islands': 'U.S. Virgin Islands',
    }
)

# The NSI join's distance cap in meters that a compiler applies by default.
DEFAULT_JOIN_CAP_M = 15.0

# The share of a boundary's area that a second state may not reach in
# CompilerInputs.from_place, measured against the TIGER/Line state polygons, which
# hold coastal and inland water.
STATE_AREA_SHARE = 0.01

# The most block groups the area of CompilerInputs.from_place may intersect unless
# the caller lifts the limit.
DEFAULT_MAX_BLOCK_GROUPS = 800

# The equal-area projection the state shares of a boundary are measured in.
_EQUAL_AREA_CRS = 'EPSG:6933'

# The exclusion category of each diagnosis by which a year sampler, the design level
# inferer or the height class inferer refuses an asset. An asset ACSYearBuiltSampler
# finds infeasible lies in a block group the census tables do not cover.
# ResidentialNeighborYearSampler gives no_donor to an asset that has no residential
# neighbor with a construction year, which is filed, as s6.3's building without a
# donor is, as having no plausible value.
_DIAGNOSIS_CATEGORY = {
    DIAGNOSIS_INVALID: MISSING_INPUT_CATEGORY,
    DIAGNOSIS_UNSUPPORTED: UNSUPPORTED_CATEGORY,
    DIAGNOSIS_INFEASIBLE: MISSING_INPUT_CATEGORY,
    DIAGNOSIS_NO_DONOR: NO_PLAUSIBLE_VALUE_CATEGORY,
}

# The feature of the stage of s6.3's values holding the source label of each value.
_VALUE_SOURCE_KEY = 'ReplacementCostSource'

# The occupancy class whose NSI story count is kept over the height count, and the
# largest NSI story count kept on it.
NSI_STORIES_CLASS = 'RES1'
NSI_STORIES_MAX = 4

# The reasons of the report rows of an NSI story count above NSI_STORIES_MAX.
_NSI_ABOVE_MAX_HEIGHT_REASON = (
    f"NSI's story count of a {NSI_STORIES_CLASS} is above {NSI_STORIES_MAX}, and "
    'the footprint height gives the story count'
)
_NSI_ABOVE_MAX_REASON = (
    f"NSI's story count of a {NSI_STORIES_CLASS} is above {NSI_STORIES_MAX}"
)

# Text that states a story count: digits, with an optional decimal part.
_PLAIN_DECIMAL = re.compile(r'[0-9]+(?:\.[0-9]+)?')

# The settings the compiler gives ObservedDonorImputer, which imputer_options
# override key by key. The README's "The imputer's settings" states their record.
DEFAULT_IMPUTER_OPTIONS: Mapping[str, object] = MappingProxyType(
    {'k': 10, 'location_scale_m': 500.0, 'area_weight': 2.0}
)

# The option names the compiler sets itself, which an options mapping may not hold,
# per configured class.
_RESERVED_OPTIONS = {
    # The budget and the pair re-draw need the imputer's default status.
    'imputer_options': ('seed', 'status_key', 'status_values', 'status_name'),
    # The compiler passes these itself; it sets warn_gaps since it reports the gaps,
    # threshold_sqft to 0 so that the budget drops no footprint, which leaves
    # drop_without_acs nothing to do, and min_unit_area_sqft from its own argument.
    'budget_options': (
        'b25024',
        'mh_park_points',
        'imputer',
        'seed',
        'threshold_sqft',
        'drop_without_acs',
        'warn_gaps',
        'min_unit_area_sqft',
    ),
    # The compiler reads the features under their default names.
    'sampler_options': (
        'b25034_block_groups',
        'b25034_tracts',
        'b25127_tracts',
        'seed',
        'world',
        'occupancy_key',
        'units_key',
        'block_group_key',
        'year_built_key',
    ),
}

# The ACS table and the level the compiler reads for each table of CompilerInputs
# given as None.
_ACS_TABLE_REQUESTS = {
    'b25024_block_groups': ('B25024', LEVEL_BLOCK_GROUP),
    'b25034_block_groups': ('B25034', LEVEL_BLOCK_GROUP),
    'b25034_tracts': ('B25034', LEVEL_TRACT),
    'b25127_tracts': ('B25127', LEVEL_TRACT),
}

# The estimates ACSYearBuiltSampler reads of each table it takes.
_SAMPLER_VARIABLES = {
    'b25034_block_groups': [row[3] for row in B25034_BINS],
    'b25034_tracts': [row[3] for row in B25034_BINS],
    'b25127_tracts': [name for _, _, pair in B25127_CELLS for name in pair],
}

# Position of each feature in the source string.
_CODE_POSITION = {
    feature: position for position, feature in enumerate(HAZUS_EQ_SOURCE_FEATURES)
}

# The sources of an observed occupancy class: the local inventory, NSI, and the
# classes the NSI join sets from a unit count band. An asset whose occupancy class
# comes from one of them has an observed occupancy class: it is not a target of the
# unit budget, and with a story count it is an observed donor. The second tuple holds
# the sources whose occupancy class the unit budget's mobile-home rule may relabel.
_OCCUPANCY_SOURCE_LABELS = ('local', 'nsi', 'derived')
_RELABELED_SOURCES = ('nsi', 'derived')

# The structure types for which Hazus defines no height class.
_WITHOUT_HEIGHT_CLASS = frozenset(
    structure_type
    for structure_type, classes in get_hazus_height_classes_by_type().items()
    if classes is None
)

# The general building type of each Hazus structure type, by the pairing the
# structure type inferer restricts its draw with.
_BUILDING_TYPE_OF_STRUCTURE_TYPE = {
    structure_type: building_type
    for building_type, structure_types in get_hazus_general_type_membership().items()
    for structure_type in structure_types
}


class CompilerInputs(NamedTuple):
    """
    The data of one study area.

    Attributes:
        footprints (AssetInventory):
            The building footprints, polygons in EPSG:4326 keyed by string asset ids,
            with one possible world. Each holds ``footprint_provider``, for an
            Overture footprint ``sources``, and ``type`` where the file is written
            with ``integer_ids``. The ids are taken as given, unless the compiler
            merges stacked footprints, which gives the merged footprints new
            geohash ids and, without a local inventory, every other footprint too.
            With ``local_polygons``, ``compile`` joins the local polygons with them
            first.
        nsi_points (AssetInventory):
            The NSI points keyed by ``fd_id``, under the SimCenter names, as
            :class:`~brails.scrapers.NSIFileReader` reads them with
            ``simcenter_format=True``.
        b25024_block_groups (pandas.DataFrame | None):
            Table B25024 per block group, as
            :class:`~brails.inferers.acs_unit_budget.acs_unit_budget.ACSUnitBudget`
            takes it. ``None``, the default, has the compiler read it from the Census
            Data API, which needs a Census API key.
        b25034_block_groups (pandas.DataFrame | None):
            Table B25034 per block group, as
            :class:`~brails.inferers.acs_year_built_sampler.acs_year_built_sampler.ACSYearBuiltSampler`
            takes it. ``None``, the default, has the compiler read it, as for
            ``b25024_block_groups``. The year sampler receives only the rows of the
            footprints' block groups, whether the table is given or read.
        b25034_tracts (pandas.DataFrame | None):
            Table B25034 per tract, in the same form. ``None``, the default, has the
            compiler read it, as for ``b25024_block_groups``. The year sampler
            receives only the rows of the footprints' tracts, whether the table is
            given or read.
        b25127_tracts (pandas.DataFrame | None):
            Table B25127 per tract, in the same form. ``None``, the default, has the
            compiler read it, as for ``b25024_block_groups``.
        mh_park_points (object | None):
            The mobile-home park points, in any form
            :class:`~brails.inferers.acs_unit_budget.acs_unit_budget.ACSUnitBudget`
            accepts for ``mh_park_points``, or an ``AssetInventory`` of points such
            as :class:`~brails.scrapers.MobileHomeParkScraper` returns. An empty
            array compiles without park points. ``None``, the default, has the
            compiler read the HIFLD points within the budget's ``mh_park_radius_m``
            of the footprints' bounding box, which needs network access.
        footprint_release (str | None):
            The Overture release the footprints come from, written to every Overture
            footprint as ``overture_<release>``. ``None`` writes no release.
        local (AssetInventory | None):
            Values known locally, with one possible world, read as
            ``local_polygons`` says. They take precedence over every other source,
            and no step replaces one of their values. They may hold no feature of
            :data:`RESERVED_LOCAL_FEATURES`, and the occupancy classes, occupancy
            groups, story counts, unit counts and ``NumberOfUnitsIsMinimum`` values
            they hold must pass the checks that the README's section "Local inputs"
            lists.
        study_area (str):
            A label of the study area for the report, such as a FIPS code.
        height_unit (str):
            The length unit of the footprints' heights, as the footprint scraper
            wrote them. Defaults to the length unit of
            :data:`brails.constants.DEFAULT_UNITS`.
        block_groups (geopandas.GeoDataFrame | None):
            One polygon per census block group, with a ``GEOID`` column, as a
            TIGER/Line file holds them. ``None``, the default, has the compiler read
            the block groups that intersect the footprints' bounding box from the
            TIGER/Line files of its ``block_group_vintage``, which needs network
            access. Every footprint must lie in a block group either way.
        boundary (shapely.geometry.Polygon | shapely.geometry.MultiPolygon | None):
            The place to compile, in EPSG:4326, holes kept. Give the footprints of
            the place and of an area around it. The result's inventory and the files
            :meth:`CompilationResult.write` saves hold the buildings inside the
            place. ``None``, the default, keeps every footprint.
        buffer_m (float | None):
            How far in meters the area around ``boundary`` reaches past it, which the
            report records and compares with the donor cap. Read only with
            ``boundary``.
        boundary_record (Mapping[str, object] | None):
            Where ``boundary`` comes from, such as the provider and the GEOID of a
            census place, which the report records. Read only with ``boundary``.
        state (str | None):
            The full name of the study area's state, as the census names it, which a
            compiler built without a state applies. ``None``, the default, leaves
            the state to the compiler.
        merge_stacked (bool):
            Whether a compiler built without ``merge_stacked`` merges the stacked
            footprints. Defaults to ``False``.
        notices (tuple[str, ...]):
            Notices about the inputs, which the report lists first, such as those
            :meth:`from_place` writes. Defaults to an empty tuple.
        local_polygons (bool):
            How ``local`` is read. ``False``, the default, keys its records by asset
            ids of ``footprints`` and does not read their geometry. ``True`` reads
            each record as a building with its own polygon, a Polygon or
            MultiPolygon in longitude and latitude, which ``compile`` joins with
            ``footprints``. :meth:`from_place` sets it when given ``local``.
        area (shapely.geometry.Polygon | shapely.geometry.MultiPolygon | None):
            The area compiled, in EPSG:4326, which :meth:`from_place` sets.
            :func:`~brails.utils.region_filter.filter_to_region` cuts a local
            inventory to it. ``compile`` does not read it.
        local_sources (tuple[Mapping[str, object], ...] | None):
            One mapping per local source :meth:`from_place` read, in the order
            given: ``source``, the path as given, ``inventory k of the list`` or
            ``the inventory``; ``kept``, the number of its records kept, those of
            the area compiled that lie in a block group; and ``outside``, the
            number of its records in the area read and outside the area compiled.
            ``compile`` records it among the report's settings.
    """

    footprints: AssetInventory
    nsi_points: AssetInventory
    b25024_block_groups: pd.DataFrame | None = None
    b25034_block_groups: pd.DataFrame | None = None
    b25034_tracts: pd.DataFrame | None = None
    b25127_tracts: pd.DataFrame | None = None
    mh_park_points: object = None
    footprint_release: str | None = None
    local: AssetInventory | None = None
    study_area: str = ''
    height_unit: str = DEFAULT_UNITS['length']
    block_groups: gpd.GeoDataFrame | None = None
    boundary: Polygon | MultiPolygon | None = None
    buffer_m: float | None = None
    boundary_record: Mapping[str, object] | None = None
    state: str | None = None
    merge_stacked: bool = False
    notices: tuple[str, ...] = ()
    local_polygons: bool = False
    area: Polygon | MultiPolygon | None = None
    local_sources: tuple[Mapping[str, object], ...] | None = None

    @classmethod
    def from_place(  # noqa: C901
        cls,
        place: str | RegionBoundary | Polygon | MultiPolygon,
        *,
        place_source: str = 'census',
        buffer_m: float = DEFAULT_DONOR_CAP_M,
        overture_options: Mapping[str, object] | None = None,
        block_group_vintage: int = DEFAULT_TIGER_VINTAGE,
        max_block_groups: int | None = DEFAULT_MAX_BLOCK_GROUPS,
        compiler: HazusEQInventoryCompiler | None = None,
        local: AssetInventory
        | str
        | os.PathLike[str]
        | Sequence[AssetInventory | str | os.PathLike[str]]
        | None = None,
        read_census: bool = False,
    ) -> CompilerInputs:
        """
        Gather the inputs of a compilation of a place from its name or boundary.

        The section "A compilation from a place" of the README beside this module
        states the steps. The area read is the place and the block groups with land
        that overlap it, widened by ``buffer_m``; its Overture footprints are read
        once. The area compiled is the place and the block groups that hold its
        buildings, widened by ``buffer_m``. The inputs hold the footprints and NSI
        points of the area compiled and the block groups of the area read, leave the
        census tables and the park points as ``None`` for the compiler to read unless
        ``read_census`` reads them, and ask it to merge stacked footprints. Given
        ``local``, they also hold the local records of the area compiled, read by
        polygon. The NSI points are under the SimCenter names.

        Args:
            place (str | RegionBoundary | Polygon | MultiPolygon):
                A place name with its state, as in ``'Berkeley, CA'``, looked up
                where ``place_source`` says; a :class:`RegionBoundary` of any kind;
                or a Shapely polygon or multipolygon in longitude and latitude.
            place_source (str, optional):
                Where a place name is looked up, ``'census'`` for the census places
                and counties or ``'osm'`` for OpenStreetMap; checked, and otherwise
                ignored, for a region that is not a place name. Defaults to
                ``'census'``.
            buffer_m (float, optional):
                How far in meters both areas reach past the place and its block
                groups. Defaults to the observed-donor imputer's default ``cap_m``.
            overture_options (Mapping[str, object], optional):
                Options of :class:`~brails.scrapers.OvertureMapsFootprintScraper`,
                such as ``'overtureRelease'`` or ``'local_path'``. The footprints are
                keyed by geohash at the scraper's area floor, so ``'id_scheme'`` and
                ``'min_area'`` are refused.
            block_group_vintage (int, optional):
                The year of the TIGER/Line release of the block groups and of a
                census boundary looked up by name. Defaults to
                :data:`~brails.constants.DEFAULT_TIGER_VINTAGE`.
            max_block_groups (int | None, optional):
                The most block groups the area read may intersect, counted before the
                footprints are read. ``None`` sets no limit. Defaults to
                :data:`DEFAULT_MAX_BLOCK_GROUPS`.
            compiler (HazusEQInventoryCompiler, optional):
                The compiler that will compile the inputs, whose
                :meth:`~HazusEQInventoryCompiler.check_state` is called for the
                place's state before the footprints are read, as
                :meth:`HazusEQInventoryCompiler.compile_place` passes it. The inputs
                are checked against that compiler only; another compiler checks them
                in ``compile``. ``None``, the default, leaves the check to
                ``compile``.
            local (AssetInventory | str | PathLike | list | tuple, optional):
                A local inventory, the path of a GeoJSON file of one, or a list or
                tuple of them, such as one file per county. Each source is cut to
                the area read on its own, so that its records are counted. ``None``,
                the default, gives no local inventory.
            read_census (bool, optional):
                Whether to read the park points and the census tables, as
                ``compiler`` reads them, so that ``compile`` finds all it would read:
                the park points around the footprints and the local records kept, and
                the tables whole for their counties. ``False``, the default, leaves
                them to the compiler.

        Returns:
            CompilerInputs:
                The footprints and NSI points of the area compiled, the block groups
                of the area read, the boundary with ``buffer_m`` and its
                ``boundary_record``, the state, the Overture release, the area
                compiled, ``merge_stacked`` set on, and the notices for the report.
                Given ``local``, the local records of the area compiled that lie in
                a block group, with ``local_polygons`` and ``local_sources`` set.
                With ``read_census``, the park points and the census tables.

        Raises:
            TypeError:
                If ``place`` is none of the accepted types, ``buffer_m`` is not a
                real number, or a source of ``local`` is neither an inventory nor a
                path, before any request.
            FileNotFoundError:
                If a path of ``local`` is not a file, before any request.
            ValueError:
                If ``buffer_m`` is less than 0 or not finite, ``overture_options``
                sets ``'id_scheme'`` or ``'min_area'``, or ``read_census`` is given
                without ``compiler``; if a source of ``local`` holds more than one
                possible world, or the sources hold different vector features or a
                record id in two of them, or a record of the area read that is not a
                building with a valid polygon, or as
                :func:`~brails.utils.region_filter.filter_to_region` refuses a
                source; if :func:`~brails.utils.region_filter.resolve_region` or the
                census lookup refuses the place; if the boundary encloses no area,
                even as repaired; if no state, or a second state, holds
                :data:`STATE_AREA_SHARE` of a boundary that is not a census one; if
                the compiler cannot take the place's state, or ``compiler`` was built
                for another state or has no seismic zone for this one; if the area
                read intersects more than ``max_block_groups`` block groups; if no
                footprint lies inside the place; or, with ``read_census``, as
                :meth:`~brails.scrapers.ACSTableScraper.get_table` raises.
            LookupError, RuntimeError:
                If no Census API key is found or the Census Data API refuses it; or,
                with ``read_census``, if the HIFLD archive shows no complete write.
            requests.exceptions.RequestException:
                If a request fails, as the scrapers raise it.
        """
        if isinstance(buffer_m, bool) or not isinstance(buffer_m, numbers.Real):
            msg = f'buffer_m must be a number of meters, not {buffer_m!r}.'
            raise TypeError(msg)
        if not (math.isfinite(buffer_m) and buffer_m >= 0):
            msg = f'buffer_m must be a finite number of at least 0, not {buffer_m}.'
            raise ValueError(msg)
        fixed = sorted(set(overture_options or {}) & {'id_scheme', 'min_area'})
        if fixed:
            msg = (
                f'overture_options sets {" and ".join(fixed)}, which from_place '
                "fixes: the footprints are keyed by geohash at the scraper's area "
                'floor, on which the stacked merge rests. Remove it from '
                'overture_options.'
            )
            raise ValueError(msg)
        if read_census and compiler is None:
            msg = (
                'read_census needs compiler: the census tables are read at its '
                'acs_vintage and the mobile-home park points within its park '
                'radius.'
            )
            raise ValueError(msg)
        listed = isinstance(local, (list, tuple))
        sources = list(local) if listed else [] if local is None else [local]
        labels = []
        for k, source in enumerate(sources, 1):
            if isinstance(source, (str, os.PathLike)):
                if not Path(source).is_file():
                    msg = f'The local source {source} is not a file.'
                    raise FileNotFoundError(msg)
                labels.append(str(source))
            elif isinstance(source, AssetInventory):
                labels.append(
                    f'inventory {k} of the list' if listed else 'the inventory'
                )
            else:
                kind = type(source).__name__
                article = 'an' if kind[0].lower() in 'aeiou' else 'a'
                msg = (
                    f'{f"Item {k} of local" if listed else "local"} is {article} '
                    f'{kind}, which is neither an AssetInventory nor the path of a '
                    'GeoJSON file.'
                )
                raise TypeError(msg)
        # Checked first, so that a missing or refused key stops before a download.
        ACSTableScraper().check_key(DEFAULT_ACS_VINTAGE)

        region = resolve_region(place, place_source, vintage=block_group_vintage)
        boundary, name, identifier = read_boundary(region)
        record = _record_boundary(region, name, identifier)
        notices = []
        if (
            isinstance(region, CensusBoundary)
            and region.vintage != block_group_vintage
        ):
            notices.append(
                f'The boundary comes from the TIGER/Line {region.vintage} files and '
                f'the block groups from the {block_group_vintage} files.'
            )
        state = _find_state(boundary, name, record, block_group_vintage, compiler)

        tiger = TIGERLineScraper(block_group_vintage)
        overlapping = tiger.get_block_groups(GeometryRegion(boundary, name))
        # The block groups likely to hold a building of the place have land and
        # overlap it, and the area read is the place and those, widened. A building
        # in a block group without land is noted below.
        land = overlapping.loc[overlapping['ALAND'] > 0].to_crs(GEOGRAPHIC_CRS)
        reach = _widen(shapely.union_all([boundary, *land.geometry]), buffer_m)
        block_groups = tiger.get_block_groups(GeometryRegion(reach, name))
        if max_block_groups is not None and len(block_groups) > max_block_groups:
            msg = (
                f'The area read around {name} intersects {len(block_groups)} block '
                f'groups, more than max_block_groups={max_block_groups}. Pass '
                'max_block_groups=None to compile it, with the memory it needs.'
            )
            raise ValueError(msg)
        # Each local source is read alone, so that its records can be counted.
        parts = [filter_to_region(source, reach) for source in sources]
        for label, part in zip(labels, parts):
            if part.n_pw != 1:
                msg = (
                    'A local source must hold one possible world, since a local '
                    f'value is the same in every world, but {label} holds '
                    f'{part.n_pw} possible worlds.'
                )
                raise ValueError(msg)
            if set(part.vector_features) != set(parts[0].vector_features):
                msg = (
                    'The local sources hold different vector features, so their '
                    f'records cannot be combined: {part.vector_features} in {label} '
                    f'and {parts[0].vector_features} in {labels[0]}.'
                )
                raise ValueError(msg)
        held = Counter(str(a) for part in parts for a in part.inventory)
        shared = sorted(key for key, count in held.items() if count > 1)
        if shared:
            msg = (
                f'{len(shared)} local record id(s) are held by records of the area '
                f'read in two sources or more: {shared[:10]!r}.'
            )
            raise ValueError(msg)
        for part in parts:
            _check_local_polygons(part.inventory)

        scraper = OvertureMapsFootprintScraper(
            {'id_scheme': 'geohash', **(overture_options or {})}
        )
        read = scraper.get_footprints(GeometryRegion(reach, name)).inventory
        inside = find_inside(read, boundary)
        if not inside:
            msg = (
                f'No Overture footprint read lies inside {name}. For a polygon, '
                'check that it is in longitude and latitude (EPSG:4326); with '
                "'local_path', check that the files cover the place."
            )
            raise ValueError(msg)
        # The block group of each footprint read, by the point find_inside reads.
        ids = list(read)
        xy = np.array(
            [reference_point(read[a], a) for a in ids], dtype=float
        ).reshape(-1, 2)
        located = (
            gpd.sjoin(
                gpd.GeoDataFrame(
                    {'asset_id': ids},
                    geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1]),
                    crs=GEOGRAPHIC_CRS,
                ),
                block_groups[['GEOID', 'ALAND', 'geometry']].to_crs(GEOGRAPHIC_CRS),
                predicate='within',
                how='left',
            )
            .drop_duplicates('asset_id')
            .set_index('asset_id')
        )
        held = located.loc[inside]
        unread = held.index[held['ALAND'] == 0]
        if len(unread):
            notices.append(
                f'{len(unread)} building(s) inside {name} lie in block groups '
                'without land, which can reach past the area read, so those block '
                f'groups may be compiled in part: {sorted(unread)[:10]}.'
            )
        chosen = block_groups[block_groups['GEOID'].isin(held['GEOID'])]
        area = _widen(
            shapely.union_all([boundary, *chosen.to_crs(GEOGRAPHIC_CRS).geometry]),
            buffer_m,
        )
        compiled = located.loc[find_inside(read, area)]
        unplaced = compiled['GEOID'].isna()
        if unplaced.any():
            notices.append(
                f'{int(unplaced.sum())} footprint(s) of the area compiled lie in no '
                'block group, such as across a national border or offshore, and '
                'were left out.'
            )
        footprints = AssetInventory()
        footprints.inventory = {a: read[a] for a in compiled.index[~unplaced]}
        # The local records of the area compiled that lie in a block group.
        records = AssetInventory()
        if parts:
            records.vector_features = list(parts[0].vector_features)
            block_group_union = shapely.union_all(
                block_groups.to_crs(GEOGRAPHIC_CRS).geometry
            )
        local_sources = []
        no_block_group = 0
        for label, part in zip(labels, parts):
            inside = find_inside(part.inventory, area)
            kept = find_inside(
                {a: part.inventory[a] for a in inside}, block_group_union
            )
            records.inventory.update((a, part.inventory[a]) for a in kept)
            no_block_group += len(inside) - len(kept)
            outside = len(part.inventory) - len(inside)
            local_sources.append(
                {'source': label, 'kept': len(kept), 'outside': outside}
            )
            notices.append(
                f'{label}: {len(kept)} local record(s) kept in the area compiled, '
                f'{outside} in the area read outside it.'
            )
        if no_block_group:
            notices.append(
                f'{no_block_group} local record(s) of the area compiled lie in no '
                'block group and were left out.'
            )

        nsi_points = NSI_Parser().get_raw_data(
            GeometryRegion(_widen(area, DEFAULT_JOIN_CAP_M), name),
            simcenter_format=True,
            omit_nulls=True,
        )
        census = {}
        if read_census:
            # The footprints compile reads include the local polygons kept.
            extent = shapely.box(
                *shapely.union_all(
                    [
                        footprints.get_extent(buffer='none'),
                        *(
                            [records.get_extent(buffer='none')]
                            if records.inventory
                            else []
                        ),
                    ]
                ).bounds
            )
            census['mh_park_points'], _, notice = _read_park_points(
                extent,
                compiler._mh_park_radius_m,  # noqa: SLF001, the compiler's radius
            )
            notices.append(notice)
            # A county's FIPS code is the first five digits of a GEOID. A local
            # record on an edge two block groups share brings the counties of both.
            xy = np.array(
                [
                    reference_point(asset, a)
                    for a, asset in records.inventory.items()
                ],
                dtype=float,
            ).reshape(-1, 2)
            touched = gpd.sjoin(
                gpd.GeoDataFrame(
                    geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1]),
                    crs=GEOGRAPHIC_CRS,
                ),
                block_groups[['GEOID', 'geometry']].to_crs(GEOGRAPHIC_CRS),
                predicate='intersects',
            )['GEOID']
            counties = sorted(
                {
                    geoid[:5]
                    for geoid in {*compiled.loc[~unplaced, 'GEOID'], *touched}
                }
            )
            tables, notice = _read_census_tables(
                ACSTableScraper(),
                list(_ACS_TABLE_REQUESTS),
                counties,
                compiler.acs_vintage,
            )
            census.update(tables)
            notices.append(notice)
        return cls(
            footprints=footprints,
            nsi_points=nsi_points,
            footprint_release=scraper.overture_release,
            study_area='' if isinstance(region, (Polygon, MultiPolygon)) else name,
            height_unit=scraper.units['length'],
            block_groups=block_groups,
            boundary=boundary,
            buffer_m=buffer_m,
            boundary_record=record,
            state=state,
            merge_stacked=True,
            notices=tuple(notices),
            local=None if local is None else records,
            local_polygons=local is not None,
            area=area,
            local_sources=None if local is None else tuple(local_sources),
            **census,
        )


class CompilationResult(NamedTuple):
    """
    The compiled inventory, with the report, frozen stages and logs of the run.

    Attributes:
        inventory (AssetInventory):
            Every footprint the run kept inside the inputs' ``boundary``, or every
            footprint it kept where the inputs give none, over the worlds 0 to
            ``n_worlds - 1``, with every feature the run gave it. A feature equal in
            every world is held as a scalar and otherwise as a list in world order.
            Each asset holds :data:`~brails.constants.EXCLUDED_KEY`, true in a world
            it was excluded from. A run that keeps no footprint gives an inventory
            without assets, which holds one world. :meth:`write` still writes the
            report rows of every world the run computed.
        report (CompilationReport):
            The actions, the exclusions, the timings and the summary of the run. With
            a boundary, its summary, the rows it saves and its exclusion groups are
            those of the buildings inside, unless given ``keep_outside``.
        freeze (StageFreeze):
            Every frozen stage, in freeze order.
        manifest (dict):
            The freeze's manifest at the end of the run.
        logs (Mapping[str, pandas.DataFrame]):
            The components' logs, by name.
        seed (int):
            The seed every component drew from.
        area_inventory (AssetInventory):
            Every footprint the run kept, inside the boundary and around it, in the
            form of :attr:`inventory`. The assets of :attr:`inventory` are this
            inventory's assets, not copies. Without a boundary it is
            :attr:`inventory`.
        boundary_assets (frozenset[str] | None):
            The ids of the footprints of ``s1.2_footprints`` inside the boundary.
            ``None`` without a boundary.
    """

    inventory: AssetInventory
    report: CompilationReport
    freeze: StageFreeze
    manifest: dict
    logs: Mapping[str, pd.DataFrame]
    seed: int
    area_inventory: AssetInventory
    boundary_assets: frozenset[str] | None

    def write(  # noqa: C901
        self,
        path: str | os.PathLike[str],
        *,
        world: int | None = None,
        integer_ids: bool = False,
        keep_partly_excluded: bool = False,
        extra_properties: str | Sequence[str] = (),
        detailed: bool = False,
        keep_outside: bool = False,
    ) -> None:
        """
        Write every world, or one, as GeoJSON, with the report and the manifest.

        The GeoJSON at ``path`` holds the compiled buildings, in every world the run
        computed or in ``world`` alone, each with the properties of
        :data:`DEFAULT_PROPERTIES` that apply to it and those of
        ``extra_properties``. Beside it, under the stem of ``path``, the call saves
        the report's summary and exclusion rows and the manifest, and with
        ``detailed`` the report's action rows and the logs. Before it writes
        anything, it removes the files of action rows and logs at the stem that it
        will not write. The section "The written file" of the README beside this
        module describes each file and when it is written.

        Args:
            path (str or os.PathLike):
                The GeoJSON file to write.
            world (int, optional):
                The number of the world to write alone, from 0 to one less than the
                compiler's ``n_worlds``. ``None`` writes every world.
            integer_ids (bool, optional):
                Whether to number the features, as
                :meth:`AssetInventory.write_to_geojson` does with it, which also
                writes each building's ``type`` and its asset id as ``unique_id``.
            keep_partly_excluded (bool, optional):
                Whether to write the buildings excluded in some, but not all, of the
                written worlds, with :data:`~brails.constants.EXCLUDED_KEY` for every
                building written.
            extra_properties (str or Sequence[str], optional):
                Features of the written inventory to write beside the default
                properties, or :data:`ALL_PROPERTIES` for every feature it holds.
                They change no value of the default properties.
            detailed (bool, optional):
                Whether to save the report's action rows and the logs too. Defaults
                to ``False``. A call that refuses the GeoJSON for a missing default
                property saves them without ``detailed`` too (see ``RuntimeError``
                below).
            keep_outside (bool, optional):
                Whether to write the buildings around the boundary too. Defaults to
                ``False``. Without a boundary it changes nothing.

        Raises:
            TypeError:
                If ``world`` is a bool or not an integer, or ``extra_properties`` is
                a string other than :data:`ALL_PROPERTIES`; nothing is then written.
            ValueError:
                If ``world`` is not one of the worlds the run computed, or
                ``extra_properties`` names a feature no building of the written
                inventory holds or names :data:`~brails.constants.EXCLUDED_KEY`;
                nothing is then written.
            RuntimeError:
                If the log :data:`MISSING_DEFAULTS_LOG` names a default property that
                a compiled building lacks in a written world. The call then writes
                the summary, the exclusion rows, the action rows, every log and the
                manifest, and no GeoJSON. Also if a frozen stage changed after it was
                frozen, in which case every file the call writes but the manifest is
                written.
            OSError:
                If a file the call removes cannot be removed, before anything is
                written. The message names the file, and the files removed before it
                stay removed.
        """
        compiled = self.area_inventory if keep_outside else self.inventory
        # The report holds the run's worlds and checks world numbers against them. An
        # inventory without assets holds one world, whatever the run computed, so the
        # worlds are not read from the inventory.
        worlds = (
            tuple(
                self.report._selected_worlds(None)  # noqa: SLF001
                or range(compiled.n_pw)
            )
            if world is None
            else (self.report._checked_world(world),)  # noqa: SLF001
        )
        if isinstance(extra_properties, str) and extra_properties != ALL_PROPERTIES:
            msg = (
                'extra_properties must be a sequence of feature names or '
                f'{ALL_PROPERTIES!r}, not {extra_properties!r}.'
            )
            raise TypeError(msg)
        everything = extra_properties == ALL_PROPERTIES
        extra = () if everything else tuple(extra_properties)
        if EXCLUDED_KEY in extra:
            msg = (
                f'{EXCLUDED_KEY} is written with keep_partly_excluded, not as an '
                'extra property.'
            )
            raise ValueError(msg)
        held = {
            key for asset in compiled.inventory.values() for key in asset.features
        }
        unknown = sorted(set(extra) - held)
        if unknown:
            msg = f'No building of the inventory holds {unknown}.'
            raise ValueError(msg)
        selected = {
            *DEFAULT_PROPERTIES,
            *extra,
            *([EXCLUDED_KEY] if keep_partly_excluded else []),
            *([_TYPE_KEY] if integer_ids else []),
        }

        path = Path(path)
        missing = self.logs[MISSING_DEFAULTS_LOG]
        lacking = missing[missing['world'].isin(worlds)]
        if self.boundary_assets is not None and not keep_outside:
            lacking = lacking[lacking['asset_id'].isin(self.boundary_assets)]
        # Every call removes the logs of another run, which this result does not
        # hold, and a lean call also the action rows and every log, all before it
        # writes anything.
        lean = not detailed and lacking.empty
        for name in (
            ('report', *LOG_NAMES)
            if lean
            else [name for name in LOG_NAMES if name not in self.logs]
        ):
            stale = path.with_name(f'{path.stem}_{name}.parquet')
            try:
                stale.unlink(missing_ok=True)
            except OSError as error:
                msg = (
                    f'{stale} cannot be removed ({error}). write removes it '
                    'first, and nothing has been written.'
                )
                raise OSError(msg) from error
        if not lacking.empty:
            self.report.save(
                path.with_name(f'{path.stem}_report.parquet'),
                worlds=worlds,
                keep_outside=keep_outside,
            )
            self.report.save_logs(path.parent, path.stem, self.logs, worlds=worlds)
            self.freeze.save_manifest(path.with_name(f'{path.stem}_manifest.json'))
            counts = lacking['property'].value_counts().to_dict()
            msg = (
                f'Compiled buildings lack {len(lacking)} default value(s) that '
                f'apply to them ({counts}), as (asset, world, property): '
                f'{[tuple(row) for row in lacking.head(10).itertuples(index=False)]}'
                f'; the log {MISSING_DEFAULTS_LOG} names them all. No GeoJSON '
                'is written.'
            )
            raise RuntimeError(msg)
        groups = self.report.exclusion_groups(
            worlds=worlds, keep_outside=keep_outside
        )
        groups = groups[groups['group'] != 'dropped']
        left_out = set(groups.loc[groups['group'] == 'every', 'asset_id'])
        if not keep_partly_excluded:
            left_out |= set(groups.loc[groups['group'] == 'some', 'asset_id'])
        excluded_in = {
            w: set(rows) for w, rows in groups.groupby('world')['asset_id']
        }
        # Every world is written from the inventory as it is, unless a building to be
        # written has an Excluded value that differs from the report's exclusion
        # rows, as after a caller adds an exclusion to the report. One world, and
        # every world after such a change, is assembled from the written worlds'
        # realizations, each building's Excluded value taken from the report.
        written = {
            asset_id: asset
            for asset_id, asset in compiled.inventory.items()
            if asset_id not in left_out
        }
        as_is = world is None
        for asset_id, asset in written.items() if as_is else ():
            excluded_values = asset.features[EXCLUDED_KEY]
            listed = [asset_id in excluded_in.get(w, ()) for w in worlds]
            if (
                excluded_values
                if isinstance(excluded_values, list)
                else [excluded_values] * len(listed)
            ) != listed:
                as_is = False
                break
        if not as_is:
            assembled = AssetInventory()
            for w in worlds:
                realization = compiled.get_world_realization(w)
                for asset_id in left_out:
                    realization.inventory.pop(asset_id, None)
                excluded = excluded_in.get(w, set())
                for asset_id, asset in realization.inventory.items():
                    asset.features[EXCLUDED_KEY] = asset_id in excluded
                assembled.add_world(realization)
                del realization
            written = assembled.inventory
        inventory = _build_inventory(
            written,
            {asset_id: asset.coordinates for asset_id, asset in written.items()},
            {
                asset_id: {
                    key: value
                    for key, value in asset.features.items()
                    if (key in selected or (everything and key != EXCLUDED_KEY))
                    # In one world, None stands for a feature that only another world
                    # holds.
                    and (world is None or value is not None)
                }
                for asset_id, asset in written.items()
            },
            n_pw=len(worlds),
            vector_features=compiled.vector_features,
        )
        inventory.write_to_geojson(str(path), integer_ids=integer_ids)
        self.report.save(
            path.with_name(f'{path.stem}_report.parquet'),
            worlds=worlds,
            actions=detailed,
            keep_outside=keep_outside,
        )
        if detailed:
            self.report.save_logs(path.parent, path.stem, self.logs, worlds=worlds)
        self.freeze.save_manifest(path.with_name(f'{path.stem}_manifest.json'))


class _ImputationOutcome(NamedTuple):
    """
    What the imputation from observed donors hands to the steps after it.

    Attributes:
        imputer (ObservedDonorImputer):
            The imputer that ran, configured by the compiler's options. The pair
            re-draw draws with it, and the year draw of non-residential
            buildings (s5.2) and the replacement cost imputation (s6.3) take its
            settings.
        targets (AssetInventory):
            The imputer's targets, carrying the budget's values.
        log (pandas.DataFrame):
            The imputer's log, as ``impute_stage`` returned it.
    """

    imputer: ObservedDonorImputer
    targets: AssetInventory
    log: pd.DataFrame


class _StoryCountsBeforeJoin(NamedTuple):
    """
    What s2.1, before the NSI join, computes for the steps after it.

    s2.1 and s2.3 are two steps because the join needs these story counts, and s2.3
    needs the story counts that NSI gives through the join.

    Attributes:
        height_story_counts (dict[str, int]):
            By asset id, the story count of each footprint whose height the inferer
            accepts, or whose local height a packaged scale converts. s2.3 writes
            each as ``StoriesFromHeight``, and as ``NumberOfStories`` where no source
            holds one or where it replaces NSI's story count.
        story_counts_for_join (dict[str, int]):
            By asset id, each footprint's story count before the join: the story
            count it states, and otherwise the story count of its height. The NSI
            join computes a footprint's unit capacity from it, and so does the cut of
            local unit counts in s2.2. A footprint with neither is absent.
        local_heights (pandas.DataFrame):
            The rows of the log ``local_heights`` without its columns ``written`` and
            ``replaced``, one per footprint that holds ``LocalHeight``, which s2.3
            completes.
    """

    height_story_counts: dict[str, int]
    story_counts_for_join: dict[str, int]
    local_heights: pd.DataFrame


class _LocalReading(NamedTuple):
    """
    What the compilation makes of a local record's occupancy and unit count.

    Attributes:
        join_value (str | None):
            The value ``local_occupancy`` gives the NSI join for the record's
            footprint, ``None`` where it does not name the footprint.
        derived (tuple[str, str] | None):
            The part of the ``derived`` source and the occupancy class that
            ``s2.2_nsi_join`` writes in it for the record, ``None`` where it writes
            none.
        claim (UnitClaim | None):
            The record's claim in ``s3.3_unit_budget``, ``None`` where it is no
            claim.
        priority (bool):
            Whether the footprint is a target that the unit budget ranks first.
        nonresidential (bool):
            Whether the footprint is a target that the unit budget never makes a
            dwelling.
        replaced (tuple[tuple[str, str, str], ...]):
            For each value the derived occupancy class or the claim replaces: the
            feature, ``'local'`` or ``'join'`` for the source of the value, and the
            reason the report gives.
        units (int | None):
            The record's own unit count, which the cut of ``s2.2_nsi_join`` checks
            against the footprint's capacity; ``None`` for a minimum, a ``RES2`` or
            a record without one.
    """

    join_value: str | None
    derived: tuple[str, str] | None = None
    claim: UnitClaim | None = None
    priority: bool = False
    nonresidential: bool = False
    replaced: tuple[tuple[str, str, str], ...] = ()
    units: int | None = None


class _LocalClaims(NamedTuple):
    """
    What ``s3.2_unit_cut`` and ``s3.3_unit_budget`` read from the local records.

    Attributes:
        claims (dict[str, UnitClaim]):
            The claim of each footprint whose local record is a claim.
        reclassed_claims (set[str]):
            The claims whose occupancy class the unit budget replaces.
        priority (list[str]):
            The targets that the unit budget ranks first.
        nonresidential (frozenset[str]):
            The targets that a local record names ``NONRESIDENTIAL``.
        derived (set[str]):
            The footprints whose occupancy class ``s2.2_nsi_join`` derives from a
            local value.
        replaced (list[tuple[str, str, str, Any, str]]):
            The asset id, feature, source label, value and reason of each value a
            claim replaces.
    """

    claims: dict[str, UnitClaim]
    reclassed_claims: set[str]
    priority: list[str]
    nonresidential: frozenset[str]
    derived: set[str]
    replaced: list[tuple[str, str, str, Any, str]]


class _WorldSources:
    """
    The frozen parts of each source, and the records that act on them.

    A part is registered under the label of the source it belongs to. A withheld
    record names, per asset and feature, the source a value is withheld from.
    :meth:`merge_world` builds one world's merged inventory from them.
    """

    def __init__(self, freeze: StageFreeze) -> None:
        """
        Start with no stage registered.

        Args:
            freeze (StageFreeze):
                The freeze the stages are frozen in and read from.
        """
        self.freeze = freeze
        self.parts: dict[str, list[str]] = {label: [] for label in PRECEDENCE}
        self.withheld: list[str] = []

    def add_part(self, label: str, stage: str, inventory: AssetInventory) -> None:
        """
        Freeze a part and register it under its source.

        Args:
            label (str):
                The source label, one of :data:`PRECEDENCE`.
            stage (str):
                The name the part is frozen under.
            inventory (AssetInventory):
                The inventory to freeze as the part.
        """
        self.freeze.freeze(stage, inventory)
        self.parts[label].append(stage)

    def add_withheld(self, stage: str, inventory: AssetInventory) -> None:
        """
        Freeze a record of withheld values and register it.

        Args:
            stage (str):
                The name the record is frozen under.
            inventory (AssetInventory):
                One asset per asset with a withheld value, one feature per withheld
                feature, holding the label of its source.
        """
        self.freeze.freeze(stage, inventory)
        self.withheld.append(stage)

    def merge_world(self, world: int) -> AssetInventory:
        """
        Compose every registered source in one world and merge them.

        Args:
            world (int):
                The index of the world whose parts are merged, from 0.

        Returns:
            AssetInventory:
                The world's merged inventory, with one possible world and its source
                string written. A feature whose value is ``None`` is left out, so the
                merged inventory of a world holds the same features whatever the
                number of worlds.
        """
        sources = {
            label: compose_source_parts(
                self.freeze,
                stages,
                world=world,
                withheld=self.withheld,
                label=label,
            )
            for label, stages in self.parts.items()
            if stages
        }
        spine = sources.pop(SPINE_LABEL)
        precedence = [
            label for label in PRECEDENCE if label in sources or label == SPINE_LABEL
        ]
        merged = spine.merge(sources, precedence, name=SPINE_LABEL)
        for asset in merged.inventory.values():
            asset.features = {
                key: value
                for key, value in asset.features.items()
                if value is not None
            }
        return merged


def _read_occupancy_sources(inventory: AssetInventory) -> dict[str, str | None]:
    """
    Read the source of each asset's occupancy class from its source string.

    Args:
        inventory (AssetInventory):
            A merged inventory of one world, each asset with a source string.

    Returns:
        dict[str, str | None]:
            The label of the source of each asset's occupancy class, by asset id in
            the inventory's order, ``None`` where no source holds one.

    Raises:
        ValueError:
            If an asset's source string is not one
            :func:`~brails.types.asset_inventory.read_source_string` reads.
    """
    return {
        asset_id: SOURCE_LABELS.get(
            read_source_string(asset_id, asset.features)[
                _CODE_POSITION[OCCUPANCY_KEY]
            ]
        )
        for asset_id, asset in inventory.inventory.items()
    }


def _read_local_occupancy(
    features: Mapping[str, Any],
) -> tuple[str | None, str | None, int | None, bool]:
    """
    Read a local record's occupancy class, occupancy group and unit count.

    Args:
        features (Mapping[str, Any]):
            The features of a record that the checks of the local inventory passed.

    Returns:
        tuple[str | None, str | None, int | None, bool]:
            The record's ``OccupancyClass``, ``OccupancyGroup`` and unit count, each
            ``None`` where the record holds none, and whether
            ``NumberOfUnitsIsMinimum`` flags the unit count as a minimum.
    """
    occupancy, group = (
        None if is_missing_value(features.get(key)) else features[key]
        for key in (OCCUPANCY_KEY, OCCUPANCY_GROUP_KEY)
    )
    units = stated_number(features.get(UNITS_KEY))
    flag = features.get(UNITS_IS_MINIMUM_KEY)
    flagged = units is not None and isinstance(flag, (bool, np.bool_)) and bool(flag)
    return occupancy, group, None if units is None else int(units), flagged


def _read_local_use_tier(features: Mapping[str, Any]) -> int | None:
    """
    Return the tier of the use a local record states, or None.

    Args:
        features (Mapping[str, Any]):
            The features of a record that the checks of the local inventory passed.

    Returns:
        int or None:
            The tier of ``occupancy_tier`` of the record's occupancy class, else of
            its occupancy group, else housing where it states a unit count, and None
            where it states no use.
    """
    occupancy, group, units, _ = _read_local_occupancy(features)
    use = occupancy or group or (HOUSING_GROUP if units is not None else None)
    return None if use is None else occupancy_tier(use)


def _build_local_record_rows(
    inputs: CompilerInputs,
    logs: Mapping[str, pd.DataFrame],
    outcomes: Mapping[tuple[str, int], tuple[object, object]],
    n_computed: int,
) -> pd.DataFrame:
    """
    Build the frame of the local records that the report's ``set_local`` takes.

    Args:
        inputs (CompilerInputs):
            The study area's data, with the local inventory keyed by the joined
            footprints.
        logs (Mapping[str, pandas.DataFrame]):
            The logs of the run, whose ``local_records``, ``budget`` and
            ``join_masked`` are read.
        outcomes (Mapping[tuple[str, int], tuple[object, object]]):
            The occupancy class and unit count of each building a local record
            reached, by asset and world.
        n_computed (int):
            The number of worlds computed.

    Returns:
        pandas.DataFrame:
            One row per local record and world, with the columns of
            ``LOCAL_RECORD_COLUMNS``.
    """
    records = logs['local_records'].set_index('joined_asset_id')
    budget = logs['budget']
    claims = set(budget.loc[budget['outcome'] == OUTCOME_CLAIM, 'asset_id'])
    masked_on = set(logs['join_masked']['asset_id'])
    tiers = {
        TIER_HOUSING: LOCAL_TIER_HOUSING,
        TIER_LODGING: LOCAL_TIER_LODGING,
        TIER_NONRESIDENTIAL: LOCAL_TIER_NONRESIDENTIAL,
    }
    rows = []
    for key, asset in inputs.local.inventory.items():
        record = records.loc[key]
        asset_id = record['asset_id']
        occupancy, group, _, _ = _read_local_occupancy(asset.features)
        for world in range(n_computed):
            held, units = outcomes.get((asset_id, world), (None, None))
            rows.append(
                (
                    asset_id,
                    record['local_id'],
                    world,
                    'id'
                    if record['reading'] == 'id'
                    else record['matched_by'] or 'none',
                    bool(record['rekeyed']),
                    group if occupancy is None else None,
                    _read_local_use_tier(asset.features) is not None,
                    asset_id in claims,
                    asset_id in masked_on,
                    None if held is None else tiers[occupancy_tier(held)],
                    units,
                )
            )
    return pd.DataFrame(rows, columns=list(LOCAL_RECORD_COLUMNS), dtype=object)


def _read_nsi_values(
    inputs: CompilerInputs,
    sources: _WorldSources,
    logs: Mapping[str, pd.DataFrame],
    asset_ids: Collection[str],
) -> dict[str, dict[str, object]]:
    """
    Read NSI's values of the buildings that local records reached.

    Args:
        inputs (CompilerInputs):
            The study area's data, whose NSI points are read.
        sources (_WorldSources):
            The sources of the run, whose NSI join parts are read.
        logs (Mapping[str, pandas.DataFrame]):
            The logs of the run, whose ``join_links`` and ``join_masked`` are read.
        asset_ids (Collection[str]):
            The buildings to read.

    Returns:
        dict[str, dict[str, object]]:
            By asset id, NSI's occupancy class, unit count, story count and building
            type where NSI gives them. A building with no NSI point that is not
            masked is absent. A story count of a ``RES1`` above
            :data:`NSI_STORIES_MAX` is left out.
    """
    points = inputs.nsi_points.inventory
    links = logs['join_links']
    masked = set(logs['join_masked']['fd_id'])
    unmasked: dict[str, list] = {}
    for fd_id, asset_id in zip(links['fd_id'], links['asset_id']):
        if fd_id not in masked:
            unmasked.setdefault(asset_id, []).append(fd_id)
    observed = sources.freeze.read(STAGE_S2_2_NSI_JOIN).inventory
    derived = sources.freeze.read(STAGE_S2_2_DERIVED).inventory
    values: dict[str, dict[str, object]] = {}
    for asset_id in set(asset_ids) & unmasked.keys():
        held = {}
        for part in (derived, observed):
            if asset_id in part:
                held.update(
                    {
                        key: part[asset_id].features[key]
                        for key in (STORIES_KEY, BUILDING_TYPE_KEY)
                        if not is_missing_value(part[asset_id].features.get(key))
                    }
                )
        if asset_id in observed:
            held[OCCUPANCY_KEY] = observed[asset_id].features.get(
                'NSIOccupancyClass'
            )
        # The story count above the limit that the compilation does not use.
        if (
            held.get(OCCUPANCY_KEY) == NSI_STORIES_CLASS
            and held.get(STORIES_KEY, 0) > NSI_STORIES_MAX
        ):
            del held[STORIES_KEY]
        housing = [
            contribution
            for contribution in (
                unit_contribution(
                    points[fd_id].features.get(OCCUPANCY_KEY),
                    points[fd_id].features.get(UNITS_KEY),
                )
                for fd_id in unmasked[asset_id]
            )
            if contribution[0] is not None
        ]
        if housing and not any(midpoint for _, midpoint in housing):
            held[UNITS_KEY] = sum(units for units, _ in housing)
        values[asset_id] = held
    return values


def _build_local_value_rows(
    inputs: CompilerInputs,
    sources: _WorldSources,
    logs: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build the frame of the local values that the report's ``set_local`` takes.

    Args:
        inputs (CompilerInputs):
            The study area's data, with the local inventory keyed by the joined
            footprints.
        sources (_WorldSources):
            The sources of the run, whose withheld records and NSI join parts are
            read.
        logs (Mapping[str, pandas.DataFrame]):
            The logs of the run, whose ``local_records``, ``stacked_local_fold``,
            ``join_links`` and ``join_masked`` are read.

    Returns:
        pandas.DataFrame:
            One row per local record and feature of ``LOCAL_REPORT_FEATURES`` it
            holds, with the columns of ``LOCAL_VALUE_COLUMNS``.
    """
    records = logs['local_records'].set_index('joined_asset_id')
    nsi = _read_nsi_values(inputs, sources, logs, set(records['asset_id']))
    fold = logs.get('stacked_local_fold')
    set_aside = (
        set()
        if fold is None
        else set(
            zip(
                fold.loc[fold['action'] != 'capped', 'input_asset_id'],
                fold.loc[fold['action'] != 'capped', 'feature'],
            )
        )
    )
    withheld: set[tuple[str, str]] = set()
    for stage in sources.withheld:
        for asset_id, asset in sources.freeze.read(stage).inventory.items():
            withheld.update(
                (asset_id, key)
                for key, value in asset.features.items()
                if value == 'local' or (isinstance(value, list) and 'local' in value)
            )
    rows = []
    for key, asset in inputs.local.inventory.items():
        asset_id = records.loc[key, 'asset_id']
        for feature in LOCAL_REPORT_FEATURES:
            given = asset.features.get(feature)
            if is_missing_value(given):
                continue
            theirs = nsi.get(asset_id, {}).get(feature)
            if theirs is None or is_missing_value(theirs):
                compared = None
            elif feature in (OCCUPANCY_KEY, BUILDING_TYPE_KEY):
                compared = str(given) == str(theirs)
            else:
                compared = float(given) == float(theirs)
            aside = (key, feature) in set_aside
            rows.append(
                (
                    records.loc[key, 'local_id'],
                    asset_id,
                    feature,
                    aside,
                    not aside and (asset_id, feature) in withheld,
                    None
                    if compared is None
                    else LOCAL_NSI_EQUAL
                    if compared
                    else LOCAL_NSI_DIFFERS,
                )
            )
    return pd.DataFrame(rows, columns=list(LOCAL_VALUE_COLUMNS), dtype=object)


def _build_nsi_point_rows(
    inputs: CompilerInputs, logs: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Build the frame of the NSI points that the report's ``set_local`` takes.

    Args:
        inputs (CompilerInputs):
            The study area's data, whose NSI points are read.
        logs (Mapping[str, pandas.DataFrame]):
            The logs of the run, whose ``local_records``, ``join_links`` and
            ``join_masked`` are read.

    Returns:
        pandas.DataFrame:
            One row per NSI point, with the columns of ``LOCAL_NSI_COLUMNS``.
    """
    masked = logs['join_masked']
    links = logs['join_links']
    fd_asset = dict(zip(links['fd_id'], links['asset_id']))
    fd_asset.update(zip(masked['fd_id'], masked['asset_id']))
    masked_points = set(masked['fd_id'])
    local_assets = set(logs['local_records']['asset_id'])
    rows = []
    for fd_id, point in inputs.nsi_points.inventory.items():
        asset_id = fd_asset.get(fd_id)
        rows.append(
            (
                fd_id,
                asset_id,
                LOCAL_PLACEMENT_MASKED
                if fd_id in masked_points
                else LOCAL_PLACEMENT_UNLINKED
                if asset_id is None
                else LOCAL_PLACEMENT_COMPATIBLE,
                asset_id in local_assets,
                unit_contribution(
                    point.features.get(OCCUPANCY_KEY), point.features.get(UNITS_KEY)
                )[0],
            )
        )
    return pd.DataFrame(rows, columns=list(LOCAL_NSI_COLUMNS), dtype=object)


def _build_local_height_rows(
    verdicts: pd.DataFrame,
    local: Collection[str],
    derived: Mapping[str, Mapping[str, Any]],
    withheld: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    """
    Return the rows of the log ``local_heights``.

    Args:
        verdicts (pandas.DataFrame):
            The rows without the columns ``written`` and ``replaced``, as
            :class:`_StoryCountsBeforeJoin` holds them.
        local (Collection[str]):
            The assets whose local height gives a story count.
        derived (Mapping[str, Mapping[str, Any]]):
            By asset id, the values of the part :data:`STAGE_S2_3_RANK_STORY_COUNTS`.
        withheld (Mapping[str, Mapping[str, str]]):
            By asset id, the NSI values of the record :data:`STAGE_S2_3_WITHHELD`.

    Returns:
        pandas.DataFrame:
            The rows with ``written`` and ``replaced``.
    """
    ids = verdicts['asset_id']
    return verdicts.assign(
        written=[STORIES_KEY in derived.get(a, {}) for a in ids],
        replaced=pd.Series(
            ['nsi' if a in local and a in withheld else None for a in ids],
            index=ids.index,
            dtype=object,
        ),
    ).astype({'written': bool})


def _note_local_heights(heights: pd.DataFrame, report: CompilationReport) -> None:
    """
    Note how many local heights gave a story count and what became of it.

    Args:
        heights (pandas.DataFrame):
            The rows of the log ``local_heights``.
        report (CompilationReport):
            The report, which receives the notice where a local height gave the
            story count or gave none.
    """
    written = int(heights['written'].sum())
    from_nsi = int(heights['replaced'].notna().sum())
    none = int(heights['stories'].isna().sum())
    clauses = []
    if written:
        clauses.append(
            f'{written} local record(s) take their story count from their own height'
            + (
                f", {from_nsi} of them in place of NSI's story count"
                if from_nsi
                else ''
            )
        )
    if none:
        clauses.append(
            f'{none} {"" if written else "local record(s) "}hold a height that '
            'gives no story count'
        )
    if clauses:
        report.note(
            'Local heights: '
            + ', and '.join(clauses)
            + (
                '. The log local_heights gives the reason for each such height.'
                if none
                else '.'
            )
        )


def _fold_local_records(  # noqa: C901
    asset_id: str,
    records: Sequence[tuple[str, str, Mapping[str, Any]]],
    head: str | None,
    rows: list[tuple],
) -> dict[str, Any]:
    """
    Fold the local records of the parts of one merged footprint into one record.

    The section "Local inputs" of the README beside this module states the rules.

    Args:
        asset_id (str):
            The merged footprint's asset id.
        records (Sequence[tuple[str, str, Mapping[str, Any]]]):
            The key of each part that holds a local record, the record's id and its
            features, in the order of decreasing plan area of the part, then key.
        head (str | None):
            The key of the merged footprint's head: the top of its stack, which
            contains the other parts, or the copy kept of a set of copies. The head's
            local record leads the fold, or the largest part's where the head holds
            none. The folded record takes each feature of the leading record first,
            except the story count, which is the largest among the records, and the
            occupancy class, occupancy group and unit count, which come from the
            records of the highest use: housing, then lodging, then nonresidential.
        rows (list[tuple]):
            The rows of the log ``stacked_local_fold``, which receive one row per
            local value that the folded record does not keep.

    Returns:
        dict[str, Any]:
            The folded record's features.
    """
    keys = [key for key, _, _ in records]
    local_ids = {key: local_id for key, local_id, _ in records}
    held = {
        key: {f: v for f, v in features.items() if not is_missing_value(v)}
        for key, _, features in records
    }
    lead = head if head in held else keys[0]
    uses = {key: _read_local_occupancy(held[key]) for key in keys}
    tiers = {
        key: tier
        for key in keys
        if (tier := _read_local_use_tier(held[key])) is not None
    }
    winning = min(tiers.values(), default=None)
    tier_keys = [key for key in keys if key in tiers and tiers[key] == winning]
    tier_lead = lead if lead in tier_keys else next(iter(tier_keys), None)

    def pick(feature: str) -> str | None:
        holding = [key for key in tier_keys if feature in held[key]]
        return tier_lead if tier_lead in holding else next(iter(holding), None)

    # A RES2 without a unit count counts as one unit in a sum.
    counts = {
        key: 1
        if uses[key][2] is None
        and uses[key][0] == MOBILE_HOME_CLASS
        and winning == TIER_HOUSING
        else uses[key][2]
        for key in tier_keys
    }
    everyone = all(count is not None for count in counts.values())
    classes = {uses[key][0] for key in tier_keys} - {None}
    differ = winning == TIER_HOUSING and len(classes) > 1
    source: dict[str, str] = {}
    summed: list[str] = []
    if len(tier_keys) == 1 or (differ and not everyone):
        source = {f: tier_lead for f in _USE_FEATURES if f in held[tier_lead]}
    elif tier_keys:
        if not differ and pick(OCCUPANCY_KEY) is not None:
            source[OCCUPANCY_KEY] = pick(OCCUPANCY_KEY)
        if winning == TIER_NONRESIDENTIAL:
            source.update(
                {
                    f: tier_lead
                    for f in (UNITS_KEY, UNITS_IS_MINIMUM_KEY)
                    if f in held[tier_lead]
                }
            )
        elif everyone:
            summed = tier_keys
    total = sum(counts[key] for key in summed)
    flagged = any(uses[key][3] for key in summed)
    from_count = False
    if summed and winning == TIER_HOUSING and OCCUPANCY_KEY in source:
        lowest, highest = unit_range(held[source[OCCUPANCY_KEY]][OCCUPANCY_KEY])
        if (highest is not None and total > highest) or (
            not flagged and total < lowest
        ):
            del source[OCCUPANCY_KEY]
            from_count = True
    source.pop(OCCUPANCY_GROUP_KEY, None)
    if OCCUPANCY_KEY not in source and pick(OCCUPANCY_GROUP_KEY) is not None:
        source[OCCUPANCY_GROUP_KEY] = pick(OCCUPANCY_GROUP_KEY)
    if UNITS_KEY not in source:
        source.pop(UNITS_IS_MINIMUM_KEY, None)

    folded = {f: held[key][f] for f, key in source.items()}
    if summed:
        folded[UNITS_KEY] = total
        if flagged or any(UNITS_IS_MINIMUM_KEY in held[key] for key in summed):
            folded[UNITS_IS_MINIMUM_KEY] = flagged
    stories = [key for key in keys if STORIES_KEY in held[key]]
    if stories:
        top = max(held[key][STORIES_KEY] for key in stories)
        source[STORIES_KEY] = next(
            key for key in (lead, *stories) if held[key].get(STORIES_KEY) == top
        )
        folded[STORIES_KEY] = top

    # A feature such as YearBuiltStatus states the status of the feature it names,
    # and is kept from the record whose value of that feature is kept.
    every = {f for features in held.values() for f in features}

    def stem(feature: str) -> str:
        base = feature.removesuffix('Status')
        return base if base != feature and base in every else feature

    for key in (lead, *keys):
        for f, value in held[key].items():
            if f not in _USE_FEATURES and stem(f) == f and f not in source:
                source[f] = key
                folded[f] = value
    for f in list(folded):
        status = f'{f}Status'
        if f in (UNITS_KEY, UNITS_IS_MINIMUM_KEY) and summed:
            given = {held[key].get(status) for key in summed}
            if given != {None}:
                folded[status] = given.pop() if len(given) == 1 else 'derived'
        elif status in held[source[f]]:
            folded[status] = held[source[f]][status]

    for key in keys:
        for f, value in held[key].items():
            named = stem(f)
            if named in _USE_FEATURES and tiers.get(key, winning) != winning:
                action = 'lower_tier'
            elif named in (UNITS_KEY, UNITS_IS_MINIMUM_KEY) and key in summed:
                continue
            elif named == OCCUPANCY_KEY and from_count and key in tier_keys:
                action = 'class_from_count'
            elif source.get(named) == key or folded.get(f) == value:
                continue
            else:
                action = 'set_aside'
            kept = folded.get(f)
            rows.append(
                (
                    action,
                    asset_id,
                    key,
                    local_ids[key],
                    f,
                    str(value),
                    None if kept is None else str(kept),
                )
            )
    return folded


def _read_local_record(  # noqa: C901, PLR0911
    features: Mapping[str, Any], observed_class: str | None, join_units: object
) -> _LocalReading:
    """
    Read what a local record's occupancy and unit count make of its footprint.

    The table of the section "Local inputs" of the README beside this module states
    the reading, row by row in the order of the conditions below. ``join_value``
    depends on neither ``observed_class`` nor ``join_units``, so a caller that needs
    only ``join_value``, before the join has run, passes ``None`` for both.

    Args:
        features (Mapping[str, Any]):
            The features of a record that the checks of the local inventory passed.
        observed_class (str | None):
            The footprint's occupancy class from NSI or the derived source, ``None``
            where neither holds one. The reading uses it only for a record without
            an occupancy class whose occupancy group is ``HOUSING``,
            ``NONRESIDENTIAL`` or none, and for such a record it is the occupancy
            class that the NSI join wrote.
        join_units (object):
            The unit count that NSI states for the footprint and the join wrote,
            ``None`` where it wrote none.

    Returns:
        _LocalReading:
            The record's ``join_value``, the occupancy class ``s2.2_nsi_join``
            derives and the record's role in ``s3.3_unit_budget``.
    """
    occupancy, group, units, flagged = _read_local_occupancy(features)
    lower = 'a unit count flagged as a minimum is a lower bound'
    flagged_units = ((UNITS_KEY, 'local', lower), (UNITS_KEY, 'join', lower))
    bin_classes = tuple(BIN_CLASSES.values())
    # The housing occupancy classes that can hold a unit count flagged as a minimum.
    holding = (
        tuple(
            c
            for c in UNIT_COUNT_CLASSES
            if unit_range(c)[1] is None or unit_range(c)[1] >= units
        )
        if flagged
        else ()
    )
    if occupancy is not None:
        counted = units is not None or join_units is not None
        if occupancy in UNIT_COUNT_CLASSES:
            if counted and (occupancy == MOBILE_HOME_CLASS or not flagged):
                return _LocalReading(
                    occupancy,
                    units=None if occupancy == MOBILE_HOME_CLASS else units,
                )
            if flagged:
                return _LocalReading(
                    occupancy,
                    claim=UnitClaim((occupancy,), units),
                    replaced=flagged_units,
                )
            return _LocalReading(occupancy, claim=UnitClaim((occupancy,)))
        if occupancy == MULTI_FAMILY_CLASS:
            if counted and not flagged:
                return _LocalReading(
                    occupancy,
                    derived=(
                        STAGE_S2_2_COUNT_CLASS,
                        count_band(units if units is not None else join_units),
                    ),
                    replaced=(
                        (
                            OCCUPANCY_KEY,
                            'local',
                            'a bare RES3 takes the occupancy class whose band holds '
                            'its unit count',
                        ),
                    ),
                    units=units,
                )
            subclass = (
                OCCUPANCY_KEY,
                'local',
                'a bare RES3 takes the RES3 subclass the unit budget gives it',
            )
            if flagged:
                return _LocalReading(
                    occupancy,
                    claim=UnitClaim(
                        tuple(c for c in holding if c in RES3_CLASSES), units
                    ),
                    replaced=(subclass, *flagged_units),
                )
            return _LocalReading(
                occupancy, claim=UnitClaim(RES3_CLASSES), replaced=(subclass,)
            )
        return _LocalReading(occupancy)
    if group in LODGING_CLASSES:
        return _LocalReading(group, derived=(STAGE_S2_2_GROUP_CLASS, group))
    if group == NONRESIDENTIAL_GROUP:
        return _LocalReading(group, nonresidential=observed_class is None)
    # The group HOUSING or none, where the unit count is the record's own.
    if units is not None and not flagged:
        band = count_band(units)
        return _LocalReading(
            band, derived=(STAGE_S2_2_COUNT_CLASS, band), units=units
        )
    if flagged:
        if observed_class in holding:
            return _LocalReading(
                HOUSING_GROUP,
                claim=UnitClaim((observed_class,), units),
                replaced=flagged_units,
            )
        replaced = flagged_units
        if observed_class is not None:
            replaced = (
                (
                    OCCUPANCY_KEY,
                    'join',
                    'the occupancy class cannot hold the unit count flagged as a '
                    'minimum',
                ),
                *flagged_units,
            )
        return _LocalReading(
            HOUSING_GROUP,
            claim=UnitClaim(tuple(c for c in holding if c in bin_classes), units),
            replaced=replaced,
        )
    if group == HOUSING_GROUP:
        if observed_class is not None and join_units is not None:
            return _LocalReading(group)
        return _LocalReading(
            group,
            claim=UnitClaim(
                (observed_class,) if observed_class is not None else bin_classes
            ),
        )
    return _LocalReading(None, priority=observed_class is None)


def _select_observed_donors(
    inventory: AssetInventory,
    occupancy_source: Mapping[str, str | None],
    reclassed_claims: Collection[str],
    *,
    vector_features: Sequence[str] | None = None,
) -> AssetInventory:
    """
    Select the observed donors of a merged world.

    An observed donor is a footprint that holds a story count and an occupancy class
    from one of :data:`_OCCUPANCY_SOURCE_LABELS`, except a claim whose occupancy
    class the unit budget replaces.

    Args:
        inventory (AssetInventory):
            A merged inventory of one world.
        occupancy_source (Mapping[str, str | None]):
            The source of each asset's occupancy class in ``inventory``, as
            :func:`_read_occupancy_sources` reads it.
        reclassed_claims (Collection[str]):
            The claims whose occupancy class the unit budget replaces, such as a
            bare ``RES3``, as ``s3.3_unit_budget`` reads them.
        vector_features (Sequence[str], optional):
            The features whose values are vectors in the result. ``None`` declares
            those of ``inventory``.

    Returns:
        AssetInventory:
            The donors, the asset objects of ``inventory``, in its order.
    """
    return _select_assets(
        inventory,
        [
            asset_id
            for asset_id, asset in inventory.inventory.items()
            if occupancy_source[asset_id] in _OCCUPANCY_SOURCE_LABELS
            and asset_id not in reclassed_claims
            and not is_missing_value(asset.features.get(STORIES_KEY))
        ],
        vector_features=vector_features,
    )


def _story_number(value: object) -> float | int | None:
    """
    Return the finite number that a stated story count gives, or None.

    Args:
        value (object):
            A story count as a source states it: a number, or text that gives one
            where it is a plain decimal number, surrounding blanks ignored.

    Returns:
        float or int or None:
            The number, or None where ``value`` gives none or one that is not
            finite.
    """
    if isinstance(value, str):
        text = value.strip()
        value = float(text) if _PLAIN_DECIMAL.fullmatch(text) else None
    return stated_number(value)


def _whole_story_count(value: object) -> int | None:
    """
    Return a stated story count as a whole number of one or more, or None.

    Args:
        value (object):
            A story count as a source states it, read by :func:`_story_number`.

    Returns:
        int or None:
            The whole number at or below the number ``value`` gives where that
            number is one or more, otherwise None.
    """
    number = _story_number(value)
    return math.floor(number) if number is not None and number >= 1 else None


def _correct_story_count(
    source: str, asset_id: str, features: dict[str, Any], corrections: list[tuple]
) -> None:
    """
    Read an asset's story count as a whole number of one or more, or remove it.

    Args:
        source (str):
            The label of the source that gives the story count.
        asset_id (str):
            The asset's id.
        features (dict[str, Any]):
            The asset's features, whose ``NumberOfStories`` is changed in place.
        corrections (list[tuple]):
            The rows of ``story_count_corrections``, which receive a row where the
            story count given is not that whole number. A blank string is removed
            without a row.
    """
    stories = features.get(STORIES_KEY)
    if is_missing_value(stories):
        return
    count = _whole_story_count(stories)
    # A blank string is missing, as an empty one is, and no change.
    blank = isinstance(stories, str) and not stories.strip()
    if not blank and (count is None or count != float(stories)):
        corrections.append((source, asset_id, STORIES_KEY, str(stories), count))
    if count is None:
        del features[STORIES_KEY]
    elif count != stories:
        features[STORIES_KEY] = count


def _is_plausible_pair(
    asset_id: object,  # noqa: ARG001
    world: int,  # noqa: ARG001
    features: Mapping[str, Any],
) -> bool:
    """
    Say whether an imputed occupancy class and story count may stand together.

    The validation that :func:`_make_draw_validation` returns calls it with the asset
    id, the world and the features after the copy of a donor's values. It keeps the
    signature the imputer gives ``validate`` and reads only ``features``.

    Args:
        asset_id (object):
            The id of the asset checked, unused.
        world (int):
            The index of the world in which the donor's values were copied, unused.
        features (Mapping[str, Any]):
            The asset's features in that world after the copy.

    Returns:
        bool:
            False where both are present and form an implausible pair, otherwise
            True.
    """
    occupancy = features.get(OCCUPANCY_KEY)
    stories = features.get(STORIES_KEY)
    if is_missing_value(occupancy) or is_missing_value(stories):
        return True
    return not is_implausible(occupancy, stories)


def _make_draw_validation(
    check: Callable[[object, Mapping[str, Any]], bool],
    own_classes: Mapping[str, str] | None = None,
) -> Callable[[object, int, Mapping[str, Any]], bool]:
    """
    Return the validation of a copy at ``s3.1_story_draw`` or ``s4.1_imputation``.

    Args:
        check (Callable[[object, Mapping[str, Any]], bool]):
            The structure type check, from :func:`_make_structure_type_check`.
        own_classes (Mapping[str, str], optional):
            At ``s3.1_story_draw``, the occupancy class each target holds of its own,
            by asset id, which takes the place of the copied one. ``None`` at
            ``s4.1_imputation``.

    Returns:
        Callable[[object, int, Mapping[str, Any]], bool]:
            The function the imputer takes as ``validate``: true where the features
            after the copy, with the target's own occupancy class in place of the
            copied one where it holds one, form a plausible pair
            (:func:`_is_plausible_pair`) and pass ``check``. At ``s3.1_story_draw``
            a target without an occupancy class of its own is not given to
            ``check``, since the occupancy class it copies there is not kept.
    """

    def validate(asset_id: object, world: int, features: Mapping[str, Any]) -> bool:
        if own_classes is not None:
            own = own_classes.get(asset_id)
            if own is None:
                return _is_plausible_pair(asset_id, world, features)
            features = {**features, OCCUPANCY_KEY: own}
        return _is_plausible_pair(asset_id, world, features) and check(
            asset_id, features
        )

    return validate


def _make_structure_type_check(
    inferer: HazusEQStructureTypeInferer,
    design: HazusEQDesignLevelInferer,
    local_types: Mapping[str, str],
) -> Callable[[object, Mapping[str, Any]], bool]:
    """
    Return the structure type check of a draw for a local building type.

    Args:
        inferer (HazusEQStructureTypeInferer):
            The structure type inferer of the study area's state, with the completed
            tables, whose ``yields_structure_type`` answers it.
        design (HazusEQDesignLevelInferer):
            The design level inferer of the design level step, whose ``draw`` gives
            the design level of a year.
        local_types (Mapping[str, str]):
            The general building type of each building whose local record states
            one, by asset id.

    Returns:
        Callable[[object, Mapping[str, Any]], bool]:
            ``check(asset_id, features)``, false where the building has a local
            building type and no structure type, and its occupancy class and story
            count, with its year and its design level, yield no structure type. The
            design level is the one the building holds, or else the one ``design``
            gives its year; without either, any design level counts, and without a
            year any era. It is true for every other building, and where the
            occupancy class or the story count is missing or a value cannot be read,
            which the design level and structure type steps diagnose later.
    """
    # The design level of each year read, which depends on the year alone.
    levels: dict[object, str] = {}

    def check(asset_id: object, features: Mapping[str, Any]) -> bool:
        building_type = local_types.get(asset_id)
        occupancy = features.get(OCCUPANCY_KEY)
        stories = features.get(STORIES_KEY)
        if (
            building_type is None
            or not is_missing_value(features.get(STRUCTURE_TYPE_KEY))
            or is_missing_value(occupancy)
            or is_missing_value(stories)
        ):
            return True
        year = features.get(YEAR_BUILT_KEY)
        if is_missing_value(year):
            year = None
        # A design level the building holds stays, as in the design level step.
        level = features.get(DESIGN_LEVEL_KEY)
        if is_missing_value(level):
            level = None
        try:
            if year is not None and level is None:
                if year not in levels:
                    levels[year] = design.draw(
                        _build_inventory(
                            ['year'],
                            {'year': [[0.0, 0.0]]},
                            {'year': {YEAR_BUILT_KEY: year}},
                        )
                    ).iloc[0]
                level = levels[year]
            return inferer.yields_structure_type(
                occupancy,
                stories,
                building_type,
                year_built=year,
                design_level=level,
                trusted_building_type=True,
            )
        except ValueError:
            return True

    return check


def _name_draw_donors(
    named: AssetInventory,
    draw: AssetInventory,
    drawn_from: Mapping[str, Sequence[object]],
    view: AssetInventory,
    n_worlds: int,
) -> AssetInventory:
    """
    Name the donor of the story count of ``s3.1_story_draw`` among those of s4.1.

    Args:
        named (AssetInventory):
            The donor whose values each target of s4.1 kept, per world, as
            :func:`imputation_donors_from_log` gives it.
        draw (AssetInventory):
            The story counts that ``s3.1_story_draw`` drew, per world, of the
            footprints that hold an occupancy class after the budget in that world
            and that the budget does not pass on: the part
            :data:`STAGE_S3_1_STORY_DRAW`.
        drawn_from (Mapping[str, Sequence[object]]):
            The donor of each story count the early draw gave, per world.
        view (AssetInventory):
            The view :data:`STAGE_S4_1_VIEW`, whose occupancy classes give the tiers
            and whose footprint polygons the buildings that s4.1 did not reach take.
        n_worlds (int):
            The number of worlds computed.

    Returns:
        AssetInventory:
            One asset per building with a donor in some world, in ascending order of
            the id as a string, holding :data:`IMPUTATION_DONOR_KEY` per world: where
            the building kept the drawn story count, the early draw's donor if its
            occupancy class is of the building's tier there, and none otherwise;
            elsewhere the donor of s4.1.
    """

    def per_world(value: object) -> list:
        return list(value) if isinstance(value, list) else [value] * n_worlds

    def find_tier(asset_id: object, world: int) -> str | None:
        asset = view.inventory.get(asset_id)
        occupancy = (
            None
            if asset is None
            else per_world(asset.features.get(OCCUPANCY_KEY))[world]
        )
        return None if is_missing_value(occupancy) else occupancy_tier(occupancy)

    donors = {
        asset_id: per_world(asset.features.get(IMPUTATION_DONOR_KEY))
        for asset_id, asset in named.inventory.items()
    }
    for asset_id, asset in draw.inventory.items():
        for world, stories in enumerate(per_world(asset.features.get(STORIES_KEY))):
            if stories is None:
                continue
            donor = drawn_from[asset_id][world]
            tier = find_tier(asset_id, world)
            donors.setdefault(asset_id, [None] * n_worlds)[world] = (
                donor
                if tier is not None and find_tier(donor, world) == tier
                else None
            )
    ids = sorted(donors, key=str)
    return _build_world_inventory(
        ids,
        {a: (named.inventory.get(a) or view.inventory[a]).coordinates for a in ids},
        {a: {IMPUTATION_DONOR_KEY: donors[a]} for a in ids},
        n_worlds,
    )


def _build_world_inventory(
    ids: Sequence[str],
    coordinates: Mapping[str, Any],
    by_world: Mapping[str, Mapping[str, list]],
    n_worlds: int,
    vector_features: Collection[str] | None = None,
) -> AssetInventory:
    """
    Build an inventory of new assets from values held per world.

    Args:
        ids (Sequence[str]):
            The asset ids, in the order of the inventory.
        coordinates (Mapping[str, Any]):
            The coordinates of each asset.
        by_world (Mapping[str, Mapping[str, list]]):
            By asset id and feature, the value in each world, ``None`` in a world
            without one. An asset without values holds none.
        n_worlds (int):
            The number of worlds computed.
        vector_features (Collection[str] | None, optional):
            The features whose values are vectors, as ``_build_inventory`` takes
            them.

    Returns:
        AssetInventory:
            The inventory, each value one where every world holds the same.
    """
    return _build_inventory(
        ids,
        coordinates,
        {
            asset_id: {
                feature: collapse_realizations(values)
                for feature, values in features.items()
            }
            for asset_id, features in by_world.items()
        },
        n_pw=n_worlds,
        vector_features=vector_features,
    )


def _write_cut_reasons(min_unit_area_sqft: float) -> dict[str, str]:
    """
    Return the reasons the report gives for a value cut to a building's capacity.

    Args:
        min_unit_area_sqft (float):
            The least gross area of a housing unit, in square feet.

    Returns:
        dict[str, str]:
            The reason by feature, for a cut unit count and the occupancy class
            that follows it.
    """
    return {
        UNITS_KEY: 'the unit count is cut to the units its gross area holds at '
        f'{min_unit_area_sqft:g} sq ft per unit',
        OCCUPANCY_KEY: 'the occupancy class follows the unit count cut to its '
        'gross area',
    }


def _fit_claim(claim: UnitClaim, capacity: int) -> UnitClaim:
    """
    Return a claim within a footprint's capacity.

    Args:
        claim (UnitClaim):
            The occupancy classes and least unit count of a footprint's claim.
        capacity (int):
            The footprint's capacity; a capacity of 0 counts as one unit.

    Returns:
        UnitClaim:
            The claim, its least unit count cut to the capacity, and its occupancy
            classes replaced by the occupancy class whose range holds the capacity
            where none has a least unit count within it.
    """
    most = max(capacity, 1)
    classes = claim.classes
    if all(unit_range(occupancy)[0] > most for occupancy in classes):
        classes = (count_band(most),)
    return UnitClaim(classes, min(claim.least, most))


def _build_unit_cut_log(rows: Sequence[tuple]) -> pd.DataFrame:
    """
    Build rows of the log ``unit_cut``.

    Args:
        rows (Sequence[tuple]):
            The rows, in the order of ``_UNIT_CUT_COLUMNS``.

    Returns:
        pandas.DataFrame:
            The rows, with the world as a nullable integer.
    """
    return pd.DataFrame(rows, columns=list(_UNIT_CUT_COLUMNS), dtype=object).astype(
        {'world': 'Int64', 'capacity': int, 'written': bool}
    )


def _read_join_units(features: Mapping[str, Any], source: str | None) -> object:
    """
    Return the unit count NSI states for a footprint, as the NSI join wrote it.

    Args:
        features (Mapping[str, Any]):
            The footprint's values of the join, or of a merged inventory.
        source (str | None):
            The label of the source of its ``NumberOfUnits``.

    Returns:
        object:
            The unit count, cut to the footprint's capacity where the join cut it,
            and ``None`` where the join wrote none or filled it at a midpoint.
    """
    if source == 'nsi' or (
        source == 'derived' and features.get(UNITS_STATUS_KEY) == STATUS_CUT
    ):
        return features.get(UNITS_KEY)
    return None


def _write_coded_values(
    asset_id: str, features: dict[str, Any], values: Mapping[str, Any], label: str
) -> None:
    """
    Write values from one source into a world's merged inventory, with codes.

    Args:
        asset_id (str):
            The asset's id, which an error message names.
        features (dict[str, Any]):
            The asset's features in the merged inventory, its source string included,
            changed in place.
        values (Mapping[str, Any]):
            The values to write, by feature name.
        label (str):
            The label of the source they belong to.

    Raises:
        ValueError:
            If the source string is not one that
            :func:`~brails.types.asset_inventory.read_source_string` reads.
    """
    codes = list(read_source_string(asset_id, features))
    for key, value in values.items():
        features[key] = value
        if key in _CODE_POSITION:
            codes[_CODE_POSITION[key]] = SOURCE_CODES[label]
    features[SOURCE_STRING_KEY] = ''.join(codes)


def _record_boundary(
    region: RegionBoundary | Polygon | MultiPolygon, name: str, identifier: object
) -> dict[str, object]:
    """
    Return the record of where a boundary comes from, for the report's settings.

    Args:
        region (RegionBoundary | Polygon | MultiPolygon):
            The region, as :func:`~brails.utils.region_filter.resolve_region` returns
            it.
        name (str):
            The region's name, as its boundary gives it.
        identifier (object):
            The id the region's boundary gives.

    Returns:
        dict[str, object]:
            :attr:`~brails.types.census_boundary.CensusBoundary.record` for a census
            boundary; ``provider`` ``'osm'`` with the ``name`` and ``osm_id`` for a
            name looked up in OpenStreetMap; ``provider`` ``'polygon'`` otherwise.
    """
    if isinstance(region, CensusBoundary):
        return dict(region.record)
    if getattr(region, 'input_type', None) == 'locationName':
        return {'provider': 'osm', 'name': name, 'osm_id': identifier}
    return {'provider': 'polygon'}


def _find_state(
    boundary: Polygon | MultiPolygon,
    name: str,
    record: Mapping[str, object],
    vintage: int,
    compiler: HazusEQInventoryCompiler | None,
) -> str:
    """
    Return the one state a boundary lies in, after the refusals its state calls for.

    A census boundary lies in the state its record names. Another boundary lies in
    each state that holds at least :data:`STATE_AREA_SHARE` of its area, measured in
    an equal-area projection against the TIGER/Line state polygons. A boundary that
    encloses no area, or that lies in no state or in two, is refused first. Then,
    without ``compiler``, a state the compiler cannot take is refused, and with it,
    what :meth:`HazusEQInventoryCompiler.check_state` refuses, in its order: a state
    other than the compiler's, a state it cannot take with its zone.

    Args:
        boundary (Polygon | MultiPolygon):
            The boundary, in EPSG:4326.
        name (str):
            The region's name, for the error messages.
        record (Mapping[str, object]):
            Where the boundary comes from, as :func:`_record_boundary` returns it.
        vintage (int):
            The year of the TIGER/Line release of the state file.
        compiler (HazusEQInventoryCompiler | None):
            The compiler whose state and seismic zone are checked against each state,
            or ``None`` to check only that the compiler can take it.

    Returns:
        str:
            The state's full name.

    Raises:
        ValueError:
            If the boundary encloses no area; if no state holds
            :data:`STATE_AREA_SHARE` of the area of a boundary that is not a census
            one; or for the refusals above.
    """
    if boundary.area == 0:
        msg = (
            f'The boundary of {name} encloses no area, even as repaired. Pass a '
            'polygon that encloses the place.'
        )
        raise ValueError(msg)
    if record['provider'] == 'census':
        states = [str(record['state'])]
    else:
        frame = read_tiger_file('STATE', 'us', vintage)
        shape = gpd.GeoSeries([boundary], crs=GEOGRAPHIC_CRS).to_crs(_EQUAL_AREA_CRS)
        shares = (
            frame.to_crs(_EQUAL_AREA_CRS).intersection(shape.iloc[0]).area
            / shape.iloc[0].area
        )
        states = frame.loc[shares >= STATE_AREA_SHARE, 'NAME'].tolist()
    if not states:
        msg = (
            f'Less than {STATE_AREA_SHARE:.0%} of the area of {name} lies in any '
            f'state of the TIGER/Line {vintage} state file. Check that the boundary '
            'is in longitude and latitude (EPSG:4326) and lies in the United '
            'States.'
        )
        raise ValueError(msg)
    if len(states) > 1:
        msg = (
            f'{name[0].upper()}{name[1:]} has {STATE_AREA_SHARE:.0%} or more of its '
            f'area in each of {" and ".join(states)}, and a compilation covers one '
            'state. Pass the part of the boundary that lies in one state.'
        )
        raise ValueError(msg)
    (state,) = states
    if compiler is None:
        _check_state(state, None, DEFAULT_DESIGN_LEVEL_METHOD, 0)
    else:
        compiler.check_state(state)
    return state


def _check_local_polygons(records: Mapping[Hashable, Asset]) -> None:  # noqa: C901
    """
    Refuse local records that are not buildings with a valid polygon.

    Args:
        records (Mapping[Hashable, Asset]):
            The local records, by id.

    Raises:
        ValueError:
            If a record has vertices that are not lists of two finite
            floating-point numbers,
            vertices outside longitude and latitude, no polygon that encloses an
            area, or a polygon that is not valid as the compiler reads it, without
            interior rings.
    """
    ids = list(records)
    rings_of, faults, geometries = [], [], []
    for asset_id in ids:
        coordinates = records[asset_id].coordinates
        try:
            rings = (
                coordinates if isinstance(coordinates[0][0], list) else [coordinates]
            )
        except (IndexError, TypeError):
            rings = []
        # Vertices as get_geometry reads them: lists of two floats.
        pairs = all(
            isinstance(vertex, list)
            and len(vertex) == 2  # noqa: PLR2004, a pair
            and all(isinstance(c, float) and math.isfinite(c) for c in vertex)
            for ring in rings
            for vertex in ring
        )
        fault, geometry = None if pairs else 'vertices', None
        if pairs and rings:
            try:
                parts = [Polygon(ring) for ring in rings]
            except ValueError:
                fault = 'a ring Shapely cannot build'
            else:
                # A ring that does not end where it starts is no polygon, as
                # get_geometry reads it.
                if all(ring[0] == ring[-1] for ring in rings):
                    geometry = parts[0] if len(parts) == 1 else MultiPolygon(parts)
                else:
                    fault = 'an outline that is not closed'
        rings_of.append(rings)
        faults.append(fault)
        geometries.append(geometry)
    polygons = np.array(geometries, dtype=object)
    west, south, east, north = shapely.bounds(polygons).T
    passed = (
        shapely.is_valid(polygons)
        & (shapely.area(polygons) > 0)
        & (LONGITUDE_RANGE[0] <= west)
        & (east <= LONGITUDE_RANGE[1])
        & (LATITUDE_RANGE[0] <= south)
        & (north <= LATITUDE_RANGE[1])
    )
    not_pairs, outside, no_polygon, not_valid = [], [], [], []
    for k in np.flatnonzero(~passed):
        asset_id, fault, geometry = ids[k], faults[k], polygons[k]
        if fault == 'vertices':
            not_pairs.append(repr(asset_id))
            continue
        if not rings_of[k]:
            no_polygon.append(repr(asset_id))
            continue
        vertices = np.array([v for ring in rings_of[k] for v in ring], dtype=float)
        reason = fault or shapely.is_valid_reason(geometry)
        if not (
            LONGITUDE_RANGE[0] <= vertices[:, 0].min()
            and vertices[:, 0].max() <= LONGITUDE_RANGE[1]
            and LATITUDE_RANGE[0] <= vertices[:, 1].min()
            and vertices[:, 1].max() <= LATITUDE_RANGE[1]
        ):
            outside.append(repr(asset_id))
        elif not reason.startswith('Self-intersection') and not (
            AssetInventory.has_area(rings_of[k])
        ):
            no_polygon.append(repr(asset_id))
        else:
            not_valid.append(f'{asset_id!r} ({reason})')
    for refused, why in (
        (
            not_pairs,
            'have vertices that are not lists of two finite floating-point numbers',
        ),
        (outside, 'have vertices outside longitude and latitude in WGS84'),
        (no_polygon, 'have no polygon that encloses an area'),
        (
            not_valid,
            'have a polygon that is not valid as the compiler reads it, without '
            'interior rings',
        ),
    ):
        if refused:
            msg = f'{len(refused)} local record(s) {why}: {", ".join(refused[:10])}.'
            raise ValueError(msg)


def _read_park_points(
    extent: BaseGeometry, radius_m: float
) -> tuple[AssetInventory, MobileHomeParkScraper, str]:
    """
    Read the mobile-home park points around the footprints from the HIFLD archive.

    Args:
        extent (BaseGeometry):
            The bounding box of the buildings around which the points are read.
        radius_m (float):
            How far in meters past the bounding box the points are read.

    Returns:
        tuple[AssetInventory, MobileHomeParkScraper, str]:
            The points, the scraper, which holds the marker and the date of the
            archive's write, and the notice that counts the points.

    Raises:
        RuntimeError, requests.exceptions.RequestException:
            If the read fails, with a sentence naming the input that was being read.
    """
    print(
        f'Reading the mobile-home park points within {radius_m:g} m of the '
        "footprints' bounding box from the HIFLD archive."
    )
    area = _widen(extent, radius_m)
    parks = MobileHomeParkScraper()
    try:
        points = parks.get_assets(GeometryRegion(area))
    except (requests.RequestException, RuntimeError) as error:
        msg = (
            'Reading the mobile-home park points from the HIFLD archive '
            f'failed: {error} To compile without the download, give the '
            'points as CompilerInputs.mh_park_points.'
        )
        raise type(error)(msg) from error
    notice = (
        f'{len(points.inventory)} mobile-home park point(s) read from the '
        f"HIFLD archive within {radius_m:g} m of the footprints' bounding "
        f'box, from its write {parks.marker} of {parks.written}.'
    )
    return points, parks, notice


def _read_census_tables(
    scraper: ACSTableScraper,
    names: Sequence[str],
    counties: Sequence[str],
    vintage: int,
) -> tuple[dict[str, pd.DataFrame], str]:
    """
    Read the ACS tables that fill fields of CompilerInputs, for whole counties.

    Args:
        scraper (ACSTableScraper):
            The ACS scraper, holding the checked Census API key.
        names (Sequence[str]):
            The names of the :class:`CompilerInputs` fields to fill. Each is a key of
            :data:`_ACS_TABLE_REQUESTS`, which gives the ACS table and the level read
            for it.
        counties (Sequence[str]):
            The five-digit FIPS codes of the counties whose tables are read.
        vintage (int):
            The last year of the ACS five-year release.

    Returns:
        tuple[dict[str, pandas.DataFrame], str]:
            Each table by its field, in the form the field takes, and the notice
            that names the release, the tables and the counties.

    Raises:
        ValueError, RuntimeError, requests.exceptions.RequestException:
            As :meth:`ACSTableScraper.get_table` raises.
    """
    print(
        f'Reading the ACS {vintage} five-year tables of {", ".join(names)} for the '
        f'counties {", ".join(counties)} from the Census Data API.'
    )
    tables = {}
    for name in names:
        table, level = _ACS_TABLE_REQUESTS[name]
        frame = scraper.get_table(table, level, counties, vintage=vintage)
        if name == 'b25024_block_groups':
            # The budget takes the table with a GEOID column.
            frame = frame.rename_axis(GEOID_COLUMN).reset_index()
        tables[name] = frame
    notice = (
        f'ACS {vintage} five-year tables read from the Census Data API for '
        f'{", ".join(names)}, covering the counties {", ".join(counties)}.'
    )
    return tables, notice


def _widen(geometry: BaseGeometry, meters: float) -> BaseGeometry:
    """
    Return a geometry in EPSG:4326 widened by a distance, in its UTM zone.

    Args:
        geometry (BaseGeometry):
            The geometry, in longitude and latitude.
        meters (float):
            How far to widen the geometry, in meters.

    Returns:
        BaseGeometry:
            The widened geometry, in longitude and latitude.
    """
    series = gpd.GeoSeries([geometry], crs=GEOGRAPHIC_CRS)
    widened = series.to_crs(series.estimate_utm_crs()).buffer(meters)
    return widened.to_crs(GEOGRAPHIC_CRS).iloc[0]


def _check_state(
    state: str, seismic_zone: str | None, design_level_method: str, seed: int
) -> None:
    """
    Raise if the inferers a compilation builds would refuse the state or zone.

    The inferers are built only for the check. Each world builds its own.

    Args:
        state (str):
            The full state name the compilation applies, as the census or the Hazus
            region table names it.
        seismic_zone (str | None):
            The 1997 UBC seismic zone it applies, or ``None`` to check the state
            alone.
        design_level_method (str):
            The design level method of :class:`HazusEQDesignLevelInferer`.
        seed (int):
            The seed the structure type inferer is built with.

    Raises:
        ValueError:
            If :class:`HazusEQStructureTypeInferer` refuses the state with its
            completed tables (a name the Hazus region table does not hold, or a
            state without a RES1 row in every era of its region's tables), or if
            :class:`HazusEQDesignLevelInferer` refuses the state, the zone or the
            method.
        NotImplementedError:
            If the design level method is not implemented.
    """
    state = _HAZUS_STATE_NAMES.get(state, state)
    try:
        HazusEQStructureTypeInferer(state, seed=seed, complete_tables=True)
    except ValueError as error:
        raise ValueError(
            f'The compiler cannot draw structure types for {state}. {error}'
        ) from error
    if seismic_zone is not None:
        HazusEQDesignLevelInferer(design_level_method, state, seismic_zone)


def _study_area_state(
    inputs: CompilerInputs, compiler_state: str | None
) -> str | None:
    """
    Return the state of a study area, as its inputs name it or its block groups lie.

    The first two digits of a block group's GEOID code its state. Inputs that name no
    state take the compiler's where one of their block groups lies in it.

    Args:
        inputs (CompilerInputs):
            The study area's data.
        compiler_state (str | None):
            The state the compiler was built for, or ``None``.

    Returns:
        str | None:
            The full state name, or ``None`` where the inputs name no state and give
            no block groups, or give GEOIDs other than 12-digit strings.

    Raises:
        ValueError:
            If the inputs name a state that is not a full state name; if they name
            none and the block groups lie in two states or more, none of them the
            compiler's; or if they name a state in which no block group lies.
    """
    names = {code: name for code, _, name in STATES}
    if inputs.state is not None and inputs.state not in names.values():
        msg = (
            'CompilerInputs.state must be a full state name as the census names '
            f"it, as in 'California', not {inputs.state!r}."
        )
        raise ValueError(msg)
    if inputs.block_groups is None or inputs.block_groups.empty:
        return inputs.state
    geoids = list(inputs.block_groups['GEOID'])
    # Other GEOIDs are refused, with a message that says how to fix them, where the
    # block groups are checked.
    if not all(
        isinstance(geoid, str)
        and len(geoid) == GEOID_LENGTH
        and geoid.isascii()
        and geoid.isdigit()
        for geoid in geoids
    ):
        return inputs.state
    states = sorted({names.get(geoid[:2], geoid[:2]) for geoid in geoids})
    if inputs.state is None and compiler_state in states:
        return compiler_state
    if inputs.state is None and len(states) > 1:
        msg = (
            f'The block groups of the inputs lie in each of {" and ".join(states)}, '
            'and a compilation covers one state. Name the state of the study area '
            'in CompilerInputs.state.'
        )
        raise ValueError(msg)
    if inputs.state is not None and inputs.state not in states:
        msg = (
            f'The inputs name {inputs.state}, and their block groups lie in '
            f'{" and ".join(states)}. Give the block groups of the study area, or '
            'leave the state to them.'
        )
        raise ValueError(msg)
    return inputs.state or states[0]


class HazusEQInventoryCompiler:
    """
    Compile a Hazus earthquake inventory of one study area over several worlds.

    The section "Hazus earthquake inventory compiler" of the README beside this
    module describes the run, its frozen stages, its worlds and the written file.

    Every constructor argument is stored as an attribute of the same name, read-only
    by convention; ``seed`` holds the seed used, never ``None``, and the options hold
    the mappings as resolved. ``state`` and ``merge_stacked`` keep ``None`` when left
    at it. Each compilation resolves them and records the values applied in its
    summary's settings.
    """

    def __init__(  # noqa: C901
        self,
        *,
        seed: int | None = None,
        n_worlds: int = DEFAULT_N_WORLDS,
        state: str | None = None,
        seismic_zone: str,
        design_level_method: str = DEFAULT_DESIGN_LEVEL_METHOD,
        join_cap_m: float = DEFAULT_JOIN_CAP_M,
        projected_crs: object = None,
        imputer_options: Mapping[str, object] | None = None,
        budget_options: Mapping[str, object] | None = None,
        sampler_options: Mapping[str, object] | None = None,
        merge_stacked: bool | None = None,
        acs_vintage: int = DEFAULT_ACS_VINTAGE,
        block_group_vintage: int = DEFAULT_TIGER_VINTAGE,
        local_overlap_share: float = DEFAULT_LOCAL_OVERLAP_SHARE,
        min_unit_area_sqft: float = MIN_UNIT_AREA_SQFT,
    ) -> None:
        """
        Store the compiler's settings and refuse any that a component would refuse.

        The constructor builds the structure type inferer, the design level inferer,
        the NSI join and the observed-donor imputer from the settings so that each
        can refuse a bad setting. It keeps none of them, since :meth:`compile` builds
        its own. A bad setting therefore raises here, before any data is read, and
        not partway through a compilation. The constructor also loads the input
        schema of :data:`DLML_DATASET`, against which every compilation checks its
        buildings.

        Args:
            seed (int, optional):
                The seed of every component. ``None`` draws one from system entropy.
            n_worlds (int, optional):
                The number of possible worlds :meth:`compile` computes. Defaults to
                :data:`DEFAULT_N_WORLDS`.
            state (str, optional):
                The full state name, as in ``'California'``, which every inferer that
                takes a state receives, under the Hazus region table's name where
                the census names a territory otherwise. The compiler accepts a state
                with a RES1 row in every era of its Hazus region's tables.
                ``None``, the default, applies the state of the
                study area, which :meth:`compile` infers.
            seismic_zone (str):
                The 1997 UBC seismic zone of the study area, which every inferer that
                takes one receives: one of ``'4'``, ``'3'``, ``'2B'``, ``'2A'``,
                ``'1'`` and ``'0'``, and ``'3'`` or ``'4'`` in California.
            design_level_method (str, optional):
                The design level method of :class:`HazusEQDesignLevelInferer`.
            join_cap_m (float, optional):
                The distance cap of the NSI join in meters.
            projected_crs (object, optional):
                The projected CRS of the join's distances, as
                :class:`NSIFootprintJoin` takes it. ``None`` estimates a UTM zone
                from the footprints.
            imputer_options (Mapping[str, object], optional):
                Keyword arguments of :class:`ObservedDonorImputer`, each overriding
                :data:`DEFAULT_IMPUTER_OPTIONS`. The compiler passes the donors
                directly and sets the seed, so ``n_batches`` and ``seed`` are
                refused.
            budget_options (Mapping[str, object], optional):
                Keyword arguments of :class:`ACSUnitBudget` other than its table,
                mobile-home park points, imputer, seed, ``threshold_sqft``,
                ``drop_without_acs``, ``warn_gaps`` and ``min_unit_area_sqft``, which
                the compiler sets.
            sampler_options (Mapping[str, object], optional):
                Keyword arguments of :class:`ACSYearBuiltSampler` other than its
                tables, seed and world, which the compiler passes.
            merge_stacked (bool, optional):
                Whether s1.2 first merges the stacked footprints of one building with
                :class:`StackedFootprintMerge`, in the footprints' height unit, which
                gives the merged footprints new geohash ids and, without a local
                inventory, every other footprint too. The footprints must then be
                Overture footprints with an ``overture_id``, except the local
                polygons and remainders that the merge passes through, as the
                README's section ``s1.2_footprints`` states. ``None``, the default,
                applies the ``merge_stacked`` of :class:`CompilerInputs`.
            acs_vintage (int, optional):
                The last year of the ACS five-year release from which :meth:`compile`
                reads each census table that :class:`CompilerInputs` gives as
                ``None``. Defaults to
                :data:`~brails.scrapers.us_census_scrapers.acs_table_scraper.DEFAULT_ACS_VINTAGE`.
            block_group_vintage (int, optional):
                The year of the TIGER/Line release from which :meth:`compile` reads
                the block groups when :class:`CompilerInputs` gives none. Where the
                census tables are read too, it must be of the decade of
                ``acs_vintage``. Defaults to
                :data:`~brails.constants.DEFAULT_TIGER_VINTAGE`.
            local_overlap_share (float, optional):
                The share of a footprint's area above which the local polygons that
                cover it remove it, used only where ``CompilerInputs.local_polygons``
                is true. It must lie below the stacked merge's ``COPY_IOU``. Defaults
                to :data:`DEFAULT_LOCAL_OVERLAP_SHARE`.
            min_unit_area_sqft (float, optional):
                The least gross area of a housing unit in square feet, which sets
                the unit capacity of a building wherever the compilation cuts a unit
                count, and the capacity the unit budget reads. Defaults to
                :data:`~brails.utils.unit_count_rules.MIN_UNIT_AREA_SQFT`.

        Raises:
            TypeError:
                If ``seed``, ``n_worlds``, ``acs_vintage`` or ``block_group_vintage``
                is not an integer, ``merge_stacked`` is neither a boolean nor
                ``None``, ``local_overlap_share`` is not a real number, an options
                argument is not a mapping, or an options mapping names an argument
                its class does not take or that the compiler sets.
            ValueError:
                If ``n_worlds`` is below 1; if ``local_overlap_share`` is below 0 or
                not below ``COPY_IOU``; if :class:`HazusEQStructureTypeInferer`
                refuses the state with its completed tables (a name the Hazus region
                table does not hold, or a state without a RES1 row in every era);
                if the zone or the
                method is refused by :class:`HazusEQDesignLevelInferer`; if
                ``imputer_options`` holds ``n_batches``; if ``min_unit_area_sqft`` is
                not a finite number above zero; or if the join or the imputer refuses
                its settings.
            NotImplementedError:
                If the design level method is not implemented.
        """
        if seed is None:
            seed = secrets.randbits(64)
        elif isinstance(seed, bool):
            msg = f'seed must be an integer or None, not {seed!r}.'
            raise TypeError(msg)
        if isinstance(n_worlds, bool):
            msg = f'n_worlds must be an integer, not {n_worlds!r}.'
            raise TypeError(msg)
        self.seed = operator.index(seed)
        self.n_worlds = operator.index(n_worlds)
        if self.n_worlds < 1:
            msg = f'n_worlds must be at least 1, not {self.n_worlds}.'
            raise ValueError(msg)
        if merge_stacked is not None and not isinstance(merge_stacked, bool):
            msg = f'merge_stacked must be a boolean or None, not {merge_stacked!r}.'
            raise TypeError(msg)
        self.merge_stacked = merge_stacked
        if isinstance(local_overlap_share, bool) or not isinstance(
            local_overlap_share, numbers.Real
        ):
            msg = (
                f'local_overlap_share must be a number, not {local_overlap_share!r}.'
            )
            raise TypeError(msg)
        if not 0 <= local_overlap_share < COPY_IOU:
            msg = (
                'local_overlap_share must be at least 0 and below '
                f'{COPY_IOU:g}, the share at which the stacked merge reads two '
                f'outlines as copies, not {float(local_overlap_share):g}.'
            )
            raise ValueError(msg)
        self.local_overlap_share = local_overlap_share
        # Refuses a min_unit_area_sqft that is not a finite number above zero.
        unit_capacity(None, min_unit_area_sqft)
        self.min_unit_area_sqft = float(min_unit_area_sqft)
        for name, vintage in (
            ('acs_vintage', acs_vintage),
            ('block_group_vintage', block_group_vintage),
        ):
            if isinstance(vintage, bool) or not isinstance(vintage, int):
                msg = f'{name} must be an integer year, not {vintage!r}.'
                raise TypeError(msg)
        self.acs_vintage = acs_vintage
        self.block_group_vintage = block_group_vintage

        # The zone is checked here against every zone of the tables, and against the
        # state's table here or, without a state, by check_state.
        if str(seismic_zone).upper() not in GENERIC_DESIGN_LEVELS:
            msg = (
                'seismic_zone must be a 1997 UBC seismic zone, one of '
                f'{", ".join(GENERIC_DESIGN_LEVELS)}, not {seismic_zone!r}.'
            )
            raise ValueError(msg)
        seismic_zone = str(seismic_zone).upper()
        if state is not None:
            _check_state(state, seismic_zone, design_level_method, self.seed)
        self.state = state
        self.seismic_zone = seismic_zone
        self.design_level_method = design_level_method

        # Built only to check the cap and the CRS. The run builds its own join.
        NSIFootprintJoin(
            cap_m=join_cap_m, seed=self.seed, projected_crs=projected_crs
        )
        self.join_cap_m = join_cap_m
        self.projected_crs = projected_crs

        if 'n_batches' in (imputer_options or {}):
            msg = (
                'imputer_options must not hold n_batches: the compiler passes '
                'the donors directly and runs the imputer without batch '
                'feedback.'
            )
            raise ValueError(msg)
        resolved = {}
        for name, given, target in (
            ('imputer_options', imputer_options, ObservedDonorImputer),
            ('budget_options', budget_options, ACSUnitBudget),
            ('sampler_options', sampler_options, ACSYearBuiltSampler),
        ):
            if given is not None and not isinstance(given, Mapping):
                msg = f'{name} must be a mapping, not {type(given).__name__}.'
                raise TypeError(msg)
            options = dict(given or {})
            reserved = [key for key in options if key in _RESERVED_OPTIONS[name]]
            accepted = inspect.signature(target).parameters
            unknown = [key for key in options if key not in accepted]
            if reserved or unknown:
                msg = (
                    f'{name} may hold only arguments of {target.__name__} the '
                    f'compiler does not set: {sorted(reserved + unknown)} are '
                    'not among them.'
                )
                raise TypeError(msg)
            resolved[name] = options
        resolved['imputer_options'] = {
            **DEFAULT_IMPUTER_OPTIONS,
            **resolved['imputer_options'],
        }
        # Built only to check the options. The run builds its own imputer.
        ObservedDonorImputer(**resolved['imputer_options'], seed=self.seed)
        # Built here so that a missing schema stops the compiler before a run.
        self._validator = SchemaValidator(DLML_DATASET)
        self.imputer_options = MappingProxyType(resolved['imputer_options'])
        self.budget_options = MappingProxyType(resolved['budget_options'])
        # The distance from the footprints within which park points are read.
        self._mh_park_radius_m = self.budget_options.get(
            'mh_park_radius_m', DEFAULT_MH_PARK_RADIUS_M
        )
        self.sampler_options = MappingProxyType(resolved['sampler_options'])

    def compile_place(
        self,
        place: str | RegionBoundary | Polygon | MultiPolygon,
        *,
        place_source: str = 'census',
        **from_place_options: object,
    ) -> CompilationResult:
        """
        Compile a place from its name or boundary.

        The call is ``compile(CompilerInputs.from_place(place,
        place_source=place_source, compiler=self, **from_place_options))``, so a
        state or zone the compiler would refuse stops it before the footprints are
        read. ``buffer_m`` defaults to the imputer's ``cap_m``. The Census API key is
        checked by both calls. No inputs are kept, so a compilation that fails loses
        the downloads; call :meth:`CompilerInputs.from_place` and :meth:`compile`
        apart to keep them. It raises what those two raise.

        Args:
            place (str | RegionBoundary | Polygon | MultiPolygon):
                The place, as :meth:`CompilerInputs.from_place` takes it.
            place_source (str, optional):
                Where a place name is looked up, as :meth:`CompilerInputs.from_place`
                takes it; checked, and otherwise ignored, for a region that is not a
                place name. Defaults to ``'census'``.
            **from_place_options:
                The other keyword arguments of :meth:`CompilerInputs.from_place`,
                except ``compiler``. ``local``, for example, gives the local
                inventories to compile with the place.

        Returns:
            CompilationResult:
                The compiled inventory of the place, with the report, frozen stages
                and logs of the run.

        Warns:
            UserWarning:
                As :meth:`compile` warns.
        """
        from_place_options.setdefault(
            'buffer_m', self.imputer_options.get('cap_m', DEFAULT_DONOR_CAP_M)
        )
        return self.compile(
            CompilerInputs.from_place(
                place, place_source=place_source, compiler=self, **from_place_options
            )
        )

    def compile(self, inputs: CompilerInputs) -> CompilationResult:  # noqa: C901
        """
        Compile the study area's building inventory over :attr:`n_worlds` worlds.

        The inputs are not modified.

        Args:
            inputs (CompilerInputs):
                The study area's data.

        Returns:
            CompilationResult:
                The compiled inventory, with the report, frozen stages and logs of
                the run.

        Warns:
            UserWarning:
                If the compilation changes story counts of the footprints or
                the NSI points, or floor counts of the parts of merged footprints,
                that are not whole numbers of one or more, counting the changes by
                source.

        Raises:
            TypeError:
                If a footprint's asset id is not a string, the boundary is not a
                Shapely Polygon or MultiPolygon, the notices are not a tuple of
                strings, or the local inventory fails a check that the README's
                section "Local inputs" lists.
            ValueError:
                If the local inventory fails a check that the README's section "Local
                inputs" lists; if no footprint lies inside the boundary, found right
                after ``s1.2_footprints`` and before the census tables are read; if
                the inputs name a state other than by its full name, or name none and
                their block groups lie in two states or more, none of them the
                compiler's, or name a state in which none lies, or if the state of
                the study area is other than the compiler's or one the inferers
                refuse with the compiler's seismic zone, checked before anything is
                read or, for block groups given as ``None``, right after they are
                read; or as the components raise, among them a footprint outside
                every block group and, with ``merge_stacked``, a footprint that is
                not Overture's; or, for a census table given as ``None``, if a store
                holds a value that cannot be a Census API key or a table the year
                sampler reads holds an estimate the Census Bureau does not publish
                where the run reads it; or, where both the census tables and the
                block groups are read, if ``acs_vintage`` and ``block_group_vintage``
                are of different decades.
            LookupError:
                If a census table is given as ``None`` and no Census API key is
                found.
            RuntimeError:
                If a frozen stage changed during the run; or, for a census table
                given as ``None``, if the Census Data API refuses the Census API key
                or answers a request with something other than the table asked; or,
                for park points given as ``None``, if the HIFLD archive shows no
                complete write.
            requests.exceptions.RequestException:
                If the Census API key check or a request for a census table fails, as
                :meth:`~brails.scrapers.ACSTableScraper.get_table` raises, or the
                download of a TIGER/Line file of block groups or of the park points
                fails.
        """
        state, seismic_zone, merge_stacked, notices = self._check_inputs(inputs)

        n_computed = self.n_worlds
        settings = {
            'study_area': inputs.study_area,
            'footprint_release': inputs.footprint_release,
            'height_unit': inputs.height_unit,
            'n_worlds': self.n_worlds,
            'worlds': list(range(n_computed)),
            'state': state,
            'seismic_zone': seismic_zone,
            'design_level_method': self.design_level_method,
            'join_cap_m': self.join_cap_m,
            'projected_crs': None
            if self.projected_crs is None
            else str(self.projected_crs),
            'imputer_options': dict(self.imputer_options),
            'budget_options': dict(self.budget_options),
            'sampler_options': dict(self.sampler_options),
            'merge_stacked': merge_stacked,
            'min_unit_area_sqft': self.min_unit_area_sqft,
        }
        if inputs.local is not None:
            settings['local_overlap_share'] = self.local_overlap_share
        if inputs.local_sources is not None:
            settings['local_sources'] = [dict(s) for s in inputs.local_sources]
        report = CompilationReport(
            self.seed,
            stages=REPORT_STAGES,
            exclusion_categories=EXCLUSION_CATEGORIES,
            settings=settings,
        )
        report.set_world_count(n_computed)
        for notice in notices:
            report.note(notice)
        freeze = StageFreeze()
        sources = _WorldSources(freeze)
        logs: dict[str, pd.DataFrame] = {}
        if inputs.local is not None:
            started = time.perf_counter()
            inputs = self._join_local(inputs, report, logs)
            report.set_timing('s1.1_local_join', time.perf_counter() - started)

        block_groups_read = inputs.block_groups is None
        inputs, acs_scraper = self._read_inputs_before_s1_2(inputs, report)
        if block_groups_read:
            state, _ = self.check_state(
                _study_area_state(inputs, self.state) or self.state
            )
            report.settings['state'] = state
        started = time.perf_counter()
        stories_inferer = StoriesFromHeightInferer(length_unit=inputs.height_unit)
        centroids = self._prepare_footprints(
            inputs,
            sources,
            logs,
            report,
            stories_inferer,
            merge_stacked=merge_stacked,
        )
        boundary_assets = self._select_inside_boundary(inputs, freeze, report)
        report.set_timing(STAGE_S1_2_FOOTPRINTS, time.perf_counter() - started)
        inputs = self._read_and_cut_census_tables(
            inputs, acs_scraper, freeze, report
        )
        floors = (
            {
                asset_id: list(zip(rows['floors'], rows['area_sqft']))
                for asset_id, rows in logs['stacked_floors'].groupby(
                    'asset_id', sort=False
                )
            }
            if 'stacked_floors' in logs
            else {}
        )
        # The plan area of each footprint's outline in square feet, as s6.2 reads it;
        # the join and the budget refuse an outline they cannot read.
        plans = {}
        for asset_id, asset in freeze.read(STAGE_S1_2_FOOTPRINTS).inventory.items():
            try:
                with_area = AssetInventory.has_area(asset.coordinates)
            except ValueError:
                continue
            if with_area:
                plan = (
                    AssetInventory.centroid_and_plan_area(asset.coordinates)[2]
                    / UNIT_TO_METER['ft'] ** 2
                )
                if plan > 0:
                    plans[asset_id] = plan

        started = time.perf_counter()
        stories = self._infer_story_counts(sources, logs, stories_inferer)
        report.set_timing('s2.1_infer_story_counts', time.perf_counter() - started)

        started = time.perf_counter()
        before_cut = self._join_nsi_to_footprints(
            inputs,
            sources,
            logs,
            centroids,
            report,
            n_computed,
            stories.story_counts_for_join,
            plans,
            floors,
        )
        report.set_timing('s2.2_nsi_join', time.perf_counter() - started)
        # The story counts changed at entry, by source and kind, and their warning.
        corrections = logs['story_count_corrections']
        parts = corrections['feature'] == NUM_FLOORS_KEY
        changed = {}
        sentences = []
        for source, name in (
            (
                SPINE_LABEL,
                'footprints and their parts' if parts.any() else 'footprints',
            ),
            ('nsi', 'NSI records'),
        ):
            counts = corrections.loc[corrections['source'] == source, 'count']
            changed[source] = {
                'floored': int(counts.notna().sum()),
                'missing': int(counts.isna().sum()),
            }
            clauses = [
                f'{number} count(s) {what}'
                for number, what in (
                    (changed[source]['floored'], 'were rounded down'),
                    (
                        changed[source]['missing'],
                        'that were below one, infinite or not a number were '
                        'treated as missing',
                    ),
                )
                if number
            ]
            if clauses:
                sentences.append(f'From the {name}, ' + ', and '.join(clauses) + '.')
        if sentences:
            changes = ' and '.join(
                what
                for what, held in (
                    ('story counts', not parts.all()),
                    ('floor counts of the parts of merged footprints', parts.any()),
                )
                if held
            )
            warnings.warn(
                ' '.join(
                    [
                        f'The compilation changed {changes} that were not whole '
                        'numbers of one or more.',
                        *sentences,
                        "The compilation result's log story_count_corrections "
                        'lists each change.',
                    ]
                ),
                UserWarning,
                stacklevel=2,
            )

        started = time.perf_counter()
        heights = self._rank_story_counts(
            sources, centroids, report, n_computed, before_cut, stories
        )
        report.set_timing('s2.3_rank_story_counts', time.perf_counter() - started)
        if inputs.local is not None:
            logs['local_heights'] = heights

        # The early draw, the unit budget and the imputation read world 0 as s2.3
        # leaves it, with the source of each footprint's occupancy class. The draw
        # and s4.1 take the same observed donors, and the budget is given the
        # imputer that s4.1 then runs on the budget's targets.
        started = time.perf_counter()
        merged = sources.merge_world(0)
        occupancy_source = _read_occupancy_sources(merged)
        local_claims = self._read_local_claims(
            inputs, sources, merged, plans, floors
        )
        donors = _select_observed_donors(
            merged,
            occupancy_source,
            local_claims.reclassed_claims,
            vector_features=DEFAULT_VECTOR_FEATURES,
        )
        # The draws of s3.1_story_draw, s4.1 and s4.3 are refused where they leave a
        # local building type no structure type.
        check = _make_structure_type_check(
            HazusEQStructureTypeInferer(state, seed=self.seed, complete_tables=True),
            HazusEQDesignLevelInferer(self.design_level_method, state, seismic_zone),
            {
                asset_id: asset.features[BUILDING_TYPE_KEY]
                for stage in sources.parts['local']
                for asset_id, asset in sources.freeze.read(stage).inventory.items()
                if not is_missing_value(asset.features.get(BUILDING_TYPE_KEY))
            },
        )
        # The reads above are timed with the unit budget.
        read = time.perf_counter() - started
        started = time.perf_counter()
        drawn, drawn_from = self._draw_story_counts(
            logs, report, n_computed, merged, donors, check
        )
        report.set_timing(STAGE_S3_1_STORY_DRAW, time.perf_counter() - started)
        started = time.perf_counter()
        cut = self._cut_units_on_drawn_stories(
            inputs,
            sources,
            logs,
            centroids,
            report,
            n_computed,
            merged,
            local_claims,
            drawn,
            plans,
            floors,
        )
        report.set_timing(STAGE_S3_2_UNIT_CUT, time.perf_counter() - started)
        started = time.perf_counter() - read
        imputer = ObservedDonorImputer(**self.imputer_options, seed=self.seed)
        status = self._allocate_units(
            inputs,
            sources,
            logs,
            centroids,
            report,
            n_computed,
            merged,
            occupancy_source,
            imputer,
            boundary_assets,
            local_claims,
            drawn,
            cut,
            plans,
            floors,
        )
        report.set_timing('s3.3_unit_budget', time.perf_counter() - started)
        started = time.perf_counter()
        imputation = self._impute_from_donors(
            sources,
            logs,
            centroids,
            n_computed,
            merged,
            occupancy_source,
            imputer,
            donors,
            status,
            local_claims,
            report,
            plans,
            floors,
            check,
        )
        report.set_timing('s4.1_imputation', time.perf_counter() - started)
        del merged, donors, drawn, cut
        self._freeze_view(STAGE_S4_1_VIEW, sources, report, n_computed)
        sources.freeze.freeze(
            STAGE_S4_1_DONORS,
            _name_draw_donors(
                imputation_donors_from_log(
                    imputation.log, imputation.targets, n_worlds=n_computed
                ),
                sources.freeze.read(STAGE_S3_1_STORY_DRAW),
                drawn_from,
                sources.freeze.read(STAGE_S4_1_VIEW),
                n_computed,
            ),
        )
        del drawn_from
        imputer = imputation.imputer
        del imputation

        self._draw_residential_years(
            inputs, sources, logs, centroids, report, n_computed
        )
        self._redraw_implausible_pairs(
            sources,
            logs,
            centroids,
            report,
            n_computed,
            imputer,
            stories_inferer,
            check,
        )
        self._assign_structure_in_each_world(
            sources,
            logs,
            centroids,
            report,
            n_computed,
            state=state,
            seismic_zone=seismic_zone,
        )
        self._freeze_view(STAGE_S5_1_VIEW, sources, report, n_computed)
        self._impute_nonresidential_years(
            sources,
            logs,
            centroids,
            report,
            n_computed,
            imputer,
            state=state,
            seismic_zone=seismic_zone,
        )

        self._withhold_replaced_values(sources, centroids)

        # Steps s6.1 to s7.1 run world by world on the world's merged inventory,
        # which s7.1 completes, and each world's results are added to those of the
        # earlier worlds.
        excluded_in = {
            world: set(ids)
            for world, ids in report.exclusions.groupby('world')['asset_id']
        }
        areas, costs, building_types, inventory = (
            AssetInventory(),
            AssetInventory(),
            AssetInventory(),
            AssetInventory(),
        )
        violations, area_rows, value_logs, lacking = [], [], [], []
        # The occupancy class and unit count of each building a local record reached,
        # by asset and world, for the report.
        reached = (
            set() if inputs.local is None else set(logs['local_records']['asset_id'])
        )
        outcomes: dict[tuple[str, int], tuple[object, object]] = {}
        for world in range(n_computed):
            started = time.perf_counter()
            merged = sources.merge_world(world)
            report.set_timing(
                f'{STAGE_S7_1_OUTPUT}_merge',
                time.perf_counter() - started,
                world=world,
            )
            excluded = set(excluded_in.get(world, ()))
            violations.append(self._check_schema(world, merged, excluded, report))
            world_areas = self._compute_gross_areas(
                world, sources, centroids, floors, area_rows, report
            )
            world_costs, value_log = self._impute_replacement_costs(
                world, sources, centroids, imputer, excluded, world_areas, report
            )
            world_building_types = self._derive_building_types(
                world, merged, sources, centroids, excluded, report
            )
            lacking.extend(
                self._assemble_output(
                    world,
                    merged,
                    excluded,
                    world_areas,
                    world_costs,
                    world_building_types,
                    report,
                )
            )
            for asset_id in reached & merged.inventory.keys():
                features = merged.inventory[asset_id].features
                outcomes[asset_id, world] = (
                    features.get(OCCUPANCY_KEY),
                    features.get(UNITS_KEY),
                )
            areas.add_world(world_areas)
            costs.add_world(world_costs)
            building_types.add_world(world_building_types)
            inventory.add_world(merged)
            value_logs.append(value_log)
            del merged

        # s6.1: the schema's violations and the count of each world's refusals.
        logs['schema_check'] = pd.concat(violations, ignore_index=True)
        report.set_schema_check(
            {'dataset': DLML_DATASET}, refused=logs['schema_check']
        )
        # The story counts changed at entry, and the RES1 buildings whose NSI story
        # count s2.3 did not use, as its report rows of world 0 name them.
        actions = report.records
        above = actions[
            (actions['stage'] == 's2.3_rank_story_counts')
            & (actions['world'] == 0)
            & actions['reason'].isin(
                [_NSI_ABOVE_MAX_HEIGHT_REASON, _NSI_ABOVE_MAX_REASON]
            )
        ]
        report.set_story_counts(
            changed,
            NSI_STORIES_MAX,
            pd.DataFrame(
                zip(
                    above['asset_id'],
                    above['reason'] == _NSI_ABOVE_MAX_HEIGHT_REASON,
                ),
                columns=STORY_COUNT_RES1_COLUMNS,
            ),
        )
        # s6.2: the source of each area, in every world.
        logs['gross_area'] = pd.DataFrame(
            area_rows, columns=['asset_id', 'world', 'area_source']
        ).astype({'asset_id': object, 'area_source': 'category'})
        # s6.3: the value imputer's log of every world.
        logs['value'] = pd.concat(value_logs, ignore_index=True)
        # s7.1: the default properties compiled buildings lack.
        logs[MISSING_DEFAULTS_LOG] = pd.DataFrame(
            lacking, columns=['asset_id', 'world', 'property'], dtype=object
        )
        if lacking:
            of_inside = (
                ''
                if boundary_assets is None
                else f', {sum(a in boundary_assets for a, _, _ in lacking)} of them '
                'of buildings inside the boundary'
            )
            report.note(
                f'{len(lacking)} default value(s) that apply to compiled '
                f'buildings are missing{of_inside}; the log {MISSING_DEFAULTS_LOG} '
                'names them, and write refuses '
                + (
                    'the file.'
                    if boundary_assets is None
                    else 'a file that holds them.'
                )
            )
        # The stages of s6.2 to s7.1, over the worlds.
        for stage, assembled in (
            (STAGE_S6_2_GROSS_AREA, areas),
            (STAGE_S6_3_REPLACEMENT_COST, costs),
            (STAGE_S6_4_BUILDING_TYPE, building_types),
            (STAGE_S7_1_OUTPUT, inventory),
        ):
            started = time.perf_counter()
            freeze.freeze(stage, assembled)
            report.set_timing(f'{stage}_freeze', time.perf_counter() - started)
        if inputs.local is not None:
            self._report_local(inputs, sources, logs, report, outcomes, n_computed)
        self._report_unit_maximum(sources, logs, report, outcomes, n_computed)

        started = time.perf_counter()
        manifest = freeze.manifest()
        report.set_timing('manifest', time.perf_counter() - started)
        report.set_manifest_stages(entry['stage'] for entry in manifest['stages'])
        inside = inventory
        if boundary_assets is not None:
            inside = _select_assets(
                inventory,
                [a for a in inventory.inventory if a in boundary_assets],
                n_pw=inventory.n_pw,
            )
        return CompilationResult(
            inventory=inside,
            report=report,
            freeze=freeze,
            manifest=manifest,
            logs=MappingProxyType(logs),
            seed=self.seed,
            area_inventory=inventory,
            boundary_assets=boundary_assets,
        )

    def _check_inputs(
        self, inputs: CompilerInputs
    ) -> tuple[str, str, bool, list[str]]:
        """
        Refuse inputs the compiler cannot compile, and resolve its settings for them.

        It runs before anything is read.

        Args:
            inputs (CompilerInputs):
                The study area's data.

        Returns:
            tuple[str | None, str, bool, list[str]]:
                The state, the seismic zone and ``merge_stacked`` the compilation
                applies, and the notices of the inputs for the report. The state is
                ``None`` where neither the compiler nor the inputs name one and the
                inputs give no block groups, whose state :meth:`compile` checks once
                it has read them.

        Raises:
            TypeError:
                If a footprint's asset id is not a string, the boundary is not a
                Shapely Polygon or MultiPolygon, the notices are not a tuple of
                strings, or as :meth:`_check_local` raises.
            ValueError:
                As :meth:`_check_local`, :func:`_study_area_state` or
                :meth:`check_state` raises.
        """
        not_strings = [
            a for a in inputs.footprints.inventory if not isinstance(a, str)
        ]
        if not_strings:
            msg = f'Footprint asset ids must be strings, not {not_strings[:10]!r}.'
            raise TypeError(msg)
        if not isinstance(inputs.boundary, (Polygon, MultiPolygon, type(None))):
            msg = (
                'The boundary must be a Shapely Polygon or MultiPolygon, not '
                f'{type(inputs.boundary).__name__}.'
            )
            raise TypeError(msg)
        if not isinstance(inputs.notices, tuple) or not all(
            isinstance(notice, str) for notice in inputs.notices
        ):
            msg = (
                'CompilerInputs.notices must be a tuple of strings, not '
                f'{inputs.notices!r}.'
            )
            raise TypeError(msg)
        named = _study_area_state(inputs, self.state) or self.state
        state, seismic_zone = (
            (None, self.seismic_zone) if named is None else self.check_state(named)
        )
        merge_stacked = (
            inputs.merge_stacked
            if self.merge_stacked is None
            else self.merge_stacked
        )
        if inputs.local is not None:
            self._check_local(inputs)
        return state, seismic_zone, merge_stacked, list(inputs.notices)

    @staticmethod
    def _check_local(inputs: CompilerInputs) -> None:  # noqa: C901
        """
        Refuse a local inventory the compiler cannot take.

        Args:
            inputs (CompilerInputs):
                The study area's data, with a local inventory.

        Raises:
            TypeError:
                If the local inventory is not an ``AssetInventory`` or holds an
                asset id that is not a string.
            ValueError:
                If the local inventory holds more than one possible world, a feature
                of :data:`RESERVED_LOCAL_FEATURES`, an ``OccupancyClass`` that the
                Hazus tables do not hold, an ``OccupancyGroup`` outside
                :data:`OCCUPANCY_GROUPS` or one that contradicts the record's
                ``OccupancyClass``, a story count or unit count that is not a whole
                number of 1 or more, a ``NumberOfUnitsIsMinimum`` that is not a bool,
                or a unit count outside the range of its housing occupancy class; if,
                read by the ids of the footprints, it holds a record whose id no
                footprint holds; or if, read by polygon, it holds a record with
                vertices outside longitude and latitude, without a polygon that
                encloses an area, or with a polygon that is not valid.
        """
        local = inputs.local
        if not isinstance(local, AssetInventory):
            msg = (
                'CompilerInputs.local must be an AssetInventory, not '
                f'{type(local).__name__}.'
            )
            raise TypeError(msg)
        not_strings = [a for a in local.inventory if not isinstance(a, str)]
        if not_strings:
            msg = f'Local asset ids must be strings, not {not_strings[:10]!r}.'
            raise TypeError(msg)
        if local.n_pw != 1:
            msg = (
                f'The local inventory holds {local.n_pw} possible worlds, but a '
                'local value is the same in every world.'
            )
            raise ValueError(msg)
        records = sorted(local.inventory.items())
        reserved = sorted(
            {key for _, asset in records for key in asset.features}
            & set(RESERVED_LOCAL_FEATURES)
        )
        if reserved:
            msg = (
                f'The local inventory holds {reserved}, which the compiler writes '
                'for values of its own.'
            )
            raise ValueError(msg)

        # The Hazus replacement cost table's occupancy classes and the bare RES3.
        classes = (*get_hazus_base_replacement_cost()[0], MULTI_FAMILY_CLASS)
        not_classes = [
            asset.features[OCCUPANCY_KEY]
            for _, asset in records
            if not is_missing_value(asset.features.get(OCCUPANCY_KEY))
            and asset.features[OCCUPANCY_KEY] not in classes
        ]
        if not_classes:
            msg = (
                f'{len(not_classes)} local record(s) hold an OccupancyClass that is '
                'not an occupancy class of the Hazus tables: '
                f'{", ".join(sorted({repr(value) for value in not_classes})[:10])}.'
            )
            raise ValueError(msg)
        unknown = [
            asset.features[OCCUPANCY_GROUP_KEY]
            for _, asset in records
            if not is_missing_value(asset.features.get(OCCUPANCY_GROUP_KEY))
            and asset.features[OCCUPANCY_GROUP_KEY] not in OCCUPANCY_GROUPS
        ]
        if unknown:
            msg = (
                f'{len(unknown)} local record(s) hold an OccupancyGroup other than '
                f'{", ".join(OCCUPANCY_GROUPS[:-1])} and {OCCUPANCY_GROUPS[-1]}: '
                f'{", ".join(sorted({repr(group) for group in unknown})[:10])}.'
            )
            raise ValueError(msg)
        contradictions = []
        for asset_id, asset in records:
            occupancy = asset.features.get(OCCUPANCY_KEY)
            group = asset.features.get(OCCUPANCY_GROUP_KEY)
            if is_missing_value(occupancy) or is_missing_value(group):
                continue
            # the occupancy group of the record's occupancy class
            if group != (
                HOUSING_GROUP
                if occupancy in HOUSING_CLASSES
                else occupancy
                if occupancy in LODGING_CLASSES
                else NONRESIDENTIAL_GROUP
            ):
                contradictions.append(f'{asset_id} ({occupancy}, {group})')
        if contradictions:
            msg = (
                f'{len(contradictions)} local record(s) hold an OccupancyGroup that '
                'contradicts their OccupancyClass: '
                f'{", ".join(contradictions[:10])}.'
            )
            raise ValueError(msg)
        for key, noun in ((STORIES_KEY, 'story count'), (UNITS_KEY, 'unit count')):
            not_whole = []
            for asset_id, asset in records:
                value = asset.features.get(key)
                if is_missing_value(value):
                    continue
                number = stated_number(value)
                if number is None or number < 1 or number % 1:
                    not_whole.append(f'{asset_id} ({value!r})')
            if not_whole:
                msg = (
                    f'{len(not_whole)} local record(s) hold a {noun} that is not a '
                    f'whole number of 1 or more: {", ".join(not_whole[:10])}.'
                )
                raise ValueError(msg)
        not_bools = []
        for asset_id, asset in records:
            flag = asset.features.get(UNITS_IS_MINIMUM_KEY)
            if not is_missing_value(flag) and not isinstance(flag, (bool, np.bool_)):
                not_bools.append(f'{asset_id} ({flag!r})')
        if not_bools:
            msg = (
                f'{len(not_bools)} local record(s) hold a NumberOfUnitsIsMinimum '
                f'that is neither true nor false: {", ".join(not_bools[:10])}.'
            )
            raise ValueError(msg)

        # Records whose unit count lies outside the range of their housing
        # occupancy class.
        out_of_range = []
        for asset_id, asset in records:
            features = asset.features
            occupancy = features.get(OCCUPANCY_KEY)
            units = stated_number(features.get(UNITS_KEY))
            if occupancy not in HOUSING_CLASSES or units is None:
                continue
            least, greatest = unit_range(occupancy)
            flag = features.get(UNITS_IS_MINIMUM_KEY)
            flagged = isinstance(flag, (bool, np.bool_)) and flag
            if (greatest is not None and units > greatest) or (
                units < least and not flagged
            ):
                out_of_range.append(f'{asset_id} ({occupancy}, {units:.15g})')
        if out_of_range:
            msg = (
                f'{len(out_of_range)} local record(s) hold a unit count outside the '
                'range of their occupancy class: '
                f'{", ".join(out_of_range[:10])}. A unit count on RES1 or RES2 '
                'is 1, a unit count on RES3A to RES3F lies in the band of its '
                'occupancy class, and a unit count on a bare RES3 is at least 2. A '
                'unit count flagged by NumberOfUnitsIsMinimum may lie below that '
                'range, not above it.'
            )
            raise ValueError(msg)

        if not inputs.local_polygons:
            stray = sorted(set(local.inventory) - set(inputs.footprints.inventory))
            if stray:
                msg = (
                    f'The local inventory holds {len(stray)} record(s) whose ids no '
                    f'footprint holds: {stray[:10]!r}. Its records are read as '
                    'values of the footprints with those ids.'
                )
                raise ValueError(msg)
            return
        _check_local_polygons(dict(records))

    def check_state(self, named: str) -> tuple[str, str]:
        """
        Return the state and the seismic zone a compilation of a study area applies.

        The state is the one the study area is in, which must be the compiler's where
        it was given one, and the zone is the compiler's. :meth:`compile` calls it
        for the state of its inputs, and :meth:`CompilerInputs.from_place` for the
        state of the place when given the compiler.

        Args:
            named (str):
                The state the study area is in, such as the inputs name or their
                block groups lie in.

        Returns:
            tuple[str, str]:
                The full state name, as the Hazus region table names it, and the 1997
                UBC seismic zone.

        Raises:
            ValueError:
                In this order: if the compiler's state and ``named`` differ; and for
                a compiler built without a state, if the inferers refuse ``named``
                with the zone.
        """
        state = _HAZUS_STATE_NAMES.get(named, named)
        if self.state is not None and state != _HAZUS_STATE_NAMES.get(
            self.state, self.state
        ):
            msg = (
                f'The compiler was built for {self.state} and the study area is in '
                f'{named}. Build the compiler without a state, and it takes the '
                'state of the study area.'
            )
            raise ValueError(msg)
        # The constructor checked the compiler's state with the zone.
        if self.state is None:
            _check_state(
                state, self.seismic_zone, self.design_level_method, self.seed
            )
        return state, self.seismic_zone

    def _join_local(  # noqa: C901
        self,
        inputs: CompilerInputs,
        report: CompilationReport,
        logs: dict[str, pd.DataFrame],
    ) -> CompilerInputs:
        """
        Join a local inventory read by polygon with the footprints, before s1.2.

        A local inventory read by id is only logged.

        Args:
            inputs (CompilerInputs):
                The study area's data, with a local inventory.
            report (CompilationReport):
                The report, which receives the join's notices.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``local_records`` and, with
                ``local_polygons``, ``local_overlaps``.

        Returns:
            CompilerInputs:
                With ``local_polygons``, a copy of the inputs whose footprints are
                the joined set and whose local inventory is keyed by the joined asset
                ids; otherwise the inputs.

        Raises:
            ValueError:
                If two local polygons have equal outlines.
        """
        local = inputs.local.inventory
        if not inputs.local_polygons:
            logs['local_records'] = pd.DataFrame(
                [(a, a, a, 'id', a, None, False) for a in local],
                columns=_LOCAL_RECORDS_COLUMNS,
                dtype=object,
            ).astype({'rekeyed': bool})
            return inputs

        footprints = inputs.footprints.inventory
        source_ids = list(footprints)
        record_ids = list(local)
        # Normalized outlines are compared vertex by vertex, as the asset id ranking
        # of brails/utils/asset_id.py compares them, so that the join and the ids
        # agree on which outlines are equal: a repeated vertex makes two outlines
        # differ in both.
        sources = shapely.normalize(
            [footprints[a].get_geometry() or Polygon() for a in source_ids]
        )
        polygons = shapely.normalize([local[a].get_geometry() for a in record_ids])
        same_outline: dict[bytes, list[str]] = {}
        for record_id, polygon in zip(record_ids, polygons):
            same_outline.setdefault(polygon.wkb, []).append(record_id)
        shared = [sorted(ids) for ids in same_outline.values() if len(ids) > 1]
        if shared:
            msg = (
                f'{sum(len(ids) for ids in shared)} local record(s) share their '
                'outline with another, so the join cannot tell which of them is '
                'the building: '
                + ', '.join('(' + ', '.join(ids) + ')' for ids in shared[:10])
                + '.'
            )
            raise ValueError(msg)

        source_overture = [
            None
            if is_missing_value(footprints[a].features.get(OVERTURE_ID_KEY))
            else footprints[a].features[OVERTURE_ID_KEY]
            for a in source_ids
        ]
        record_overture = [
            None
            if is_missing_value(local[a].features.get(OVERTURE_ID_KEY))
            else local[a].features[OVERTURE_ID_KEY]
            for a in record_ids
        ]
        source_outline: dict[bytes, list[int]] = {}
        named: dict[str, list[int]] = {}
        for j, geometry in enumerate(sources):
            source_outline.setdefault(geometry.wkb, []).append(j)
            if source_overture[j] is not None:
                named.setdefault(source_overture[j], []).append(j)
        touching: dict[int, list[int]] = {}
        touched: dict[int, list[int]] = {}
        for i, j in zip(
            *shapely.STRtree(sources).query(polygons, predicate='intersects')
        ):
            touching.setdefault(int(j), []).append(int(i))
            touched.setdefault(int(i), []).append(int(j))

        matches = []
        not_touched = 0
        for i, polygon in enumerate(polygons):
            equal = source_outline.get(polygon.wkb, [])
            by_overture = [
                j
                for j in touched.get(i, [])
                if record_overture[i] is not None
                and source_overture[j] == record_overture[i]
            ]
            if equal:
                matches.append((min(equal, key=source_ids.__getitem__), 'outline'))
            elif by_overture:
                matches.append(
                    (min(by_overture, key=source_ids.__getitem__), 'overture_id')
                )
            else:
                matches.append((None, None))
            if not by_overture and record_overture[i] in named:
                not_touched += 1

        share = self.local_overlap_share
        local_outlines = set(same_outline)
        rows = []
        removed = {}
        remainders = []
        surrounding = 0
        for j in sorted(
            set(touching).union(*(named.get(o, []) for o in record_overture))
        ):
            near = touching.get(j, [])
            union = shapely.union_all(polygons[near])
            area = sources[j].area
            covered = sources[j].intersection(union).area / area if area else 0.0
            if sources[j].wkb in local_outlines:
                removed[j] = 'outline'
            elif source_overture[j] is not None and any(
                record_overture[i] == source_overture[j] for i in near
            ):
                removed[j] = 'overture_id'
            elif covered > share:
                removed[j] = 'overlap'
            pieces = []
            if removed.get(j) == 'overture_id':
                for part in shapely.get_parts(sources[j].difference(union)):
                    if not isinstance(part, Polygon) or part.is_empty:
                        continue
                    ring = [[x, y] for x, y in part.exterior.coords]
                    sqft = (
                        AssetInventory.centroid_and_plan_area(ring)[2]
                        - sum(
                            AssetInventory.centroid_and_plan_area(list(hole.coords))[
                                2
                            ]
                            for hole in part.interiors
                        )
                    ) / UNIT_TO_METER['ft'] ** 2
                    # A footprint holds no interior ring, and this part's outline
                    # would cover the local polygon inside it again.
                    if sqft >= DEFAULT_MIN_AREA_SQFT and part.interiors:
                        surrounding += 1
                    elif sqft >= DEFAULT_MIN_AREA_SQFT:
                        pieces.append(len(remainders))
                        remainders.append(
                            (
                                ring,
                                {
                                    **deepcopy(footprints[source_ids[j]].features),
                                    FOOTPRINT_EDIT_KEY: REMAINDER_EDIT,
                                },
                            )
                        )
            plan_sqft = (
                AssetInventory.centroid_and_plan_area(
                    footprints[source_ids[j]].coordinates
                )[2]
                / UNIT_TO_METER['ft'] ** 2
            )
            rows.append(
                [
                    source_ids[j],
                    source_overture[j],
                    covered,
                    plan_sqft * (1 - covered),
                    removed.get(j),
                    pieces,
                ]
            )

        spines = []
        parts = []
        for record_id, (match, _) in zip(record_ids, matches):
            record = local[record_id].features
            own_height = not is_missing_value(record.get(HEIGHT_KEY))
            spine = (
                {}
                if match is None
                else {
                    key: deepcopy(value)
                    for key, value in footprints[source_ids[match]].features.items()
                    if not (own_height and key in _HEIGHT_FEATURES)
                }
            )
            part = {}
            for key, value in record.items():
                if key not in _LOCAL_PROVENANCE and key not in _LOCAL_HEIGHT_NAMES:
                    part[key] = deepcopy(value)
                elif not is_missing_value(value):
                    target = spine if key in _LOCAL_PROVENANCE else part
                    target[_LOCAL_HEIGHT_NAMES.get(key, key)] = deepcopy(value)
            for key, fallback in (
                (FOOTPRINT_PROVIDER_KEY, LOCAL_PROVIDER),
                (_TYPE_KEY, 'building'),
            ):
                if is_missing_value(spine.get(key)):
                    spine[key] = fallback
            spine[LOCAL_ASSET_ID_KEY] = record_id
            spines.append(spine)
            parts.append(part)

        kept = [a for j, a in enumerate(source_ids) if j not in removed]
        held = set(kept)
        geometries = [
            *(footprints[a].coordinates for a in kept),
            *(local[a].coordinates for a in record_ids),
            *(ring for ring, _ in remainders),
        ]
        keys = [
            *kept,
            *(None if a in held else a for a in record_ids),
            *(None for _ in remainders),
        ]
        if None in keys:
            features = [
                *(footprints[a].features for a in kept),
                *spines,
                *(features for _, features in remainders),
            ]
            ids = assign_asset_ids(
                geometries,
                [
                    None
                    if is_missing_value(f.get(OVERTURE_ID_KEY))
                    else str(f[OVERTURE_ID_KEY])
                    for f in features
                ],
            ).ids
            held.update(key for key in keys if key is not None)
            for position, given in enumerate(keys):
                if given is None:
                    key = ids[position]
                    if key in held:
                        key = assign_free_ranked_id(geometries[position], held)['id']
                    held.add(key)
                    keys[position] = key
        local_keys = keys[len(kept) : len(kept) + len(record_ids)]
        remainder_keys = keys[len(kept) + len(record_ids) :]

        joined = AssetInventory(vector_features=inputs.footprints.vector_features)
        joined.inventory = {a: footprints[a] for a in kept}
        for key, record_id, spine in zip(local_keys, record_ids, spines):
            joined.inventory[key] = Asset(
                key, deepcopy(local[record_id].coordinates), spine
            )
        for key, (ring, features) in zip(remainder_keys, remainders):
            joined.inventory[key] = Asset(key, ring, features)
        keyed = AssetInventory(vector_features=inputs.local.vector_features)
        keyed.inventory = {
            key: Asset(key, deepcopy(local[record_id].coordinates), part)
            for key, record_id, part in zip(local_keys, record_ids, parts)
        }

        logs['local_records'] = pd.DataFrame(
            [
                (
                    record_id,
                    key,
                    key,
                    'polygon',
                    None if match is None else source_ids[match],
                    rule,
                    key != record_id,
                )
                for record_id, key, (match, rule) in zip(
                    record_ids, local_keys, matches
                )
            ],
            columns=_LOCAL_RECORDS_COLUMNS,
            dtype=object,
        ).astype({'rekeyed': bool})
        for row in rows:
            row[5] = ';'.join(remainder_keys[k] for k in row[5]) or None
        logs['local_overlaps'] = pd.DataFrame(
            rows,
            columns=[
                'asset_id',
                'overture_id',
                'covered_share',
                'uncovered_sqft',
                'removed_by',
                'remainder_ids',
            ],
        ).astype(
            {
                'asset_id': object,
                'overture_id': object,
                'covered_share': float,
                'uncovered_sqft': float,
                'removed_by': object,
                'remainder_ids': object,
            }
        )

        rules = Counter(removed.values())
        if record_ids:
            report.note(
                f'Local polygons: {len(record_ids)} local record(s) join the '
                f'footprints. {rules["outline"]} footprint(s) were removed by an '
                f'equal outline, {rules["overture_id"]} by their Overture id and '
                f'{rules["overlap"]} because local polygons cover more than '
                f'{share:g} of their area, and '
                f'{sum(j not in removed for j in touching)} that the local polygons '
                f'touch were kept. {len(remainders)} part(s) of footprints removed '
                'by their Overture id returned as footprints of their own.'
                + (
                    f' {surrounding} such part(s) of {DEFAULT_MIN_AREA_SQFT:g} sq '
                    'ft or more surround a local polygon and did not return, since '
                    'a footprint holds no interior ring.'
                    if surrounding
                    else ''
                )
            )
        rekeyed = sum(key != a for key, a in zip(local_keys, record_ids))
        if rekeyed:
            report.note(
                f'{rekeyed} local record(s) were given a new asset id because their '
                'id was held by a footprint kept; the log local_records names them.'
            )
        releases = sorted(
            {
                str(local[a].features[FOOTPRINT_RELEASE_KEY])
                for a in record_ids
                if not is_missing_value(local[a].features.get(FOOTPRINT_RELEASE_KEY))
            }
        )
        release = (
            None
            if inputs.footprint_release is None
            else f'{OVERTURE_PROVIDER}_{inputs.footprint_release}'
        )
        if release is not None and set(releases) - {release}:
            report.note(
                f'The local polygons name the footprint release(s) '
                f'{", ".join(releases)}, and the footprints of the run are of '
                f'{release}.'
            )
        if not_touched:
            report.note(
                f'{not_touched} local record(s) name an Overture id whose footprint '
                'they do not touch; the id was not used to join them.'
            )
        return inputs._replace(footprints=joined, local=keyed)

    @staticmethod
    def _fold_local_inventory(
        inputs: CompilerInputs,
        merged: StackedMergeResult,
        logs: dict[str, pd.DataFrame],
        rows: list[tuple],
    ) -> AssetInventory:
        """
        Key the local records by the stacked merge's assets, one record per asset.

        Args:
            inputs (CompilerInputs):
                The study area's data, with a local inventory keyed as the footprints
                the merge read.
            merged (StackedMergeResult):
                The stacked merge of those footprints. A merged footprint receives
                ``LocalAssetId`` where the records are read by polygon.
            logs (dict[str, pandas.DataFrame]):
                The logs, whose ``local_records`` take the asset id each record
                reaches.
            rows (list[tuple]):
                The rows of the log ``stacked_local_fold``, which receive the local
                values the folded records do not keep.

        Returns:
            AssetInventory:
                The local inventory keyed by the merged footprints, the records of
                the parts of a merged footprint folded into one.

        Raises:
            RuntimeError:
                If a folded record is keyed by no footprint of the merge.
        """
        parts = merged.parts
        reached = dict(zip(parts['input_asset_id'], parts['asset_id']))
        area = dict(zip(parts['input_asset_id'], parts['plan_area_m2']))
        # A merged footprint's head is that of its stack, or the copy kept.
        heads = {}
        for asset_id, rule, key, is_head in zip(
            parts['asset_id'],
            parts['rule'],
            parts['input_asset_id'],
            parts['is_head'],
        ):
            if is_head and (rule == RULE_STACKED or asset_id not in heads):
                heads[asset_id] = key
        records = logs['local_records']
        local_ids = dict(zip(records['joined_asset_id'], records['local_id']))
        groups: dict[str, list[str]] = {}
        for key in inputs.local.inventory:
            groups.setdefault(reached.get(key, key), []).append(key)

        folded = AssetInventory(vector_features=inputs.local.vector_features)
        for asset_id, keys in groups.items():
            record = deepcopy(inputs.local.inventory[keys[0]])
            if len(keys) > 1:
                keys.sort(key=lambda key: (-area[key], key))
                record.features = _fold_local_records(
                    asset_id,
                    [
                        (key, local_ids[key], inputs.local.inventory[key].features)
                        for key in keys
                    ],
                    heads[asset_id],
                    rows,
                )
            folded.add_asset(asset_id, record)
            if inputs.local_polygons and asset_id in merged.inventory.inventory:
                merged.inventory.inventory[asset_id].features[LOCAL_ASSET_ID_KEY] = (
                    ';'.join(sorted(local_ids[key] for key in keys))
                )
        records['asset_id'] = pd.Series(
            [reached.get(key, key) for key in records['joined_asset_id']],
            index=records.index,
            dtype=object,
        )
        missing = sorted(set(folded.inventory) - set(merged.inventory.inventory))
        if missing:
            msg = (
                f'The stacked merge left {len(missing)} local record(s) without a '
                f'footprint: {", ".join(missing[:10])}.'
            )
            raise RuntimeError(msg)
        return folded

    def _report_unit_maximum(
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        report: CompilationReport,
        outcomes: Mapping[tuple[str, int], tuple[object, object]],
        n_computed: int,
    ) -> None:
        """
        Report the cuts, the points left without room and the units over capacity.

        Args:
            sources (_WorldSources):
                The sources of the run, whose local records are read.
            logs (dict[str, pandas.DataFrame]):
                The logs of the run, whose ``unit_cut``, ``join_unlinked``,
                ``budget_gaps``, ``local_records`` and ``stacked_parts`` are read.
            report (CompilationReport):
                The report, which receives the counts of the unit maximum.
            outcomes (Mapping[tuple[str, int], tuple[object, object]]):
                The occupancy class and unit count of each building a local record
                reached, by asset and world.
            n_computed (int):
                The number of worlds computed.
        """
        unit_cut = logs['unit_cut']
        nsi = unit_cut[(unit_cut['origin'] == 'nsi') & unit_cut['written']]
        rows = []
        if STAGE_S1_2_LOCAL in sources.parts['local']:
            local = sources.freeze.read(STAGE_S1_2_LOCAL).inventory
            # The local record of each building. A merged footprint whose records
            # were folded takes the record of its head part, where the head holds
            # one.
            records = logs['local_records']
            parts = logs.get('stacked_parts')
            heads = (
                set()
                if parts is None
                else set(parts.loc[parts['is_head'], 'input_asset_id'])
            )
            local_ids = {}
            for asset_id, key, local_id in zip(
                records['asset_id'], records['joined_asset_id'], records['local_id']
            ):
                if asset_id not in local_ids or key in heads:
                    local_ids[asset_id] = local_id
            for row in unit_cut[unit_cut['origin'] == 'local'].itertuples(
                index=False
            ):
                occupancy, _, units, _ = _read_local_occupancy(
                    local[row.asset_id].features
                )
                lowered = []
                if units is not None and row.units_after < row.units_before:
                    lowered.append((UNITS_KEY, row.units_before, row.units_after))
                if occupancy is not None and unit_range(occupancy)[0] > max(
                    row.capacity, 1
                ):
                    lowered.append((OCCUPANCY_KEY, occupancy, row.class_after))
                for world in (
                    range(n_computed) if pd.isna(row.world) else [row.world]
                ):
                    rows.extend(
                        (
                            row.asset_id,
                            local_ids[row.asset_id],
                            world,
                            feature,
                            before,
                            after,
                            outcomes.get((row.asset_id, world), (None, None))[1],
                        )
                        for feature, before, after in lowered
                    )
        gaps = logs['budget_gaps']
        unlinked = logs['join_unlinked']
        report.set_unit_maximum(
            self.min_unit_area_sqft,
            nsi_cut=nsi[list(UNIT_MAXIMUM_NSI_CUT_COLUMNS)],
            local_cut=pd.DataFrame(
                rows, columns=list(UNIT_MAXIMUM_LOCAL_CUT_COLUMNS), dtype=object
            ),
            no_room=unlinked.loc[
                unlinked['reason'] == REASON_NO_ROOM,
                list(UNIT_MAXIMUM_NO_ROOM_COLUMNS),
            ],
            over_capacity=gaps.loc[
                gaps['kind'] == GAP_UNITS_OVER_CAPACITY,
                list(UNIT_MAXIMUM_OVER_CAPACITY_COLUMNS),
            ],
        )

    @staticmethod
    def _report_local(
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        report: CompilationReport,
        outcomes: Mapping[tuple[str, int], tuple[object, object]],
        n_computed: int,
    ) -> None:
        """
        Hand the report what became of the local records, and add a notice of them.

        Args:
            inputs (CompilerInputs):
                The study area's data, with the local inventory keyed by the joined
                footprints.
            sources (_WorldSources):
                The sources of the run, whose withheld records and NSI join parts
                are read.
            logs (dict[str, pandas.DataFrame]):
                The logs of the run, from which the report's section ``local`` is
                built.
            report (CompilationReport):
                The report, which receives :meth:`CompilationReport.set_local` and a
                notice.
            outcomes (Mapping[tuple[str, int], tuple[object, object]]):
                The occupancy class and unit count of each building a local record
                reached, by asset and world.
            n_computed (int):
                The number of worlds computed.
        """
        overlaps = logs.get('local_overlaps')
        report.set_local(
            _build_local_record_rows(inputs, logs, outcomes, n_computed),
            _build_local_value_rows(inputs, sources, logs),
            sources=inputs.local_sources or (),
            footprints=None
            if overlaps is None
            else {
                'kept': int(overlaps['removed_by'].isna().sum()),
                **{
                    way: int((overlaps['removed_by'] == way).sum())
                    for way in LOCAL_REMOVED_BY
                },
                'remainders': sum(
                    len(ids.split(';')) for ids in overlaps['remainder_ids'].dropna()
                ),
            },
            nsi=_build_nsi_point_rows(inputs, logs),
            heights=logs['local_heights'][list(LOCAL_HEIGHT_COLUMNS)],
        )
        counts = report.summary()['local']
        notice = (
            f'Local records: {counts["records"]}'
            + (
                ' inside the boundary'
                if inputs.boundary is not None
                else ' in the area compiled'
            )
            + f', {counts["excluded"]["every"]} excluded in every world and '
            f'{counts["excluded"]["some"]} in some.'
        )
        masked = counts['nsi']['masked']
        if masked['points']:
            notice += (
                f' {masked["points"]} NSI point(s) with {masked["units"]:g} housing '
                'unit(s) lie in local footprints of another tier and give them no '
                'value; the unit budget can place their units only through the '
                'census counts.'
            )
        report.note(notice)

    def _prepare_footprints(  # noqa: C901
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        report: CompilationReport,
        stories_inferer: StoriesFromHeightInferer,
        *,
        merge_stacked: bool,
    ) -> dict[str, list[list[float]]]:
        """
        Run s1.2: freeze the footprints with their block groups and plan areas.

        With ``merge_stacked``, the stacked footprints are merged first, the local
        records of a merged footprint's parts are folded into one, and the rest of
        the step reads the merged set. A story count of the footprints is read as a
        whole number of one or more, or removed.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            sources (_WorldSources):
                The sources, to which the footprints and a local inventory are added
                as :data:`STAGE_S1_2_FOOTPRINTS` and :data:`STAGE_S1_2_LOCAL`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``footprint_ties`` and, as
                ``story_count_corrections``, the story counts and the parts' floor
                counts changed. With ``merge_stacked`` they receive the merge's parts
                table as ``stacked_parts``, its id log as ``stacked_asset_ids`` and,
                as ``stacked_floors``, the plan area reaching each floor count of a
                merged footprint whose parts differ. With a local inventory as well,
                ``stacked_local_fold`` receives the local values that the merged
                record does not keep and the capped floor counts of parts, and the
                ``asset_id`` of ``local_records`` becomes the merged footprint's.
            report (CompilationReport):
                The report, whose notices count the merges and the local unit counts
                that the unit budget does not read.
            stories_inferer (StoriesFromHeightInferer):
                The inferer of story counts from footprint heights that s2.1 reads,
                from which a part of a merged footprint without a floor count takes
                one.
            merge_stacked (bool):
                Whether to merge the stacked footprints, as the compilation resolved
                :attr:`merge_stacked`.

        Returns:
            dict[str, list[list[float]]]:
                Each footprint's centroid as coordinates, the exterior rings'
                centroid of :meth:`AssetInventory.centroid_and_plan_area`.

        Raises:
            ValueError:
                If a footprint lies outside every block group or encloses no area, or
                as :meth:`StackedFootprintMerge.merge` raises.
            RuntimeError:
                As :meth:`_fold_local_inventory` raises.
        """
        footprints = inputs.footprints
        records = {} if inputs.local is None else inputs.local.inventory
        local = None if inputs.local is None else deepcopy(inputs.local)
        # (source, id, feature, value given, count written or None) per change.
        corrections: list[tuple] = []
        if merge_stacked:
            polygons = records if inputs.local_polygons else {}
            # A local polygon or a remainder that the merge must not join passes
            # through it.
            through = [
                key
                for key, asset in footprints.inventory.items()
                if local is not None
                and (
                    key in polygons
                    or asset.features.get(FOOTPRINT_EDIT_KEY) == REMAINDER_EDIT
                )
                and (
                    asset.features.get(FOOTPRINT_PROVIDER_KEY) != OVERTURE_PROVIDER
                    or is_missing_value(asset.features.get(OVERTURE_ID_KEY))
                    or not is_missing_value(asset.features.get(FOOTPRINT_EDIT_KEY))
                    or (
                        key in polygons
                        and not is_missing_value(
                            polygons[key].features.get(LOCAL_HEIGHT_KEY)
                        )
                    )
                )
            ]
            merge = StackedFootprintMerge(length_unit=inputs.height_unit)
            merged = merge.merge(
                footprints, pass_through=through, keep_keys=local is not None
            )
            footprints = merged.inventory
            logs['stacked_parts'] = merged.parts
            # The keys of an assign_asset_ids log entry, so that the log keeps its
            # columns when nothing collides.
            logs['stacked_asset_ids'] = pd.DataFrame(
                merged.id_log,
                columns=['position', 'geohash', 'area_m2', 'rank', 'id', 'reason'],
            )
            fold_rows: list[tuple] = []
            if local is not None:
                local = self._fold_local_inventory(inputs, merged, logs, fold_rows)
            # The same inferer as s2.1's, so a part's height gives s2.1's story
            # count.
            floor_rows = []
            stacked = merged.parts[merged.parts['rule'] == RULE_STACKED]
            for asset_id, rows in stacked.groupby('asset_id', sort=False):
                floors = {}
                folded = (
                    None
                    if local is None or asset_id not in local.inventory
                    else _whole_story_count(
                        local.inventory[asset_id].features.get(STORIES_KEY)
                    )
                )
                for key in rows['input_asset_id']:
                    features = inputs.footprints.inventory[key].features
                    stated = (
                        records[key].features.get(STORIES_KEY)
                        if key in records
                        else None
                    )
                    own = not is_missing_value(stated)
                    if not own:
                        stated = features.get(NUM_FLOORS_KEY)
                        count = _whole_story_count(stated)
                        number = _story_number(stated)
                        # A value that is no positive number states no floor count,
                        # so the part takes its height's count and the log omits it.
                        if number is not None and number > 0 and count != number:
                            corrections.append(
                                (
                                    SPINE_LABEL,
                                    key,
                                    NUM_FLOORS_KEY,
                                    str(stated),
                                    count,
                                )
                            )
                    # A story count or floor count the part states, else the story
                    # count of its height.
                    whole = _whole_story_count(stated)
                    floors[key] = whole or stories_inferer.stories_of(features)
                    if (
                        not own
                        and folded is not None
                        and (floors[key] or 0) > folded
                    ):
                        fold_rows.append(
                            (
                                'capped',
                                asset_id,
                                key,
                                None,
                                STORIES_KEY,
                                str(floors[key]),
                                str(folded),
                            )
                        )
                counts = sorted({c for c in floors.values() if c is not None})
                if len(counts) > 1:
                    for count in counts:
                        union = shapely.union_all(
                            [
                                inputs.footprints.inventory[key].get_geometry()
                                for key, part in floors.items()
                                if part is None or part >= count
                            ]
                        )
                        area_m2 = AssetInventory.centroid_and_plan_area(union)[2]
                        floor_rows.append(
                            (asset_id, count, area_m2 / UNIT_TO_METER['ft'] ** 2)
                        )
            logs['stacked_floors'] = pd.DataFrame(
                floor_rows, columns=['asset_id', 'floors', 'area_sqft']
            ).astype({'asset_id': object})
            # The drawing kept of a set of duplicates is a head too, so the rule
            # tells it from the head of a stack.
            rule = merged.parts['rule']
            head = merged.parts['is_head']
            notice = (
                'Stacked footprints: '
                f'{int(((rule == RULE_STACKED) & ~head).sum())} footprint(s) '
                f'merged into {int(((rule == RULE_STACKED) & head).sum())} '
                f'asset(s); {int(((rule == RULE_COPY) & ~head).sum())} '
                'duplicate drawing(s) dropped.'
            )
            if local is not None:
                fold = pd.DataFrame(fold_rows, columns=_FOLD_COLUMNS, dtype=object)
                logs['stacked_local_fold'] = fold
                reached = logs['local_records']['asset_id']
                reached = reached[reached.isin(set(merged.parts['asset_id']))]
                not_kept = int((fold['action'] != 'capped').sum())
                lower = int((fold['action'] == 'lower_tier').sum())
                if len(reached):
                    notice += (
                        f' {len(reached)} local record(s) on {reached.nunique()} '
                        f'asset(s) of the merge; {not_kept} local value(s) not '
                        'kept, '
                        + (
                            f'{lower} of them values of a record whose use ranks '
                            "below the building's (housing, then lodging, then "
                            'nonresidential), '
                            if lower
                            else ''
                        )
                        + 'as the log stacked_local_fold names them.'
                    )
            report.note(notice)
        spine, ties = CensusTractScraper().get_census_geographies(
            footprints,
            levels=(LEVEL_BLOCK_GROUP,),
            polygons=inputs.block_groups,
        )
        logs['footprint_ties'] = ties
        release = inputs.footprint_release
        joined = (
            set(logs['local_records']['asset_id'])
            if inputs.local is not None and inputs.local_polygons
            else set()
        )
        centroids = {}
        for asset_id, asset in spine.inventory.items():
            lon, lat, area_m2 = AssetInventory.centroid_and_plan_area(
                asset.coordinates
            )
            # The parts share these lists; nothing in the run changes them.
            centroids[asset_id] = [[lon, lat]]
            features = asset.features
            datasets = sorted(
                {
                    entry['dataset']
                    for entry in parse_sources(features.get(SOURCES_KEY))
                    if isinstance(entry.get('dataset'), str) and entry['dataset']
                }
            )
            overture = features.get(FOOTPRINT_PROVIDER_KEY) == OVERTURE_PROVIDER
            # A local polygon keeps the release and the datasets it holds.
            given = {
                key
                for key in (FOOTPRINT_RELEASE_KEY, FOOTPRINT_DATASETS_KEY)
                if asset_id in joined and not is_missing_value(features.get(key))
            }
            if (
                overture
                and release is not None
                and FOOTPRINT_RELEASE_KEY not in given
            ):
                features[FOOTPRINT_RELEASE_KEY] = f'{OVERTURE_PROVIDER}_{release}'
            if datasets and FOOTPRINT_DATASETS_KEY not in given:
                features[FOOTPRINT_DATASETS_KEY] = ';'.join(datasets)
            features[PLAN_AREA_KEY] = area_m2 / UNIT_TO_METER['ft'] ** 2
            _correct_story_count(SPINE_LABEL, asset_id, features, corrections)
        logs['story_count_corrections'] = pd.DataFrame(
            corrections,
            columns=['source', 'id', 'feature', 'value', 'count'],
            dtype=object,
        )
        sources.add_part(SPINE_LABEL, STAGE_S1_2_FOOTPRINTS, spine)
        if local is not None:
            for asset_id, asset in local.inventory.items():
                asset.coordinates = centroids[asset_id]
                # The local GrossArea also under a name of its own, which the output
                # keeps where the GrossArea of s6.2 takes its place.
                if not is_missing_value(asset.features.get(GROSS_AREA_KEY)):
                    asset.features[LOCAL_GROSS_AREA_KEY] = asset.features[
                        GROSS_AREA_KEY
                    ]
            sources.add_part('local', STAGE_S1_2_LOCAL, local)
            tiers = Counter(
                _read_local_use_tier(asset.features)
                for asset in local.inventory.values()
                if _read_local_occupancy(asset.features)[2] is not None
            )
            lodging, other = tiers[TIER_LODGING], tiers[TIER_NONRESIDENTIAL]
            if lodging == 1:
                report.note(
                    '1 local record of lodging or group quarters holds a unit '
                    'count, which counts rooms or beds. The unit budget does not '
                    'read it, and the output keeps it.'
                )
            elif lodging:
                report.note(
                    f'{lodging} local records of lodging or group quarters hold a '
                    'unit count, which counts rooms or beds. The unit budget does '
                    'not read these counts, and the output keeps them.'
                )
            if other == 1:
                report.note(
                    '1 local record of a nonresidential use holds a unit count. The '
                    'unit budget does not read it, and the output keeps it.'
                )
            elif other:
                report.note(
                    f'{other} local records of a nonresidential use hold a unit '
                    'count. The unit budget does not read these counts, and the '
                    'output keeps them.'
                )
        return centroids

    def _read_inputs_before_s1_2(
        self, inputs: CompilerInputs, report: CompilationReport
    ) -> tuple[CompilerInputs, ACSTableScraper | None]:
        """
        Read the park points and block groups not given; check the Census API key.

        All run before s1.2, so that a run without a usable key or without the files
        stops before any step. The census tables left as ``None`` are read after
        s1.2, by :meth:`_read_and_cut_census_tables`.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            report (CompilationReport):
                The report, whose settings record the release of each input read and
                the write of the HIFLD archive, whose notices count the park points
                and name the states of the block groups, and which times the two
                reads as ``s1.2_mh_park_points`` and ``s1.2_block_groups``.

        Returns:
            tuple[CompilerInputs, ACSTableScraper | None]:
                A copy of the inputs holding the inputs read, and the scraper holding
                the checked key, or ``None`` when every table is given.

        Raises:
            ValueError:
                If both the tables and the block groups are read and their vintages
                are of different decades, or as :class:`ACSTableScraper` and
                :meth:`TIGERLineScraper.get_block_groups` raise.
            LookupError, RuntimeError, ValueError:
                If no key is found, a store holds a value that cannot be one or the
                API refuses it, with a sentence naming the tables that need it; or,
                for a RuntimeError, if the HIFLD archive shows no complete write.
            requests.exceptions.RequestException:
                If the Census API key check fails, or the download of the park points
                or of a TIGER/Line file, with a sentence naming the input that was
                being read.
        """
        missing = [
            name for name in _ACS_TABLE_REQUESTS if getattr(inputs, name) is None
        ]
        # A GEOID can carry over from one decade to the next with a changed boundary,
        # so tables and polygons of two decades would be joined without an error.
        if (
            missing
            and inputs.block_groups is None
            and self.acs_vintage // 10 != self.block_group_vintage // 10
        ):
            decade = self.acs_vintage // 10 * 10
            msg = (
                f'acs_vintage {self.acs_vintage} and block_group_vintage '
                f'{self.block_group_vintage} are of different decades. The tables '
                "of an ACS release count the block groups of its decade's census, "
                'so set block_group_vintage to a TIGER/Line release from '
                f'{decade} to {decade + 9}.'
            )
            raise ValueError(msg)
        scraper = None
        if missing:
            try:
                scraper = ACSTableScraper()
                scraper.check_key(self.acs_vintage)
            except (LookupError, RuntimeError, ValueError) as error:
                msg = (
                    f'{error} CompilerInputs leaves {", ".join(missing)} as None, '
                    'so the compiler reads them from the Census Data API, which '
                    'needs a Census API key. Give the tables in CompilerInputs to '
                    'compile without one.'
                )
                raise type(error)(msg) from error
            report.settings['acs_vintage'] = self.acs_vintage

        if inputs.mh_park_points is None:
            started = time.perf_counter()
            points, parks, notice = _read_park_points(
                inputs.footprints.get_extent(buffer='none'), self._mh_park_radius_m
            )
            inputs = inputs._replace(mh_park_points=points)
            report.settings['mh_park_write'] = {
                'marker': parks.marker,
                'written': parks.written,
            }
            report.note(notice)
            report.set_timing('s1.2_mh_park_points', time.perf_counter() - started)

        if inputs.block_groups is None:
            started = time.perf_counter()
            vintage = self.block_group_vintage
            area = GeometryRegion(inputs.footprints.get_extent(buffer='none'))
            try:
                block_groups = TIGERLineScraper(vintage).get_block_groups(area)
            except requests.RequestException as error:
                msg = (
                    f'Reading the block groups from the TIGER/Line {vintage} files '
                    f'failed: {error} To compile without the download, give the '
                    'polygons as CompilerInputs.block_groups.'
                )
                raise type(error)(msg) from error
            inputs = inputs._replace(block_groups=block_groups)
            report.settings['block_group_vintage'] = vintage
            report.note(
                f'Block groups read from the TIGER/Line {vintage} files of '
                f'{", ".join(sorted(set(block_groups[STATE_NAME_COLUMN])))} for the '
                "footprints' bounding box."
            )
            report.set_timing('s1.2_block_groups', time.perf_counter() - started)
        return inputs, scraper

    def _select_inside_boundary(
        self, inputs: CompilerInputs, freeze: StageFreeze, report: CompilationReport
    ) -> frozenset[str] | None:
        """
        Find the footprints of ``s1.2_footprints`` that lie inside the boundary.

        A footprint is inside by the rule of
        :func:`~brails.utils.region_filter.find_inside`, which
        :func:`~brails.utils.region_filter.filter_to_region` applies too.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            freeze (StageFreeze):
                The freeze holding :data:`STAGE_S1_2_FOOTPRINTS`.
            report (CompilationReport):
                The report, which receives the footprints inside the boundary, the
                boundary among its settings, and a notice of an area narrower than
                the donor cap.

        Returns:
            frozenset[str] | None:
                The ids of the footprints inside the boundary, or ``None`` where the
                inputs give no boundary.

        Raises:
            ValueError:
                If no footprint lies inside the boundary.
        """
        if inputs.boundary is None:
            return None
        spine = freeze.read(STAGE_S1_2_FOOTPRINTS).inventory
        boundary, _, _ = read_boundary(inputs.boundary)
        inside = frozenset(find_inside(spine, boundary))
        if not inside:
            msg = (
                f'None of the {len(spine)} footprints lies inside the boundary. '
                'Pass a boundary and footprints of one place, both in longitude '
                'and latitude (EPSG:4326).'
            )
            raise ValueError(msg)
        report.set_boundary(inside, len(spine))
        report.settings.update(
            boundary=mapping(inputs.boundary),
            buffer_m=inputs.buffer_m,
            boundary_record=None
            if inputs.boundary_record is None
            else dict(inputs.boundary_record),
        )
        cap = self.imputer_options.get('cap_m', DEFAULT_DONOR_CAP_M)
        if inputs.buffer_m is None or inputs.buffer_m < cap:
            width = (
                'of unknown width'
                if inputs.buffer_m is None
                else f'{inputs.buffer_m:g} m wide'
            )
            report.note(
                f'The area around the boundary is {width}, and the donor cap is '
                f'{cap:g} m, so a building near the boundary may take values other '
                'than those a compilation of a wider area gives it.'
            )
        return inside

    def _read_and_cut_census_tables(
        self,
        inputs: CompilerInputs,
        scraper: ACSTableScraper | None,
        freeze: StageFreeze,
        report: CompilationReport,
    ) -> CompilerInputs:
        """
        Read the census tables not given and cut B25034 to the footprints' rows.

        A table is read whole for each county of the footprints. The year sampler
        receives the rows of B25034 for the footprints' block groups and tracts only,
        whether the table is read or given, and every tract of B25127, whose county
        totals it sums. The cut keeps every row whose index entry is not a GEOID of
        the table's level or occurs more than once, so that the year sampler refuses
        the table.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            scraper (ACSTableScraper | None):
                The scraper the tables are read with, holding the checked key, or
                ``None`` when every table is given, which reads nothing.
            freeze (StageFreeze):
                The freeze holding :data:`STAGE_S1_2_FOOTPRINTS`, whose block groups
                name the counties and the rows of B25034.
            report (CompilationReport):
                The report, whose notice names the release, the tables and the
                counties, and which times the reading as ``s1.2_acs_tables``.

        Returns:
            CompilerInputs:
                A copy of ``inputs`` holding the tables read, each in the form its
                field takes, and the B25034 tables cut to the footprints' rows.

        Raises:
            ValueError:
                If a table read for the year sampler holds, in the rows it receives,
                an estimate the Census Bureau does not publish, or as
                :meth:`ACSTableScraper.get_table` raises.
            RuntimeError, requests.exceptions.RequestException:
                As :meth:`ACSTableScraper.get_table` raises.
        """
        started = time.perf_counter()
        block_groups = {
            asset.features[BLOCK_GROUP_KEY]
            for asset in freeze.read(STAGE_S1_2_FOOTPRINTS).inventory.values()
        }
        # A county's FIPS code is the first five digits of a GEOID.
        counties = sorted({geoid[:5] for geoid in block_groups})
        requested = [
            name for name in _ACS_TABLE_REQUESTS if getattr(inputs, name) is None
        ]
        if scraper is not None:
            tables, notice = _read_census_tables(
                scraper, requested, counties, self.acs_vintage
            )
            inputs = inputs._replace(**tables)
        rows = {
            'b25034_block_groups': (block_groups, GEOID_LENGTH),
            'b25034_tracts': (
                {geoid[:TRACT_GEOID_LENGTH] for geoid in block_groups},
                TRACT_GEOID_LENGTH,
            ),
        }
        for name, (geoids, digits) in rows.items():
            frame = getattr(inputs, name)
            kept = [
                geoid in geoids
                or repeated
                or not (
                    isinstance(geoid, str)
                    and len(geoid) == digits
                    and geoid.isascii()
                    and geoid.isdigit()
                )
                for geoid, repeated in zip(
                    frame.index, frame.index.duplicated(keep=False), strict=True
                )
            ]
            inputs = inputs._replace(**{name: frame.loc[kept]})
        if scraper is None:
            return inputs
        for name in requested:
            if name not in _SAMPLER_VARIABLES:
                continue
            table, level = _ACS_TABLE_REQUESTS[name]
            estimates = getattr(inputs, name)[_SAMPLER_VARIABLES[name]]
            unfit = estimates.index[~np.isfinite(estimates).all(axis=1)]
            if len(unfit):
                msg = (
                    f'The ACS {self.acs_vintage} table {table} read for {name}, by '
                    f'{level.replace("_", " ")}, holds an estimate the Census '
                    f'Bureau does not publish for {len(unfit)} GEOID(s), among them '
                    f'{list(unfit[:5])}. Give {name} in CompilerInputs with those '
                    'estimates filled, or choose another acs_vintage.'
                )
                raise ValueError(msg)
        report.note(notice)
        report.set_timing('s1.2_acs_tables', time.perf_counter() - started)
        return inputs

    def _join_nsi_to_footprints(  # noqa: C901
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        story_counts_for_join: Mapping[str, int],
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> dict[str, str]:
        """
        Run s2.2: join the NSI points to the frozen footprints, and cut unit counts.

        Before the join, each NSI point's story count is read as a whole number of
        one or more, or removed. The points given are not changed. The section
        "s2.2_nsi_join" of the README beside this module states what the step passes
        the join, the occupancy classes it derives from local values and the cuts
        of local values.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            sources (_WorldSources):
                The sources, to which the join's observed and derived values are
                added as :data:`STAGE_S2_2_NSI_JOIN` and :data:`STAGE_S2_2_DERIVED`,
                with centroids as their coordinates. With a local inventory, the
                occupancy classes derived from local values are added as
                :data:`STAGE_S2_2_COUNT_CLASS` and :data:`STAGE_S2_2_GROUP_CLASS`,
                the cut local values as :data:`STAGE_S2_2_UNIT_CUT`, and the values
                they replace as the records :data:`STAGE_S2_2_WITHHELD` and
                :data:`STAGE_S2_2_WITHHELD_JOIN`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive the join's links, unlinked points, branch
                counts, ``unit_cut`` and, with a local inventory, masked records, and
                in ``story_count_corrections`` the story counts from NSI changed.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the cut and the withheld values of every
                world.
            n_computed (int):
                The number of worlds computed.
            story_counts_for_join (Mapping[str, int]):
                Each footprint's story count before the join, from which the unit
                capacity is computed, as :meth:`_infer_story_counts` gives it.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint, as
                :func:`~brails.utils.unit_count_rules.gross_area` takes them.

        Returns:
            dict[str, str]:
                By asset id, the occupancy class of each footprint whose unit count
                or occupancy class the step cut, as it was before the cut.

        Raises:
            ValueError:
                If the inputs hold no NSI point, as where NSI holds no building.
        """
        if not inputs.nsi_points.inventory:
            msg = (
                'The inputs hold no NSI point, so no footprint can be joined with '
                'an NSI record. NSI may hold no building in the area read.'
            )
            raise ValueError(msg)
        # The copy shares every point whose story count stays as given.
        points = copy(inputs.nsi_points)
        points.inventory = dict(points.inventory)
        rows = []
        for fd_id, asset in inputs.nsi_points.inventory.items():
            features = dict(asset.features)
            _correct_story_count('nsi', str(fd_id), features, rows)
            if features != asset.features:
                points.inventory[fd_id] = copy(asset)
                points.inventory[fd_id].features = features
        local_occupancy = local_units = None
        if inputs.local is not None:
            local = sources.freeze.read(STAGE_S1_2_LOCAL).inventory
            local_occupancy, local_units = {}, {}
            for asset_id, asset in local.items():
                value = _read_local_record(asset.features, None, None).join_value
                if value is not None:
                    local_occupancy[asset_id] = value
                units = _read_local_occupancy(asset.features)[2]
                if (
                    units is not None
                    and _read_local_use_tier(asset.features) == TIER_HOUSING
                ):
                    local_units[asset_id] = units
        result = NSIFootprintJoin(
            cap_m=self.join_cap_m,
            seed=self.seed,
            projected_crs=self.projected_crs,
            min_unit_area_sqft=self.min_unit_area_sqft,
        ).join(
            sources.freeze.read(STAGE_S1_2_FOOTPRINTS),
            points,
            local_occupancy=local_occupancy,
            local_units=local_units,
            stories=story_counts_for_join,
            plan_areas=plans,
            floors=floors,
        )
        corrections = logs['story_count_corrections']
        logs['story_count_corrections'] = pd.DataFrame(
            [*corrections.itertuples(index=False, name=None), *rows],
            columns=corrections.columns,
            dtype=object,
        )
        logs['join_links'] = result.links
        logs['join_unlinked'] = result.unlinked
        logs['join_branch_counts'] = result.branch_counts.reset_index()
        for part in (result.observed, result.derived):
            for asset_id, asset in part.inventory.items():
                asset.coordinates = centroids[asset_id]
                # NSI's GrossArea also under a name of its own, which no local
                # inventory may hold.
                if not is_missing_value(asset.features.get(GROSS_AREA_KEY)):
                    asset.features[NSI_GROSS_AREA_KEY] = asset.features[
                        GROSS_AREA_KEY
                    ]
        sources.add_part('nsi', STAGE_S2_2_NSI_JOIN, result.observed)
        sources.add_part('derived', STAGE_S2_2_DERIVED, result.derived)

        reasons = _write_cut_reasons(self.min_unit_area_sqft)
        cut_rows = []
        # (asset id, feature, old value, new value, source label, reason, action)
        # per value the step cuts, derives or withholds, in every world
        actions = []
        before_cut = {}
        for row in result.cut.itertuples(index=False):
            cut_rows.append(
                (row.asset_id, None, STAGE_S2_2_NSI_JOIN, 'nsi', *row[1:])
            )
            before_cut[row.asset_id] = row.class_before
            if not row.written:
                continue
            actions.append(
                (
                    row.asset_id,
                    UNITS_KEY,
                    row.units_before,
                    row.units_after,
                    'nsi',
                    reasons[UNITS_KEY],
                    'derived',
                )
            )
            written = result.derived.inventory[row.asset_id].features
            if row.class_after != row.class_before and OCCUPANCY_KEY in written:
                actions.append(
                    (
                        row.asset_id,
                        OCCUPANCY_KEY,
                        row.class_before,
                        row.class_after,
                        'nsi',
                        reasons[OCCUPANCY_KEY],
                        'derived',
                    )
                )

        if inputs.local is not None:
            logs['join_masked'] = result.masked
            parts: dict[str, dict[str, dict[str, Any]]] = {
                STAGE_S2_2_COUNT_CLASS: {},
                STAGE_S2_2_GROUP_CLASS: {},
                STAGE_S2_2_UNIT_CUT: {},
            }
            withheld: dict[str, dict[str, str]] = {}
            withheld_join: dict[str, dict[str, str]] = {}
            for asset_id in sorted(local, key=str):
                joined = {
                    label: part.inventory[asset_id].features
                    for label, part in (
                        ('nsi', result.observed),
                        ('derived', result.derived),
                    )
                    if asset_id in part.inventory
                }
                observed_class = next(
                    (
                        features[OCCUPANCY_KEY]
                        for features in joined.values()
                        if not is_missing_value(features.get(OCCUPANCY_KEY))
                    ),
                    None,
                )
                held = {**joined.get('derived', {}), **joined.get('nsi', {})}
                join_units = _read_join_units(
                    held, 'nsi' if UNITS_KEY in joined.get('nsi', {}) else 'derived'
                )
                features = local[asset_id].features
                if (
                    asset_id in before_cut
                    and features.get(OCCUPANCY_KEY) in HOUSING_CLASSES
                ):
                    before_cut[asset_id] = features[OCCUPANCY_KEY]
                reading = _read_local_record(features, observed_class, join_units)
                occupancy = None if reading.derived is None else reading.derived[1]
                cut = self._cut_local_units(
                    asset_id,
                    features,
                    reading,
                    occupancy,
                    story_counts_for_join.get(asset_id, held.get(STORIES_KEY)),
                    plans,
                    floors,
                )
                if cut is not None:
                    cut_row, before, units, after = cut
                    before_cut[asset_id] = before
                    cut_rows.append(cut_row)
                    changed = {UNITS_KEY: units}
                    if reading.derived is not None:
                        occupancy = after
                    elif after != before:
                        changed[OCCUPANCY_KEY] = after
                    parts[STAGE_S2_2_UNIT_CUT][asset_id] = changed
                    items = [
                        (f, v, features[f], 'local') for f, v in changed.items()
                    ]
                    nsi_units = joined.get('nsi', {}).get(UNITS_KEY)
                    if nsi_units is not None:
                        items.append((UNITS_KEY, units, nsi_units, 'nsi'))
                    for feature, value, old, label in items:
                        record = withheld if label == 'local' else withheld_join
                        record.setdefault(asset_id, {})[feature] = label
                        actions.append(
                            (
                                asset_id,
                                feature,
                                old,
                                value,
                                label,
                                reasons[feature],
                                'withheld',
                            )
                        )
                if reading.derived is None:
                    continue
                parts[reading.derived[0]][asset_id] = {OCCUPANCY_KEY: occupancy}
                for feature, _, reason in reading.replaced:
                    withheld.setdefault(asset_id, {})[feature] = 'local'
                    actions.append(
                        (
                            asset_id,
                            feature,
                            features[feature],
                            occupancy,
                            'local',
                            reason,
                            'withheld',
                        )
                    )
            for stage, values in parts.items():
                sources.add_part(
                    'derived',
                    stage,
                    _build_inventory(sorted(values, key=str), centroids, values),
                )
            for stage, record in (
                (STAGE_S2_2_WITHHELD, withheld),
                (STAGE_S2_2_WITHHELD_JOIN, withheld_join),
            ):
                sources.add_withheld(
                    stage,
                    _build_inventory(sorted(record, key=str), centroids, record),
                )
        logs['unit_cut'] = _build_unit_cut_log(cut_rows)
        for world in range(n_computed):
            for asset_id, feature, old, new, label, reason, action in actions:
                report.record_action(
                    asset_id,
                    feature,
                    stage=STAGE_S2_2_NSI_JOIN,
                    action=action,
                    world=world,
                    old=old,
                    new=new,
                    source=label,
                    reason=reason,
                )
        return before_cut

    def _cut_local_units(
        self,
        asset_id: str,
        features: Mapping[str, Any],
        reading: _LocalReading,
        occupancy: str | None,
        stories: object,
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> tuple[tuple, str, int, str] | None:
        """
        Cut a local record's unit count to the capacity of its footprint, at s2.2.

        Args:
            asset_id (str):
                The footprint's asset id.
            features (Mapping[str, Any]):
                The local record's values.
            reading (_LocalReading):
                The record as :func:`_read_local_record` reads it.
            occupancy (str | None):
                The occupancy class the step derives from the record, or ``None``.
            stories (object):
                The footprint's story count before the join, or else NSI's.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint.

        Returns:
            tuple[tuple, str, int, str] | None:
                The cut's row of the log ``unit_cut``, the occupancy class before the
                cut, the cut unit count and the occupancy class that follows it, or
                ``None`` where nothing is cut.
        """
        if reading.units is None:
            return None
        capacity = compute_footprint_capacity(
            asset_id, stories, plans, floors, self.min_unit_area_sqft
        )
        if capacity is None:
            return None
        before = occupancy or features[OCCUPANCY_KEY]
        after, units = fit_to_capacity(before, reading.units, capacity)
        if units == reading.units:
            return None
        row = (
            asset_id,
            None,
            STAGE_S2_2_NSI_JOIN,
            'local',
            before,
            reading.units,
            capacity,
            after,
            units,
            True,
        )
        return row, before, units, after

    def _infer_story_counts(
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        inferer: StoriesFromHeightInferer,
    ) -> _StoryCountsBeforeJoin:
        """
        Run ``s2.1_infer_story_counts`` before the NSI join, on footprint heights.

        Args:
            sources (_WorldSources):
                The sources as ``s1.2_footprints`` leaves them. The method merges
                them for world 0, whose values up to ``s2.3_rank_story_counts`` are
                those of every world. There ``inferer`` reads the footprint heights,
                and an inferer of the local heights reads the local heights.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``stories``.
            inferer (StoriesFromHeightInferer):
                The inferer of story counts from footprint heights.

        Returns:
            _StoryCountsBeforeJoin:
                The height story counts, the story counts for the join and the
                verdicts on the local heights.
        """
        merged = sources.merge_world(0)
        verdicts = inferer.check(merged)
        logs['stories'] = verdicts.rename_axis('asset_id').reset_index()
        passing = _select_assets(
            merged,
            verdicts.index[verdicts['diagnosis'] == DIAGNOSIS_OK],
            vector_features=DEFAULT_VECTOR_FEATURES,
        )
        counts = inferer.draw(passing)[STORIES_FROM_HEIGHT_KEY]

        # Meters is the unit a local inventory defines for a height (the README's
        # "Local inputs"), and LocalHeightSource stands in for the footprint
        # provider, which selects the packaged scale.
        heights = AssetInventory()
        for asset_id, asset in merged.inventory.items():
            if LOCAL_HEIGHT_KEY in asset.features:
                features = {HEIGHT_KEY: asset.features[LOCAL_HEIGHT_KEY]}
                if LOCAL_HEIGHT_SOURCE_KEY in asset.features:
                    features[FOOTPRINT_PROVIDER_KEY] = asset.features[
                        LOCAL_HEIGHT_SOURCE_KEY
                    ]
                heights.add_asset(
                    asset_id, Asset(asset_id, asset.coordinates, features)
                )
        local_inferer = StoriesFromHeightInferer(length_unit='m')
        local_verdicts = local_inferer.check(heights)
        local_counts = local_inferer.draw(
            _select_assets(
                heights,
                local_verdicts.index[local_verdicts['diagnosis'] == DIAGNOSIS_OK],
            )
        )[STORIES_FROM_HEIGHT_KEY]
        ids = list(heights.inventory)
        local_heights = pd.DataFrame(
            {
                'asset_id': ids,
                'local_height_m': [
                    heights.inventory[a].features[HEIGHT_KEY] for a in ids
                ],
                'height_source': [
                    heights.inventory[a].features.get(FOOTPRINT_PROVIDER_KEY)
                    for a in ids
                ],
                'diagnosis': [local_verdicts.loc[a, 'diagnosis'] for a in ids],
                'detail': [local_verdicts.loc[a, 'detail'] for a in ids],
                'stories': [local_counts.get(a) for a in ids],
            },
            dtype=object,
        )

        height_story_counts = {**counts.to_dict(), **local_counts.to_dict()}
        story_counts_for_join = {}
        for asset_id, asset in merged.inventory.items():
            count = _whole_story_count(asset.features.get(STORIES_KEY))
            if count is None:
                count = height_story_counts.get(asset_id)
            if count is not None:
                story_counts_for_join[asset_id] = count
        return _StoryCountsBeforeJoin(
            height_story_counts, story_counts_for_join, local_heights
        )

    def _rank_story_counts(  # noqa: C901
        self,
        sources: _WorldSources,
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        before_cut: Mapping[str, str],
        before: _StoryCountsBeforeJoin,
    ) -> pd.DataFrame:
        """
        Run s2.3, after the NSI join: write the story counts of heights.

        The section "s2.3_rank_story_counts" of the README beside this module states
        the procedure. A footprint's occupancy class is read as it was before the
        cuts of s2.2.

        Args:
            sources (_WorldSources):
                The sources after the join, to which the counts are added as the part
                :data:`STAGE_S2_3_RANK_STORY_COUNTS` and the NSI counts withheld as
                the record :data:`STAGE_S2_3_WITHHELD`.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the withheld NSI counts of every world, a
                notice of those above :data:`NSI_STORIES_MAX` and a notice of the
                local heights.
            n_computed (int):
                The number of worlds computed.
            before_cut (Mapping[str, str]):
                By asset id, the occupancy class of each footprint whose unit count
                ``s2.2_nsi_join`` cut to the capacity of its gross area, as it stood
                before the cut.
            before (_StoryCountsBeforeJoin):
                What :meth:`_infer_story_counts` computed before the join, of which
                this step reads the height story counts and the local heights.

        Returns:
            pandas.DataFrame:
                The rows of the log ``local_heights``.

        Raises:
            ValueError:
                If an asset's source string is not one
                :func:`~brails.types.asset_inventory.read_source_string` reads.
        """
        merged = sources.merge_world(0)
        counts = before.height_story_counts
        local = set(
            before.local_heights.loc[
                before.local_heights['stories'].notna(), 'asset_id'
            ]
        )

        derived: dict[str, dict[str, Any]] = {}
        withheld: dict[str, dict[str, str]] = {}
        # (asset id, old count, new count or None, reason) per NSI count withheld.
        replaced: list[tuple] = []
        for asset_id, count in counts.items():
            features = merged.inventory[asset_id].features
            occupancy = before_cut.get(asset_id, features.get(OCCUPANCY_KEY))
            values = {STORIES_FROM_HEIGHT_KEY: count}
            code = read_source_string(asset_id, features)[
                _CODE_POSITION[STORIES_KEY]
            ]
            if is_missing_value(features.get(STORIES_KEY)):
                values[STORIES_KEY] = count
            elif code == SOURCE_CODES['nsi'] and (
                asset_id in local
                or occupancy != NSI_STORIES_CLASS
                or features[STORIES_KEY] > NSI_STORIES_MAX
            ):
                values[STORIES_KEY] = count
                withheld[asset_id] = {STORIES_KEY: 'nsi'}
                if asset_id in local:
                    reason = _LOCAL_HEIGHT_REASON
                elif occupancy == NSI_STORIES_CLASS:
                    reason = _NSI_ABOVE_MAX_HEIGHT_REASON
                else:
                    reason = (
                        'the footprint height gives the story count of an '
                        f'occupancy class other than {NSI_STORIES_CLASS}'
                    )
                replaced.append((asset_id, features[STORIES_KEY], count, reason))
            derived[asset_id] = values
        for asset_id, asset in merged.inventory.items():
            features = asset.features
            if (
                asset_id not in derived
                and before_cut.get(asset_id, features.get(OCCUPANCY_KEY))
                == NSI_STORIES_CLASS
                and read_source_string(asset_id, features)[
                    _CODE_POSITION[STORIES_KEY]
                ]
                == SOURCE_CODES['nsi']
                and features[STORIES_KEY] > NSI_STORIES_MAX
            ):
                withheld[asset_id] = {STORIES_KEY: 'nsi'}
                replaced.append(
                    (asset_id, features[STORIES_KEY], None, _NSI_ABOVE_MAX_REASON)
                )

        sources.add_part(
            'derived',
            STAGE_S2_3_RANK_STORY_COUNTS,
            _build_inventory(sorted(derived, key=str), centroids, derived),
        )
        sources.add_withheld(
            STAGE_S2_3_WITHHELD,
            _build_inventory(sorted(withheld, key=str), centroids, withheld),
        )
        for world in range(n_computed):
            for asset_id, old, new, reason in replaced:
                report.record_action(
                    asset_id,
                    STORIES_KEY,
                    stage='s2.3_rank_story_counts',
                    action='withheld',
                    world=world,
                    old=old,
                    new=new,
                    source='nsi',
                    reason=reason,
                )
        above = [
            new
            for _, _, new, reason in replaced
            if reason in (_NSI_ABOVE_MAX_HEIGHT_REASON, _NSI_ABOVE_MAX_REASON)
        ]
        if above:
            from_height = sum(new is not None for new in above)
            clauses = [
                f'{number} {"takes" if number == 1 else "take"} {what}'
                for number, what in (
                    (from_height, 'the story count of the footprint height'),
                    (
                        len(above) - from_height,
                        'a story count as a building without one does',
                    ),
                )
                if number
            ]
            report.note(
                f'NSI states more than {NSI_STORIES_MAX} stories for {len(above)} '
                f'building(s) of occupancy class {NSI_STORIES_CLASS}, a story count '
                'that is not used for that occupancy class: '
                + ', and '.join(clauses)
                + '.'
            )

        heights = _build_local_height_rows(
            before.local_heights, local, derived, withheld
        )
        _note_local_heights(heights, report)
        return heights

    def _draw_story_counts(
        self,
        logs: dict[str, pd.DataFrame],
        report: CompilationReport,
        n_computed: int,
        merged: AssetInventory,
        donors: AssetInventory,
        check: Callable[[object, Mapping[str, Any]], bool],
    ) -> tuple[dict[str, list[int | None]], dict[str, list]]:
        """
        Run s3.1_story_draw: draw a story count for every footprint without one.

        The section "s3.1_story_draw" of the README beside this module states the
        procedure.

        Args:
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``story_draw``.
            report (CompilationReport):
                The report, which receives a notice of the footprints that no donor
                gives a story count.
            n_computed (int):
                The number of worlds computed.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here.
            donors (AssetInventory):
                The observed donors, those of ``s4.1_imputation``.
            check (Callable[[object, Mapping[str, Any]], bool]):
                The structure type check. It refuses a drawn story count where a
                footprint with a local building type and an occupancy class of its
                own would be left without a structure type.

        Returns:
            tuple[dict[str, list[int | None]], dict[str, list]]:
                Per world, the story count drawn for each footprint without one,
                ``None`` in a world where no donor gave one, and the donor of each
                drawn story count.
        """
        missing = [
            asset_id
            for asset_id, asset in merged.inventory.items()
            if is_missing_value(asset.features.get(STORIES_KEY))
        ]
        own_classes = {
            asset_id: merged.inventory[asset_id].features[OCCUPANCY_KEY]
            for asset_id in missing
            if not is_missing_value(
                merged.inventory[asset_id].features.get(OCCUPANCY_KEY)
            )
        }
        drawn: dict[str, list[int | None]] = {
            a: [None] * n_computed for a in missing
        }
        drawn_from: dict[str, list] = {a: [None] * n_computed for a in missing}
        logged = []
        # The second run takes the nearest donors at any distance, for the worlds
        # in which the first found no donor within the cap or in the block group.
        for any_distance in (False, True):
            ids = [a for a in missing if None in drawn[a]]
            if not ids:
                break
            features = {
                asset_id: {
                    key: value
                    for key, value in merged.inventory[asset_id].features.items()
                    if key not in (OCCUPANCY_KEY, UNITS_KEY)
                }
                | {STORIES_KEY: collapse_realizations(drawn[asset_id])}
                for asset_id in ids
            }
            options = dict(self.imputer_options)
            if any_distance:
                options['cap_m'] = math.inf
            targets = _build_inventory(
                ids,
                {a: merged.inventory[a].coordinates for a in ids},
                features,
                n_pw=n_computed,
            )
            result = ObservedDonorImputer(**options, seed=self.seed).impute_stage(
                targets,
                donors,
                n_worlds=n_computed,
                validate=_make_draw_validation(check, own_classes),
            )
            named = imputation_donors_from_log(
                result.log, targets, n_worlds=n_computed
            ).inventory
            open_worlds = {
                (a, w) for a in ids for w in range(n_computed) if drawn[a][w] is None
            }
            for asset_id, asset in result.imputed.inventory.items():
                stories = asset.features.get(STORIES_KEY)
                for world in range(n_computed):
                    value = stories[world] if isinstance(stories, list) else stories
                    if drawn[asset_id][world] is None and value is not None:
                        drawn[asset_id][world] = value
                        donor = named[asset_id].features[IMPUTATION_DONOR_KEY]
                        drawn_from[asset_id][world] = (
                            donor[world] if isinstance(donor, list) else donor
                        )
            log = result.log[
                [
                    (a, w) in open_worlds
                    for a, w in zip(result.log['asset_id'], result.log['world'])
                ]
            ].copy()
            log['any_distance'] = any_distance
            logged.append(log)
        story_draw = (
            pd.concat(logged, ignore_index=True)
            if logged
            else pd.DataFrame(columns=[*LOG_COLUMNS, 'any_distance'])
        )
        story_draw['values'] = [
            json.dumps(dict(values), default=str, sort_keys=True)
            for values in story_draw['values']
        ]
        logs['story_draw'] = story_draw
        without = sum(None in counts for counts in drawn.values())
        if without:
            one = without == 1
            report.note(
                f'Story counts: {without} footprint{"s" * (not one)} found no donor '
                'of a story count at any distance. '
                f'{"Its unit count was" if one else "Their unit counts were"} not '
                'cut, and the unit budget read '
                f'{"its plan area" if one else "their plan areas"} at one story.'
            )
        return drawn, drawn_from

    def _cut_units_on_drawn_stories(  # noqa: C901
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        merged: AssetInventory,
        local_claims: _LocalClaims,
        drawn: Mapping[str, list[int | None]],
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> dict[str, dict[str, list]]:
        """
        Run s3.2_unit_cut: cut unit counts to the capacity a drawn story count gives.

        The section "s3.2_unit_cut" of the README beside this module states the
        procedure.

        Args:
            inputs (CompilerInputs):
                The study area's data.
            sources (_WorldSources):
                The sources, to which the cut values are added as the part
                :data:`STAGE_S3_2_UNIT_CUT` and the values they replace as the record
                :data:`STAGE_S3_2_UNIT_WITHHELD` and, with a local inventory,
                :data:`STAGE_S3_2_UNIT_WITHHELD_JOIN`.
            logs (dict[str, pandas.DataFrame]):
                The logs, whose ``unit_cut`` receives a row per cut and world.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the withheld values of each world.
            n_computed (int):
                The number of worlds computed.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here.
            local_claims (_LocalClaims):
                The local records as the budget reads them, whose claims are not cut
                here.
            drawn (Mapping[str, list[int | None]]):
                The story counts of ``s3.1_story_draw``, per world.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint.

        Returns:
            dict[str, dict[str, list]]:
                By asset id and feature, the cut value in each world, ``None`` in a
                world where the value is not cut.
        """
        reasons = _write_cut_reasons(self.min_unit_area_sqft)
        # The sources of the values a cut replaces, in their order of precedence.
        held = {
            label: compose_source_parts(
                sources.freeze,
                sources.parts[label],
                world=0,
                withheld=sources.withheld,
                label=label,
            ).inventory
            for label in _OCCUPANCY_SOURCE_LABELS
            if sources.parts[label]
        }
        cut: dict[str, dict[str, list]] = {}
        # The label of the value each cut replaces, and of a join's value beneath a
        # local one, per world.
        withheld: tuple[dict, dict] = ({}, {})
        rows, actions = [], []
        for asset_id, counts in drawn.items():
            features = merged.inventory[asset_id].features
            occupancy, units = features.get(OCCUPANCY_KEY), features.get(UNITS_KEY)
            codes = read_source_string(asset_id, features)
            labels = {
                SOURCE_LABELS.get(codes[_CODE_POSITION[key]])
                for key in (OCCUPANCY_KEY, UNITS_KEY)
            }
            if (
                asset_id in local_claims.claims
                or occupancy not in HOUSING_CLASSES
                or is_missing_value(units)
                or not labels <= set(_OCCUPANCY_SOURCE_LABELS)
            ):
                continue
            for world, stories in enumerate(counts):
                capacity = compute_footprint_capacity(
                    asset_id, stories, plans, floors, self.min_unit_area_sqft
                )
                if capacity is None:
                    continue
                occupancy_after, units_after = fit_to_capacity(
                    occupancy, units, capacity
                )
                if units_after == units:
                    continue
                rows.append(
                    (
                        asset_id,
                        world,
                        STAGE_S3_2_UNIT_CUT,
                        'local'
                        if SOURCE_LABELS.get(codes[_CODE_POSITION[UNITS_KEY]])
                        == 'local'
                        else 'nsi',
                        occupancy,
                        units,
                        capacity,
                        occupancy_after,
                        units_after,
                        True,
                    )
                )
                changed = {UNITS_KEY: units_after}
                if occupancy_after != occupancy:
                    changed[OCCUPANCY_KEY] = occupancy_after
                for feature, value in changed.items():
                    cut.setdefault(asset_id, {}).setdefault(
                        feature, [None] * n_computed
                    )[world] = value
                    holders = [
                        label
                        for label, part in held.items()
                        if asset_id in part
                        and not is_missing_value(
                            part[asset_id].features.get(feature)
                        )
                    ]
                    for record, label in zip(withheld, holders):
                        record.setdefault(asset_id, {}).setdefault(
                            feature, [None] * n_computed
                        )[world] = label
                        actions.append(
                            (
                                world,
                                asset_id,
                                feature,
                                held[label][asset_id].features[feature],
                                value,
                                label,
                            )
                        )
        sources.add_part(
            'imputed',
            STAGE_S3_2_UNIT_CUT,
            _build_world_inventory(sorted(cut, key=str), centroids, cut, n_computed),
        )
        for stage, record in zip(
            (STAGE_S3_2_UNIT_WITHHELD, STAGE_S3_2_UNIT_WITHHELD_JOIN)[
                : 1 if inputs.local is None else 2
            ],
            withheld,
        ):
            sources.add_withheld(
                stage,
                _build_world_inventory(
                    sorted(record, key=str), centroids, record, n_computed
                ),
            )
        logs['unit_cut'] = _build_unit_cut_log(
            [*logs['unit_cut'].itertuples(index=False, name=None), *rows]
        )
        for world, asset_id, feature, old, new, label in actions:
            report.record_action(
                asset_id,
                feature,
                stage=STAGE_S3_2_UNIT_CUT,
                action='withheld',
                world=world,
                old=old,
                new=new,
                source=label,
                reason=reasons[feature],
            )
        return cut

    def _read_local_claims(  # noqa: C901
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        merged: AssetInventory,
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> _LocalClaims:
        """
        Read the local records as ``s3.3_unit_budget`` passes them to the budget.

        Args:
            inputs (CompilerInputs):
                The study area's data, whose local inventory is read.
            sources (_WorldSources):
                The sources, whose parts of the NSI join hold the join's values.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint.

        Returns:
            _LocalClaims:
                The claims, the targets the records name and the values the claims
                replace, all empty without a local inventory. A claim whose
                occupancy classes the capacity of its stated story count cannot hold
                is among those whose occupancy class the budget replaces.
        """
        claims: dict[str, UnitClaim] = {}
        reclassed_claims = set()
        priority, nonresidential, derived = [], [], set()
        # (asset id, feature, source label, value, reason) per value the budget
        # replaces
        replaced: list[tuple[str, str, str, Any, str]] = []
        if inputs.local is not None:
            local = sources.freeze.read(STAGE_S1_2_LOCAL).inventory
            # The sources of the NSI join, which hold a unit count of the join that a
            # local unit count hides from the merged inventory.
            joined = {
                label: compose_source_parts(
                    sources.freeze,
                    sources.parts[label],
                    world=0,
                    withheld=sources.withheld,
                    label=label,
                ).inventory
                for label in ('nsi', 'derived')
            }
            for asset_id in sorted(local, key=str):
                features = merged.inventory[asset_id].features
                codes = read_source_string(asset_id, features)
                class_source = SOURCE_LABELS.get(
                    codes[_CODE_POSITION[OCCUPANCY_KEY]]
                )
                observed_class = (
                    features.get(OCCUPANCY_KEY) if class_source in joined else None
                )
                join_units = _read_join_units(
                    features, SOURCE_LABELS.get(codes[_CODE_POSITION[UNITS_KEY]])
                )
                record = local[asset_id].features
                reading = _read_local_record(record, observed_class, join_units)
                if reading.priority:
                    priority.append(asset_id)
                if reading.nonresidential:
                    nonresidential.append(asset_id)
                if reading.derived is not None:
                    derived.add(asset_id)
                if reading.claim is None:
                    continue
                claims[asset_id] = reading.claim
                capacity = compute_footprint_capacity(
                    asset_id,
                    features.get(STORIES_KEY),
                    plans,
                    floors,
                    self.min_unit_area_sqft,
                )
                if (
                    capacity is not None
                    and _fit_claim(reading.claim, capacity).classes
                    != reading.claim.classes
                ):
                    reclassed_claims.add(asset_id)
                for feature, origin, reason in reading.replaced:
                    if feature == OCCUPANCY_KEY:
                        reclassed_claims.add(asset_id)
                    if origin == 'local':
                        if not is_missing_value(record.get(feature)):
                            replaced.append(
                                (asset_id, feature, 'local', record[feature], reason)
                            )
                    elif feature == OCCUPANCY_KEY:
                        replaced.append(
                            (asset_id, feature, class_source, observed_class, reason)
                        )
                    else:
                        replaced.extend(
                            (
                                asset_id,
                                feature,
                                label,
                                part[asset_id].features[feature],
                                reason,
                            )
                            for label, part in joined.items()
                            if asset_id in part
                            and not is_missing_value(
                                part[asset_id].features.get(feature)
                            )
                        )
        return _LocalClaims(
            claims,
            reclassed_claims,
            priority,
            frozenset(nonresidential),
            derived,
            replaced,
        )

    def _allocate_units(
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        merged: AssetInventory,
        occupancy_source: Mapping[str, str | None],
        imputer: ObservedDonorImputer,
        boundary_assets: frozenset[str] | None,
        local_claims: _LocalClaims,
        drawn: Mapping[str, list[int | None]],
        cut: Mapping[str, Mapping[str, list]],
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> dict[str, bool]:
        """
        Run s3.3_unit_budget: the unit budget, called once per world.

        The section "s3.3_unit_budget" of the README beside this module states the
        procedure, and the section "Local inputs" states which local records the step
        passes as claims and which targets it names.

        Args:
            inputs (CompilerInputs):
                The study area's data, whose B25024 table and mobile-home park points
                the budget reads.
            sources (_WorldSources):
                The sources, to which the budget's values are added as the part
                :data:`STAGE_S3_3_UNIT_BUDGET`, the drawn story counts as the part
                :data:`STAGE_S3_1_STORY_DRAW`, the occupancy classes it relabels and
                the local values its claims replace as the record
                :data:`STAGE_S3_3_WITHHELD`, and, with a local inventory, the join's
                values its claims replace as the record
                :data:`STAGE_S3_3_WITHHELD_JOIN`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``budget``, ``budget_diagnostic``,
                ``budget_gaps`` and ``budget_nonresidential``, and in ``unit_cut``
                the claims cut to their capacity.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the replaced values of every world and
                notices of the budget's gaps.
            n_computed (int):
                The number of worlds computed.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here, since
                ``s4.1_imputation`` reads it after the budget.
            occupancy_source (Mapping[str, str | None]):
                The source of each footprint's occupancy class in ``merged``, as
                :func:`_read_occupancy_sources` reads it.
            imputer (ObservedDonorImputer):
                The imputer whose status round the budget takes and which s4.1 runs.
            boundary_assets (frozenset[str] | None):
                The footprints inside the boundary, whose block groups the notice of
                the gaps counts, or ``None`` without a boundary.
            local_claims (_LocalClaims):
                The local records as the budget reads them.
            drawn (Mapping[str, list[int | None]]):
                The story counts of ``s3.1_story_draw``, per world.
            cut (Mapping[str, Mapping[str, list]]):
                By asset id and feature, the unit count that ``s3.2_unit_cut`` cut to
                the capacity of the drawn story count, and the occupancy class that
                follows it, in each world, ``None`` in a world where the value is not
                cut.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint, as
                :func:`~brails.utils.unit_count_rules.gross_area` takes them.

        Returns:
            dict[str, bool]:
                The residential status that s4.1 gives the imputer, false for a
                footprint the budget passes on in any world and true for one it makes
                a dwelling or a mobile home or takes as a claim in every world.
        """
        claims, reclassed_claims, priority, nonresidential, derived, replaced = (
            local_claims
        )
        # A footprint has an observed occupancy class where one of
        # _OCCUPANCY_SOURCE_LABELS holds its class. The unit budget takes these
        # footprints and the claims as its reached footprints.
        reached_ids = [
            a
            for a, source in occupancy_source.items()
            if source in _OCCUPANCY_SOURCE_LABELS or a in claims
        ]
        target_ids = [
            a
            for a, source in occupancy_source.items()
            if source not in _OCCUPANCY_SOURCE_LABELS and a not in claims
        ]
        # A footprint whose value a cut replaced keeps the cut occupancy class.
        unit_cut = logs['unit_cut']
        kept_class = (
            derived
            | set(cut)
            | set(unit_cut.loc[unit_cut['origin'] == 'local', 'asset_id'])
        )
        relabel = {
            a: source
            for a, source in occupancy_source.items()
            if source in _RELABELED_SOURCES and a not in kept_class
        }
        parks = inputs.mh_park_points
        if isinstance(parks, AssetInventory):
            # The budget takes the points' longitude and latitude.
            parks = np.array(
                [asset.coordinates[0] for asset in parks.inventory.values()]
            )
        budget = ACSUnitBudget(
            inputs.b25024_block_groups,
            parks,
            imputer=imputer,
            seed=self.seed,
            threshold_sqft=0,
            warn_gaps=False,
            min_unit_area_sqft=self.min_unit_area_sqft,
            **self.budget_options,
        )
        allocations, cut_rows, claim_cuts = self._call_budget_per_world(
            inputs,
            sources,
            budget,
            merged,
            occupancy_source,
            drawn,
            cut,
            plans,
            floors,
            target_ids,
            reached_ids,
            relabel,
            local_claims,
            n_computed,
        )

        passed, status, values = self._combine_budget_worlds(allocations, n_computed)
        logs['budget'] = pd.concat(
            [a.log.assign(world=w) for w, a in enumerate(allocations)],
            ignore_index=True,
        )
        logs['budget_diagnostic'] = pd.concat(
            [a.diagnostic for a in allocations], ignore_index=True
        )
        logs['budget_gaps'] = gaps = pd.concat(
            [a.gaps.assign(world=w) for w, a in enumerate(allocations)],
            ignore_index=True,
        )
        logs['budget_nonresidential'] = pd.DataFrame(
            sorted(passed, key=lambda pair: (pair[1], str(pair[0]))),
            columns=['asset_id', 'world'],
        ).astype({'asset_id': object, 'world': int})
        self._note_budget_gaps(report, gaps, merged, boundary_assets, n_computed)
        # (world, asset id, feature, source label, value, reason) per value the
        # budget replaces, in each world.
        replacements = []
        for world, allocation in enumerate(allocations):
            replacements.extend(
                (
                    world,
                    row.asset_id,
                    row.feature,
                    row.source,
                    row.value,
                    'a footprint near a mobile-home park point made a mobile home',
                )
                for row in allocation.withheld.itertuples(index=False)
            )
            replacements.extend((world, *entry) for entry in replaced)
        replacements.extend(claim_cuts)
        logs['unit_cut'] = _build_unit_cut_log(
            [*unit_cut.itertuples(index=False, name=None), *cut_rows]
        )
        # A record withholds a feature of an asset from one source, so the join's
        # values that a claim replaces have a record of their own.
        withheld: dict[str, dict[str, list]] = {}
        withheld_join: dict[str, dict[str, list]] = {}
        for world, asset_id, feature, source, _, _ in replacements:
            record = (
                withheld_join
                if source != 'local' and asset_id in claims
                else withheld
            )
            record.setdefault(asset_id, {}).setdefault(feature, [None] * n_computed)[
                world
            ] = source
        kept = sorted(merged.inventory, key=str)
        for stage, record in (
            (STAGE_S3_3_WITHHELD, withheld),
            *(
                ()
                if inputs.local is None
                else ((STAGE_S3_3_WITHHELD_JOIN, withheld_join),)
            ),
        ):
            sources.add_withheld(
                stage,
                _build_world_inventory(
                    sorted(record, key=str), centroids, record, n_computed
                ),
            )
        sources.add_part(
            'imputed',
            STAGE_S3_3_UNIT_BUDGET,
            _build_world_inventory(
                kept,
                centroids,
                {a: values[a] for a in kept if a in values},
                n_computed,
                vector_features=allocations[0].imputed.vector_features,
            ),
        )
        # A drawn story count stays where the footprint holds an occupancy class
        # after the budget and is not passed on. Elsewhere s4.1 copies a story count,
        # with the occupancy class of the same donor where the footprint holds none.
        story_draw = {}
        for asset_id, counts in drawn.items():
            own = not is_missing_value(
                merged.inventory[asset_id].features.get(OCCUPANCY_KEY)
            )
            budgeted = values.get(asset_id, {}).get(
                OCCUPANCY_KEY, [None] * n_computed
            )
            kept_counts = [
                count
                if budgeted[w] is not None or (own and (asset_id, w) not in passed)
                else None
                for w, count in enumerate(counts)
            ]
            if any(count is not None for count in kept_counts):
                story_draw[asset_id] = {STORIES_KEY: kept_counts}
        sources.add_part(
            'imputed',
            STAGE_S3_1_STORY_DRAW,
            _build_world_inventory(kept, centroids, story_draw, n_computed),
        )

        by_world: dict[int, list] = {world: [] for world in range(n_computed)}
        for world, *entry in replacements:
            by_world[world].append(entry)
        for world in range(n_computed):
            for asset_id, feature, source, old, reason in by_world[world]:
                report.record_action(
                    asset_id,
                    feature,
                    stage=STAGE_S3_3_UNIT_BUDGET,
                    action='withheld',
                    world=world,
                    old=old,
                    new=values.get(asset_id, {}).get(feature, [None] * n_computed)[
                        world
                    ],
                    source=source,
                    reason=reason,
                )
        return status

    def _call_budget_per_world(
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        budget: ACSUnitBudget,
        merged: AssetInventory,
        occupancy_source: Mapping[str, str | None],
        drawn: Mapping[str, list[int | None]],
        cut: Mapping[str, Mapping[str, list]],
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
        target_ids: Sequence[str],
        reached_ids: Sequence[str],
        relabel: Mapping[str, str],
        local_claims: _LocalClaims,
        n_computed: int,
    ) -> tuple[list[UnitBudgetResult], list[tuple], list[tuple]]:
        """
        Call the unit budget once per world, on that world's gross areas and claims.

        Args:
            inputs (CompilerInputs):
                The study area's data, whose local inventory the claims read.
            sources (_WorldSources):
                The sources, whose frozen local records the claims read.
            budget (ACSUnitBudget):
                The unit budget, built with the compiler's settings.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here.
            occupancy_source (Mapping[str, str | None]):
                The source of each footprint's occupancy class in ``merged``.
            drawn (Mapping[str, list[int | None]]):
                The story counts of ``s3.1_story_draw``, per world.
            cut (Mapping[str, Mapping[str, list]]):
                By asset id and feature, the unit count that ``s3.2_unit_cut`` cut to
                the capacity of the drawn story count, and the occupancy class that
                follows it, in each world, ``None`` in a world where the value is not
                cut.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint, as
                :func:`~brails.utils.unit_count_rules.gross_area` takes them.
            target_ids (Sequence[str]):
                The footprints without an observed occupancy class that hold no
                claim, to which the budget may give an occupancy class and a unit
                count.
            reached_ids (Sequence[str]):
                The footprints with an observed occupancy class, and the claims.
            relabel (Mapping[str, str]):
                The footprints the mobile-home rule may convert, with the source of
                their occupancy class.
            local_claims (_LocalClaims):
                The local records as the budget reads them.
            n_computed (int):
                The number of worlds computed.

        Returns:
            tuple[list[UnitBudgetResult], list[tuple], list[tuple]]:
                The budget's result in each world, in world order; the rows of the
                log ``unit_cut`` of the claims cut; and, per value a claim cut
                replaces, (world, asset id, feature, source label, value, reason).
        """
        local = (
            {}
            if inputs.local is None
            else sources.freeze.read(STAGE_S1_2_LOCAL).inventory
        )
        claim_cuts = []
        read_class = {
            a for a, feature, *_ in local_claims.replaced if feature == OCCUPANCY_KEY
        }
        cut_rows = []
        allocations: list[UnitBudgetResult] = []
        for world in range(n_computed):
            # The world's working inventory: world 0 with its drawn story counts and
            # the values of s3.2_unit_cut.
            working = _select_assets(merged, merged.inventory)
            for asset_id in drawn.keys() | cut.keys():
                asset = merged.inventory[asset_id]
                values = {
                    feature: by_world[world]
                    for feature, by_world in cut.get(asset_id, {}).items()
                    if by_world[world] is not None
                }
                if drawn.get(asset_id, [None] * n_computed)[world] is not None:
                    values[STORIES_KEY] = drawn[asset_id][world]
                working.inventory[asset_id] = Asset(
                    asset_id, asset.coordinates, {**asset.features, **values}
                )
            world_claims, rows, cuts = self._cut_claims_in_world(
                world,
                working,
                local_claims.claims,
                local,
                occupancy_source,
                merged,
                read_class,
                plans,
                floors,
            )
            cut_rows.extend(rows)
            claim_cuts.extend(cuts)
            gross_areas = {}
            for asset_id, plan in plans.items():
                stories = stated_number(
                    working.inventory[asset_id].features.get(STORIES_KEY)
                )
                gross_areas[asset_id] = gross_area(
                    plan,
                    1.0 if stories is None else stories,
                    floors.get(asset_id, ()),
                )
            allocations.append(
                budget.allocate(
                    _select_assets(
                        working, target_ids, vector_features=DEFAULT_VECTOR_FEATURES
                    ),
                    _select_assets(
                        working, reached_ids, vector_features=DEFAULT_VECTOR_FEATURES
                    ),
                    world=world,
                    relabel_sources=relabel,
                    claims=world_claims,
                    priority=local_claims.priority,
                    nonresidential=local_claims.nonresidential,
                    gross_areas=gross_areas,
                )
            )
        return allocations, cut_rows, claim_cuts

    def _cut_claims_in_world(
        self,
        world: int,
        working: AssetInventory,
        claims: Mapping[str, UnitClaim],
        local: Mapping[str, Asset],
        occupancy_source: Mapping[str, str | None],
        merged: AssetInventory,
        read_class: Collection[str],
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
    ) -> tuple[dict[str, UnitClaim], list[tuple], list[tuple]]:
        """
        Cut the claims of one world to the capacity of their footprints.

        Args:
            world (int):
                The index of the world whose claims are cut.
            working (AssetInventory):
                The world's working inventory, with its story counts.
            claims (Mapping[str, UnitClaim]):
                By asset id, the claim of each footprint whose local record is a
                claim, with its occupancy classes and least unit count, before this
                world's cut to capacity.
            local (Mapping[str, Asset]):
                The local records, by asset id.
            occupancy_source (Mapping[str, str | None]):
                The source of each footprint's occupancy class in ``merged``.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. Not changed here.
            read_class (Collection[str]):
                The claims whose occupancy class the reading of the local records
                already replaces.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint.

        Returns:
            tuple[dict[str, UnitClaim], list[tuple], list[tuple]]:
                The world's claims, each within its footprint's capacity; a row of
                the log ``unit_cut`` per claim cut; and, per value a claim cut
                replaces, (world, asset id, feature, source label, value, reason).
        """
        lowered = (
            'the occupancy class is lowered to the occupancy class whose least '
            f'unit count its gross area holds at {self.min_unit_area_sqft:g} sq ft '
            'per unit'
        )
        world_claims, cut_rows, claim_cuts = {}, [], []
        for asset_id, claim in claims.items():
            capacity = compute_footprint_capacity(
                asset_id,
                working.inventory[asset_id].features.get(STORIES_KEY),
                plans,
                floors,
                self.min_unit_area_sqft,
            )
            world_claims[asset_id] = claim
            if capacity is None:
                continue
            world_claims[asset_id] = fitted = _fit_claim(claim, capacity)
            if fitted == claim:
                continue
            own, _, units, flagged = _read_local_occupancy(local[asset_id].features)
            if own is None and len(claim.classes) == 1:
                own = claim.classes[0]
            cut_rows.append(
                (
                    asset_id,
                    world,
                    STAGE_S3_3_UNIT_BUDGET,
                    'local',
                    own,
                    units if flagged else None,
                    capacity,
                    own if fitted.classes == claim.classes else fitted.classes[0],
                    fitted.least,
                    True,
                )
            )
            source = occupancy_source[asset_id]
            if (
                fitted.classes != claim.classes
                and asset_id not in read_class
                and source in _OCCUPANCY_SOURCE_LABELS
            ):
                claim_cuts.append(
                    (
                        world,
                        asset_id,
                        OCCUPANCY_KEY,
                        source,
                        merged.inventory[asset_id].features[OCCUPANCY_KEY],
                        lowered,
                    )
                )
        return world_claims, cut_rows, claim_cuts

    @staticmethod
    def _combine_budget_worlds(
        allocations: Sequence[UnitBudgetResult], n_computed: int
    ) -> tuple[set[tuple[str, int]], dict[str, bool], dict[str, dict]]:
        """
        Combine the unit budget's results of every world.

        Args:
            allocations (Sequence[UnitBudgetResult]):
                The budget's result in each world, in world order.
            n_computed (int):
                The number of worlds computed.

        Returns:
            tuple[set[tuple[str, int]], dict[str, bool], dict[str, dict]]:
                Each footprint passed on, with the world; the residential status
                that s4.1 gives the imputer; and the budget's values of each
                footprint, per feature and world.

        Raises:
            RuntimeError:
                If a world's budget dropped a footprint, which the compiler's
                ``threshold_sqft`` of 0 rules out.
        """
        dropped = {a for allocation in allocations for a in allocation.dropped}
        if dropped:
            msg = (
                f'The unit budget dropped {len(dropped)} footprint(s) at a '
                'threshold_sqft of 0, which the compiler does not handle.'
            )
            raise RuntimeError(msg)
        passed = {
            (asset_id, world)
            for world, allocation in enumerate(allocations)
            for asset_id in allocation.nonresidential
        }
        status = {}
        for asset_id in {a for a, _ in passed}:
            status[asset_id] = False
        for asset_id in set(allocations[0].residential) - status.keys():
            if all(a.residential.get(asset_id) is True for a in allocations):
                status[asset_id] = True
        # The budget's values of each footprint, per feature and world.
        values: dict[str, dict[str, list]] = {}
        for world, allocation in enumerate(allocations):
            for asset_id, asset in allocation.imputed.inventory.items():
                for feature, value in asset.features.items():
                    values.setdefault(asset_id, {}).setdefault(
                        feature, [None] * n_computed
                    )[world] = value[0] if isinstance(value, list) else value
        return passed, status, values

    @staticmethod
    def _note_budget_gaps(
        report: CompilationReport,
        gaps: pd.DataFrame,
        merged: AssetInventory,
        boundary_assets: frozenset[str] | None,
        n_computed: int,
    ) -> None:
        """
        Add to the report the notices of the unit budget's gaps.

        Args:
            report (CompilationReport):
                The report, which receives the notices.
            gaps (pandas.DataFrame):
                The budget's log ``budget_gaps``, with the column ``world``.
            merged (AssetInventory):
                World 0's inventory as ``s2.3_rank_story_counts`` leaves it: one
                asset per footprint, each feature from the first source in
                :data:`PRECEDENCE` with a value for it that is not withheld. Up to
                that step every world holds the same values. The method reads from it
                the block group of each footprint inside the boundary, and does not
                change it.
            boundary_assets (frozenset[str] | None):
                The footprints inside the boundary, whose block groups the notice of
                the gaps counts, or ``None`` without a boundary.
            n_computed (int):
                The number of worlds computed.
        """
        # The notices give the largest count over the worlds of each count summed
        # over one world's gaps.
        inside_groups = (
            None
            if boundary_assets is None
            else {
                merged.inventory[a].features.get(BLOCK_GROUP_KEY)
                for a in boundary_assets
                if a in merged.inventory
            }
        )
        found = []
        for world in range(n_computed):
            world_gaps = gaps[gaps['world'] == world]
            short = world_gaps[world_gaps['kind'] == GAP_CANDIDATE_SHORTFALL]
            over = world_gaps[world_gaps['kind'] == GAP_UNITS_OVER_CAPACITY]
            groups = set(short['block_group']) | set(over['block_group'])
            lost = world_gaps[
                world_gaps['kind'].isin(
                    [
                        GAP_BIN_WITHOUT_BUILDING,
                        GAP_MOBILE_HOME_SHORTFALL,
                        GAP_UNITS_CLIPPED,
                        GAP_UNITS_OVER_CAPACITY,
                    ]
                )
                & world_gaps['block_group'].isin(groups)
            ]
            inside = groups & (inside_groups or set())
            beyond = world_gaps[world_gaps['kind'] == GAP_UNITS_BEYOND_CENSUS]
            found.append(
                (
                    len(groups),
                    int(lost['units'].sum()),
                    int(short['count'].sum()),
                    len(inside),
                    int(lost.loc[lost['block_group'].isin(inside), 'units'].sum()),
                    int(beyond['count'].sum()),
                    beyond['block_group'].nunique(),
                    int(beyond['units'].sum()),
                )
            )
        (
            n_groups,
            units,
            buildings,
            n_inside,
            held,
            claimed,
            in_groups,
            beyond_units,
        ) = (max(counts) for counts in zip(*found))
        if n_groups:
            where = f'In {n_groups} block group{"s" * (n_groups != 1)}, '
            sentences = []
            if units:
                sentences.append(
                    f'{where}the footprints cannot hold all the housing units the '
                    f'census counts: {units} housing unit{"s" * (units != 1)} found '
                    f'no footprint to hold {"them" if units != 1 else "it"}.'
                )
            if buildings:
                sentences.append(
                    ('The census' if units else f'{where}the census')
                    + ' counts housing units by the number of units in their '
                    f'building, and {buildings} of the buildings those units '
                    'need, at the middle of each size bin, found no footprint.'
                )
            if units:
                sentences.append(
                    'The inventory therefore holds fewer housing units there than '
                    'the census.'
                )
            if boundary_assets is not None:
                sentences.append(
                    f'Of these block groups, {n_inside} '
                    f'hold{"s" * (n_inside == 1)} footprints inside the boundary'
                    + (f', with {held} of these housing units.' if held else '.')
                    if n_inside
                    else 'None of these block groups holds footprints inside the '
                    'boundary.'
                )
            sentences.append(
                'The log budget_gaps lists the units and buildings by block group.'
            )
            report.note(' '.join(sentences))
        if claimed:
            report.note(
                f'In {in_groups} block group{"s" * (in_groups != 1)}, {claimed} '
                f'local record{"s" * (claimed != 1)} '
                f'hold{"s" * (claimed == 1)} {beyond_units} '
                f'unit{"s" * (beyond_units != 1)} more than the census counts for '
                'buildings of their size, as the log budget_gaps records under '
                f'{GAP_UNITS_BEYOND_CENSUS}.'
            )

    def _impute_from_donors(  # noqa: C901
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        n_computed: int,
        merged: AssetInventory,
        occupancy_source: Mapping[str, str | None],
        imputer: ObservedDonorImputer,
        donors: AssetInventory,
        status: Mapping[str, bool],
        local_claims: _LocalClaims,
        report: CompilationReport,
        plans: Mapping[str, float],
        floors: Mapping[str, Sequence[tuple[float, float]]],
        check: Callable[[object, Mapping[str, Any]], bool],
    ) -> _ImputationOutcome:
        """
        Run s4.1: fill what is still missing from observed donors.

        The targets hold, in each world, their features in that world's merged
        inventory after ``s3.3_unit_budget``, and for a target whose residential
        status the budget decided, the imputer takes that status in place of its own
        status round. The section "s4.1_imputation" of the README beside this module
        states the procedure.

        Args:
            sources (_WorldSources):
                The sources, to which the imputed values are added as the part
                :data:`STAGE_S4_1_IMPUTATION`, and the occupancy classes of the
                targets that the fill lowers as the record
                :data:`STAGE_S4_1_WITHHELD`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``imputer``.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            n_computed (int):
                The number of worlds computed.
            merged (AssetInventory):
                The inventory that ``s3.3_unit_budget`` read, world 0's as
                ``s2.3_rank_story_counts`` leaves it: one asset per footprint, each
                feature from the first source in :data:`PRECEDENCE` with a value for
                it that is not withheld. Up to that step every world holds the same
                values. Not changed here.
            occupancy_source (Mapping[str, str | None]):
                The source of each footprint's occupancy class in ``merged``, as
                ``s3.3_unit_budget`` read it.
            imputer (ObservedDonorImputer):
                The imputer the unit budget was given.
            donors (AssetInventory):
                The observed donors, those of ``s3.1_story_draw``. A claim whose
                occupancy class ``s3.3_unit_budget`` replaces or the cut before it
                lowers is not one.
            status (Mapping[str, bool]):
                The residential status ``s3.3_unit_budget`` gives targets.
            local_claims (_LocalClaims):
                The local records as ``s3.3_unit_budget`` read them. A target that a
                local record names ``NONRESIDENTIAL`` draws from the donors of the
                nonresidential tier alone.
            report (CompilationReport):
                The report, which receives a row for each unit count the step fills
                or replaces and each occupancy class it lowers, in the world it
                does so.
            plans (Mapping[str, float]):
                Each footprint's plan area in square feet.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint.
            check (Callable[[object, Mapping[str, Any]], bool]):
                The structure type check, which refuses a copy that leaves the target
                no structure type.

        Returns:
            _ImputationOutcome:
                The imputer, its targets and its log.
        """
        # A claim's unit count before the budget is missing or a minimum, and a unit
        # count on an occupancy class outside UNIT_COUNT_CLASSES counts no housing
        # units, so neither kind of donor gives one.
        for asset_id, asset in list(donors.inventory.items()):
            if UNITS_KEY in asset.features and (
                asset_id in local_claims.claims
                or asset.features.get(OCCUPANCY_KEY) not in UNIT_COUNT_CLASSES
            ):
                donors.inventory[asset_id] = Asset(
                    asset_id,
                    asset.coordinates,
                    {k: v for k, v in asset.features.items() if k != UNITS_KEY},
                )
        # Every footprint that is not an observed donor is a target, with its
        # features in each world's merged inventory.
        target_ids = [a for a in merged.inventory if a not in donors.inventory]
        by_world: dict[str, dict[str, list]] = {a: {} for a in target_ids}
        for world in range(n_computed):
            merged_world = sources.merge_world(world)
            for asset_id in target_ids:
                for key, value in merged_world.inventory[asset_id].features.items():
                    by_world[asset_id].setdefault(key, [None] * n_computed)[
                        world
                    ] = value
            del merged_world
        targets = _build_world_inventory(
            target_ids,
            {a: merged.inventory[a].coordinates for a in target_ids},
            by_world,
            n_computed,
        )
        # A target that a local record names NONRESIDENTIAL draws only from the donors
        # whose occupancy class is of the nonresidential tier, which excludes lodging.
        named = [a for a in targets.inventory if a in local_claims.nonresidential]
        runs = [
            (
                [
                    a
                    for a in targets.inventory
                    if a not in local_claims.nonresidential
                ],
                donors,
            )
        ]
        if named:
            runs.append(
                (
                    named,
                    _select_assets(
                        donors,
                        [
                            a
                            for a, asset in donors.inventory.items()
                            if occupancy_tier(asset.features[OCCUPANCY_KEY])
                            == TIER_NONRESIDENTIAL
                        ],
                    ),
                )
            )
        imputations = [
            imputer.impute_stage(
                _select_assets(targets, ids, n_pw=n_computed),
                pool,
                n_worlds=n_computed,
                status=status,
                # A copy passes when its occupancy class and story count are a
                # plausible pair that leaves a local building type a structure type.
                validate=_make_draw_validation(check),
            )
            for ids, pool in runs
        ]
        imputed = {
            asset_id: asset
            for imputation in imputations
            for asset_id, asset in imputation.imputed.inventory.items()
        }
        imputation_log = imputations[0].log
        if len(imputations) > 1:
            imputation_log = pd.concat(
                [imputation.log for imputation in imputations], ignore_index=True
            ).sort_values(
                'asset_id',
                key=lambda ids: ids.astype(str),
                kind='stable',
                ignore_index=True,
            )
        imputer_log = imputation_log.copy()
        imputer_log['values'] = [
            json.dumps(dict(values), default=str, sort_keys=True)
            for values in imputer_log['values']
        ]
        logs['imputer'] = imputer_log
        # A footprint with an observed occupancy class outside the residential
        # classes is a target for its story count only, since the join gives units
        # only to the NSI points of housing.
        for asset_id, asset in imputed.items():
            class_of = merged.inventory[asset_id].features.get(OCCUPANCY_KEY)
            if (
                occupancy_source[asset_id] in _OCCUPANCY_SOURCE_LABELS
                and class_of not in UNIT_COUNT_CLASSES
            ):
                asset.features.pop(UNITS_KEY, None)

        values = {asset_id: asset.features for asset_id, asset in imputed.items()}
        filled: dict[str, dict[str, list]] = {}
        withheld: dict[str, dict[str, list]] = {}
        # (world, asset id, feature, old value, reason) per value the fill writes
        rows = []
        for asset_id, target in targets.inventory.items():
            for world in range(n_computed):
                # Each feature's value in the world, and whether it was copied.
                found = {}
                for key in (OCCUPANCY_KEY, UNITS_KEY, STORIES_KEY):
                    for copied, held in (
                        (True, values.get(asset_id, {})),
                        (False, target.features),
                    ):
                        value = held.get(key)
                        value = value[world] if isinstance(value, list) else value
                        if not is_missing_value(value):
                            found[key] = (value, copied)
                            break
                occupancy, copied_class = found.get(OCCUPANCY_KEY, (None, True))
                if occupancy not in UNIT_COUNT_CLASSES:
                    continue
                low, high = unit_range(occupancy)
                units, copied = found.get(UNITS_KEY, (None, True))
                if units is not None and not copied:
                    continue
                in_range = units is not None and (
                    low <= units <= (units if high is None else high)
                )
                count = units if in_range else WHOLE_UNIT_MIDPOINTS[occupancy]
                capacity = compute_footprint_capacity(
                    asset_id,
                    found.get(STORIES_KEY, (None,))[0],
                    plans,
                    floors,
                    self.min_unit_area_sqft,
                )
                lowered = occupancy
                if capacity is not None:
                    lowered, count = fit_to_capacity(occupancy, count, capacity)
                if in_range and count == units:
                    continue
                cut = (
                    ', cut to the units its gross area holds'
                    if count != WHOLE_UNIT_MIDPOINTS[occupancy]
                    else ''
                )
                filled.setdefault(asset_id, {}).setdefault(
                    UNITS_KEY, [None] * n_computed
                )[world] = count
                rows.append(
                    (
                        world,
                        asset_id,
                        UNITS_KEY,
                        units,
                        count,
                        'a dwelling without a unit count takes the midpoint unit '
                        f'count of its occupancy class{cut}'
                        if units is None
                        else 'a copied unit count is cut to the units its gross '
                        'area holds'
                        if in_range
                        else 'a copied unit count outside the range of the '
                        "dwelling's occupancy class is replaced by the midpoint "
                        f'unit count of that occupancy class{cut}',
                    )
                )
                if lowered == occupancy:
                    continue
                filled[asset_id].setdefault(OCCUPANCY_KEY, [None] * n_computed)[
                    world
                ] = lowered
                rows.append(
                    (
                        world,
                        asset_id,
                        OCCUPANCY_KEY,
                        occupancy,
                        lowered,
                        _write_cut_reasons(self.min_unit_area_sqft)[OCCUPANCY_KEY],
                    )
                )
                if not copied_class:
                    codes = target.features[SOURCE_STRING_KEY]
                    codes = codes[world] if isinstance(codes, list) else codes
                    withheld.setdefault(asset_id, {}).setdefault(
                        OCCUPANCY_KEY, [None] * n_computed
                    )[world] = SOURCE_LABELS[codes[_CODE_POSITION[OCCUPANCY_KEY]]]
        for asset_id, by_feature in filled.items():
            for feature, by_world in by_feature.items():
                given = values.get(asset_id, {}).get(feature)
                given = given if isinstance(given, list) else [given] * n_computed
                values[asset_id] = {
                    **values.get(asset_id, {}),
                    feature: collapse_realizations(
                        [
                            old if new is None else new
                            for new, old in zip(by_world, given)
                        ]
                    ),
                }
        kept = sorted(merged.inventory, key=str)
        sources.add_part(
            'imputed',
            STAGE_S4_1_IMPUTATION,
            _build_inventory(
                kept,
                centroids,
                values,
                n_pw=n_computed,
                vector_features=imputations[0].imputed.vector_features,
            ),
        )
        sources.add_withheld(
            STAGE_S4_1_WITHHELD,
            _build_world_inventory(
                sorted(withheld, key=str), centroids, withheld, n_computed
            ),
        )
        for world, asset_id, feature, old, new, reason in sorted(
            rows, key=lambda row: (row[0], str(row[1]))
        ):
            report.record_action(
                asset_id,
                feature,
                stage=STAGE_S4_1_IMPUTATION,
                action='derived',
                world=world,
                old=old,
                new=new,
                source='imputed',
                reason=reason,
            )
        return _ImputationOutcome(imputer, targets, imputation_log)

    def _draw_residential_years(
        self,
        inputs: CompilerInputs,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
    ) -> None:
        """
        Run s4.2 in every world: the year built of residential buildings.

        The section "s4.2_residential_year" of the README beside this module states
        the procedure.

        Args:
            inputs (CompilerInputs):
                The study area's data, whose census tables the year sampler reads.
            sources (_WorldSources):
                The sources, to which the years are added as the part
                :data:`STAGE_S4_2_RESIDENTIAL_YEAR`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``year_fit``, with a ``world`` column.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the exclusions of every world.
            n_computed (int):
                The number of worlds computed.
        """
        view = sources.freeze.read(STAGE_S4_1_VIEW)
        kept = list(view.inventory)
        assembled = AssetInventory()
        fits = []
        for world in range(n_computed):
            started = time.perf_counter()
            frozen = view.get_world_realization(world)
            sampler = ACSYearBuiltSampler(
                inputs.b25034_block_groups,
                inputs.b25034_tracts,
                inputs.b25127_tracts,
                seed=self.seed,
                world=world,
                **self.sampler_options,
            ).fit(frozen)
            fits.append(sampler.fit_report.reset_index().assign(world=world))
            targets = [
                a
                for a, asset in frozen.inventory.items()
                if asset.features.get(OCCUPANCY_KEY) in UNIT_COUNT_CLASSES
                and is_missing_value(asset.features.get(YEAR_BUILT_KEY))
            ]
            verdicts = sampler.check(_select_assets(frozen, targets))
            for row in verdicts[verdicts['diagnosis'] != DIAGNOSIS_OK].itertuples():
                report.record_exclusion(
                    row.Index,
                    world=world,
                    stage='s4.2_residential_year',
                    category=_DIAGNOSIS_CATEGORY[row.diagnosis],
                    diagnosis=row.diagnosis,
                    detail=row.detail,
                    resolvable_by=row.resolvable_by,
                )
            passing = list(verdicts.index[verdicts['diagnosis'] == DIAGNOSIS_OK])
            years = sampler.draw(_select_assets(frozen, passing))
            assembled.add_world(
                _build_inventory(
                    kept,
                    centroids,
                    {
                        asset_id: {YEAR_BUILT_KEY: int(year)}
                        for asset_id, year in years.items()
                    },
                    vector_features=(),
                )
            )
            del frozen
            report.set_timing(
                's4.2_residential_year', time.perf_counter() - started, world=world
            )

        logs['year_fit'] = pd.concat(fits, ignore_index=True)
        started = time.perf_counter()
        sources.add_part('drawn', STAGE_S4_2_RESIDENTIAL_YEAR, assembled)
        report.set_timing(
            's4.2_residential_year_freeze', time.perf_counter() - started
        )

    def _redraw_implausible_pairs(
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        imputer: ObservedDonorImputer,
        stories: StoriesFromHeightInferer,
        check: Callable[[object, Mapping[str, Any]], bool],
    ) -> None:
        """
        Re-draw implausible pairs of occupancy class and story count in every world.

        In ``s4.3_pair_redraw``, each world's re-draw reads that world's inventory,
        merged from the sources after ``s4.2_residential_year``, and its donors are
        selected again in the view :data:`STAGE_S4_1_VIEW` in that world. The
        section "s4.3_pair_redraw" of the README beside this module states the
        procedure.

        Args:
            sources (_WorldSources):
                The sources, to which the re-drawn values are added as the part
                :data:`STAGE_S4_3_PAIR_REDRAW`, the height counts that replace NSI's
                as the part :data:`STAGE_S4_3_DERIVED`, and the values they replace
                as the record :data:`STAGE_S4_3_WITHHELD`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``pair_redraw``, with a ``world`` column.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, which receives the actions of every world.
            n_computed (int):
                The number of worlds computed.
            imputer (ObservedDonorImputer):
                The imputer of s4.1, whose draw the pair re-draw takes.
            stories (StoriesFromHeightInferer):
                The inferer of story counts from footprint heights.
            check (Callable[[object, Mapping[str, Any]], bool]):
                The structure type check, which refuses a donor whose values leave
                the building no structure type.

        Raises:
            ValueError:
                If an asset's source string is not one
                :func:`~brails.types.asset_inventory.read_source_string` reads.
        """
        view = sources.freeze.read(STAGE_S4_1_VIEW)
        kept = list(view.inventory)
        stages = (STAGE_S4_3_WITHHELD, STAGE_S4_3_PAIR_REDRAW, STAGE_S4_3_DERIVED)
        assembled = {stage: AssetInventory() for stage in stages}
        redraws = []
        for world in range(n_computed):
            started = time.perf_counter()
            frozen = view.get_world_realization(world)
            merged_world = sources.merge_world(world)
            new: dict[str, dict[str, dict[str, Any]]] = {
                stage: {} for stage in stages
            }
            # The re-draw draws from the observed donors of the view.
            donors = _select_observed_donors(
                frozen, _read_occupancy_sources(frozen), ()
            )
            redraw = PairRedraw(
                imputer, donors, stories, world=world, check=check
            ).redraw(merged_world)
            redraws.append(redraw.log)
            for row in redraw.withheld.itertuples(index=False):
                new[STAGE_S4_3_WITHHELD].setdefault(row.asset_id, {})[
                    row.feature
                ] = row.source
                replaced = {
                    **redraw.updates.get(row.asset_id, {}),
                    **redraw.derived.get(row.asset_id, {}),
                }
                report.record_action(
                    row.asset_id,
                    row.feature,
                    stage='s4.3_pair_redraw',
                    action='withheld',
                    world=world,
                    old=row.value,
                    new=replaced.get(row.feature),
                    source=row.source,
                    reason=(
                        'a member of an implausible pair of occupancy class and '
                        'story count'
                    ),
                )
            for label, stage, action, reason, values_of in (
                (
                    'imputed',
                    STAGE_S4_3_PAIR_REDRAW,
                    'redrawn',
                    "a donor's value for a member of an implausible pair",
                    redraw.updates,
                ),
                (
                    'derived',
                    STAGE_S4_3_DERIVED,
                    'derived',
                    "the footprint height's count for an uncorroborated NSI count",
                    redraw.derived,
                ),
            ):
                for asset_id, values in values_of.items():
                    for feature, value in values.items():
                        report.record_action(
                            asset_id,
                            feature,
                            stage='s4.3_pair_redraw',
                            action=action,
                            world=world,
                            old=merged_world.inventory[asset_id].features.get(
                                feature
                            ),
                            new=value,
                            source=label,
                            reason=reason,
                        )
                    new[stage].setdefault(asset_id, {}).update(values)
                    _write_coded_values(
                        asset_id,
                        merged_world.inventory[asset_id].features,
                        values,
                        label,
                    )

            for stage in stages:
                assembled[stage].add_world(
                    _build_inventory(kept, centroids, new[stage], vector_features=())
                )
            del frozen, merged_world
            report.set_timing(
                's4.3_pair_redraw', time.perf_counter() - started, world=world
            )

        logs['pair_redraw'] = pd.concat(redraws, ignore_index=True)
        started = time.perf_counter()
        sources.add_withheld(STAGE_S4_3_WITHHELD, assembled[STAGE_S4_3_WITHHELD])
        sources.add_part(
            'imputed', STAGE_S4_3_PAIR_REDRAW, assembled[STAGE_S4_3_PAIR_REDRAW]
        )
        sources.add_part(
            'derived', STAGE_S4_3_DERIVED, assembled[STAGE_S4_3_DERIVED]
        )
        report.set_timing('s4.3_pair_redraw_freeze', time.perf_counter() - started)

    def _assign_structure_in_each_world(
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        *,
        state: str,
        seismic_zone: str,
    ) -> None:
        """
        Give each building its design level, structure type and height class.

        This runs in every world and also applies the W1 carve-out. Each world's
        draws read that world's inventory, merged from the sources after
        ``s4.3_pair_redraw``. A building excluded from the world by an earlier step,
        which can only be ``s4.2_residential_year``, takes none. The section
        "s5.1_structure" of the README beside this module states the procedure.

        Args:
            sources (_WorldSources):
                The sources after ``s4.3_pair_redraw``, which each world's merge
                reads, and to which the structure types are added as the part
                :data:`STAGE_S5_1_STRUCTURE` and the design levels, height classes
                and carve-out levels as the part :data:`STAGE_S5_1_DERIVED`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``resolution``, with a ``world`` column.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, whose exclusions are read and which receives the actions
                and exclusions of every world.
            n_computed (int):
                The number of worlds computed.
            state (str):
                The full state name the compilation applies.
            seismic_zone (str):
                The 1997 UBC seismic zone the compilation applies.

        Raises:
            ValueError:
                If an asset's source string is not one
                :func:`~brails.types.asset_inventory.read_source_string` reads, or,
                as :meth:`ResolutionLoop.resolve` raises, a building type has no
                source.
        """
        kept = list(sources.freeze.read(STAGE_S4_1_VIEW).inventory)
        exclusions = report.exclusions
        stages = (STAGE_S5_1_STRUCTURE, STAGE_S5_1_DERIVED)
        assembled = {stage: AssetInventory() for stage in stages}
        resolutions = []
        for world in range(n_computed):
            started = time.perf_counter()
            merged_world = sources.merge_world(world)
            new: dict[str, dict[str, dict[str, Any]]] = {
                stage: {} for stage in stages
            }
            excluded = set(exclusions.loc[exclusions['world'] == world, 'asset_id'])
            resolutions.append(
                {
                    'world': world,
                    **self._assign_structure(
                        world,
                        sources,
                        report,
                        merged_world,
                        kept,
                        excluded,
                        new[STAGE_S5_1_DERIVED],
                        new[STAGE_S5_1_STRUCTURE],
                        state=state,
                        seismic_zone=seismic_zone,
                    ),
                }
            )
            for stage in stages:
                assembled[stage].add_world(
                    _build_inventory(kept, centroids, new[stage], vector_features=())
                )
            del merged_world
            report.set_timing(
                's5.1_structure', time.perf_counter() - started, world=world
            )

        logs['resolution'] = pd.DataFrame(resolutions)
        started = time.perf_counter()
        sources.add_part(
            'drawn', STAGE_S5_1_STRUCTURE, assembled[STAGE_S5_1_STRUCTURE]
        )
        sources.add_part(
            'derived', STAGE_S5_1_DERIVED, assembled[STAGE_S5_1_DERIVED]
        )
        report.set_timing('s5.1_structure_freeze', time.perf_counter() - started)

    def _assign_structure(  # noqa: C901
        self,
        world: int,
        sources: _WorldSources,
        report: CompilationReport,
        merged_world: AssetInventory,
        candidates: Sequence[str],
        excluded: set[str],
        derived: dict[str, dict[str, Any]],
        drawn: dict[str, dict[str, Any]],
        *,
        state: str,
        seismic_zone: str,
        step: str = 's5.1',
    ) -> dict[str, int]:
        """
        Give assets their design levels, structure types and height classes.

        Design levels and structure types go to the assets with a construction year,
        and height classes to every asset with a structure type and no height class.
        The structure type inferer receives the assets whose building type comes from
        the local inventory as ``trusted_building_type_assets``.

        The section "s5.1_structure" of the README beside this module states the
        procedure.

        Args:
            world (int):
                The index of the world being compiled. The structure type inferer
                draws in it, and the report records it.
            sources (_WorldSources):
                The sources, whose frozen parts say which source holds a building
                type.
            report (CompilationReport):
                The report, which receives the actions and exclusions.
            merged_world (AssetInventory):
                The world's merged inventory, into which the design levels are
                written.
            candidates (Sequence[str]):
                The ids of the assets to give values; those in ``excluded`` are
                skipped.
            excluded (set[str]):
                The assets excluded in the world, to which the refused ones are
                added.
            derived (dict[str, dict[str, Any]]):
                The world's new derived values, written per asset.
            drawn (dict[str, dict[str, Any]]):
                The world's new drawn values, written per asset.
            state (str):
                The full state name the compilation applies.
            seismic_zone (str):
                The 1997 UBC seismic zone the compilation applies.
            step (str, optional):
                The label of the step the report files the rows under, the prefix of
                each report stage: ``'s5.1'`` for the buildings with a year before
                s5.2, ``'s5.3'`` for those s5.2 gives one. Defaults to ``'s5.1'``.

        Returns:
            dict[str, int]:
                The loop's counts: ``passed_first_screen``,
                ``resolved_by_withholding`` and ``excluded``.

        Raises:
            ValueError:
                If an asset's source string is not one
                :func:`~brails.types.asset_inventory.read_source_string` reads, or,
                as :meth:`ResolutionLoop.resolve` raises, a building type has no
                source.
        """
        design = HazusEQDesignLevelInferer(
            self.design_level_method, state, seismic_zone
        )
        heights = HazusEQHeightClassInferer()
        labeled = [
            (label, sources.freeze.read(stage))
            for label in PRECEDENCE
            for stage in sources.parts[label]
        ]

        def holds_value(asset_id: str, key: str) -> bool:
            """
            Say whether an asset holds a feature's value in the merged inventory.

            Args:
                asset_id (str):
                    The id of the asset to look up.
                key (str):
                    The name of the feature to look up.

            Returns:
                bool:
                    Whether the value is not missing.
            """
            return not is_missing_value(
                merged_world.inventory[asset_id].features.get(key)
            )

        # Derive a design level for each asset with a year and no design level.
        with_year = [
            a
            for a in candidates
            if a not in excluded
            and holds_value(a, YEAR_BUILT_KEY)
            and not holds_value(a, DESIGN_LEVEL_KEY)
        ]
        checked = design.check(_select_assets(merged_world, with_year))
        for row in checked[checked['diagnosis'] != DIAGNOSIS_OK].itertuples():
            excluded.add(row.Index)
            report.record_exclusion(
                row.Index,
                world=world,
                stage=f'{step}_design_level',
                category=_DIAGNOSIS_CATEGORY[row.diagnosis],
                diagnosis=row.diagnosis,
                detail=row.detail,
                resolvable_by=row.resolvable_by,
            )
        usable = list(checked.index[checked['diagnosis'] == DIAGNOSIS_OK])
        for asset_id, level in design.draw(
            _select_assets(merged_world, usable)
        ).items():
            derived.setdefault(asset_id, {})[DESIGN_LEVEL_KEY] = level
            _write_coded_values(
                asset_id,
                merged_world.inventory[asset_id].features,
                {DESIGN_LEVEL_KEY: level},
                'derived',
            )

        without_structure_type = [
            a
            for a in candidates
            if a not in excluded
            and holds_value(a, YEAR_BUILT_KEY)
            and not holds_value(a, STRUCTURE_TYPE_KEY)
        ]
        # The source holding each building type, in merge precedence.
        type_sources = {}
        for asset_id in without_structure_type:
            if not holds_value(asset_id, BUILDING_TYPE_KEY):
                continue
            for label, part in labeled:
                asset = part.inventory.get(asset_id)
                value = (
                    None if asset is None else asset.features.get(BUILDING_TYPE_KEY)
                )
                if isinstance(value, list):
                    value = value[world]
                if not is_missing_value(value):
                    type_sources[asset_id] = label
                    break
        # The screen and the loop, then the type draw.
        structure = HazusEQStructureTypeInferer(
            state,
            seed=self.seed,
            world=world,
            complete_tables=True,
            trusted_building_type_assets={
                a for a, label in type_sources.items() if label == 'local'
            },
        )
        loop = ResolutionLoop(
            ComposedScreen(design, structure),
            report_stages={
                STAGE_DESIGN_LEVEL: f'{step}_design_level',
                STAGE_STRUCTURE_TYPE: f'{step}_structure_type',
                STAGE_RESOLUTION: f'{step}_resolution',
            },
        )
        resolution = loop.resolve(
            _select_assets(merged_world, without_structure_type),
            report,
            building_type_sources=type_sources,
        )
        excluded.update(resolution.excluded)
        types = structure.draw(resolution.resolved)
        for asset_id, structure_type in types.items():
            drawn.setdefault(asset_id, {})[STRUCTURE_TYPE_KEY] = structure_type

        # Derive a height class for each asset that has a structure type and no
        # height class.
        height_class_inputs = {}
        for asset_id in candidates:
            structure_type = types.get(asset_id)
            if structure_type is None and holds_value(asset_id, STRUCTURE_TYPE_KEY):
                structure_type = merged_world.inventory[asset_id].features[
                    STRUCTURE_TYPE_KEY
                ]
            if (
                asset_id in excluded
                or structure_type is None
                or holds_value(asset_id, HEIGHT_CLASS_KEY)
            ):
                continue
            height_class_inputs[asset_id] = {
                STRUCTURE_TYPE_KEY: structure_type,
                STORIES_KEY: merged_world.inventory[asset_id].features.get(
                    STORIES_KEY
                ),
            }
        with_structure_type = _build_inventory(
            height_class_inputs,
            {a: merged_world.inventory[a].coordinates for a in height_class_inputs},
            height_class_inputs,
        )
        classed = heights.check(with_structure_type)
        for row in classed[classed['diagnosis'] != DIAGNOSIS_OK].itertuples():
            excluded.add(row.Index)
            report.record_exclusion(
                row.Index,
                world=world,
                stage=f'{step}_height_class',
                category=_DIAGNOSIS_CATEGORY[row.diagnosis],
                diagnosis=row.diagnosis,
                detail=row.detail,
            )
        ok = list(classed.index[classed['diagnosis'] == DIAGNOSIS_OK])
        for asset_id, height_class in heights.draw(
            _select_assets(with_structure_type, ok)
        ).items():
            if height_class is not None:
                derived.setdefault(asset_id, {})[HEIGHT_CLASS_KEY] = height_class

        if state == CARVE_OUT_STATE and design.method == CARVE_OUT_METHOD:
            drawn_levels = [
                a
                for a in types.index
                if a in derived and DESIGN_LEVEL_KEY in derived[a]
            ]
            levels = pd.Series(
                {a: derived[a][DESIGN_LEVEL_KEY] for a in drawn_levels},
                dtype=object,
            )
            adjusted = apply_w1_carveout(levels, types.reindex(levels.index))
            for asset_id in levels.index[adjusted != levels]:
                derived[asset_id][DESIGN_LEVEL_KEY] = adjusted[asset_id]
                report.record_action(
                    asset_id,
                    DESIGN_LEVEL_KEY,
                    stage=f'{step}_carve_out',
                    action='derived',
                    world=world,
                    old=levels[asset_id],
                    new=adjusted[asset_id],
                    source='derived',
                    reason='a Pre-Code W1 building is taken as Moderate-Code',
                )

        return {
            'passed_first_screen': resolution.passed_first_screen,
            'resolved_by_withholding': resolution.resolved_by_withholding,
            'excluded': resolution.excluded_count,
        }

    def _impute_nonresidential_years(
        self,
        sources: _WorldSources,
        logs: dict[str, pd.DataFrame],
        centroids: Mapping[str, list[list[float]]],
        report: CompilationReport,
        n_computed: int,
        imputer: ObservedDonorImputer,
        *,
        state: str,
        seismic_zone: str,
    ) -> None:
        """
        Run s5.2 and s5.3: years built, then structure, for buildings without a year.

        s5.2 draws a year built for each building without one, and s5.3 gives those
        buildings their design levels, structure types and height classes. Each step
        is timed in each world, and the freeze of its parts once, under its own
        label.

        The sections "s5.2_nonresidential_year" and "s5.3_nonresidential_structure"
        of the README beside this module state the procedure.

        Args:
            sources (_WorldSources):
                The sources, to which the parts are added as
                :data:`STAGE_S5_2_NONRESIDENTIAL_YEAR`,
                :data:`STAGE_S5_3_NONRESIDENTIAL_STRUCTURE` and
                :data:`STAGE_S5_3_DERIVED`.
            logs (dict[str, pandas.DataFrame]):
                The logs, which receive ``neighbor_year`` and
                ``nonresidential_resolution``, each with a ``world`` column.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            report (CompilationReport):
                The report, whose exclusions are read and which receives the actions
                and exclusions of every world.
            n_computed (int):
                The number of worlds computed.
            imputer (ObservedDonorImputer):
                The imputer of s4.1, whose ``k`` and ``cap_m`` the sampler takes.
            state (str):
                The full state name the compilation applies.
            seismic_zone (str):
                The 1997 UBC seismic zone the compilation applies.

        Raises:
            ValueError:
                If an asset's source string is not one
                :func:`~brails.types.asset_inventory.read_source_string` reads, or,
                as :meth:`ResolutionLoop.resolve` raises, a building type has no
                source.
        """
        view = sources.freeze.read(STAGE_S5_1_VIEW)
        kept = list(view.inventory)
        exclusions = report.exclusions
        stages = (
            STAGE_S5_2_NONRESIDENTIAL_YEAR,
            STAGE_S5_3_NONRESIDENTIAL_STRUCTURE,
            STAGE_S5_3_DERIVED,
        )
        assembled = {stage: AssetInventory() for stage in stages}
        picks, resolutions = [], []
        for world in range(n_computed):
            started = time.perf_counter()
            excluded = set(exclusions.loc[exclusions['world'] == world, 'asset_id'])
            frozen = view.get_world_realization(world)
            merged_world = view.get_world_realization(world)
            new: dict[str, dict[str, dict[str, Any]]] = {
                stage: {} for stage in stages
            }
            sampler = ResidentialNeighborYearSampler(
                seed=self.seed,
                world=world,
                k=imputer.k,
                cap_m=imputer.cap_m,
            ).select_donors(sources.freeze, STAGE_S5_1_VIEW)
            targets = [
                a
                for a, asset in frozen.inventory.items()
                if a not in excluded
                and asset.features.get(OCCUPANCY_KEY) not in UNIT_COUNT_CLASSES
                and is_missing_value(asset.features.get(YEAR_BUILT_KEY))
            ]
            verdicts = sampler.check(_select_assets(frozen, targets))
            for row in verdicts[verdicts['diagnosis'] != DIAGNOSIS_OK].itertuples():
                excluded.add(row.Index)
                report.record_exclusion(
                    row.Index,
                    world=world,
                    stage='s5.2_nonresidential_year',
                    category=_DIAGNOSIS_CATEGORY[row.diagnosis],
                    diagnosis=row.diagnosis,
                    detail=row.detail,
                    resolvable_by=row.resolvable_by,
                )
            passing = list(verdicts.index[verdicts['diagnosis'] == DIAGNOSIS_OK])
            picked = sampler.draw_details(_select_assets(frozen, passing))
            picks.append(
                picked.rename_axis('asset_id').reset_index().assign(world=world)
            )
            for asset_id, year in picked[YEAR_BUILT_KEY].items():
                new[STAGE_S5_2_NONRESIDENTIAL_YEAR][asset_id] = {
                    YEAR_BUILT_KEY: int(year)
                }
                _write_coded_values(
                    asset_id,
                    merged_world.inventory[asset_id].features,
                    {YEAR_BUILT_KEY: int(year)},
                    'imputed',
                )
            assembled[STAGE_S5_2_NONRESIDENTIAL_YEAR].add_world(
                _build_inventory(
                    kept,
                    centroids,
                    new[STAGE_S5_2_NONRESIDENTIAL_YEAR],
                    vector_features=(),
                )
            )
            report.set_timing(
                STAGE_S5_2_NONRESIDENTIAL_YEAR,
                time.perf_counter() - started,
                world=world,
            )
            started = time.perf_counter()
            resolutions.append(
                {
                    'world': world,
                    **self._assign_structure(
                        world,
                        sources,
                        report,
                        merged_world,
                        passing,
                        excluded,
                        new[STAGE_S5_3_DERIVED],
                        new[STAGE_S5_3_NONRESIDENTIAL_STRUCTURE],
                        state=state,
                        seismic_zone=seismic_zone,
                        step='s5.3',
                    ),
                }
            )
            for stage in stages[1:]:
                assembled[stage].add_world(
                    _build_inventory(kept, centroids, new[stage], vector_features=())
                )
            del frozen, merged_world
            report.set_timing(
                STAGE_S5_3_NONRESIDENTIAL_STRUCTURE,
                time.perf_counter() - started,
                world=world,
            )

        logs['neighbor_year'] = pd.concat(picks, ignore_index=True)
        logs['nonresidential_resolution'] = pd.DataFrame(resolutions)
        started = time.perf_counter()
        sources.add_part(
            'imputed',
            STAGE_S5_2_NONRESIDENTIAL_YEAR,
            assembled[STAGE_S5_2_NONRESIDENTIAL_YEAR],
        )
        report.set_timing(
            f'{STAGE_S5_2_NONRESIDENTIAL_YEAR}_freeze', time.perf_counter() - started
        )
        started = time.perf_counter()
        sources.add_part(
            'drawn',
            STAGE_S5_3_NONRESIDENTIAL_STRUCTURE,
            assembled[STAGE_S5_3_NONRESIDENTIAL_STRUCTURE],
        )
        sources.add_part(
            'derived', STAGE_S5_3_DERIVED, assembled[STAGE_S5_3_DERIVED]
        )
        report.set_timing(
            f'{STAGE_S5_3_NONRESIDENTIAL_STRUCTURE}_freeze',
            time.perf_counter() - started,
        )

    def _freeze_view(
        self,
        stage: str,
        sources: _WorldSources,
        report: CompilationReport,
        n_computed: int,
    ) -> None:
        """
        Freeze each world's merged inventory of every source as one view.

        The report receives the time of each world's merge under ``f'{stage}_merge'``
        and that of the freeze under ``f'{stage}_freeze'``.

        Args:
            stage (str):
                The name the view is frozen under.
            sources (_WorldSources):
                The sources whose parts and records each world's merge takes.
            report (CompilationReport):
                The report, which receives the timings.
            n_computed (int):
                The number of worlds computed.
        """
        view = AssetInventory()
        for world in range(n_computed):
            started = time.perf_counter()
            view.add_world(sources.merge_world(world))
            report.set_timing(
                f'{stage}_merge', time.perf_counter() - started, world=world
            )
        started = time.perf_counter()
        sources.freeze.freeze(stage, view)
        report.set_timing(f'{stage}_freeze', time.perf_counter() - started)

    def _compute_gross_areas(
        self,
        world: int,
        sources: _WorldSources,
        centroids: Mapping[str, list[list[float]]],
        floors: Mapping[str, Sequence[tuple[float, float]]],
        rows: list[tuple[str, int, str | None]],
        report: CompilationReport,
    ) -> AssetInventory:
        """
        Run s6.2 in one world: the gross area of every building.

        The area is computed from the footprint in the world's realization of the
        view :data:`STAGE_S5_1_VIEW`, whose story counts are final, for every
        building of the view, excluded ones included, so that a building the schema
        check excludes keeps its row in the log ``gross_area``. The area of a merged
        footprint with rows in ``floors`` and a positive story count is
        :func:`~brails.utils.unit_count_rules.gross_area` over its rows, which adds
        each floor of its parts once and never exceeds its plan area times its story
        count. The section "s6.2_gross_area" of the README beside this module states
        the procedure.

        Args:
            world (int):
                The index of the world whose areas are computed.
            sources (_WorldSources):
                The sources of the run, from whose freeze the method reads the view
                :data:`STAGE_S5_1_VIEW`, whose story counts are final.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            floors (Mapping[str, Sequence[tuple[float, float]]]):
                The rows of the log ``stacked_floors`` by merged footprint, as
                (floor count, plan area in square feet of the parts that reach it or
                have no known floor count) in ascending order of floor count.
            rows (list[tuple[str, int, str | None]]):
                The rows of the log ``gross_area``, to which the step adds the (asset
                id, world, ``area_source``) of each building in the world:
                :data:`~brails.constants.AREA_FROM_PARTS` for an area counted over
                the parts, else the source ``footprint_gross_area`` gives.
            report (CompilationReport):
                The report, which receives the step's time in the world.

        Returns:
            AssetInventory:
                One asset per building of the view, holding its gross area in the
                world where the footprint gives one. The run freezes the areas of
                every world as :data:`STAGE_S6_2_GROSS_AREA`, which no merge takes.

        Raises:
            ValueError:
                As :func:`footprint_gross_area` raises, for a building without a
                readable footprint.
        """
        started = time.perf_counter()
        view = sources.freeze.read(STAGE_S5_1_VIEW)
        values = {}
        for asset_id, asset in view.get_world_realization(world).inventory.items():
            area, area_source = footprint_gross_area(asset_id, asset)
            parts = floors.get(asset_id)
            if area_source == AREA_FROM_STORIES and parts:
                # The first row's area is the plan area of the merged outline.
                area = gross_area(parts[0][1], asset.features[STORIES_KEY], parts)
                area_source = AREA_FROM_PARTS
            rows.append((asset_id, world, area_source))
            if area is not None:
                values[asset_id] = {GROSS_AREA_KEY: area}
        report.set_timing(
            STAGE_S6_2_GROSS_AREA, time.perf_counter() - started, world=world
        )
        return _build_inventory(
            list(view.inventory), centroids, values, vector_features=()
        )

    def _withhold_replaced_values(  # noqa: C901
        self, sources: _WorldSources, centroids: Mapping[str, list[list[float]]]
    ) -> None:
        """
        Withhold from every later merge the values that s6.2, s6.3 and s6.4 replace.

        Each record is named by the step whose value takes the place of the values it
        withholds, and each names, per building, the source a value is withheld from:
        :data:`STAGE_S6_2_WITHHELD_LOCAL` the local ``GrossArea``,
        :data:`STAGE_S6_2_WITHHELD_JOIN` NSI's ``GrossArea``,
        :data:`STAGE_S6_2_WITHHELD_FOOTPRINT` a ``GrossArea`` the footprints carry,
        :data:`STAGE_S6_3_WITHHELD` the join's ``ReplacementCost`` where no local
        value outranks it, :data:`STAGE_S6_4_WITHHELD` NSI's ``BuildingType`` and
        :data:`STAGE_S6_4_WITHHELD_FOOTPRINT` a ``BuildingType`` the footprints
        carry. One building's ``GrossArea`` of two sources needs two records, since a
        record withholds a feature from one source. The run calls this after the view
        :data:`STAGE_S5_1_VIEW` is frozen and before the first merge of s6.1, so that
        the unit budget, the structure type draw and the rates of s6.3 read these
        values.

        Args:
            sources (_WorldSources):
                The sources, to which the six records are added.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
        """
        local = [
            (asset_id, asset.features)
            for stage in sources.parts['local']
            for asset_id, asset in sources.freeze.read(stage).inventory.items()
        ]
        kept = sources.freeze.read(STAGE_S5_1_VIEW).inventory.keys() - {
            asset_id
            for asset_id, features in local
            if not is_missing_value(features.get(REPLACEMENT_COST_KEY))
        }
        records: dict[str, dict[str, dict[str, str]]] = {
            STAGE_S6_2_WITHHELD_LOCAL: {
                asset_id: {GROSS_AREA_KEY: 'local'}
                for asset_id, features in local
                if not is_missing_value(features.get(GROSS_AREA_KEY))
            },
            STAGE_S6_2_WITHHELD_JOIN: {},
            STAGE_S6_2_WITHHELD_FOOTPRINT: {},
            STAGE_S6_3_WITHHELD: {},
            STAGE_S6_4_WITHHELD: {},
            STAGE_S6_4_WITHHELD_FOOTPRINT: {},
        }
        # Footprints from BRAILS's scrapers carry neither feature, but a caller's
        # footprints may.
        for stage in sources.parts[SPINE_LABEL]:
            for asset_id, asset in sources.freeze.read(stage).inventory.items():
                for key, record in (
                    (GROSS_AREA_KEY, STAGE_S6_2_WITHHELD_FOOTPRINT),
                    (BUILDING_TYPE_KEY, STAGE_S6_4_WITHHELD_FOOTPRINT),
                ):
                    if not is_missing_value(asset.features.get(key)):
                        records[record][asset_id] = {key: SPINE_LABEL}
        for label, stage in (
            ('nsi', STAGE_S2_2_NSI_JOIN),
            ('derived', STAGE_S2_2_DERIVED),
        ):
            for asset_id, asset in sources.freeze.read(stage).inventory.items():
                features = asset.features
                if not is_missing_value(features.get(GROSS_AREA_KEY)):
                    records[STAGE_S6_2_WITHHELD_JOIN][asset_id] = {
                        GROSS_AREA_KEY: label
                    }
                if asset_id in kept and not is_missing_value(
                    features.get(REPLACEMENT_COST_KEY)
                ):
                    records[STAGE_S6_3_WITHHELD][asset_id] = {
                        REPLACEMENT_COST_KEY: label
                    }
                # The join puts a BuildingType in its observed part only; the derived
                # part is read in case a join ever puts one there.
                if not is_missing_value(features.get(BUILDING_TYPE_KEY)):
                    records[STAGE_S6_4_WITHHELD][asset_id] = {
                        BUILDING_TYPE_KEY: label
                    }
        for stage, withheld in records.items():
            sources.add_withheld(
                stage, _build_inventory(withheld, centroids, withheld)
            )

    def _check_schema(
        self,
        world: int,
        merged: AssetInventory,
        excluded: set[str],
        report: CompilationReport,
    ) -> pd.DataFrame:
        """
        Run s6.1 in a world: check buildings not excluded against the schema.

        The schema reads none of ``GrossArea``, ``ReplacementCost`` and
        ``BuildingType``, which s6.2 to s6.4 give after the check.

        Args:
            world (int):
                The index of the world the merged inventory holds, which the report
                records.
            merged (AssetInventory):
                The world's inventory merged from the sources after
                ``s5.3_nonresidential_structure``: one asset per footprint, each
                feature from the first source in :data:`PRECEDENCE` with a value for
                it that is not withheld. It holds none of the values that
                ``s6.2_gross_area``, ``s6.3_replacement_cost`` and
                ``s6.4_building_type`` replace.
            excluded (set[str]):
                The buildings excluded from the world, to which those the schema
                refuses are added.
            report (CompilationReport):
                The report, which receives an exclusion for each building the schema
                refuses and the step's time in the world.

        Returns:
            pandas.DataFrame:
                The schema's violations in the world, with a ``world`` column.
        """
        started = time.perf_counter()
        checked = _select_assets(
            merged, (a for a in merged.inventory if a not in excluded)
        )
        verdict = self._validator.validate(checked)
        for asset_id, messages in verdict.by_asset().items():
            report.record_exclusion(
                asset_id,
                world=world,
                stage='s6.1_schema_check',
                category=FAILS_SCHEMA_CATEGORY,
                diagnosis=DIAGNOSIS_INVALID,
                detail='; '.join(messages),
            )
            excluded.add(asset_id)
        report.set_timing(
            's6.1_schema_check', time.perf_counter() - started, world=world
        )
        return verdict.to_dataframe().drop(columns='world_index').assign(world=world)

    def _impute_replacement_costs(
        self,
        world: int,
        sources: _WorldSources,
        centroids: Mapping[str, list[list[float]]],
        imputer: ObservedDonorImputer,
        excluded: set[str],
        areas: AssetInventory,
        report: CompilationReport,
    ) -> tuple[AssetInventory, pd.DataFrame]:
        """
        Run s6.3 in one world: the value of every building.

        Every building of the view :data:`STAGE_S5_1_VIEW` is valued, excluded ones
        included, at its gross area of s6.2 in the world. The section
        "s6.3_replacement_cost" of the README beside this module states the
        procedure.

        Args:
            world (int):
                The index of the world valued.
            sources (_WorldSources):
                The sources, whose freeze holds the view and the donor stage.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            imputer (ObservedDonorImputer):
                The imputer of s4.1, whose ``k``, ``cap_m`` and distance weights the
                value imputer takes.
            excluded (set[str]):
                The buildings excluded from the world, to which those left without a
                value are added.
            areas (AssetInventory):
                One asset per building of the view :data:`STAGE_S5_1_VIEW`, holding
                the gross area that ``s6.2_gross_area`` computes in the world where
                the footprint gives one.
            report (CompilationReport):
                The report, which receives an exclusion for each building left
                without a value that is not yet excluded, and the step's time in the
                world.

        Returns:
            tuple[AssetInventory, pandas.DataFrame]:
                One asset per building of the view, holding its value and the value's
                source label where the value is not a kept local one, and the value
                imputer's log of the world.

        Raises:
            ValueError:
                As :meth:`ReplacementCostImputer.impute_stage` raises.
        """
        started = time.perf_counter()
        valuer = ReplacementCostImputer(
            seed=self.seed,
            k=imputer.k,
            cap_m=imputer.cap_m,
            location_scale_m=imputer.location_scale_m,
            area_weight=imputer.area_weight,
            stories_weight=imputer.stories_weight,
            # A rate divides a value, NSI's, the join's sum of NSI's or a local one,
            # by NSI's GrossArea, never by a local GrossArea.
            gross_area_key=NSI_GROSS_AREA_KEY,
        )
        result = valuer.impute_stage(
            sources.freeze,
            STAGE_S5_1_VIEW,
            STAGE_S4_1_DONORS,
            world=world,
            target_area_key=GROSS_AREA_KEY,
            areas=areas,
        )
        values: dict[str, dict[str, Any]] = {}
        for asset_id, outcome in zip(result.log['asset_id'], result.log['outcome']):
            code = OUTCOME_VALUE_CODES.get(outcome)
            if code is None and asset_id not in excluded:
                # The three outcomes the value imputer gives without a value. A
                # building without an occupancy class fails the schema check first,
                # and every footprint encloses an area, so only no_donor is expected
                # here.
                category, diagnosis = {
                    OUTCOME_NO_CLASS: (MISSING_INPUT_CATEGORY, DIAGNOSIS_INVALID),
                    OUTCOME_NO_AREA: (MISSING_INPUT_CATEGORY, DIAGNOSIS_INVALID),
                    OUTCOME_NO_DONOR: (
                        NO_PLAUSIBLE_VALUE_CATEGORY,
                        DIAGNOSIS_NO_DONOR,
                    ),
                }.get(
                    outcome,
                    # The imputer gives no other outcome without a value. One would
                    # say neither that an input is missing nor that the donor search
                    # found none, only that the imputer, with its inputs, gave no
                    # value, which infeasible states.
                    (NO_PLAUSIBLE_VALUE_CATEGORY, DIAGNOSIS_INFEASIBLE),
                )
                report.record_exclusion(
                    asset_id,
                    world=world,
                    stage='s6.3_replacement_cost',
                    category=category,
                    diagnosis=diagnosis,
                    detail=f'the value step gives no {REPLACEMENT_COST_KEY}: '
                    f'{outcome}',
                )
                excluded.add(asset_id)
            # A local value is already in the merged inventory and is left alone.
            elif code is not None and code != SOURCE_CODES['local']:
                values[asset_id] = {
                    REPLACEMENT_COST_KEY: result.costs.inventory[asset_id].features[
                        REPLACEMENT_COST_KEY
                    ],
                    _VALUE_SOURCE_KEY: SOURCE_LABELS[code],
                }
        kept = list(sources.freeze.read(STAGE_S5_1_VIEW).inventory)
        report.set_timing(
            STAGE_S6_3_REPLACEMENT_COST, time.perf_counter() - started, world=world
        )
        return (
            _build_inventory(kept, centroids, values, vector_features=()),
            result.log,
        )

    def _derive_building_types(
        self,
        world: int,
        merged: AssetInventory,
        sources: _WorldSources,
        centroids: Mapping[str, list[list[float]]],
        excluded: set[str],
        report: CompilationReport,
    ) -> AssetInventory:
        """
        Run s6.4 in one world: the building type of each building's structure type.

        Every building without a local ``BuildingType`` takes the building type of
        its structure type in the world, excluded ones included, by the pairing of
        ``get_hazus_general_type_membership`` that the structure type inferer draws
        with. A local building type is kept. A building not yet excluded whose local
        building type differs from that of its structure type is excluded from the
        world as a ``conflict``, since its local inventory contradicts itself.

        Args:
            world (int):
                The index of the world the merged inventory holds.
            merged (AssetInventory):
                The world's inventory merged from the sources after
                ``s5.3_nonresidential_structure``: one asset per footprint, each
                feature from the first source in :data:`PRECEDENCE` with a value for
                it that is not withheld. It holds none of the values that
                ``s6.2_gross_area``, ``s6.3_replacement_cost`` and
                ``s6.4_building_type`` replace.
            sources (_WorldSources):
                The sources, whose local parts say which building has a local
                building type.
            centroids (Mapping[str, list[list[float]]]):
                Each footprint's centroid, which the assets built here take as their
                coordinates.
            excluded (set[str]):
                The buildings excluded from the world, to which those whose building
                types contradict each other are added.
            report (CompilationReport):
                The report, which receives an exclusion for each such building and
                the step's time in the world.

        Returns:
            AssetInventory:
                One asset per building of the merged inventory, holding the building
                type where the step gives one.
        """
        started = time.perf_counter()
        local_building_types = {
            asset_id
            for stage in sources.parts['local']
            for asset_id, asset in sources.freeze.read(stage).inventory.items()
            if not is_missing_value(asset.features.get(BUILDING_TYPE_KEY))
        }
        building_types: dict[str, dict[str, Any]] = {}
        for asset_id, asset in merged.inventory.items():
            structure_type = asset.features.get(STRUCTURE_TYPE_KEY)
            building_type = _BUILDING_TYPE_OF_STRUCTURE_TYPE.get(structure_type)
            if asset_id not in local_building_types:
                if building_type is not None:
                    building_types[asset_id] = {BUILDING_TYPE_KEY: building_type}
            elif (
                asset_id not in excluded
                and building_type is not None
                and asset.features[BUILDING_TYPE_KEY] != building_type
            ):
                report.record_exclusion(
                    asset_id,
                    world=world,
                    stage='s6.4_building_type',
                    category=CONFLICT_CATEGORY,
                    diagnosis=DIAGNOSIS_INFEASIBLE,
                    detail=f'the local {BUILDING_TYPE_KEY} '
                    f'{asset.features[BUILDING_TYPE_KEY]!r} is not the building '
                    f'type {building_type!r} of the {STRUCTURE_TYPE_KEY} '
                    f'{structure_type!r}',
                    # Without it, s6.4 writes the structure type's building type.
                    resolvable_by=(BUILDING_TYPE_KEY,),
                )
                excluded.add(asset_id)
        report.set_timing(
            STAGE_S6_4_BUILDING_TYPE, time.perf_counter() - started, world=world
        )
        return _build_inventory(
            list(merged.inventory), centroids, building_types, vector_features=()
        )

    def _assemble_output(
        self,
        world: int,
        merged: AssetInventory,
        excluded: set[str],
        areas: AssetInventory,
        costs: AssetInventory,
        building_types: AssetInventory,
        report: CompilationReport,
    ) -> list[tuple[str, int, str]]:
        """
        Run s7.1 in one world: write Excluded and the results of s6.2 to s6.4.

        Every building receives ``Excluded`` and the building type of s6.4. A
        building not excluded from the world also receives its value of s6.3, coded
        by its source label, and its gross area of s6.2 as ``GrossArea``, and is
        checked for the properties of :data:`DEFAULT_PROPERTIES` that apply to it.

        Args:
            world (int):
                The index of the world the merged inventory holds.
            merged (AssetInventory):
                The world's inventory merged from the sources after
                ``s5.3_nonresidential_structure``: one asset per footprint, each
                feature from the first source in :data:`PRECEDENCE` with a value for
                it that is not withheld. It holds none of the values that
                ``s6.2_gross_area``, ``s6.3_replacement_cost`` and
                ``s6.4_building_type`` replace. The method writes ``Excluded`` and
                the values of those steps into it.
            excluded (set[str]):
                The buildings excluded from the world.
            areas (AssetInventory):
                One asset per building of the view :data:`STAGE_S5_1_VIEW`, holding
                the gross area that ``s6.2_gross_area`` computes in the world where
                the footprint gives one.
            costs (AssetInventory):
                One asset per building of the view :data:`STAGE_S5_1_VIEW`, holding
                the replacement cost that ``s6.3_replacement_cost`` imputes in the
                world and its source label; a building that keeps a local value holds
                neither.
            building_types (AssetInventory):
                One asset per building, holding the building type that
                ``s6.4_building_type`` derives from its structure type in the world;
                a building with a local building type holds none.
            report (CompilationReport):
                The report, which receives the step's time in the world.

        Returns:
            list[tuple[str, int, str]]:
                The (asset id, world, property) of each default property a compiled
                building lacks where it applies.

        Raises:
            ValueError:
                If a source string is not one that
                :func:`~brails.types.asset_inventory.read_source_string` reads.
        """
        started = time.perf_counter()
        lacking = []
        for asset_id, asset in merged.inventory.items():
            features = asset.features
            features[EXCLUDED_KEY] = asset_id in excluded
            features.update(building_types.inventory[asset_id].features)
            if asset_id in excluded:
                continue
            value = costs.inventory[asset_id].features
            if not is_missing_value(value.get(REPLACEMENT_COST_KEY)):
                _write_coded_values(
                    asset_id,
                    features,
                    {REPLACEMENT_COST_KEY: value[REPLACEMENT_COST_KEY]},
                    value[_VALUE_SOURCE_KEY],
                )
            area = areas.inventory[asset_id].features.get(GROSS_AREA_KEY)
            if area is not None:
                features[GROSS_AREA_KEY] = area
            lacking.extend(
                (asset_id, world, key)
                for key in DEFAULT_PROPERTIES
                if is_missing_value(features.get(key))
                and not (
                    key == UNITS_KEY
                    and features.get(OCCUPANCY_KEY) not in UNIT_COUNT_CLASSES
                )
                and not (
                    key == HEIGHT_CLASS_KEY
                    and features.get(STRUCTURE_TYPE_KEY) in _WITHOUT_HEIGHT_CLASS
                )
            )
        report.set_timing(
            STAGE_S7_1_OUTPUT, time.perf_counter() - started, world=world
        )
        return lacking
