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
A synthetic study area for the compiler tests.

Four block groups of one tract make up the area. The western one holds houses,
apartments and shops with NSI points, and the eastern one mostly footprints without
an NSI point, around a mobile-home park point. The northern one has no B25024 counts,
so its footprints without an NSI point take their residential status from the
imputer, world by world. The fourth, 3 km away, holds one footprint beyond the donor
cap of every donor. Positions are in meters in UTM zone 10N near San Francisco and
stored in EPSG:4326. Footprint heights are in feet, the scraper's default unit.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from brails.compilers.hazus_earthquake.hazus_eq_inventory_compiler import (
    CompilerInputs,
)
from brails.constants import (
    BUILDING_TYPE_KEY,
    FOOTPRINT_PROVIDER_KEY,
    GEOGRAPHIC_CRS,
    GROSS_AREA_KEY,
    OCCUPANCY_GROUP_KEY,
    OCCUPANCY_KEY,
    REPLACEMENT_COST_KEY,
    STORIES_KEY,
    STRUCTURE_TYPE_KEY,
    UNITS_KEY,
    YEAR_BUILT_KEY,
)
from brails.inferers.acs_year_built_sampler.acs_year_built_sampler import (
    B25034_BINS,
    B25127_CELLS,
)
from brails.scrapers.nsi_parser.nsi_conventions import to_simcenter
from brails.scrapers.overture_maps_scraper.overture_maps_scraper import (
    HEIGHT_KEY,
    OVERTURE_PROVIDER,
    SOURCES_KEY,
)
from brails.types.asset_inventory import Asset, AssetInventory
from brails.utils.unit_count_rules import NONRESIDENTIAL_GROUP

METRIC_CRS = 'EPSG:32610'
X0, Y0 = 550_000.0, 4_180_000.0
_TO_LONLAT = Transformer.from_crs(METRIC_CRS, GEOGRAPHIC_CRS, always_xy=True)

SEED = 20261111
TRACT = '06075010100'
BG_WEST = '060750101001'
BG_EAST = '060750101002'
BG_NORTH = '060750101003'
BG_FAR = '060750101004'
RELEASE = '2026-10-21.0'
MH_PARK = (400.0, 200.0)

OSM = 'dataset: OpenStreetMap, record_id: w1'
MIXED = (
    'dataset: Microsoft ML Buildings; property: /properties/height, '
    'dataset: OpenStreetMap'
)

# Footprints as id: (x, y, side, height in feet or None, sources). A footprint whose
# sources are None is an OpenStreetMap footprint without them; the others are
# Overture's.
FOOTPRINTS: dict[str, tuple[float, float, float, float | None, str | None]] = {
    'h01': (10, 10, 11, 13.0, OSM),
    'h02': (30, 10, 11, 26.0, OSM),
    'h03': (50, 10, 11, 13.0, OSM),
    'h04': (70, 10, 11, None, OSM),
    'h05': (10, 40, 11, None, OSM),
    'h06': (30, 40, 11, 13.0, MIXED),
    'h07': (50, 40, 11, None, OSM),
    'h08': (70, 40, 11, None, OSM),
    'w01': (10, 70, 11, None, OSM),
    'w02': (40, 70, 11, 13.0, OSM),
    'w03': (70, 70, 11, None, OSM),
    'p01': (10, 100, 25, 52.0, OSM),
    'c01': (50, 100, 20, 13.0, OSM),
    'c02': (90, 100, 30, None, OSM),
    'c03': (140, 100, 12, None, OSM),
    'c04': (160, 140, 20, 26.0, OSM),
    'c05': (120, 140, 20, None, OSM),
    'u01': (10, 170, 9, 13.0, OSM),
    'u02': (40, 170, 10, None, OSM),
    'u03': (70, 170, 12, 26.0, OSM),
    'u04': (100, 170, 14, None, OSM),
    'u05': (130, 170, 16, 13.0, None),
    'd01': (0, 210, 5, None, OSM),
    'r01': (220, 10, 11, None, OSM),
    'r02': (245, 10, 11, 13.0, OSM),
    'r03': (270, 10, 11, None, OSM),
    'r04': (295, 10, 11, None, OSM),
    'r05': (385, 185, 11, None, OSM),
    'l01': (360, 190, 11, None, OSM),
    'l02': (220, 60, 20, 52.0, OSM),
    'u06': (220, 100, 9, None, OSM),
    'u07': (250, 100, 10, 13.0, OSM),
    'u08': (280, 100, 11, None, OSM),
    'u09': (310, 100, 12, None, OSM),
    'u10': (340, 100, 13, 26.0, OSM),
    'u11': (220, 140, 14, None, OSM),
    'u12': (250, 140, 15, None, OSM),
    'u13': (280, 140, 9, None, OSM),
    'u14': (310, 140, 10, None, OSM),
    'u15': (340, 140, 12, None, OSM),
    'q01': (20, 340, 12, None, OSM),
    'q02': (60, 340, 12, None, OSM),
    'q03': (100, 340, 12, None, OSM),
    'q04': (140, 340, 12, None, OSM),
    'n01': (20, 300, 12, None, OSM),
    'n02': (50, 300, 12, None, OSM),
    'n03': (80, 300, 12, None, OSM),
    'n04': (110, 300, 12, None, OSM),
    'n05': (140, 300, 12, None, OSM),
    'n06': (170, 300, 12, None, OSM),
    'f01': (3000, 0, 12, None, OSM),
}

# NSI points as fd_id: (footprint, dx, dy, fields). The point lies at the footprint's
# lower left corner plus (dx, dy) meters, so (5, 5) is inside an eleven-meter house
# and a negative offset puts it outside, for the walk.
_HOUSE = {
    'occtype': 'RES1-1SNB',
    'resunits': 1,
    'num_story': 1,
    'sqft': 1400.0,
    'fullrep': 350000.0,
    'bldgtype': 'W',
    'med_yr_blt': 1955,
}
NSI_RECORDS: dict[int, tuple[str, float, float, dict[str, Any]]] = {
    1: ('h01', 5, 5, _HOUSE),
    2: ('h02', 5, 5, _HOUSE),
    3: ('h03', 5, 5, {**_HOUSE, 'num_story': 2}),
    4: ('h04', 5, 5, _HOUSE),
    5: ('h05', 5, 5, _HOUSE),
    6: ('h06', 5, 5, {**_HOUSE, 'num_story': 2}),
    7: ('h07', 5, 5, _HOUSE),
    8: ('h08', 5, 5, _HOUSE),
    9: ('w01', -6, 5, _HOUSE),
    10: ('w02', 16, 5, {k: v for k, v in _HOUSE.items() if k != 'num_story'}),
    11: ('w03', 5, 5, {k: v for k, v in _HOUSE.items() if k != 'num_story'}),
    12: (
        'p01',
        10,
        10,
        {
            'occtype': 'RES3C',
            'resunits': 8,
            'num_story': 3,
            'sqft': 9000.0,
            'fullrep': 2.0e6,
            'bldgtype': 'W',
        },
    ),
    13: (
        'c01',
        10,
        10,
        {
            'occtype': 'COM1',
            'num_story': 1,
            'sqft': 4000.0,
            'fullrep': 8.0e5,
            'bldgtype': 'C',
        },
    ),
    14: (
        'c02',
        10,
        10,
        {
            'occtype': 'EDU1',
            'num_story': 5,
            'sqft': 40000.0,
            'fullrep': 9.0e6,
            'bldgtype': 'C',
        },
    ),
    15: (
        'c03',
        6,
        6,
        {
            'occtype': 'RES2',
            'resunits': 1,
            'num_story': 4,
            'sqft': 1100.0,
            'fullrep': 9.0e4,
            'bldgtype': 'H',
        },
    ),
    16: (
        'c04',
        10,
        10,
        {
            'occtype': 'COM4',
            'num_story': 3,
            'sqft': 6000.0,
            'fullrep': 1.5e6,
            'bldgtype': 'S',
        },
    ),
    17: ('r01', 5, 5, _HOUSE),
    18: ('r02', 5, 5, _HOUSE),
    19: ('r03', 5, 5, _HOUSE),
    20: ('r04', 5, 5, _HOUSE),
    21: ('r05', 5, 5, _HOUSE),
    22: ('l01', 5, 5, _HOUSE),
    28: ('c05', 10, 10, {'occtype': 'COM1', 'bldgtype': 'C'}),
    24: ('q01', 5, 5, _HOUSE),
    25: ('q02', 5, 5, {'occtype': 'COM1', 'num_story': 1, 'bldgtype': 'C'}),
    26: ('q03', 5, 5, {'occtype': 'COM1', 'num_story': 1, 'bldgtype': 'C'}),
    27: ('q04', 5, 5, {'occtype': 'COM1', 'num_story': 1, 'bldgtype': 'C'}),
    23: (
        'l02',
        10,
        10,
        {
            'occtype': 'COM1',
            'num_story': 2,
            'sqft': 5000.0,
            'fullrep': 1.0e6,
            'bldgtype': 'M',
        },
    ),
    # A second NSI point on l02, so the join sums the two values.
    29: (
        'l02',
        12,
        12,
        {
            'occtype': 'COM1',
            'num_story': 2,
            'sqft': 2000.0,
            'fullrep': 4.0e5,
            'bldgtype': 'M',
        },
    ),
}

# Values known locally, by footprint.
LOCAL = {
    'l01': {
        OCCUPANCY_KEY: 'RES1',
        UNITS_KEY: 1,
        STORIES_KEY: 1,
        GROSS_AREA_KEY: 777.0,
    },
    'l02': {STRUCTURE_TYPE_KEY: 'URM', YEAR_BUILT_KEY: 1990, STORIES_KEY: 2},
    'u07': {YEAR_BUILT_KEY: 1950},
    'c02': {YEAR_BUILT_KEY: 1975, REPLACEMENT_COST_KEY: 5.0e6},
    'h04': {BUILDING_TYPE_KEY: 'W'},
    'q03': {STRUCTURE_TYPE_KEY: 'C1', YEAR_BUILT_KEY: 1960, BUILDING_TYPE_KEY: 'W'},
    'u08': {STRUCTURE_TYPE_KEY: 'URM', YEAR_BUILT_KEY: 1980},
    'c01': {OCCUPANCY_GROUP_KEY: NONRESIDENTIAL_GROUP, UNITS_KEY: 4},
}


# B25024 lines per block group, as (estimate, margin).
B25024_LINES = {
    BG_WEST: {'002': (14, 3), '004': (2, 2), '006': (8, 3), '010': (1, 1)},
    BG_EAST: {'002': (8, 3), '004': (2, 2), '010': (4, 2)},
}


def lonlat(x: float, y: float) -> list[float]:
    """
    Return the longitude and latitude of a local metric position.

    Args:
        x (float):
            Meters east of the fixture origin.
        y (float):
            Meters north of it.

    Returns:
        list[float]:
            The longitude and latitude.
    """
    lon, lat = _TO_LONLAT.transform(X0 + x, Y0 + y)
    return [lon, lat]


def square(x: float, y: float, side: float) -> list[list[float]]:
    """
    Return a closed square ring with its lower left corner at a position.

    Args:
        x (float):
            Meters east of the fixture origin.
        y (float):
            Meters north of it.
        side (float):
            The side in meters.

    Returns:
        list[list[float]]:
            The ring's longitude and latitude pairs.
    """
    corners = [(x, y), (x + side, y), (x + side, y + side), (x, y + side), (x, y)]
    return [lonlat(cx, cy) for cx, cy in corners]


def local_records(records: dict[str, dict]) -> AssetInventory:
    """
    Return local records keyed by the ids of their footprints.

    Args:
        records (dict[str, dict]):
            The features of each record, by footprint id.

    Returns:
        AssetInventory:
            The records.
    """
    local = AssetInventory()
    for asset_id, features in records.items():
        ring = square(*FOOTPRINTS[asset_id][:3])
        local.add_asset(asset_id, Asset(asset_id, ring, dict(features)))
    return local


def build_inputs(
    *, reverse: bool = False, nsi_names: bool = False
) -> CompilerInputs:
    """
    Build the study area.

    Args:
        reverse (bool, optional):
            Whether to insert the footprints, the NSI points and the local assets in
            reverse order.
        nsi_names (bool, optional):
            Whether to give the NSI points under NSI's own field names, as NSI serves
            them, and not under the SimCenter names.

    Returns:
        CompilerInputs:
            The study area's data.
    """
    order = (lambda items: list(items)[::-1]) if reverse else list

    footprints = AssetInventory()
    for asset_id, (x, y, side, height, sources) in order(FOOTPRINTS.items()):
        features: dict[str, Any] = {'type': 'building'}
        if sources is None:
            features[FOOTPRINT_PROVIDER_KEY] = 'osm'
        else:
            features[FOOTPRINT_PROVIDER_KEY] = OVERTURE_PROVIDER
            features[SOURCES_KEY] = sources
        if height is not None:
            features[HEIGHT_KEY] = height
        footprints.add_asset(asset_id, Asset(asset_id, square(x, y, side), features))

    points = AssetInventory()
    for fd_id, (footprint, dx, dy, fields) in order(NSI_RECORDS.items()):
        x, y = FOOTPRINTS[footprint][:2]
        coordinate = lonlat(x + dx, y + dy)
        features = {k: v for k, v in fields.items() if v is not None}
        block_group = BG_NORTH if y >= 250 else BG_WEST if x < 200 else BG_EAST
        features.update(
            fd_id=fd_id,
            cbfips=block_group + '000',
            x=coordinate[0],
            y=coordinate[1],
            type='building',
        )
        if not nsi_names:
            features = to_simcenter(features)
        points.add_asset(fd_id, Asset(fd_id, [coordinate], features))

    local = AssetInventory()
    for asset_id, features in order(LOCAL.items()):
        x, y, side = FOOTPRINTS[asset_id][:3]
        local.add_asset(
            asset_id, Asset(asset_id, square(x, y, side), dict(features))
        )

    corners = {
        BG_WEST: ((-50, -50), (200, -50), (200, 250), (-50, 250)),
        BG_EAST: ((200, -50), (450, -50), (450, 250), (200, 250)),
        BG_NORTH: ((-50, 250), (450, 250), (450, 450), (-50, 450)),
        BG_FAR: ((2900, -100), (3100, -100), (3100, 100), (2900, 100)),
    }
    block_groups = gpd.GeoDataFrame(
        {'GEOID': list(corners)},
        geometry=[
            shapely.Polygon([lonlat(*corner) for corner in ring])
            for ring in corners.values()
        ],
        crs=GEOGRAPHIC_CRS,
    )

    rows = []
    for geoid, lines in B25024_LINES.items():
        row: dict[str, Any] = {'geoid': geoid}
        for number in range(1, 12):
            estimate, margin = lines.get(f'{number:03d}', (0, 0))
            row[f'B25024_{number:03d}E'] = estimate
            row[f'B25024_{number:03d}M'] = margin
        rows.append(row)
    b25024 = pd.DataFrame(rows)

    b25034_variables = [row[3] for row in B25034_BINS]
    b25034_block_groups = pd.DataFrame(
        3.0, index=[BG_WEST, BG_EAST], columns=b25034_variables
    )
    b25034_tracts = pd.DataFrame(6.0, index=[TRACT], columns=b25034_variables)
    b25127_variables = [name for cell in B25127_CELLS for name in cell[2]]
    b25127_tracts = pd.DataFrame(1.0, index=[TRACT], columns=b25127_variables)

    return CompilerInputs(
        footprints=footprints,
        nsi_points=points,
        block_groups=block_groups,
        b25024_block_groups=b25024,
        b25034_block_groups=b25034_block_groups,
        b25034_tracts=b25034_tracts,
        b25127_tracts=b25127_tracts,
        mh_park_points=np.array([lonlat(*MH_PARK)]),
        footprint_release=RELEASE,
        local=local,
        study_area='06075',
    )


def in_state(inputs: CompilerInputs, code: str) -> CompilerInputs:
    """
    Return the study area moved to another state, whose code begins its GEOIDs.

    Args:
        inputs (CompilerInputs):
            The study area, as :func:`build_inputs` gives it.
        code (str):
            The two-digit code of the state.

    Returns:
        CompilerInputs:
            The study area with the census GEOIDs of its block groups and tables
            moved to the state.
    """

    def move(geoid: str) -> str:
        return code + geoid[2:]

    return inputs._replace(
        block_groups=inputs.block_groups.assign(
            GEOID=inputs.block_groups['GEOID'].map(move)
        ),
        b25024_block_groups=inputs.b25024_block_groups.assign(
            geoid=inputs.b25024_block_groups['geoid'].map(move)
        ),
        b25034_block_groups=inputs.b25034_block_groups.rename(index=move),
        b25034_tracts=inputs.b25034_tracts.rename(index=move),
        b25127_tracts=inputs.b25127_tracts.rename(index=move),
    )
