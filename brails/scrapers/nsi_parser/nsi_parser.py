# Copyright (c) 2024 The Regents of the University of California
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
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS 'AS IS'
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
#
# Contributors:
# Barbaros Cetiner
#
#
# Last updated:
# 01-23-2026

"""
This module defines a class for scraping data from NSI.

.. autosummary::

      NSI_Parser
"""

import requests
from requests.adapters import HTTPAdapter, Retry
import json
from shapely.geometry import Point, Polygon
from shapely.wkt import loads
import logging
from pathlib import Path
from typing import Optional, Union

from brails.utils import GeoTools
from brails.types.asset_inventory import AssetInventory
from brails.types.region_boundary import RegionBoundary
from brails.scrapers.nsi_parser.nsi_conventions import ASSET_TYPE  # noqa: F401
from brails.scrapers.nsi_parser.nsi_file_reader import (
    record_to_asset,
    write_raw_records,
)

# Configure logging:
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define global variables:
API_ENDPOINT = 'https://nsi.sec.usace.army.mil/nsiapi/structures?bbox='


def _record_points(features: list[dict]) -> list[Point]:
    """
    Return the point of each served NSI feature, at its record's x and y.

    NSI serves each feature's point rounded to six decimals, beside the record's
    ``x`` and ``y``, which are not rounded. The rounding can move a point across a
    footprint's edge. A record without ``x`` or ``y`` keeps the served point, and the
    number of such records is printed.

    Args:
        features (list[dict]):
            GeoJSON features as NSI serves them.

    Returns:
        list[Point]:
            The point of each record, in the order of ``features``.
    """
    points = []
    served = 0
    for feature in features:
        properties = feature['properties']
        if properties.get('x') is None or properties.get('y') is None:
            points.append(Point(feature['geometry']['coordinates']))
            served += 1
        else:
            points.append(Point(properties['x'], properties['y']))
    if served:
        print(
            f'NSI records without x or y, placed at the point NSI serves: {served}'
        )
    return points


class NSI_Parser:
    """
    A class for interacting with the National Structure Inventory (NSI) data.

    This class provides methods for fetching and processing NSI data,
    including mapping the data to building footprints, extracting relevant
    attributes, and generating inventory outputs in formats compatible with
    BRAILS and other GIS applications.

    BRAILS is compatible with the records of the NSI 2026 Base only.

    Key responsibilities of this class include:
    - Fetching NSI data for given bounding box coordinates.
    - Mapping NSI points to corresponding footprints.
    - Converting NSI attributes to BRAILS-compatible attributes.
    - Optionally retrieving extended features (such as split levels and
                                               basement information).
    - Generating and formatting the processed data in GeoJSON format for
      further analysis.

    Attributes:
        attributes (dict):
            Stores the processed attributes for each footprint, including
            location, building characteristics, and extended features.
        brails2r2dmap (dict):
            A mapping between NSI attributes and their corresponding BRAILS
            attributes.
        footprints (dict):
            Stores the footprint data.
        nsi2brailsmap (dict):
            A mapping between NSI attribute keys and their corresponding BRAILS
            attributes.
    """

    def __init__(self):
        """
        Initialize the NSI_Parser instance.

        This method sets up the internal mappings for NSI attributes to
        BRAILS-compatible attributes, and initializes dictionaries for storing
        attributes and footprint data.
        """
        self.attributes = {}
        self.brails2r2dmap = {
            'lon': 'Longitude',
            'lat': 'Latitude',
            'fparea': 'PlanArea',
            'numstories': 'NumberOfStories',
            'erabuilt': 'YearBuilt',
            'repaircost': 'ReplacementCost',
            'constype': 'StructureType',
            'occupancy': 'OccupancyClass',
            'fp': 'Footprint',
        }
        self.footprints = {}
        self.nsi2brailsmap = {
            'x': 'lon',
            'y': 'lat',
            'sqft': 'fparea',
            'num_story': 'numstories',
            'med_yr_blt': 'erabuilt',
            'val_struct': 'repaircost',
            'bldgtype': 'constype',
            'occtype': 'occupancy',
            'fd_id': 'fd_id',
            'found_ht': 'found_ht',
            'ground_elv': 'ground_elv',
            'firmzone': 'FloodZone',
            'occtype_extended': ['splitlevel', 'basement'],
        }
        # Extended features will be provided only when get_extended_features
        # option is selected

    def __get_bbox(self, footprints: list) -> tuple:
        """
        Get the bounding box for a footprint.

        Method that determines the extent of the area covered by the
        footprints as a tight-fit rectangular bounding box

        Args:
            footprints (list) List of footprint data defined as a list of
                lists of coordinates in EPSG 4326, i.e., [[vert1],....
                [vertlast]]. Vertices are defined in [longitude,latitude]
                fashion.
        Returns:
            tuple: containing the minimum and maximum latitude and
                longitude values.
        """
        lats = []
        lons = []

        def extract_coords(data):
            # Check if this is a coordinate pair [lon, lat]:
            if isinstance(data, (list, tuple)) and len(data) == 2 \
                and isinstance(data[0], (int, float)):
                lons.append(data[0])
                lats.append(data[1])
            elif isinstance(data, list):
                for item in data:
                    extract_coords(item)

        # Recursively find all lon/lat pairs in the input:
        extract_coords(footprints)

        if not lats:
            logging.error('No valid coordinates found in footprints.')
            return (0.0, 0.0, 0.0, 0.0)

        minlat, maxlat = min(lats), max(lats)
        minlon, maxlon = min(lons), max(lons)

        return (minlat, minlon, maxlat, maxlon)        

    def __get_nsi_data(self, bbox: tuple) -> dict:
        """
        Get the NSI data for a bounding box entry.

        Args:
            bbox (tuple) Tuple containing the minimum and maximum latitude and
                longitude values.
        Returns:
            dict: Dictionary containing extracted NBI data keyed using the
                NBI point coordinates
        """
        # Unpack the bounding box coordinates:
        (minlat, minlon, maxlat, maxlon) = bbox

        # Construct the query URL for the bounding box input
        bboxstr = (
            f'{minlon:.5f},{minlat:.5f},{minlon:.5f},{maxlat:.5f},'
            f'{maxlon:.5f},{maxlat:.5f},{maxlon:.5f},{minlat:.5f},'
            f'{minlon:.5f},{minlat:.5f}'
        )
        url = API_ENDPOINT + bboxstr

        # Define a retry stratey for common error codes to use in downloading
        # NBI data:
        session = requests.Session()
        retries = Retry(
            total=5, backoff_factor=0.1, status_forcelist=[500, 502, 503, 504]
        )
        session.mount('https://', HTTPAdapter(max_retries=retries))

        # Download NBI data using the defined retry strategy, read downloaded
        # GeoJSON data into a list:
        print(
            '\nGetting National Structure Inventory (NSI) building '
            'data for the entered location...'
        )

        try:
            response = session.get(url, timeout=10)
            response.raise_for_status()  # Raise an HTTPError for bad responses
            data = response.json().get('features', [])

            # Convert GeoJSON features to a dictionary with (lon, lat) as keys
            return dict(
                zip(_record_points(data), (feat['properties'] for feat in data))
            )

        except requests.exceptions.RequestException as e:
            logging.error(f'Request failed: {e}')
            return {}
        except (KeyError, ValueError) as e:
            logging.error(f'Unexpected response structure: {e}')
            return {}

    def GetNSIData(
        self,
        footprints: list,
        lengthUnit: str = 'ft',
        outfile: str = '',
        get_extended_features: bool = False,
        add_features: list = [],
    ):
        """
        Match NSI buildings points to a set of footprints.

        Method that reads NSI buildings points and matches the data to a set
        of footprints and writes the data in a BRAILS-compatible format

        Args:
            footprints: List of footprint data defined as a list of lists of
                coordinates in EPSG 4326, i.e., [[vert1],....[vertlast]].
                Vertices are defined in [longitude,latitude] fashion.

            lengthUnit: The units for the data to be returned in, 'm' or 'ft'

            outfile: string containing the name of the output file
                Currently, only GeoJSON format is supported

            get_extended_features: additionally get split level and gararge

            add_features: list of features to be included

        Output:
            dict: Attribute dictionary for the footprints containing the
                attributes: 1)latitude, 2)longitude, 3)building plan area,
                4)number of floors, 5)year of construction, 6)replacement cost,
                7)structure type, 8)occupancy class, 9)footprint polygon
                If "get_extended_features" option is selected, output
                additionally includes 10) split level and 11) gararge
        """

        def get_attr_from_datadict(
            datadict,
            footprints,
            nsi2brailsmap,
            get_extended_features=False,
            add_features=[],
        ):
            # Parsers for building and occupancy types:
            def bldgtype_parser(bldgtype):
                bldgtype = bldgtype + '1'
                if bldgtype == 'M1':
                    bldgtype = 'RM1'
                return bldgtype

            def occ_parser(occtype):
                if '-' in occtype:
                    occtype = occtype.split('-')[0]
                return occtype

            def split_parser(occtype):
                # TODO-ADAM: by default no
                split = 'No'
                if 'RES1-SL' in occtype:
                    split = 'Yes'
                return split

            def base_parser(occtype):
                # TODO-ADAM: By default what?
                base = 'NA'
                if 'RES1' in occtype:
                    if 'NB' in occtype:
                        base = 'No'
                    elif 'WB' in occtype:
                        base = 'Yes'

                return base

            # Extract the NSI points from the data dictionary input:
            points = list(datadict.keys())

            # Normalize footprints to eliminate multi-polygon errors:
            normalized_footprints = []
            for fp in footprints:
                try:
                    # If it is a list of lists of lists:
                    if isinstance(fp, list) and len(fp) > 0 and isinstance(fp[0], list) and isinstance(fp[0][0], list):
                        # Get the exterior shell:
                        poly_obj = Polygon(fp[0], fp[1:])
                    else:
                        # If it is a simple list of coordinates:
                        poly_obj = Polygon(fp)
                    
                    # Ensure it is valid, if not, try to fix it:
                    if not poly_obj.is_valid:
                        poly_obj = poly_obj.buffer(0)
                    normalized_footprints.append(poly_obj)
                except Exception as e:
                    logging.error(f"Error processing footprint: {e}")
                    # Fallback to an empty polygon to keep indices aligned
                    normalized_footprints.append(Polygon())

            # Match NBI data to footprints:
            _, fp2ptmap, points_keep_footprint_index = \
                GeoTools.match_points_to_polygons(
                    points, 
                    normalized_footprints
                )

            # Write the matched footprints to a list:
            footprintsMatched = fp2ptmap.keys()

            # Initialize the attributes dictionary:
            attributes = {'fp': [], 'fp_json': []}
            nsikeys = list(nsi2brailsmap.keys())
            brailskeys = list(nsi2brailsmap.values())

            basic_indices = [
                i for i, s in enumerate(nsikeys) if '_extended' not in s
            ]
            extended_indices = [i for i, s in enumerate(nsikeys) if '_extended' in s]

            for key in [brailskeys[i] for i in basic_indices]:
                attributes[key] = []

            for key in add_features:
                attributes[key] = []

            if get_extended_features:
                for key in [brailskeys[i] for i in extended_indices]:
                    for subkey in key:
                        attributes[subkey] = []

            # Extract NSI attributes corresponding to each building footprint
            # and write them in attributes dictionary:
            for fp_wkt in footprintsMatched:
                # Convert WKT string back to object:
                fp = loads(fp_wkt)
                # Get the coordinates back in list format for the attributes
                # dict. This handles both simple polygons and those with holes:
                fp_coords = [list(fp.exterior.coords)] + \
                    [list(ring.coords) for ring in fp.interiors]
                pt = fp2ptmap[fp_wkt]
                ptres = datadict[pt]
                attributes['fp'].append(fp_coords)
                attributes['fp_json'].append(
                    (
                        '{"type":"Feature","geometry":'
                        + '{"type":"Polygon","coordinates":['
                        + f"""{fp}"""
                        + ']},"properties":{}}'
                    )
                )
                for key in nsikeys:
                    # Get Basic features
                    if key == 'bldgtype':
                        attributes[nsi2brailsmap[key]].append(
                            bldgtype_parser(ptres[key])
                        )
                    elif key == 'occtype':
                        attributes[nsi2brailsmap[key]].append(occ_parser(ptres[key]))
                    elif key == 'occtype_extended':
                        if get_extended_features:
                            key_org = key.split('_')[0]
                            attributes[nsi2brailsmap[key][0]].append(
                                split_parser(ptres[key_org])
                            )
                            attributes[nsi2brailsmap[key][1]].append(
                                base_parser(ptres[key_org])
                            )
                        else:
                            pass
                    else:
                        attributes[nsi2brailsmap[key]].append(ptres[key])

                    # Sy - User provided features
                    if key in add_features:
                        attributes[key].append(ptres[key])

            # Display the number of footprints that can be matched to NSI
            # points:
            print(
                f'Found a total of {len(footprintsMatched)} building points'
                ' in NSI that match the footprint data.'
            )

            return attributes, points_keep_footprint_index

        # Determine the coordinates of the bounding box including the
        # footprints:
        bbox = self.__get_bbox(footprints)

        # Get the NBI data for computed bounding box:
        datadict = self.__get_nsi_data(bbox)

        # Create a footprint-merged building inventory from extracted NBI data:
        attributes, points_keep_footprint_index = get_attr_from_datadict(
            datadict,
            footprints,
            self.nsi2brailsmap,
            get_extended_features=get_extended_features,
            add_features=add_features,
        )

        # Convert to footprint areas to sqm if needed:
        if lengthUnit == 'm':
            fparea = [area / (3.28084**2) for area in attributes['fparea']]
            attributes.update({'fparea': fparea})

        self.attributes = attributes.copy()

        # Reformat the class variables to make them compatible with the
        # InventoryGenerator:
        self.footprints = self.attributes['fp'].copy()
        del self.attributes['fp']
        del self.attributes['fp_json']

        geojson = {
            'type': 'FeatureCollection',
            'crs': {
                'type': 'name',
                'properties': {'name': 'urn:ogc:def:crs:OGC:1.3:CRS84'},
            },
            'features': [],
        }

        for ind, fp in enumerate(self.footprints):
            feature = {
                'id': str(ind),
                'type': 'Feature',
                'properties': {},
                'geometry': {'type': 'Polygon', 'coordinates': []},
            }
            feature['geometry']['coordinates'] = [fp] \
                if not isinstance(fp[0][0], list) else fp            
            attrkeys = list(attributes.keys())
            for key in attrkeys:
                if key != 'fp' and key != 'fp_json':
                    attr = attributes[key][ind]
                    # if convertKeys:
                    #    keyout = attrmap[key]
                    # else:
                    keyout = key
                    feature['properties'][keyout] = 'NA' if attr is None else attr
            feature['properties']['type'] = 'building'
            geojson['features'].append(feature)

        return geojson, points_keep_footprint_index

    def get_raw_data(
        self,
        region: RegionBoundary,
        *,
        simcenter_format: bool = False,
        raw_parquet_path: Optional[Union[str, Path]] = None,
        omit_nulls: bool = False,
    ) -> AssetInventory:
        """
        Retrieve raw NSI data for a specified region.

        Args:
            region (RegionBoundary):
                The region boundary object defining the area of interest.
            simcenter_format (bool):
                When True, each record's fields are renamed to SimCenter conventions
                and its packed occupancy code is decoded; see
                :func:`brails.scrapers.nsi_parser.nsi_conventions.to_simcenter`.
                Defaults to False, which keeps the NSI names and values untouched.
            raw_parquet_path (str or Path, optional):
                When given, the records inside the region are also written to this
                parquet file under their NSI names, as served and before any
                SimCenter conversion, in ascending ``fd_id``; see
                :func:`~brails.scrapers.nsi_parser.nsi_file_reader.write_raw_records`.
                :meth:`NSIFileReader.read
                <brails.scrapers.nsi_parser.nsi_file_reader.NSIFileReader.read>` can
                read the file back as the inventory returned.
            omit_nulls (bool):
                When True, a field whose value is null is left out of an asset's
                features, as ``NSIFileReader`` leaves it out. Defaults to False.

        Returns:
            AssetInventory:
                An `AssetInventory` object containing assets (buildings) within
                the given region, extracted from the NSI data.

        Raises:
            ValueError:
                With ``simcenter_format``, as
                :func:`~brails.scrapers.nsi_parser.nsi_conventions.to_simcenter`
                raises.

        Notes:
            The function retrieves NSI data within the bounding box of the
            provided region boundary, filters out points outside the boundary,
            and returns the resulting data in an `AssetInventory`.

            The length unit for the data is assumed to be in meters ('m') or
            feet ('ft') as specified in the class initialization, but the
            function currently does not modify the length unit in this method.

        Example:
            region = RegionBoundary(...)
            inventory = get_raw_data(region)
        """
        bpoly, _, _ = region.get_boundary()
        bbox = bpoly.bounds

        # Get NSI data for the computed bounding box:
        datadict = self._get_nsi_data(bbox)

        # Keep the records whose point falls inside bpoly:
        datadict = {
            fd_id: record
            for fd_id, record in datadict.items()
            if bpoly.contains(record[0])
        }

        # Display the number of NSI records that are within roi:
        print(
            f'\nFound a total of {len(datadict)} building points in'
            ' NSI that are within the entered region of interest'
        )

        # Write the records as served:
        if raw_parquet_path is not None:
            write_raw_records(
                (datadict[fd_id][1] for fd_id in sorted(datadict)),
                raw_parquet_path,
            )

        # Save the results in the inventory:
        inventory = AssetInventory()
        for fd_id, (geometry, properties) in datadict.items():
            asset = record_to_asset(
                properties,
                [[geometry.x, geometry.y]],
                simcenter_format=simcenter_format,
                omit_nulls=omit_nulls,
            )
            inventory.add_asset(fd_id, asset)

        return inventory

    def get_filtered_data_given_inventory(
        self,
        inventory: AssetInventory,
        length_unit: str = 'ft',
        outfile: str = '',
        get_extended_features: bool = False,
        add_features: list = [],
    ):
        """
        Get NSI data corresponding to an AssetInventory.

        Input:  RegionBoundary
                   The region boundary
                length unit
                   The units data to be returned in, 'm' or 'ft'
                outfile
                   Optional string
                get_extended_features
                   additionally get split level and gararge
                add_features
                   Optional list of strings. Use this if you want to include
                   additional features in the filtered inventory

        Output: dict
                Attribute dictionary for the footprints containing the
                attributes: 1)latitude, 2)longitude, 3)building plan area,
                4)number of floors, 5)year of construction, 6)replacement cost,
                7)structure type, 8)occupancy class, 9)footprint polygon
                If "get_extended_features" option is selected, output
                additionally includes 10) split level and 11) gararge
        """
        footprints, asset_keys = inventory.get_coordinates()
        geojson, footprints_index = self.GetNSIData(
            footprints,
            length_unit,
            get_extended_features=get_extended_features,
            add_features=add_features,
        )

        # print('keys: ', asset_keys, ' index   ', footprints_index)
        # print(geojson)

        #
        # now update original inventory
        #

        for index, feature in enumerate(geojson['features']):
            # Access geometry and properties
            properties = feature['properties']
            properties['type'] = 'building'
            asset_id = asset_keys[footprints_index[index]]
            inventory.add_asset_features(asset_id, properties)
            # print(asset_id, properties)

        return inventory
        # return self.GetNSIData(footprints(),  length_unit)

    @staticmethod
    def _get_nsi_data(bbox: tuple) -> dict:
        """
        Get the NSI data for a bounding box entry.

        Args:
            bbox (tuple) Tuple containing the minimum and maximum latitude and
                longitude values.
        Returns:
            dict: Dictionary containing extracted NSI data keyed using the fd_id of
                each record, with the record's point geometry and its properties as
                the value. NSI serves one record per occupancy of a mixed-use
                structure, all of them on the same coordinate; keying by record id
                keeps every record.
        """
        # Unpack the bounding box coordinates:
        (minlon, minlat, maxlon, maxlat) = bbox

        # Construct the query URL for the bounding box input
        bboxstr = (
            f'{minlon:.5f},{minlat:.5f},{minlon:.5f},{maxlat:.5f},'
            f'{maxlon:.5f},{maxlat:.5f},{maxlon:.5f},{minlat:.5f},'
            f'{minlon:.5f},{minlat:.5f}'
        )
        url = API_ENDPOINT + bboxstr

        # Define a retry stratey for common error codes to use in downloading
        # NBI data:
        session = requests.Session()
        retries = Retry(
            total=5,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504, 520, 522, 524],
            allowed_methods=['GET'],
        )
        session.mount('https://', HTTPAdapter(max_retries=retries))

        # Download NSI data using the defined retry strategy, read downloaded
        # GeoJSON data into a list:
        logging.info(
            '\nGetting National Structure Inventory (NSI) building '
            'data for the entered location...'
        )

        try:
            # Prevent 403 Forbidden errors by mimicking a browser
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/91.0.4472.124 Safari/537.36'
            }
            response = session.get(url, headers=headers, timeout=30)
            response.raise_for_status()

            # Check content type before parsing to avoid blind failures
            if 'application/json' not in response.headers.get('Content-Type', ''):
                logging.warning(
                    f'NSI returned non-JSON content type: {response.headers.get("Content-Type")}'
                )

            data = response.json().get('features', [])

        except requests.exceptions.RequestException as e:
            logging.error(f'NSI Network Request failed: {e}')
            return {}
        except (KeyError, ValueError) as e:
            # Log response to see if we got an HTML error page (e.g., 'Bad Gateway')
            snippet = (
                response.text[:200] if 'response' in locals() else 'No response data'
            )
            logging.error(
                f'Failed to parse NSI JSON: {e}. \nResponse snippet: {snippet}'
            )
            return {}

        # Keyed by record id, and built outside the request handling so that a record
        # NSI serves without one raises here rather than being reported as a failed
        # download and returned as an empty pull.
        records = {
            feat['properties']['fd_id']: (point, feat['properties'])
            for feat, point in zip(data, _record_points(data))
        }
        if len(records) != len(data):
            message = (
                f'NSI served {len(data)} records under {len(records)} distinct '
                'fd_id values, so records would be lost'
            )
            raise ValueError(message)
        return records
