# National Structure Inventory

`NSI_Parser` and `NSIFileReader` read the building records of the National Structure
Inventory (NSI), the point inventory of structures that the U.S. Army Corps of
Engineers maintains. `NSI_Parser` fetches the records of a region from the NSI API,
and `NSIFileReader` reads them from a parquet table. The fields BRAILS expects and
the feature names they take are constants in `nsi_conventions.py` beside this page.
This page states how each class places the records and converts their fields, what
each field becomes, what NSI's `fullrep` and `sqft` hold, and which records BRAILS
reads. The docstrings state the arguments in full, the return values, and the errors.

## Inputs

`NSI_Parser` reads the records through `NSI_Parser.get_raw_data`, and
`NSIFileReader` through `NSIFileReader.read`. The table names each argument that
this page describes and the section that describes it:

| Argument | Method | What it gives the method | Section |
|---|---|---|---|
| `region` | Both | The region whose records are kept | [Where each record is placed] |
| `path` | `NSIFileReader.read` | The parquet table to read | [The raw parquet table] |
| `raw_parquet_path` | `NSI_Parser.get_raw_data` | A parquet file to which the records are also written | [The raw parquet table] |
| `simcenter_format` | Both | Whether each record passes through `to_simcenter`, false by default | [The conversion to SimCenter names] |
| `omit_nulls` | `NSI_Parser.get_raw_data` | Whether a field whose value is null is left out of an asset's features, false by default | [Results] |

The NSI fields of a record are described in the sections [The fields and the features
they become] and [The value fields] of [Results], since each field becomes a feature
of the result.

## Method

### Where each record is placed

`NSI_Parser.get_raw_data` places each record at its `x` and `y`, which are not
rounded, and not at the point NSI serves beside them, which is rounded to six
decimals. A record without `x` or `y` keeps the served point, and the call prints the
number of such records.

> [!NOTE]
> On the 58,406 records that the NSI API served for Berkeley, California, in one
> run, the served point lies up to 0.070 m from the record's `x` and `y`, and within
> 0.066 m for 99 percent of the records. Two of these records lie about 2 cm outside
> a building footprint at their `x` and `y` and inside it at the served point. In
> the two runs compared, `NSIFootprintJoin` linked each of the two records to that
> footprint from the served point, which lies inside it, and refused the link from
> the record's `x` and `y`.

`NSI_Parser.get_raw_data` requests the records in the bounding box of the region and
keeps those whose point lies strictly inside the region's boundary, so a record on
the boundary is left out. The request states the bounds to five decimals of a
degree, so a record inside the region that lies within 0.000005 degrees of an edge of
the bounding box can fall outside the requested box and be missed.

`NSIFileReader.read` places each record at the values of the table's `x` and `y`
columns. Given a `region`, it keeps the rows whose point lies strictly inside the
region's boundary, and without one it keeps every row.

### The raw parquet table

Given `raw_parquet_path`, `NSI_Parser.get_raw_data` also writes the records inside
the region to a parquet table through `write_raw_records`. The table keeps the NSI
names whatever the value of `simcenter_format`. `NSIFileReader.read` reads such a
table back from its `path`. The table has one column for each field of
`NSI_RAW_SCHEMA`, which lists the fields the NSI 2026 API serves, and one column for
each other field a record holds. Each column of a schema field is stored under the
type the schema declares. `write_raw_records` refuses a record without `x` or `y`, so
a call given `raw_parquet_path` raises `ValueError` when one of the records inside
the region lacks them. The docstring of `write_raw_records` lists its other refusals.

### The conversion to SimCenter names

Both methods keep NSI's field names and values by default. With
`simcenter_format=True`, each record passes through `to_simcenter`, which renames the
fields listed in `NSI_TO_SIMCENTER` to SimCenter feature names, maps the building
type codes, and decodes the occupancy code. Section [The fields and the features
they become] gives each renamed field, each mapped code, and each decoded feature. A
field the mapping does not list keeps its NSI name. `to_simcenter` refuses a record
that holds a field both under its NSI name and under the SimCenter name it becomes,
since the conversion would keep only one of the two values. The refusal covers the
fields of `NSI_TO_SIMCENTER` only: a `SplitLevel` or `Basement` that a record already
holds is replaced, without a refusal, where the record's occupancy code gives one.

> [!NOTE]
> For example, `to_simcenter` converts a record with an `occtype` of `RES2`, a
> `bldgtype` of `H`, a `sqft` of 1,100 and a `val_struct` of 40,000 into one with an
> `OccupancyClass` of `RES2`, a `BuildingType` of `MH`, a `GrossArea` of 1,100 and a
> `val_struct` of 40,000. It refuses a record that holds both `sqft` and `GrossArea`.

## Results

Both methods return an `AssetInventory` with one point asset per record, at the point
that section [Where each record is placed] gives. The assets are keyed by `fd_id`,
the identifier NSI gives each record. NSI serves one record for each occupancy of a
mixed-use structure, all at one coordinate, so one structure can have several
records, each with its own `fd_id`.

The features of an asset are the record's fields and the feature `type`. The fields
keep their NSI names or, with `simcenter_format=True`, are converted as section
[The conversion to SimCenter names] states. The feature `type` is `building` on every
asset and replaces any `type` field of the record. `NSIFileReader.read` leaves out
every field whose value is null, and `NSI_Parser.get_raw_data` leaves such a field
out only when `omit_nulls` is true.

### The fields and the features they become

The table lists the fields `NSI_TO_SIMCENTER` renames, with NSI's description of
each, shortened from its [technical documentation for the 2026 Base].

| NSI field | Feature | NSI's description |
|----|----|----|
| `x` | `Longitude` | The x coordinate of the structure, in WGS84 |
| `y` | `Latitude` | The y coordinate of the structure, in WGS84 |
| `sqft` | `GrossArea` | The estimated square footage of the structure |
| `num_story` | `NumberOfStories` | The number of stories of the structure |
| `med_yr_blt` | `YearBuiltTractMedian` | The median year built of the structures in the Census tract |
| `fullrep` | `ReplacementCost` | The full, not depreciated, estimated replacement value of the structure |
| `bldgtype` | `BuildingType` | The building type, commonly associated with the exterior wall |
| `occtype` | `OccupancyClass` | The occupancy type of the structure |
| `resunits` | `NumberOfUnits` | The estimated number of housing units at the building |
| `found_type` | `FoundationType` | The foundation type, as a one-letter code |
| `found_ht` | `FoundationHeight` | The foundation height above the ground elevation, in feet |
| `ground_elv` | `GroundElevation` | The ground elevation at the structure, in feet (NAVD88) |
| `firmzone` | `FloodZone` | The estimated 2025 flood zone of the structure |

`BUILDING_TYPE_MAP` maps the `bldgtype` code `H`, manufactured housing, to `MH`. The
other codes, `W`, `S`, `C`, and `M` (wood, steel, concrete, and masonry), match the
Hazus general building types and pass through unchanged.

`OccupancyClass` is the part of `occtype` before the hyphen, so `RES1-1SNB` becomes
`RES1`. The RES3 subtypes, such as `RES3A`, carry no hyphen and stay as they are. For
single-family homes, NSI's occupancy code adds a subtype after the hyphen, which
[NSI's occupancy table] lists. The subtype gives the story count or `SL` for split
level, then `WB` with basement or `NB` with none, as in `RES1-1SNB` and `RES1-SLWB`.
From the subtype of a `RES1` code, `to_simcenter` reads two features. `SplitLevel` is
true where the subtype begins with `SL` and false for any other subtype, so every
`RES1` code with a subtype gives a `SplitLevel`. `Basement` is true where the subtype
ends with `WB` and false where it ends with `NB`. A feature the occupancy code does
not state is left out, not defaulted: a code without a subtype gives neither feature,
and a subtype that ends with neither `WB` nor `NB` gives no `Basement`.
`to_simcenter` does not read the story count in the subtype, and `NumberOfStories`
comes from `num_story`.

> [!NOTE]
> For example, `RES1-1SNB` gives an `OccupancyClass` of `RES1`, a `SplitLevel` of
> false and a `Basement` of false. `RES1-SLWB` gives `RES1`, a `SplitLevel` of true
> and a `Basement` of true. `RES3A` gives an `OccupancyClass` of `RES3A`, `COM1`
> gives one of `COM1`, and neither gives a `SplitLevel` or a `Basement`.

`med_yr_blt` becomes `YearBuiltTractMedian` and not `YearBuilt`. Every building of a
tract carries the same value, which is not an observation of a building's own year
built. [`YearBuiltSampler`] draws a year for each building around the tract median.

### The value fields

`fullrep` is NSI's full replacement value, its replacement cost new: the cost to
construct a comparable new structure, in August 2025 price levels. NSI estimates it
as the structure's square footage times a cost per square foot for the occupancy
type, a cost that generally falls as the square footage grows. The cost is adjusted
for the county's construction wages and, for single-family homes, for the income of
the Census tract relative to that of its Census division. NSI's documentation states
that no adjustments are made "for differences in material costs or differences in
regional construction practices". `fullrep` excludes contents, which NSI states
separately as `val_cont`. BRAILS applies no price-level adjustment.

`val_struct` is NSI's depreciated replacement value of the structure. NSI's
documentation describes the depreciation as based on the structure's age and the
likely level of maintenance and reinvestment in its area. `val_struct` keeps its NSI
name, and no SimCenter feature is taken from it.

### `sqft` and the footprint

`sqft` becomes `GrossArea`, and no NSI field becomes `PlanArea`. Beside `sqft`, NSI
states `ftprntsqft`, the square footage of the footprint polygon used for the record,
and `ftprntid`, the footprint's identifier, which stacked structures share. With
these fields, `sqft` can be compared with the gross area computed from NSI's own
footprint. For one record, the ratio of the two is

```math
r = S / (F \, n)
```

Here $`S`$ is the record's `sqft`, $`F`$ is the area of NSI's own footprint
(`ftprntsqft`), and $`n`$ is the record's story count (`num_story`).

> [!NOTE]
> Over the 165,152 records for San Francisco in the NSI 2026 Base, $`r`$ has a median
> of 0.9252 and quartiles of 0.5546 and 1.0. The 137,869 records alone on their NSI
> footprint have a median of 1.0 and a lower quartile of 0.706, and the 27,283
> records (16.5 percent) that share a footprint with another record have a median of
> 0.118. On the 7,849 NSI footprints of San Francisco shared by several records (the
> 27,283 records above), the records of a footprint agree on $`F`$ and $`n`$, and
> the sum of `sqft` over a footprint's records divided by $`F \, n`$ lies between
> 0.99998 and 1.00002.

The ratio of `sqft` to the gross area computed from the footprints that
`NSIFootprintJoin` assigns NSI records to has not been measured.
[`brails/imputers/replacement_cost/README.md`] states what these ratios mean for a
value computed from a rate.

> [!NOTE]
> Of the 2,243,922 records of the NSI 2026 Base for the nine San Francisco Bay Area
> counties, every record holds a `fullrep` and a `sqft`, and both are positive.

## Scope

BRAILS is compatible with the records of the NSI 2026 Base only. Some of the fields
of `NSI_RAW_SCHEMA` first appear in the public records of that release: NSI's
documentation lists `fullrep` as a new field, and `resunits` and `ftprntsqft` as
fields moved from the private to the public set. A table from an earlier release has
no `fullrep`, so no `ReplacementCost` is taken from it, and `NSIFileReader` reads
such a table without a warning.

`NSI_Parser.GetNSIData` and `NSI_Parser.get_filtered_data_given_inventory` do not use
the conventions of `nsi_conventions.py`. They match the records to footprints
themselves and rename the fields through `nsi2brailsmap`, which `NSI_Parser` sets
when it is constructed. That mapping takes `sqft` as `fparea`, the building's plan
area in those methods' output, and `val_struct`, the depreciated value, as
`repaircost`. This page describes `to_simcenter`, not that mapping.

[Where each record is placed]: #where-each-record-is-placed
[The raw parquet table]: #the-raw-parquet-table
[The conversion to SimCenter names]: #the-conversion-to-simcenter-names
[Results]: #results
[The fields and the features they become]: #the-fields-and-the-features-they-become
[The value fields]: #the-value-fields
[technical documentation for the 2026 Base]: https://www.hec.usace.army.mil/confluence/nsi/technicalreferences/latest/technical-documentation
[NSI's occupancy table]: https://www.hec.usace.army.mil/confluence/nsi/technicalreferences/latest/technical-documentation
[`YearBuiltSampler`]: ../../inferers/year_built_sampler/year_built_sampler.py
[`brails/imputers/replacement_cost/README.md`]: ../../imputers/replacement_cost/README.md
