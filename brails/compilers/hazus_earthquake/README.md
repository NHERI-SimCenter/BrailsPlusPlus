# Hazus earthquake inventory compiler

`HazusEQInventoryCompiler` builds the building inventory that a Hazus earthquake
damage and loss assessment reads, for one study area and over several possible
worlds. It is in `hazus_eq_inventory_compiler.py` beside this page, with
`CompilerInputs`, which holds the data of the study area, and `CompilationResult`,
which holds what a run produces. The table below adds the three classes of the same
folder that carry out pieces of the run. The section [Concepts][compilers-concepts]
of [`brails/compilers/README.md`][compilers-readme] defines the terms this page
shares with the general compilers page, such as possible world, stage, part, record,
view, computed stage, source and donor. The section [Composition and
assembly][compilers-composition-and-assembly] of that page states how a source is put
together from frozen stages. The docstrings state what a caller passes and receives.

The compiler grew out of the inventory synthesis framework of Lochhead, Zsarnóczay
and Deierlein ([2026][lochhead-2026]). It keeps the structure of that framework: the
sources are attributed to building footprints, disagreements between sources are
settled by a stated order of precedence, and the gaps are filled, by imputation where
a feature is missing for some buildings and by inference where no source states it.
The methods of its steps differ from those of the paper, and this page states what
the compiler does. If you use the compiler in your work, please cite the paper beside
BRAILS++.

The table gives the four classes that carry out a run, each with the file it is in
and its sections:

| Class | File | What it does | Section |
|---|---|---|---|
| `HazusEQInventoryCompiler` | `hazus_eq_inventory_compiler.py` | Builds the building inventory of one study area over several possible worlds; its `compile` takes a `CompilerInputs` and returns a `CompilationResult` | [Inputs], [Method], [Results] and [Scope] |
| `PairRedraw` | `pair_redraw.py` | Finds the assets whose occupancy class and story count form an implausible pair, decides from the sources of the two values which one gives way, and replaces or re-draws that value | [Pair re-draw] |
| `ComposedScreen` | `resolution_loop.py` | Asks the Hazus earthquake inference chain whether the chain can accept an asset before a structure type is drawn for it | [Composed screen] |
| `ResolutionLoop` | `resolution_loop.py` | Decides, for each asset of one world, whether the asset goes on to the structure type draw or is excluded from that world | [Resolution loop] |

The sections [Inputs], [Method], [Results] and [Scope] are the compiler's. They state
what the compiler reads, how the run proceeds step by step in the order of the steps'
labels, what a run returns and writes, and where the compiler applies, with its
limits. The sections of the three other classes follow them.

## Inputs

A compilation reads the data of the study area from a `CompilerInputs` and the
settings of the run from the compiler's constructor, and the first subsection below
states both. The next states the settings the compiler gives the observed-donor
imputer. The next three state the inputs the compiler reads itself where
`CompilerInputs` leaves them as `None`: the census tables, the mobile-home park
points and the block groups. The last three state a boundary, a local inventory and
the inputs that `CompilerInputs.from_place` gathers for a place.

### The inventory and its inputs

A run produces one building for each footprint it keeps. A feature whose value is
uncertain, such as a construction year drawn from census tables, can take a different
value in each possible world. The run computes the compiler's `n_worlds` worlds
([Possible worlds]). A building that a step cannot complete in a world, or finds
inconsistent there, is *excluded* from that world: it stays in the inventory, its
feature `Excluded` is true in that world, and the run's report names the step that
excluded it and the reason. [The run in outline] states from which step on a building
can be excluded and which steps skip an excluded one, and [Exclusions] lists the
report stages the exclusions are filed under.

In each world from which a building is not excluded, it holds the features of
`DEFAULT_PROPERTIES` that apply to it ([`s7.1_output`] states which apply). The table
lists them in the order of `DEFAULT_PROPERTIES`, under the names the output gives
them:

| Feature | Name |
|---|---|
| occupancy class | `OccupancyClass` |
| unit count | `NumberOfUnits` |
| story count | `NumberOfStories` |
| construction year | `YearBuilt` |
| design level | `DesignLevel` |
| structure type | `StructureType` |
| height class | `HeightClass` |
| replacement cost | `ReplacementCost` |
| census block group | `BLOCKGROUP_GEOID` |
| plan area | `PlanArea` |
| gross area | `GrossArea` |
| general building type | `BuildingType` |
| source string | `SourceString` |

A building also holds the other features the run gave it, such as the values of the
NSI records joined to it.

On this page, the *residential occupancy classes* are those of `UNIT_COUNT_CLASSES`
in `brails/utils/unit_count_rules.py`: `RES1`, `RES2` and `RES3A` to `RES3F`. `RES4`
to `RES6`, such as hotels and nursing homes, are not among them, so the run gives
their buildings the construction years of residential neighbors and not census years
([`s4.2_residential_year`] and [`s5.2_nonresidential_year`]).

The caller gives the data of the study area in a `CompilerInputs`. The list names its
main fields in the order of the sections below, and only the first two are required:

- `footprints`: the building footprints, as polygons, each carrying `type` where the
  file is to be written with `integer_ids` ([The written file]);
- `nsi_points`: the points of the National Structure Inventory (NSI) under the
  SimCenter names, as the NSI reader returns them with `simcenter_format=True`. A
  field that `to_simcenter` of `brails/scrapers/nsi_parser/nsi_conventions.py`
  renames, a key of `NSI_TO_SIMCENTER`, is not read while it keeps its NSI name.
  `fd_id` and `cbfips`, which `to_simcenter` passes through, are read under their NSI
  names;
- optionally, three tables of the American Community Survey (ACS), in four fields:
  B25024, the housing units by the number of units in their building, per block group
  (`b25024_block_groups`); B25034, the housing units by the year their building was
  built, per block group (`b25034_block_groups`) and per tract (`b25034_tracts`); and
  B25127, the occupied housing units by year built and building size, per tract
  (`b25127_tracts`). A table left as `None` is read from the Census Data API
  ([The census tables]);
- optionally, `mh_park_points`: the points of the mobile-home parks, which are read
  from HIFLD where they are left as `None` ([The mobile-home parks]);
- optionally, `block_groups`: the polygons of the census block groups
  ([Block groups]);
- optionally, `boundary`, the place to compile inside the area the footprints cover,
  with `buffer_m`, how far the area reaches past the place, and `boundary_record`,
  where the boundary comes from ([A boundary]);
- optionally, `local`, a local inventory of values known locally, which takes
  precedence over every other source with the exceptions that
  [Precedence and its exceptions] lists, and `local_polygons`, how its records are
  read ([Local inputs]);
- optionally, `state` and `merge_stacked`: the state of the study area and whether to
  merge its stacked footprints, two settings that a compiler built without them
  applies (below);
- optionally, `footprint_release`, `height_unit` and `study_area`: the Overture
  release of the footprints, the length unit of their heights and a label of the
  study area for the report.

The other fields are `notices`, notices about the inputs, which the report lists
first, and `area` and `local_sources`, which `CompilerInputs.from_place` sets
([A compilation from a place]).

The constructor of the compiler takes the settings of the run. The table gives each
setting with its default and the section that states what the run does with it:

| Setting | What it sets | Default | Section |
|---|---|---|---|
| `seed` | The seed of every random draw | `None`, for which the compiler draws one | Below |
| `n_worlds` | The number of possible worlds | 10, `DEFAULT_N_WORLDS` | [Possible worlds] |
| `state` | The state of the study area | `None` | Below |
| `seismic_zone` | The 1997 UBC seismic zone of the study area, which the user supplies | No default; it must be given | Below |
| `design_level_method` | The design level method that the Hazus inferers read | `'5.1'`, `DEFAULT_DESIGN_LEVEL_METHOD` | [`s5.1_structure`] |
| `join_cap_m` | The distance cap of the NSI join | 15 m, `DEFAULT_JOIN_CAP_M` | [`s2.2_nsi_join`] |
| `projected_crs` | The projected coordinate system of the join's distances | `None`, for which a UTM zone is estimated from the footprints | [`s2.2_nsi_join`] |
| `min_unit_area_sqft` | The least gross area of a housing unit, which sets each footprint's capacity, the housing units its gross area has space for | 300 square feet, `MIN_UNIT_AREA_SQFT` of `brails/utils/unit_count_rules.py` | [`s2.2_nsi_join`] |
| `imputer_options` | Options of `ObservedDonorImputer` | `None`, which applies `DEFAULT_IMPUTER_OPTIONS` | [The imputer's settings] |
| `budget_options` | Options of `ACSUnitBudget` | `None` | [`s3.3_unit_budget`] |
| `sampler_options` | Options of `ACSYearBuiltSampler` | `None` | [`s4.2_residential_year`] |
| `merge_stacked` | Whether to merge stacked footprints first | `None` | Below, and [`s1.2_footprints`] |
| `acs_vintage` | The ACS release of the census tables the run reads | 2024, `DEFAULT_ACS_VINTAGE` of `brails/scrapers/us_census_scrapers/acs_table_scraper.py` | [The census tables] |
| `block_group_vintage` | The TIGER/Line release of the block groups it reads | 2023, `DEFAULT_TIGER_VINTAGE` of `brails/constants.py` | [Block groups] |
| `local_overlap_share` | The share of a footprint's area above which local polygons remove it | `DEFAULT_LOCAL_OVERLAP_SHARE` | [`s1.1_local_join`] |

The section [The defaults][unit-budget-defaults] of
[`brails/inferers/acs_unit_budget/README.md`][unit-budget] states the benchmark and
the basis of the default of `min_unit_area_sqft`.

Given no seed, the compiler draws one, which `CompilationResult.seed` and the
report's summary hold, so that the run can be repeated with the same inputs. These
include the inputs the compiler reads itself, which [The census tables],
[The mobile-home parks] and [Block groups] state, and a run repeats exactly only with
the mobile-home park points given in `CompilerInputs`, since a later write of the
HIFLD archive replaces its points. The constructor checks the settings. It also
builds the NSI join and the observed-donor imputer and, given a state, the structure
type inferer and the design level inferer. It builds them there so that each can
refuse its own settings and a bad setting raises an error in the constructor, before
any data is read. A compiler built without a state builds the two inferers when
`compile` checks the state of the study area, and a design level method they refuse
is refused there.

The seismic zone has no default. It is one of `'4'`, `'3'`, `'2B'`, `'2A'`, `'1'` and
`'0'`, and `'3'` or `'4'` in California. The constructor reads the zone as text in
capital letters, so it takes `'2b'` as `'2B'` and the number 4 as `'4'`, and it
refuses any other value, `None` included.

The state and `merge_stacked` default to `None`. A compilation applies the state the
inputs name. Where they name none, it applies the compiler's state if one of their
block groups lies in that state, and otherwise the state of their block groups, which
the first two digits of each GEOID give. A compiler whose `merge_stacked` is `None`
applies the inputs' `merge_stacked`, which is off unless set, and the inputs that
`CompilerInputs.from_place` gathers set it on ([A compilation from a place]). Before
reading any data, `compile` refuses, in this order:

1. a state the inputs name other than by its full name, such as `'CA'`;
2. inputs that name no state and whose block groups lie in two states or more, none
   of them the compiler's;
3. inputs that name a state in which none of their block groups lies;
4. a state other than the compiler's;
5. a state the compiler cannot take with its zone.

Block groups the compiler reads itself are checked as soon as they are read.

> [!NOTE]
> For example, inputs that name no state and whose block groups lie in California and
> Nevada take California from a compiler built for California. A compiler built
> without a state, or for Oregon, refuses them by the second rule. A compiler built
> without a state and with the zone `'2A'` takes inputs in Nevada but refuses inputs
> in California by the fifth rule, since California takes only `'3'` and `'4'`.

### The imputer's settings

The compiler gives `ObservedDonorImputer` its own values of three settings in place
of the imputer's defaults, which the section [Defaults][observed-donor-defaults] of
[`brails/imputers/observed_donor_imputer/README.md`][observed-donor] states:

- `k`, the number of nearest donors from which one is picked: 10;
- `location_scale_m`, the meters of separation counted as one unit of donor distance:
  500;
- `area_weight`, the weight of the difference of log plan areas: 2.

`DEFAULT_IMPUTER_OPTIONS` holds these three values. They come from the SimCenter
masking test, which ran this set. Against the test's starting values, a `k` of 5, a
location scale of 100 m and an area weight of 1, the set gave better scores of the
occupancy class, the story count and the unit count on average in both cities and a
lower exact agreement of the occupancy class for nonresidential buildings. The test
compared footprint heights, whereas the imputer compares story counts, so the test is
a comparison of settings, and the three values are not calibrated yet. The note below
states the result. `imputer_options` overrides them one by one.

> [!NOTE]
> The SimCenter masking test compared settings of the imputer on one building per
> Overture footprint in San Francisco and Richmond, California, each with an NSI
> occupancy class and story count: 137,170 buildings in San Francisco and 28,279 in
> Richmond. It hid the occupancy class, unit count and story count of about a fifth
> of the buildings and imputed these values again from the others, in five
> realizations of each setting. It scored the imputed values against NSI by three
> scores, lower being better: the Brier score of the occupancy class and the
> continuous ranked probability score of the story count and of $`\ln(1 + u)`$, with
> $`u`$ the unit count. In that test the distance compared footprint heights, whereas
> the imputer compares story counts, so the test did not measure the imputer's
> `stories_weight`. With the buildings masked independently at random, the compiler's
> set, a `k` of 10, a location scale of 500 m and an area weight of 2, lowered the
> three scores against the starting values by 8.6 percent on average in San Francisco
> and by 7.5 percent in Richmond. It lowered the share of the masked nonresidential
> buildings that receive their exact NSI occupancy class by 3.9 percentage points in
> San Francisco and by 9.2 in Richmond. The share of the one-story buildings that
> receive their exact story count changed by -0.5 percentage points in San Francisco
> and +0.5 in Richmond, and that of the two-story buildings by +0.1 and +1.6. The
> figures of San Francisco rest on one random seed, and those of Richmond are
> averages over three. The test passed a setting only if it lowered the three scores
> on average in both cities and lost at most one percentage point of any of these
> three shares in either city, so the compiler's set did not pass. The set was not
> run with whole block groups masked.

The compiler gives the imputer its donors directly, so the imputer runs without batch
feedback, in which the targets of the imputer filled in one batch become donors for
later batches. `n_batches` is therefore refused. `imputer_options` may not name
`seed` either, since the compiler sets it itself. Nor may it name `status_key`,
`status_values` or `status_name`: the unit budget and the pair re-draw need the
imputer's default status, an occupancy class among the residential occupancy classes.
The neighbor year sampler of [`s5.2_nonresidential_year`],
`ResidentialNeighborYearSampler`, takes the imputer's `k` and `cap_m`, the donor cap,
the distance in meters within which the imputer looks for the nearest donors. A
target with no candidate within the cap draws a donor of its own block group instead,
and that donor can lie beyond the cap. The replacement cost imputer of
[`s6.3_replacement_cost`], `ReplacementCostImputer`, takes `k` and `cap_m` and the
imputer's `location_scale_m`, `area_weight` and `stories_weight`, the weight of the
difference of story counts. For a replacement cost, `k`, `cap_m` and
`location_scale_m` are not calibrated yet, and the section [The same-class neighbor
draw][replacement-cost-neighbor-draw] of
[`brails/imputers/replacement_cost/README.md`][replacement-cost] states the one
measurement of the two weights.

### The census tables

Where a census table of `CompilerInputs` is `None`, `ACSTableScraper` reads it from
the Census Data API, from the ACS five-year release that the compiler's `acs_vintage`
names. A table that is given is not requested, and B25024 and B25127 tables that are
given are used as they are. The tables are read right after [`s1.2_footprints`],
which gives each footprint its block group, and after the footprints inside a
boundary are marked ([A boundary]). The requests cover every block group or tract of
each county in which one of the footprints' block groups lies, so a single footprint
across a county line brings in the whole of that county.

Reading a table needs a Census API key, which `find_census_api_key` in
`brails/utils/census_api_key.py` looks up in the stores that the section
[The Census API key][census-api-key] of
[`brails/scrapers/us_census_scrapers/README.md`][census-scrapers] lists. Before
`s1.2_footprints` starts, `compile` asks the API whether it accepts the key. Without
a key, or with one the API refuses, the run stops there.

The year sampler of [`s4.2_residential_year`] receives the rows of B25034 for the
footprints' block groups and their tracts, whether the table is given or read, and
every tract of B25127, whose county totals it sums. Where the run reads a table, it
stops if one of those rows holds an estimate the Census Bureau does not publish. In a
table that is given, the year sampler refuses a value that is not a finite number. In
such a table, it reads as zero a negative value, the code that the Census Bureau
gives in place of an estimate it does not publish. The report records the release
among its settings and, in a notice, the tables and the counties read, and it times
the reading as `s1.2_acs_tables`.

### The mobile-home parks

Where `CompilerInputs.mh_park_points` is `None`, `MobileHomeParkScraper`
([`brails/scrapers/mobile_home_park_scraper/README.md`][mh-park-scraper]) reads the
mobile-home park points of HIFLD that lie within the unit budget's `mh_park_radius_m`
of the footprints' bounding box, before [`s1.2_footprints`]. The reading needs
network access. The run passes the points' longitude and latitude to the budget, as
it does for an `AssetInventory` of points given in `CompilerInputs.mh_park_points`. A
notice counts the points, and the report times the reading as `s1.2_mh_park_points`.
The archive names no release, and a later write of the archive replaces its points.
The report's settings therefore record the write that was read, and a run repeats
exactly only with the points given in `CompilerInputs`.

### Block groups

`CompilerInputs.block_groups` gives one polygon per census block group, with a
`GEOID` column, as a TIGER/Line file gives them. Without it, `TIGERLineScraper` reads
the block groups that intersect the footprints' bounding box from the TIGER/Line
files of the compiler's `block_group_vintage`, before [`s1.2_footprints`]. The
reading needs network access. The report's settings record the release, a notice
names the states read, and the report times the reading as `s1.2_block_groups`. Give
the polygons to avoid the download, or leave `block_groups` as `None`. Either way,
every footprint must lie in a block group, and `s1.2_footprints` states the error for
one that does not.

The tables of an ACS release count the block groups of its decade's census, and a
GEOID can carry over from one decade to the next with a changed boundary. Where the
run reads both the census tables and the block groups, it therefore refuses a
`block_group_vintage` whose decade differs from that of `acs_vintage`. The defaults
of the two settings, 2024 and 2023, share a decade.

### A boundary

`CompilerInputs.boundary` is a place to compile inside the area the footprints cover,
a Shapely Polygon or MultiPolygon in longitude and latitude whose holes are kept. A
building's values depend on the other buildings of its block group and on donors
within the imputer's `cap_m`, so the footprints are given for an area around the
place, and the buildings around it are compiled for the sake of those inside. The
field `buffer_m` of `CompilerInputs` states how far the area reaches past the place,
and the field `boundary_record` where the boundary comes from. The report's settings
record both, with the boundary as a GeoJSON geometry.

Right after [`s1.2_footprints`], `compile` marks the footprints whose centroid, as
`s1.2_footprints` computes it, lies strictly inside the boundary. `find_inside` in
`brails/utils/region_filter.py` implements this rule, which `filter_to_region`
applies too. A run with no footprint inside stops there with `ValueError`. The report
records the footprints inside, and a notice is added where `buffer_m` is not given or
is less than the donor cap, the imputer's `cap_m`. Every step then runs on every
footprint, and the frozen stages and the manifest cover them all.

In the result, `inventory` is the inventory of the buildings inside the boundary,
`area_inventory` that of every building, and `boundary_assets` the ids of the
footprints inside. The report's summary counts the actions, exclusions and schema
refusals of the buildings inside, records the number of footprints inside and outside
as `boundary`, and says in a notice which of its counts are of the buildings inside.
[The written file] states what `write` saves after a compilation with a boundary.

### Local inputs

A local inventory, `CompilerInputs.local`, holds values known locally, in one
possible world. The subsections [Records by id and by polygon], [Features and their
values] and [The checks] state how the records of a local inventory are read, what
they may hold and what `compile` checks. Those from [Precedence and its exceptions]
to [Limits] state what the compilation does with their values. The local inventories
of the San Francisco Bay Area and Clatsop County are published on Zenodo,
[https://doi.org/10.5281/zenodo.24995299], and the hybrid inventories
compiled with them are also available publicly,
[https://doi.org/10.5281/zenodo.24994898].

#### Records by id and by polygon

`CompilerInputs.local_polygons` selects how the records of a local inventory are
read:

- **By id**, the default. Each local record is keyed by the id of a footprint, and
  its geometry is not read.
- **By polygon**, with `local_polygons=True`. Each local record is a building with
  its own polygon, the footprint of that building. The local inventory need not hold
  every building of the area, since `CompilerInputs.footprints` adds the buildings it
  lacks. `compile` joins the local polygons with the footprints before
  `s1.2_footprints`. [`s1.1_local_join`] states the join and what a local polygon
  takes from its footprint.

`from_place` sets `local_polygons` when given `local` ([A compilation from a place]).
The local records use the feature names of the compiled inventory, such as
`OccupancyClass`, `NumberOfUnits` and `NumberOfStories`, and a local record holds a
feature only where its value is known.

With `local_polygons`, the compiler keeps a `height` that a local record gives, in
meters, as `LocalHeight`, and the record's `height_source`, which names the source
and method of the height, as `LocalHeightSource`. It renames the two features because
a feature named `height` is read as a height the footprint source gives.
[`s2.1_infer_story_counts`] derives a story count from `LocalHeight` with the scale
that `LocalHeightSource` names. A height without such a scale gives no story count,
and a notice counts the heights that give none, as [`s2.3_rank_story_counts`] states.

#### Features and their values

Besides the local values, the compiler writes a few features of its own, which a
local inventory must not hold. `RESERVED_LOCAL_FEATURES` lists all seven in either
reading:

- `BLOCKGROUP_GEOID`, the block group of the building;
- `NSIGrossArea`, the gross area of its NSI records;
- `SourceString`, the source of each of its values;
- `LocalGrossArea`, the copy of a local `GrossArea`;
- `LocalAssetId` ([`s1.1_local_join`]), `LocalHeight` and `LocalHeightSource`
  ([Records by id and by polygon]), which the compiler writes only with
  `local_polygons`.

A local value under one of these names would take the place of the compiler's, so
`compile` refuses it in either reading ([The checks]).

`OccupancyClass` names an occupancy class of the Hazus tables or a bare `RES3`, the
occupancy class `RES3` without a subclass letter. The housing occupancy classes are
`RES1`, `RES2`, `RES3` and `RES3A` to `RES3F`: the residential occupancy classes of
[The inventory and its inputs] and a bare `RES3`. Where a building's occupancy class
is unknown, `OccupancyGroup` can state its use:

- `HOUSING`, for a building of dwelling units, a mobile home included;
- `RES4`, `RES5` or `RES6`, for lodging or group quarters;
- `NONRESIDENTIAL`, for any other use.

Only the occupancy class `RES2` states that a building is a mobile home. Where a
local record holds both an occupancy class and an occupancy group, the occupancy
class is read, and the occupancy group must agree with it: `HOUSING` with a housing
occupancy class, `RES4` to `RES6` with the same occupancy class, and `NONRESIDENTIAL`
with any other occupancy class.

A story count `NumberOfStories` and a unit count `NumberOfUnits` are whole numbers of
1 or more. A whole number given as a float, such as `2.0`, is read as that number.
`NumberOfUnitsIsMinimum` is true or false. A unit count on a housing occupancy class
lies in the range of that occupancy class. The table below gives the ranges:

| Occupancy class | Range of the unit count |
|---|---|
| `RES1`, `RES2` | one unit |
| `RES3A` to `RES3F` | the band of the occupancy class: 2 units on `RES3A`, 3 to 4 on `RES3B`, 5 to 9 on `RES3C`, 10 to 19 on `RES3D`, 20 to 49 on `RES3E`, and 50 or more on `RES3F` |
| bare `RES3` | at least two units |

A unit count flagged by `NumberOfUnitsIsMinimum` is a lower bound, so it may lie
below that range but not above it.

> [!NOTE]
> For example, a unit count of at least three agrees with `RES3C`, whose band is 5 to
> 9 units, while a unit count of at least two contradicts `RES1`.

A unit count on `RES4`, `RES5` or `RES6` is a count of rooms or beds and has no
range, nor does a unit count on any other occupancy class or on a local record
without an occupancy class. On a local record whose occupancy class is not a housing
occupancy class, or whose occupancy group is `RES4`, `RES5`, `RES6` or
`NONRESIDENTIAL`, a unit count counts no housing units. The unit budget does not read
it, the cut to the capacity of a footprint does not lower it, and the output keeps
it.

#### The checks

`compile` checks a local inventory before any step runs. In either reading, it
refuses a local inventory that is not an `AssetInventory`, and one that holds:

- more than one possible world;
- an asset id that is not a string;
- a feature of `RESERVED_LOCAL_FEATURES`;
- an `OccupancyClass` that is neither an occupancy class of the Hazus tables nor a
  bare `RES3`;
- an `OccupancyGroup` outside its five values, or one that contradicts the local
  record's occupancy class;
- a story count or unit count that is not a whole number of 1 or more;
- a `NumberOfUnitsIsMinimum` that is neither true nor false;
- a unit count outside the range of its housing occupancy class.

Read by id, it refuses a local record whose id no footprint holds. Read by polygon,
it refuses a local record:

- with vertices that are not lists of two finite floating-point numbers;
- with vertices outside longitude and latitude;
- without a polygon that encloses an area;
- with a polygon that is not valid, such as one whose outline crosses itself or is
  not closed, or one whose parts overlap once its interior rings are left out, as
  [`s1.1_local_join`] states.

A local record built as an `Asset` with vertices outside longitude and latitude holds
no coordinates and is refused as one without a polygon. Read by polygon, two local
records whose outlines are equal are refused as well, at the start of
`s1.1_local_join`: after the checks above, and before `compile` makes any request of
its own. Each message says why the local inventory is refused. The compiler repairs
no record. `from_place` keeps of each local source the records of the area it reads
before it checks them, as step 4 of [A compilation from a place] states.

#### Precedence and its exceptions

The compiler reads a value that BRAILS++ treats as missing (`None`, NaN, an empty
string or `NA`) as no value, and the building then takes the feature from the next
source. Each world's merged inventory, which combines the values of every source in
an order of precedence, puts local values first, as [The run in outline] states. A
local value therefore stays in every merged inventory, and no step replaces one with
a value of its own. There are six exceptions:

- The local records of the parts that the stacked merge joins become one record,
  which keeps only some of their values ([The records of a merged footprint]).
- A bare `RES3` takes the occupancy class that its unit count, the unit count NSI
  states for its footprint or the unit budget gives it, as the table of [Occupancy
  class and unit count] states. Before any cut to the capacity, that occupancy class
  is a `RES3` subclass, which a cut can lower to `RES1` where the capacity of the
  footprint is below two units.
- Where a local unit count of housing exceeds the capacity of its footprint, the
  housing units its gross area has space for at `min_unit_area_sqft` per unit, 300
  square feet by default ([The inventory and its inputs]), the unit count is cut to
  the capacity, never below one unit. A local occupancy class whose least unit count
  exceeds the capacity is lowered to the occupancy class whose band contains the
  capacity. The cut reads a unit count on `RES1`, `RES3A` to `RES3F`, a bare `RES3`
  or a local record of the group `HOUSING` or of no group. A footprint without a
  story count at [`s2.2_nsi_join`] is cut by [`s3.2_unit_cut`] on the story count
  that `s3.1_story_draw` draws, and a footprint that still has none is not cut, as
  those steps and [`s3.3_unit_budget`] state.
- A unit count flagged as a minimum on `RES1`, `RES3A` to `RES3F`, a bare `RES3` or a
  local record of the group `HOUSING` or of no group is replaced by the unit budget's
  unit count, which is at least as large, or equal to the capacity of the building
  where the minimum exceeds it, as the table of [Occupancy class and unit count] and
  `s3.3_unit_budget` state.
- From `s6.1` on, the merged inventory leaves a local `GrossArea` out, the output's
  `GrossArea` is the area of `s6.2`, and the local one is kept as `LocalGrossArea`
  ([`s6.1_schema_check`]).
- [`s7.1_output`] writes `Excluded` for every building in every world and overwrites
  a local one.

#### Occupancy class and unit count

The compilation reads a local record's occupancy class, occupancy group and unit
count together, in [`s2.2_nsi_join`] and [`s3.3_unit_budget`], as the table below
states. Some local records become claims, local records whose unit count, and in some
cases occupancy class, the unit budget sets (see `s3.3_unit_budget`). The budget
takes a claim's housing units from the census counts of its block group where those
counts leave units for it, and otherwise gives it units beyond the census, as the
section [Claims][unit-budget-claims] of
[`brails/inferers/acs_unit_budget/README.md`][unit-budget] states. A *minimum* is a
unit count that `NumberOfUnitsIsMinimum` flags as a lower bound. A unit count that
NSI states for a footprint is the sum of the unit counts its NSI records of housing
state, or that sum cut to the capacity where the NSI join cuts it. The join writes it
only where every one of these records states a unit count and the sum lies in the
range of the local record's housing occupancy class, where it has one, so it is never
a total filled at the midpoint of an occupancy class. In the table, a target of the
budget is a footprint that has no observed occupancy class and is not a claim, and
the budget makes a target a dwelling when it gives the target a residential occupancy
class and a unit count (see `s3.3_unit_budget`). The tiers are housing, lodging and
group quarters (`RES4` to `RES6`), and nonresidential uses ([The records of a merged
footprint]).

| Local record | Read as |
|----|----|
| **With an occupancy class.** The unit count is the record's own or, where it has none, the one NSI states for its footprint. |  |
| `RES2` with a unit count, or `RES1` or `RES3A` to `RES3F` with a unit count that is not a minimum | that occupancy class and that unit count |
| `RES1` or `RES3A` to `RES3F` with a minimum | a claim of that occupancy class, with at least the minimum and the least unit count of the occupancy class: a `RES3C` flagged at 3 takes at least 5 units |
| `RES1`, `RES2` or `RES3A` to `RES3F` without a unit count | a claim of that occupancy class |
| bare `RES3` with a unit count that is not a minimum | the occupancy class whose band contains the unit count |
| bare `RES3` with a minimum | a claim of the `RES3` subclasses whose greatest unit count, if they have one, is not below the minimum, with at least the minimum |
| bare `RES3` without a unit count | a claim of `RES3A` to `RES3F` |
| any other occupancy class | that occupancy class. A unit count is kept and not read. |
| **Without an occupancy class, of the group** `RES4`, `RES5`, `RES6` **or** `NONRESIDENTIAL`. |  |
| `RES4`, `RES5` or `RES6` | that occupancy class. A unit count is kept and not read. |
| `NONRESIDENTIAL` | the occupancy class of its nonresidential NSI records, or, without one, a target that the budget never makes a dwelling and whose donor at [`s4.1_imputation`] is of the nonresidential tier. A unit count is kept and not read. |
| **Without an occupancy class, of the group** `HOUSING` **or of no group.** The unit count is the record's own. |  |
| a unit count that is not a minimum | the occupancy class whose band contains the unit count |
| a minimum | a claim of the occupancy class the NSI join writes for the footprint where that occupancy class is a residential occupancy class whose greatest unit count, if it has one, is not below the minimum, and otherwise of those of `RES1` and `RES3A` to `RES3F` whose greatest unit count, if they have one, is not below the minimum, with at least the minimum |
| the group `HOUSING` and no unit count | the occupancy class and unit count the NSI join writes where NSI states a unit count. Where the NSI join writes an occupancy class and no unit count, a claim of that occupancy class, which over several NSI records is the occupancy class whose band contains the sum of their unit counts, each at the midpoint of its occupancy class, and without an occupancy class of the NSI join, a claim of `RES1` and `RES3A` to `RES3F`. |
| no group and no unit count | the values of its NSI records, or, without an NSI occupancy class, a target that the budget ranks ahead of every other target (`s3.3_unit_budget`) |

> [!NOTE]
> For example, a local record of the group `HOUSING` with a unit count of 12 flagged
> as a minimum, on a footprint for which the NSI join writes `RES3C`, is a claim of
> `RES3D`, `RES3E` and `RES3F` with at least 12 units, since the band of `RES3C` ends
> at 9 units.

Each outcome of a housing occupancy class in the table is then cut to the capacity of
the footprint, the housing units its gross area has space for at `min_unit_area_sqft`
per unit, 300 square feet by default, as `s2.2_nsi_join`, [`s3.2_unit_cut`] and
`s3.3_unit_budget` state. A count of rooms or beds and a unit count on another
occupancy class are not cut ([Features and their values]). Where a claim, a cut or a
derived occupancy class replaces a local value or a value of the NSI join, the
replaced value is withheld from its source, with a `withheld` row in the report, as
those steps state.

#### The records of a merged footprint

With `merge_stacked`, the local records of the footprints that the stacked merge
joins become one record of the merged footprint. The merged footprint is one building
whatever uses its records state. A local record on a drawing that the merge drops as
a copy goes to the drawing kept and folds with that drawing's record by the same
rules.

The occupancy class, occupancy group and unit count of the merged record come from
the local records of the highest tier they state: housing, then lodging (`RES4` to
`RES6`), then nonresidential. The local records of a lower tier lose their occupancy
class, occupancy group and unit count, so that a hotel's rooms are not added to the
units of the apartments stacked on it. The *head* of a merged footprint is the
footprint that contains the others of its stack, or the drawing kept of a set of
copies. The *lead record* is the head's local record where it is of the highest tier,
and otherwise the local record of that tier on the largest part.

A single local record of the highest tier keeps its occupancy class and unit count as
given. Where two or more local records of the highest tier meet, the tier decides:

- **Housing.** The unit counts are summed where every record states one, a `RES2`
  without a unit count counting as one unit, and the sum is a lower bound where one
  of the counts is. Where these records give different occupancy classes, the merged
  record holds no occupancy class, and the compiler derives one from the summed unit
  count as for any unit count without an occupancy class. Where they share an
  occupancy class and the sum lies outside its range, the occupancy class gives way
  to the unit count in the same way. Where a record states no unit count, the merged
  record keeps the occupancy class the records share, without a unit count, or, where
  their occupancy classes differ, takes the occupancy class and unit count of the
  lead record.
- **Lodging.** The occupancy class is the one the records share, or else the lead
  record's or the first one stated, and the counts of rooms or beds are summed where
  each record states one.
- **Nonresidential.** The occupancy class is the lead record's or else the first one
  stated, and the unit count is the lead record's.

> [!NOTE]
> For example, a `RES1` record of 1 unit and a `RES3A` record of 2 units give a
> merged record of 3 units without an occupancy class, and the compiler derives
> `RES3B` from the 3 units. The log `stacked_local_fold` holds a row of action
> `set_aside` for each of the two occupancy classes.

The merged record holds an occupancy group only where it holds no occupancy class.
Its story count is the largest that its local records state, and every other value is
that of the head's local record, or else of the largest part whose local record holds
one. A status such as `YearBuiltStatus` comes with the value it qualifies, and a
summed unit count takes the status its records share, or `derived`. Read by polygon,
a merged footprint's `LocalAssetId` lists the ids of its local records, sorted and
joined by `;`.

The log `stacked_local_fold`, written with a local inventory and `merge_stacked`, has
one row per local value that the merged record does not keep. A row holds its
`action`, the merged footprint's `asset_id`, the part's asset id before the merge as
`input_asset_id`, the record's `local_id`, the `feature`, the `value` given and the
value `kept` in its place, both as text. The actions are:

- `lower_tier`, for the occupancy class, occupancy group or unit count of a local
  record of a lower tier, with the flag and the statuses of these values;
- `class_from_count`, for a shared occupancy class whose range the summed unit count
  leaves;
- `set_aside`, for any other value, differing housing occupancy classes included.

The log also holds a row of action `capped`, with no `local_id`, for a part whose
floor count exceeds the local story count, by the rule that [`s1.2_footprints`]
states. The row's `feature` is `NumberOfStories`, its `value` the part's floor count
and its `kept` the local story count. A notice counts the local records on the assets
of the merge and the local values not kept, and its count of values not kept leaves
out the rows `capped`.

#### Replacement cost and building type

Some local values act on more than their own feature:

- A local `ReplacementCost` is kept, and it gives the other buildings a rate only
  where the building's NSI records state a `GrossArea`, as [`s6.3_replacement_cost`]
  states.
- A local `BuildingType`, the general building type (`W`, `S`, `C`, `M` or `MH`),
  restricts the structure type draw to the structure types of that building type, as
  [`s5.1_structure`] states, and it is written unchanged. A local structure type is
  never re-drawn. The structure type inferer's `trusted_building_type_assets` names
  the buildings whose building type comes from the local inventory, and not those
  whose building type comes from NSI or from a caller's footprints. On the West Coast
  only, a building so named can draw from a fallback of the inferer where neither the
  inferer's tables nor a within-type split give the building type weight, as the
  sections [Building types without weight on RES1][hazus-res1-weight] and [Wood at
  mid-rise][hazus-wood-mid-rise] of
  [`brails/inferers/hazus_inferer_earthquake/README.md`][hazus-tables] state.

The structure type check asks the structure type inferer whether a building has a
structure type to draw. A story count or an occupancy class that [`s3.1_story_draw`],
[`s4.1_imputation`] or [`s4.3_pair_redraw`] draws or copies for a building with a
local building type (at `s3.1_story_draw`, only where the footprint holds an
occupancy class of its own) is refused where the check refuses it, and another donor
is tried, as those sections state. Not every draw is checked, and a building can
still be excluded, as `s3.1_story_draw` states.

#### The report on local records

The report's summary holds a section `local` that counts what became of the local
records (the section [The summary][compilers-summary] of
[`brails/compilers/README.md`][compilers-readme]), and a notice gives the section's
main counts. The section counts, record by record, the local values of the default
properties other than `BLOCKGROUP_GEOID` and `SourceString`
(`LOCAL_REPORT_FEATURES`), so a local record folded by the stacked merge counts its
own values. It compares the occupancy class, the unit count, the story count and the
building type with NSI's values of the same building:

- the occupancy class of the NSI point that governs the footprint;
- the sum of the unit counts that the footprint's NSI points of housing state, where
  every one of them states one;
- the story count and the building type that the NSI join gives.

The section does not compare NSI's year, which is a tract median. Nor does it compare
a story count above `NSI_STORIES_MAX` that NSI gives a `RES1`, which the compilation
does not use ([`s2.3_rank_story_counts`]), or any value of a footprint whose NSI
points are all masked, each of a tier other than the local record's
([`s2.2_nsi_join`]). The section and the notice count the masked points and their
housing units. The section's unit counts keep the rooms and beds of lodging apart
from housing units ([Features and their values]), so that statistics on housing read
`RES1` to `RES3` only.

#### Limits

These limits apply to local values:

- A local `BuildingType` that names no Hazus general building type, such as `RM` or
  `URM`, leaves the draw no structure type to choose. A building whose structure type
  would be drawn is then excluded as `missing_input` under `s5.1_structure_type` or
  `s5.3_structure_type`, in each world from which no earlier step excluded it.
- A local `BuildingType` for which the structure type inferer has nothing to draw at
  the building's occupancy class and story count, such as `MH` on a `RES1` or `W` on
  a `RES2`, leaves the building without a structure type. The building is excluded as
  `conflict` under `s5.1_structure_type` or `s5.3_structure_type`, in each world from
  which no earlier step excluded it.
- A local `StructureType` that is not a Hazus structure type, such as `W1X`, is never
  drawn, so no draw refuses it. Where the building holds no height class, the height
  class operation of `s5.1` excludes it as `missing_input`, with a construction year
  or without, as [`s5.1_structure`] states. Where the building also holds a local
  `HeightClass`, [`s6.1_schema_check`] excludes it as `fails_schema`. Either way, it
  is excluded in each world from which no earlier step excluded it.
- A local `BuildingType` that is not the building type of the building's structure
  type, whether a local one or one its footprint carries, excludes the building as
  `conflict` under `s6.4_building_type`, in each world from which no earlier step
  excluded it, as [`s6.4_building_type`] states.
- A local `PlanArea` is written as the output's `PlanArea`, while `s6.2` computes the
  gross area from the footprint's outline. A local `Excluded` is overwritten by
  `s7.1`, as [Precedence and its exceptions] states.

### A compilation from a place

`CompilerInputs.from_place` gathers the inputs of a place, and the compiler's
`compile_place` compiles them in one call. The place is a name with its state, a
`RegionBoundary` or a Shapely polygon. A name is looked up among the census places
and counties by `CensusBoundary`, or in OpenStreetMap with `place_source='osm'`.
`from_place` takes these steps, the quick ones and the likely failures first:

1. Before any download, it asks the Census Data API whether the API accepts the key,
   since the compiler reads the census tables with that key. The section [The Census
   API key][census-api-key] of
   [`brails/scrapers/us_census_scrapers/README.md`][census-scrapers] states where the
   key is looked up.
2. It reads the boundary, from the TIGER/Line files of `block_group_vintage` for a
   census name, and finds its state. A census boundary lies in the state its record
   names. Another boundary lies in each state that contains at least
   `STATE_AREA_SHARE` (0.01, a value not calibrated yet) of its area. It first
   refuses a boundary that encloses no area, or that lies in no state or in two.
   Then, without `compiler`, it refuses a state the compiler cannot take. Given a
   compiler, it refuses what that compiler's `check_state` refuses, in this order: a
   state other than the compiler's, and a state the compiler cannot take with its
   seismic zone.
3. It widens the place, together with the block groups with land that overlap it, by
   `buffer_m` into the area read. It refuses the area read where that area intersects
   more than `max_block_groups` (800 by default) block groups.
4. Given `local`, one or several inventories or GeoJSON files, it filters each source
   on its own to the area read, reading each file once. From each source, it keeps
   the local records whose outline has its centroid in the area read, and only then
   checks them, so no check reaches a local record whose centroid lies outside the
   area read. A local polygon whose outline crosses itself can have its centroid
   outside the area read while the outline lies in that area, and the polygon is then
   left out with no error and no notice. It refuses a source of more than one
   possible world, since a local value is the same in every world. It also refuses
   sources that declare different `vector_features`, an id found in two sources and a
   local record of the area read that is not a building with a valid polygon, as the
   section [The checks] states for a local inventory read by polygon. It refuses a
   source that `filter_to_region` of `brails/utils/region_filter.py` refuses, such as
   a file that is not a GeoJSON FeatureCollection. A source that is neither an
   inventory nor a path, and a path that is not a file, are refused before the Census
   API key is checked.
5. It reads the Overture footprints of the area read once, keyed by geohash, and
   refuses the place where none of them lies inside it. The place and the block
   groups that contain a footprint inside it, widened by `buffer_m`, make the area
   compiled. Footprints outside the area compiled are left out, and so are those in
   no block group, with a notice. A notice also names a building inside the place
   whose block group has no land and may reach past the area read. Given `local`, the
   local records of the area compiled that lie in a block group are kept and combined
   into one inventory, a notice per source counts them, and the inputs set
   `local_polygons`.
6. It reads the NSI points of the area compiled, widened by `DEFAULT_JOIN_CAP_M`, and
   asks for them under the SimCenter names.

The inputs carry the boundary ([A boundary]), `buffer_m`, `boundary_record` (where
the boundary comes from), the state, the area compiled as `area`, `merge_stacked` set
on, and the notices, which the report lists. The block groups are those of the area
read. A compiler built without a state or `merge_stacked` applies the inputs', as
[The inventory and its inputs] states.

Without `read_census`, the census tables and the park points are left for the
compiler to read, as [The census tables] and [The mobile-home parks] state. With it,
the inputs hold them, read around the footprints and the local records together, so
that `compile` finds all it would read, unless a remainder of a cut outline, a part
of a footprint that the local polygon join returns as a footprint of its own
([`s1.1_local_join`]), lies in a county with no other footprint or local record. The
tables then hold no row for that remainder's block group. A compilation of the same
inputs, kept for example with `pickle`, makes no request to the Census Data API or
the HIFLD archive. The report of such a compilation names, in its notices and not
among its settings, the ACS release of the census tables and the write of the HIFLD
archive that the park points were read from, the version of the park layer that the
notice names by its marker and that marker's date. The docstring of `compile_place`
states what it adds to the two calls.

> [!NOTE]
> For example, the first call below compiles Berkeley, California, with a local
> inventory in one call. The second gathers the same inputs with the census tables
> and the park points, which can then be kept and compiled.
>
> ```python
> from brails.compilers import CompilerInputs, HazusEQInventoryCompiler
>
> compiler = HazusEQInventoryCompiler(seismic_zone='4')
> result = compiler.compile_place('Berkeley, CA', local='berkeley_local.geojson')
>
> inputs = CompilerInputs.from_place(
>     'Berkeley, CA',
>     compiler=compiler,
>     local='berkeley_local.geojson',
>     read_census=True,
> )
> result = compiler.compile(inputs)
> ```

## Method

[The run in outline] lists the nineteen steps of a run and states what they share:
the merged inventories and the order of their sources, the naming of the stages, and
the exclusions. Each step section after it states what the step reads, what it does,
what it freezes, and which exclusions it files under which report stage.

### The run in outline

The run has nineteen steps in seven groups, labeled `s1.1` to `s7.1` in the order
they run: `s3.2_unit_cut` is the second step of the group `s3`. The table names what
each step gives the buildings.

| Step | What it gives the buildings |
|---|---|
| [`s1` Footprints] |  |
| [`s1.1_local_join`] | local polygons in place of the footprints they cover, where a local inventory is read by polygon |
| [`s1.2_footprints`] | block group, plan area and footprint provenance |
| [`s2` Observed values] |  |
| [`s2.1_infer_story_counts`] | story counts from the footprint height or the local height, not yet written |
| [`s2.2_nsi_join`] | the values of the NSI records joined to them, and unit counts cut to their capacity, the housing units their gross area has space for |
| [`s2.3_rank_story_counts`] | those story counts, written and ranked against NSI's |
| [`s3` Housing units] |  |
| [`s3.1_story_draw`] | story counts of the footprints still without one, from observed donors, as [`s4.1_imputation`] defines them |
| [`s3.2_unit_cut`] | unit counts cut to the capacity that a drawn story count gives |
| [`s3.3_unit_budget`] | occupancy classes and unit counts from the census counts of housing units |
| [`s4` Completion] |  |
| [`s4.1_imputation`] | what is still missing, from observed donors |
| [`s4.2_residential_year`] | construction years of the residential buildings |
| [`s4.3_pair_redraw`] | new values for implausible pairs of occupancy class and story count |
| [`s5` Structure] |  |
| [`s5.1_structure`] | design level, structure type and height class |
| [`s5.2_nonresidential_year`] | construction years of the other buildings |
| [`s5.3_nonresidential_structure`] | what `s5.1` gives, for those buildings |
| [`s6` Derived values] |  |
| [`s6.1_schema_check`] | the check against the Hazus input schema |
| [`s6.2_gross_area`] | gross area |
| [`s6.3_replacement_cost`] | replacement cost |
| [`s6.4_building_type`] | general building type |
| [`s7` Output] |  |
| [`s7.1_output`] | the compiled inventory |

The steps up to `s4.1` place the footprints and complete the occupancy class, the
unit count and the story count of each one. Steps `s1.1` to `s2.3` give the same
values in every possible world, but from `s3.1` on a step can give a building a
different value in each world, as [Possible worlds] states. `s4.2` gives a
construction year from the census tables to each residential building without one,
and `s4.3` replaces implausible pairs of occupancy class and story count. `s5.1`
gives a design level and a structure type to every building that holds a year by
then, and a height class to every building with a structure type. `s5.2` and `s5.3`
do the same for the other buildings, whose years are copied from residential
neighbors. The last five steps check each building against the input schema of the
assessment, compute its gross area, give it its replacement cost and its general
building type, and assemble the output.

Each step adds its values to the run as frozen stages, of the kinds that the section
[Stages and freezing][compilers-stages-and-freezing] of
[`brails/compilers/README.md`][compilers-readme] defines, and the steps after it read
them from there. Many steps read each world's merged inventory: the values of every
source in that world, less those that a record of withheld values removes from its
source, merged so that each feature takes the value of the source of highest
precedence that holds one. `PRECEDENCE` orders the sources, highest first:

1. `local`, the local values.
2. `footprint`, the footprints.
3. `nsi`, NSI.
4. `derived`, the *derived values*: the NSI join's sums and the values later steps
   compute from a building's other features.
5. `imputed`, the imputed values.
6. `drawn`, the drawn values.

Between steps, the run also freezes two views, `s4.1_view` after `s4.1` and
`s5.1_view` after `s5.1`. They hold the merged inventory of every world as it stands,
and later steps read them. The section [Frozen stages] lists the stages.

A step's label begins the names of its timings in the report's summary, of the report
stages it files rows under, and of most of the stages it freezes. The exceptions are
the six records of withheld values frozen right after `s5.3`: three are named after
`s6.2` and the other three after `s6.3` and `s6.4`, because the values of those steps
replace what the records withhold. The section [`s6.1_schema_check`] lists them.

From `s4.2` on, a step that cannot complete a building in a world, or finds it
inconsistent, excludes it from that world, as [The inventory and its inputs] defines
an excluded building. Steps `s5.1`, `s5.2`, `s5.3` and `s6.1` then skip the building
in that world. The other steps compute their values for it as for any building, and
`s7.1` leaves the computed gross area and replacement cost out of its output
([`s7.1_output`]). The report files each exclusion, with a diagnosis, under one of
the categories that the section
[Exclusion categories][compilers-exclusion-categories] of
`brails/compilers/README.md` defines, as that section states. Each step section names
the diagnosis of each exclusion it files, and the table [Exclusions] collects them by
report stage.

### `s1` Footprints

#### `s1.1_local_join`

With `local_polygons`, `compile` joins the local polygons with the footprints in this
step, before [`s1.2_footprints`], as the rest of this section states. A local
inventory read by id is only logged, in `local_records`, and without a local
inventory the step does not run. The section [Records by id and by polygon] states
the two readings.

A footprint is left out in three cases:

- Its outline equals a local polygon's.
- It carries the Overture id (`overture_id`) of a local polygon it touches.
- The local polygons that touch it cover more than `local_overlap_share` of its area.

That setting of the compiler defaults to `DEFAULT_LOCAL_OVERLAP_SHARE`, 0.5, a value
not calibrated yet. It must lie below the stacked merge's `COPY_IOU`, 0.75, whose
basis the section [The thresholds][stacked-footprints-thresholds] of
[`brails/aggregators/stacked_footprints/README.md`][stacked-footprints] states. The
stacked merge reads two outlines whose intersection over union is `COPY_IOU` or more
as copies and keeps one of them. The share of a footprint $`F`$ that a local polygon
$`L`$ covers is their intersection over the footprint's area, and it is at least
their intersection over union, since their union contains the footprint:

```math
|F \cap L| \,/\, |F| \;\ge\; |F \cap L| \,/\, |F \cup L|
```

Here $`|\cdot|`$ is an area. A setting below `COPY_IOU` therefore lets the local
polygon join remove every footprint that copies a local polygon before the merge can
drop the polygon.

Outlines are compared vertex by vertex, so a polygon that repeats a vertex matches
only by Overture id or by the share. Where a footprint without an Overture id
contains a local polygon that covers no more than `local_overlap_share` of it, the
footprint stays, as a building beside the polygon. Two local records whose outlines
are equal are refused at the start of the step, as [The checks] states.

> [!NOTE]
> The rules of the join were applied at the default share, by a script outside the
> compiler and without a compilation, to the 31,439 footprints of Overture release
> `2026-11-18.0` in Clatsop County, Oregon, footprints under 450 sq ft included. The
> local inventory, a file built for a compilation of the county, holds the footprints
> of the Oregon Department of Geology and Mineral Industries, which share neither an
> outline nor an Overture id with an Overture footprint, and Overture's own polygons
> where none of those footprints touches them. Over all sizes, the rules removed
> 20,851 Overture footprints and kept 1,103 that touch a local polygon. Of those
> kept, 948 have a plan area of 450 sq ft or more, and 454 of these have their
> representative point inside a local polygon: each is probably a second drawing of a
> local building, which the inventory then counts as one more building. No other
> share was measured.

A local polygon is read by its outer ring: its interior rings are not read, so its
plan area is that of its outline, and what lies inside the outline counts as covered.
A polygon whose parts overlap once its interior rings are left out, such as an island
drawn inside a courtyard, is therefore refused.

Where a footprint is left out for its Overture id, as when the local inventory holds
its outline in pieces cut along parcel lines, each part of it returns as a footprint
of its own if no local polygon covers the part and the part reaches
`DEFAULT_MIN_AREA_SQFT`, 450 sq ft (the smallest plan area that the footprint
scrapers keep by default under the `'geohash'` id scheme). Such a footprint is a
*remainder of a cut outline*: it takes the footprint's features, with `FootprintEdit`
set to `remainder_of_cut_outline`. A part of that size that surrounds a local polygon
does not return, since a footprint holds no interior ring, and the notice of the join
counts it. The column `uncovered_sqft` of the log `local_overlaps` gives, for each
footprint in the log, the plan area in square feet that the local polygons do not
cover, so it includes the area of a part that does not return as well as that of the
parts that do.

A local polygon takes the features, such as the height, Overture's building class and
the sources, of the footprint whose outline it repeats, or of the footprint it
touches whose Overture id it carries. A local polygon whose record gives a `height`
of its own takes none of the footprint's `height`, `num_floors`, `min_height` and
`sources`, and its record's height is kept as `LocalHeight`, as
[Records by id and by polygon] states. A footprint provider, Overture id, release,
datasets, `FootprintEdit`, sources or `type` that its local record gives replaces the
footprint's. Where neither the local record nor the footprint names a provider, the
polygon takes `LOCAL_PROVIDER`, `local`, and where neither gives a `type`, it takes
`building`. A local polygon keeps the id of its record unless a footprint kept holds
that id, and `LocalAssetId` holds the local record's id either way.

The log `local_records`, written in either reading, holds one row per local record,
with these columns:

| Column | Value |
|---|---|
| `local_id` | the local record's id |
| `asset_id` | the asset id of the building the local record reaches |
| `joined_asset_id` | the asset id the join gives the local record, the same as `asset_id` except where the stacked merge joins the local record's footprint |
| `reading` | how the local record was read, `id` or `polygon` |
| `footprint_id` | the footprint the local record is matched to, empty where no footprint matched a polygon |
| `matched_by` | the rule that matched them, `outline` or `overture_id`, empty where no footprint matched a polygon and where the local record is read by id |
| `rekeyed` | whether the local record took an asset id other than its own |

The log `local_overlaps` lists each footprint that the local polygons touch or name
by Overture id, with the share of it they cover and, for a footprint removed, the
rule that removed it. With any local inventory, the report's settings record
`local_overlap_share`, and the report times the join as `s1.1_local_join`.

#### `s1.2_footprints`

The mobile-home park points and the block groups that `CompilerInputs` does not give
are read before this step, and, where a census table is left as `None`, the Census
API key is checked then. The census tables left as `None` are read right after the
step. The sections [The census tables], [The mobile-home parks] and [Block groups]
state these reads.

The step gives each footprint its census block group and its plan area.
`CensusTractScraper` gives each footprint the GEOID of the census block group that
contains the centroid of its outline, as `BLOCKGROUP_GEOID`. The footprints whose
centroid lies on an edge or a corner shared by several block groups are listed in the
log `footprint_ties`. A footprint outside every block group, or one whose outline
encloses no area, stops the run with `ValueError`. Each footprint receives its plan
area in square feet as `PlanArea`. An Overture footprint also receives the release
and the datasets of its sources, and a local polygon keeps the `footprint_release`
and `footprint_datasets` it gives. The release, the datasets and the caller's
`footprint_provider` make up `FOOTPRINT_PROVENANCE_FEATURES`.

The step freezes the footprints as `s1.2_footprints`, the one part of the source
labeled `footprint`, which holds every building of the run and its outline. Where a
local inventory is given, the step freezes it as `s1.2_local`, the one part of the
source labeled `local`. A local asset in it takes its footprint's centroid as its
coordinates, and a `GrossArea` it holds is copied to `LocalGrossArea`, which the
output keeps ([`s6.1_schema_check`]). A unit count on a local record of lodging or
group quarters, or of a nonresidential use, is not a count of housing units, as
[Features and their values] states. The unit budget reads neither kind of unit count,
the output keeps both, and a notice counts the local records of each kind that hold
one. The step files no row in the report.

The step reads each story count that the footprints state in `NumberOfStories` as a
whole number of one or more, or as missing:

- Text that is a plain decimal number, surrounding blanks ignored, is read as that
  number, and other text as no number.
- A number of one or more that is not whole is rounded down.
- A value below one or infinite, or one that gives no number, is treated as missing,
  so that the building takes a story count as a building without one does.
- A missing value, such as NaN, an empty string or a blank one, stays missing.

> [!NOTE]
> For example, `'3'` is read as 3, and `'2.5'` as 2.5, which is rounded down to 2, as
> the number 2.5 is. `'1e3'` and `'nan'` are read as no number and are treated as
> missing.

[`s2.2_nsi_join`] reads NSI's story counts by the same rule, and so does this step
for the `num_floors` of each part of a merged footprint, which `stacked_floors` and
`s6.2_gross_area` read. A part whose floor count is not a positive number takes the
story count of its height, and its floor count is not counted as a change. The log
`story_count_corrections` lists each story count so changed, a part's floor count
among them, with these columns:

| Column | Value |
|---|---|
| `source` | `footprint` or `nsi` |
| `id` | the id of the footprint or the part, or the NSI record's `fd_id`, as text |
| `feature` | the feature that held the value |
| `value` | the value given, as text |
| `count` | the story count written in its place, empty where the value was treated as missing |

The compilation issues one warning that counts these changes by source, with a part's
floor count under the footprints, and the report's summary holds the same counts
under `story_counts`.

With `merge_stacked`, which is off by default ([The inventory and its inputs]),
`StackedFootprintMerge` first merges the stacked Overture footprints of one building,
such as a podium and the towers drawn on it, into one footprint, as the section
[Method][stacked-footprints-method] of
`brails/aggregators/stacked_footprints/README.md` states. A footprint takes part in
the merge where each of these is true:

- Its `footprint_provider` is `overture`.
- It holds an `overture_id`.
- It holds no `FootprintEdit`.
- For a local polygon, it holds no `LocalHeight`.

Every other local polygon and every remainder of a cut outline ([`s1.1_local_join`])
passes through the merge as it is, and the merge refuses any other footprint. Every
later step reads the merged footprints under their new geohash ids. With a local
inventory, a footprint that the merge does not join keeps its id, a local polygon's
own id included, and only a merged footprint takes a new one. The local records of a
merged footprint's parts become one record, as [The records of a merged footprint]
states. A merged footprint takes the height of the tallest of the footprints it
merges, over the union of their outlines, so a story count from that height is the
tallest part's. `s6.2_gross_area` then adds the area of each floor once, from the
parts that reach it. The logs `stacked_parts`, `stacked_asset_ids` and
`stacked_floors` hold the merge's table of the footprints it merged, its log of ids
and, for a merged footprint whose parts give different floor counts, the plan area
that reaches each floor count. A notice in the report counts the merges. Without the
option, the footprints are taken as given, keyed by the caller's asset ids.

The log `stacked_floors` holds rows for a merged footprint whose parts give at least
two different floor counts. A part's floor count is its local `NumberOfStories`, or
else its `num_floors`, read by the rule above for a story count of the footprints, or
else the story count its height gives by the rule of [`s2.1_infer_story_counts`]. A
part without any has no known floor count. For each floor count among the parts, in
ascending order, one row holds the merged footprint's `asset_id`, the count as
`floors` and, as `area_sqft`, the plan area in square feet of the union of the parts
that reach that count or have no known one. The first row's area is the merged
footprint's plan area. Where a part's floor count from its `num_floors` or its height
exceeds the story count of the merged footprint's local record, the building is
compiled at the local story count, and the log `stacked_local_fold` holds a row of
action `capped` for the part.

### `s2` Observed values

#### `s2.1_infer_story_counts`

After [`s1.2_footprints`], before NSI's points are joined, the step computes the
story count that each footprint's height gives, and [`s2.3_rank_story_counts`] writes
these story counts after the join. The story counts of the heights depend only on
what the join does not change: each footprint's height, provider and sources, and a
local polygon's own height and its source. The step reads the merged inventory of
possible world 0 as the sources stand then. These sources hold one world, so the step
gives the same counts in every world. `StoriesFromHeightInferer` checks each
footprint's height, in the length unit the caller gives, and its verdicts are the log
`stories`. For each footprint it accepts, it converts the height to a story count, as
[`brails/inferers/stories_from_height_inferer/README.md`][stories-from-height]
states. The verdicts on local heights and their story counts pass to
`s2.3_rank_story_counts`, which completes them as the log `local_heights`. The step
freezes nothing and files no row in the report.

#### `s2.2_nsi_join`

The step joins the NSI records to the footprints with `NSIFootprintJoin`, which takes
the compiler's `join_cap_m` as its cap, 15 m unless set otherwise
(`DEFAULT_JOIN_CAP_M`), and measures distances in its `projected_crs`. The section
[Scope][join-scope] of
[`brails/aggregators/points_to_polygons/README.md`][points-to-polygons] states how
that cap compares with caps of 30 and 60 m. Before the join, the step reads each NSI
record's `NumberOfStories` as [`s1.2_footprints`] reads a story count of the
footprints, so that every story count NSI gives the compilation is a whole number of
one or more or missing. The join's README states the method: which record goes to
which footprint and which record governs.

Where a local inventory is given, the step passes `local_occupancy`, which names each
local footprint whose record states a use. The section
[Occupancy class and unit count] states what each local record becomes. The step
passes the local records as follows:

- A local record with an occupancy class is passed as that occupancy class, a bare
  `RES3` included: the occupancy class `RES3` without a subclass letter.
- A local record without one is passed as its occupancy group (`OccupancyGroup`)
  where that is `NONRESIDENTIAL`, `RES4`, `RES5` or `RES6`.
- A local record of the group `HOUSING` or of no group is passed as the occupancy
  class whose band contains its unit count, or as `HOUSING` where that unit count is
  flagged as a minimum or where the record states the group `HOUSING` and no unit
  count.

The join's README sorts uses into the three tiers that its section
[The occupancy class of a record][join-record-class] states: housing, lodging and
group quarters, and nonresidential uses. On a footprint that `local_occupancy` names,
the join *masks* the NSI records of a tier other than the local record's, as its
section [Footprints of known use][join-known-use] states: for example, a commercial
NSI record inside a local house. A masked NSI record gives the footprint no occupancy
class, unit count, story count, area or value, though `NSIOccupancyClass` and
`NSIRecords` can still name it. The log `join_masked`, written with any local
inventory, lists the masked NSI records, which the report's section `local` and its
notice count as masked NSI points with their housing units. Their housing units reach
no building. The census counts of the block group still include them, so
[`s3.3_unit_budget`] can place them on other footprints, and they are lost where no
footprint can take them.

The join returns the values of each footprint in two inventories. One holds the
values as the NSI records state them, and it is frozen as `s2.2_nsi_join`, the one
part of the source labeled `nsi`. These values include the story count and building
type of the footprint's governing record, its occupancy class where the footprint
takes that of the governing record, and the gross area and the replacement cost,
each where only one of the footprint's NSI records states it. The other inventory
holds the values the join computes: the occupancy class of the band of a footprint's
summed housing units, the footprint's unit count where that sum counts an NSI record
without a positive `NumberOfUnits` at the midpoint of the record's occupancy class,
and the sums of the areas and replacement costs of several NSI records. It is frozen
as `s2.2_derived`, a part of the `derived` source. A `GrossArea` in either inventory
is copied to `NSIGrossArea`, which [`s6.3_replacement_cost`] divides by. The join's
links, unlinked records and counts of records by branch are the logs `join_links`,
`join_unlinked` and `join_branch_counts`.

> [!NOTE]
> For example, three `RES3A` records with a unit count of 2 each on one footprint sum
> 6 housing units, and the join gives the footprint `RES3C`, whose band of 5 to 9
> units contains 6, unless the cut below lowers it.

A footprint whose only housing record in NSI states one unit takes the occupancy
class `RES1` of a single-family house, or `RES2` where that record is a mobile home,
however large the footprint is and whatever other records it holds. A large footprint
of this kind can be a mixed building whose housing units NSI records as one, or a
building of another use.

The step passes the join each footprint's plan area and a story count for it: one
that the local record or the footprint states, or else one that a local height or a
footprint height gives. A footprint without such a story count takes that of its
governing NSI record. The step also passes the floors of a merged footprint and the
least gross area of a housing unit, the compiler's `min_unit_area_sqft`, 300 square
feet unless set otherwise ([The inventory and its inputs]). The unit budget's page
states the benchmark and the basis of that value in [The
defaults][unit-budget-defaults]. From these the join computes each footprint's
*capacity*, the whole number of housing units its gross area has space for at one
housing unit per `min_unit_area_sqft`:

```math
C = \lfloor A / a \rfloor
```

Here $`C`$ is the capacity, $`A`$ the gross area, which is the plan area times the
story count or, for a merged footprint, the area of its floors, and $`a`$ the value
of `min_unit_area_sqft`. The brackets round down. A footprint without a story count,
its own or its governing NSI record's, has no capacity. A cut treats a capacity below
one as one, so that a footprint keeps at least one unit.

The join cuts NSI's unit counts above the capacity and lets a walking NSI point, a
point that lies outside every footprint and that the join tries on the footprints
within the cap ([The walk][join-walk]), join only a footprint with room for its units
where the point has two housing units or more and is not a `RES2`, as the section
[The capacity and the cut][join-capacity] of the join's README states. Where a local
inventory is given, the step also passes the unit count of each local record of
housing that holds one, which counts against the footprint's room, and the join cuts
no unit count of that footprint. Where no footprint within the cap both accepts a
walking NSI point and has room for it, the point is in `join_unlinked` with the
reason `no_room_within_cap`, and its housing units are not among the units the
footprints of its block group hold. A cut unit count is derived, coded `R`, with a
`derived` row under `s2.2_nsi_join` in every possible world, and so is the occupancy
class that follows it where the join writes one.

> [!NOTE]
> For example, at the default 300 square feet per unit, a footprint of one story and
> 400 sq ft has a capacity of 1 unit. Two `RES3A` records with a unit count of 2 each
> inside it sum 4 housing units, which are cut to 1, and the footprint takes `RES1`
> with 1 unit.

Then a local unit count above the capacity of its footprint is cut in the same way,
never below one unit, and a local occupancy class whose least unit count exceeds the
capacity is lowered to the occupancy class whose band contains the capacity. This cut
reads the local record's own unit count, on `RES1`, `RES3A` to `RES3F`, a bare `RES3`
or a record of the group `HOUSING` or of no group, and only where the footprint holds
a story count: the story count passed to the join, or else NSI's. The cut values are
frozen as `s2.2_unit_cut`, a part of the `derived` source, except the occupancy class
of a bare `RES3` or of a local record without an occupancy class of its own, which
`s2.2_count_class` holds. The local values they replace are withheld in
`s2.2_withheld`, and the unit count NSI states for the footprint in
`s2.2_withheld_join`, each with a `withheld` row under `s2.2_nsi_join` in every
world.

> [!NOTE]
> For example, at the default 300 square feet per unit, a footprint of one story and
> 1,550 sq ft has a capacity of 5 units, and a local `RES3C` with a unit count of 8
> on it becomes a `RES3C` of 5 units. On one story of 2,110 sq ft, a capacity of 7
> units, a local `RES3D` with a unit count of 12 becomes a `RES3C` of 7 units, since
> the least unit count of `RES3D` is 10.

The log `unit_cut` holds one row per cut, of this step, of [`s3.2_unit_cut`] and of
the local records that `s3.3_unit_budget` passes as claims, the local records whose
unit count, and in some cases occupancy class, the budget sets. Its columns:

| Column | Value |
|---|---|
| `asset_id` | the building |
| `world` | the world of the cut, empty for a cut of this step, which applies in every world |
| `stage` | the label of the step that made the cut |
| `origin` | the origin of the values cut, `nsi` or `local` |
| `class_before`, `units_before` | the occupancy class and unit count before the cut |
| `capacity` | the capacity |
| `class_after`, `units_after` | the occupancy class and unit count after the cut |
| `written` | whether the cut value was written, false only where the join leaves a cut unit count unwritten |

The report's summary counts these cuts, and the walking NSI points left unlinked for
lack of room, under `unit_maximum`, as the section [The summary][compilers-summary]
of `brails/compilers/README.md` states.

The step gives an occupancy class to each local record that the table of [Occupancy
class and unit count] reads as the occupancy class whose band contains the unit
count: a bare `RES3`, or a local record of the group `HOUSING` or of no group, whose
unit count is not a minimum. It gives that occupancy class as the join does for NSI's
unit counts. A unit count of 5, for example, gives `RES3C`. These occupancy classes
are frozen as `s2.2_count_class`, a part of the `derived` source, and each bare
`RES3` they replace is withheld in the record `s2.2_withheld`, with a `withheld` row
under `s2.2_nsi_join` in every world. A local record whose only occupancy is the
group `RES4`, `RES5` or `RES6` takes that occupancy class in `s2.2_group_class`,
another part of the `derived` source. The step files no other row in the report.

#### `s2.3_rank_story_counts`

Right after the join, the step writes the story counts of [`s2.1_infer_story_counts`]
and ranks them against NSI's, deciding which of the two each footprint keeps. Like
`s2.1_infer_story_counts`, it reads the merged inventory of possible world 0 and
gives the same counts in every world. It reads each footprint's occupancy class as it
was before the cuts of [`s2.2_nsi_join`], so that a building the cut makes `RES1`
keeps the story count it would have kept uncut.

Each story count of a height is kept as `StoriesFromHeight`. The table below decides
which story count becomes the footprint's `NumberOfStories`. On the occupancy class
`NSI_STORIES_CLASS`, `RES1`, the single-family house, NSI's story count is kept
against that of a footprint height up to `NSI_STORIES_MAX`, four stories, a limit not
calibrated yet. Above four, NSI's story count is not used, and a footprint whose
height gives no story count leaves this step without one and takes one as a building
without a story count does, at the early draw, [`s3.1_story_draw`]. A notice counts
the `RES1` footprints whose NSI story count is above four, other than those whose NSI
story count a local height replaces, and how many of them take the story count of a
footprint height and how many take one at the draw.

| Story count before the step | Story count of a height | Story count kept |
|---|---|---|
| none | one | the story count of the height |
| none | none | none (see `s3.1_story_draw`) |
| one that the local record or the footprints state | any | the story count stated |
| NSI's, on an occupancy class other than `RES1` | one | the story count of the height |
| NSI's, on `RES1`, four stories or fewer | one, of a footprint height | NSI's |
| NSI's, on `RES1`, four stories or fewer | one, of a local height | the story count of the local height |
| NSI's, on `RES1`, above four stories | one | the story count of the height |
| NSI's, on `RES1`, above four stories | none | none (see `s3.1_story_draw`) |
| NSI's, other than on `RES1` above four stories | none | NSI's |

The story counts are frozen as `s2.3_rank_story_counts`, a part of the `derived`
source, and the NSI story counts replaced or not used as the record `s2.3_withheld`.
The report holds a `withheld` row under `s2.3_rank_story_counts` for each of these
NSI story counts, in every world. The step excludes no building.

A local polygon that gives a height of its own, `LocalHeight` in meters, takes its
story count from that height where neither the local record nor the footprint whose
features the polygon takes states a story count. Its `height_source` names the scale,
one of those packaged with `StoriesFromHeightInferer`, which
[`brails/inferers/stories_from_height_inferer/README.md`][stories-from-height] lists.
`s2.1_infer_story_counts` computes the story count, and this step writes it as
`StoriesFromHeight` and `NumberOfStories`, coded `R`. It replaces NSI's story count
as the table above states. The NSI story count so replaced is withheld with the
others, and its report rows give the reason that the local height gives the story
count. The notice of NSI story counts above four does not count such a polygon,
whatever its NSI story count. A height whose story count exceeds the most its scale
trusts, or whose `height_source` names no packaged scale, gives no story count.

> [!NOTE]
> For example, a `RES1` footprint with NSI's 1 story and a local height of 6.0 m on
> the scale `sbfo_1.1_roof_mean` takes 2 stories.

The log `local_heights`, written with any local inventory, lists every local height,
with these columns:

| Column | Value |
|---|---|
| `asset_id` | the building |
| `local_height_m` | the height |
| `height_source` | the record's `height_source`, which names the scale |
| `diagnosis`, `detail` | the inferer's verdict on the height |
| `stories` | the story count the height gives |
| `written` | whether that story count became `NumberOfStories` |
| `replaced` | `nsi` where it replaced NSI's story count |

A notice counts the local records that take their story count from their own height,
those of them whose story count replaces NSI's, and those whose height gives no story
count.

### `s3` Housing units

#### `s3.1_story_draw`

The step gives a story count, in each possible world, to every footprint that still
holds none. It runs before the unit budget, so that every building reaches the budget
with a story count, from which the budget computes the building's gross area. It
reads world 0's merged inventory after [`s2.3_rank_story_counts`]. It runs
`ObservedDonorImputer` with the compiler's settings ([The imputer's settings]) on
those footprints, without their occupancy class, unit count or residential status, so
that the occupancy class does not rank the donors. Of the imputer's values, the step
keeps only the story count. The donors are the observed donors that
[`s4.1_imputation`] defines. The imputer's own status round filters them by the
residential status it draws, as in `s4.1_imputation`.

Where the footprint holds an occupancy class of its own, two kinds of drawn story
count are refused:

- a story count that this occupancy class makes implausible (see [Pair re-draw]);
- a story count with which that occupancy class and a local `BuildingType` of the
  footprint yield no structure type, unless the footprint holds a `StructureType`.

The check behind the second refusal is the *structure type check*. The compiler asks
the structure type inferer, built with the completed tables of the study area's
state, whether the footprint has a structure type to draw, as for a building that
`trusted_building_type_assets` would name
(`HazusEQStructureTypeInferer.yields_structure_type`). Where the footprint holds a
construction year, the check reads that year's era and the design level the footprint
holds, or else the design level that the design level inferer of [`s5.1_structure`]
gives the year. Without a year it accepts any era, and any design level unless the
footprint holds one.

A footprint without an occupancy class of its own is not given the structure type
check here, since the occupancy class it would be checked with is not the one it
keeps. Its drawn story count is refused only where it forms an implausible pair with
the occupancy class of its donor, which the draw copies and the step does not keep.
Where the unit budget gives such a footprint an occupancy class, the footprint keeps
the drawn story count. No step re-draws the pair of that occupancy class and the
drawn story count: where the pair is implausible, `s4.3` only logs it ([The action
table]). The footprint is excluded where the pair leaves its local building type no
structure type. Where the budget gives it none, `s4.1_imputation` copies its
occupancy class and story count together and checks them.

After a refusal, the imputer's repair tries other donors, up to `max_attempts`, whose
default `s4.1_imputation` states. A footprint whose repair finds none keeps its first
draw. Where the first draw leaves the footprint no structure type, the footprint is
excluded where its structure type is drawn, at `s5.1_structure` or
[`s5.3_nonresidential_structure`]. A building that passes the check without a year
can still be excluded there, where the year that [`s4.2_residential_year`] or
[`s5.2_nonresidential_year`] gives it later selects an era or a design level without
a structure type, since no later step replaces that year.

A footprint with no donor within the imputer's cap or in its block group takes the
nearest donors at any distance, in a second run of the imputer without a cap. The log
`story_draw` holds the rows of both runs, with the column `any_distance` true for the
second run. Like the log `imputer`, which holds those of `s4.1_imputation`, it holds
the rows of the status round, which copy no value, and those of the draw.

The drawn story counts are frozen after the budget, as the part `s3.1_story_draw` of
the `imputed` source. In each world, the part holds the drawn story count of each
footprint that holds an occupancy class after the budget there and that the budget
does not pass on there (see [`s3.3_unit_budget`]). The other footprints take their
story count in `s4.1_imputation`, together with their occupancy class from the same
donor where they hold none.

Where the study area has no observed donor at all, a footprint without a story count
keeps none, its unit counts are not cut, the budget reads its plan area at one story,
and a notice counts these footprints. The step excludes no building.

#### `s3.2_unit_cut`

In each possible world, the step cuts the unit counts and occupancy classes of the
buildings whose story count [`s3.1_story_draw`] drew, on the capacity that the drawn
story count gives, as [`s2.2_nsi_join`] cuts those of the other buildings. It cuts a
local unit count as `s2.2_nsi_join` does. It also cuts a unit count, stated or
computed, that the NSI join wrote for a footprint without a story count, a unit count
the join could not cut. A value it changes is coded `I` and can differ by world.

The values are frozen as `s3.2_unit_cut`, a part of the `imputed` source. The values
they replace are frozen, in the worlds where they are replaced, as the record
`s3.2_unit_withheld` and, for NSI's unit count beneath a local one, as the record
`s3.2_unit_withheld_join`. The report holds a `withheld` row under `s3.2_unit_cut`
for each replaced value in each world where it is replaced. Each cut gives a row of
the log `unit_cut` in that world.

A claim, a local record whose unit count the unit budget sets, is not cut here:
[`s3.3_unit_budget`] cuts it before each call of the budget. The step excludes no
building.

#### `s3.3_unit_budget`

The step reads world 0's merged inventory after `s2.3`, with each possible world's
story counts of [`s3.1_story_draw`] and values of [`s3.2_unit_cut`], and the source
of each footprint's occupancy class. A footprint has an *observed occupancy class*
when the local inventory, NSI, the NSI join's derived values or the occupancy classes
that [`s2.2_nsi_join`] derives from local values give it one.

With a local inventory, the step also gives the budget its *claims*: local records
whose unit count, and in some cases occupancy class, the budget sets. The table of
[Occupancy class and unit count] states which local records are claims. The
footprints without an observed occupancy class, other than the claims, are the
budget's targets.

`ACSUnitBudget`, configured by the compiler's `budget_options`, distributes among the
targets and the claims the housing units that table B25024 counts in their block
group, less the units of the footprints that already have an occupancy class, as
[`brails/inferers/acs_unit_budget/README.md`][unit-budget] states. Near a mobile-home
park point, the budget makes some footprints mobile homes. It converts only targets
and footprints whose single-family occupancy class came from NSI or the join, other
than claims, and it converts no footprint of these kinds:

- a footprint whose occupancy class `s2.2_nsi_join` derives from a local value;
- a footprint whose local unit count `s2.2_nsi_join` cuts;
- a footprint whose values `s3.2_unit_cut` cuts.

The budget makes each of the other targets a dwelling, with a residential occupancy
class and a unit count, or passes it on. With a local inventory, the step names two
kinds of target: local records that state no use and local records of the group
`NONRESIDENTIAL`, each without an NSI occupancy class, as the table of [Occupancy
class and unit count] states. The budget ranks the first kind ahead of every other
target, and it never makes the second kind dwellings.

The step calls the budget once per world, with the story counts of that world, those
of `s3.1_story_draw` included, and the values of `s3.2_unit_cut` in that world. To
judge how many housing units a footprint has space for, the budget takes the gross
area that the compiler gives it: the plan area of the footprint's outline times its
story count, or for a merged footprint the area of its floors, as [`s6.2_gross_area`]
computes it, and the plan area alone for a footprint without a story count. A
`GrossArea` that NSI, a local inventory or the footprints give is not read for the
budget. The compiler's `min_unit_area_sqft` ([The inventory and its inputs]), 300
square feet unless set otherwise, is the least gross area of a housing unit, and the
compiler refuses `budget_options` that hold it. The section
[The defaults][unit-budget-defaults] of the budget's page states the benchmark and
the basis of the value.

Before each call, each claim is cut to the capacity of its footprint in that world,
as `s2.2_nsi_join` defines the capacity:

- a unit count flagged as a minimum becomes at most the capacity, never below one
  unit;
- a claim none of whose occupancy classes has a least unit count within the capacity
  takes the occupancy class whose band contains the capacity.

> [!NOTE]
> For example, at the default 300 square feet per unit, a footprint of one story and
> 2,110 sq ft has a capacity of 7 units. A `RES3D` claim without a unit count on that
> footprint becomes a `RES3C` claim, since the least unit count of `RES3D` is 10 and
> the band of `RES3C`, 5 to 9 units, contains 7. A bare `RES3` claim on a footprint
> with a capacity of 1 unit becomes a `RES1` claim of one unit.

The occupancy class so replaced is withheld, with the reason "the occupancy class is
lowered to the occupancy class whose least unit count its gross area holds at 300 sq
ft per unit", or the compiler's `min_unit_area_sqft` in place of 300 where it is set
otherwise. Each cut of a claim gives a row of the log `unit_cut` in that world. A
footprint without a story count is not cut. Since the story counts, and so the gross
areas, can differ between worlds, so can the dwellings and the housing units each
size bin places.

The compiler gives the budget a `threshold_sqft` of 0 and refuses `budget_options`
that hold `threshold_sqft` or `drop_without_acs`, so the budget drops no footprint,
whatever its plan area. In a block group with B25024 counts, a small footprint that
the budget makes no dwelling is passed on like a larger one, and [`s4.1_imputation`]
gives it the occupancy class of a donor outside `RES1` to `RES3F`, with the story
count it lacks. Small footprints without a dwelling therefore stay in the compiled
inventory as buildings without housing units, of a lodging or nonresidential
occupancy class. Many of them are accessory buildings, such as garages and sheds,
which a compilation cannot tell apart from other small nonresidential buildings by
their plan area alone.

In a block group without B25024 counts, the budget decides no target's residential
status. There, `s4.1` decides the residential status in each world, so the status can
differ between worlds.

The step freezes two stages, and a third with a local inventory:

- `s3.3_withheld`, the record of the occupancy classes that the mobile-home rule
  replaces and of the local values that a claim replaces, each withheld from its
  source in the worlds where it is replaced;
- `s3.3_withheld_join`, with a local inventory, the record of the join's values that
  a claim replaces;
- `s3.3_unit_budget`, a part of the `imputed` source, which holds the budget's values
  in each world.

The report holds a `withheld` row under `s3.3_unit_budget` for each replaced value in
each world where it is replaced. The budget's logs are `budget`, `budget_diagnostic`,
`budget_gaps` and `budget_nonresidential`. They hold the rows of every world's budget
with the column `world`, and `budget_nonresidential` names each footprint passed on
and the world.

The report adds two notices, and each count in them is its largest value in any one
world:

- Where the footprints of a block group have too little capacity for the housing
  units the census counts, or are too few for the buildings those units need, a
  notice says how many housing units in those block groups, mobile homes included,
  found no footprint and how many of the buildings found none. It gives the number of
  those block groups and, with a boundary, how many of them have footprints inside it
  and how many of the housing units without a footprint are in them. The census
  counts housing units by the number of units in their building, and the buildings
  are those the units need at the middle of each size bin. The log `budget_gaps`
  lists these housing units and buildings by block group, and it also records housing
  units lost in other block groups, which raise no notice.
- Where claims take housing units beyond the census counts of their size bins, a
  notice gives how many local records do, how many such units they take and in how
  many block groups, and `budget_gaps` counts these local records and their housing
  units under `units_beyond_census`.

### `s4` Completion

#### `s4.1_imputation`

The step fills the occupancy class, the unit count and the story count that are still
missing. The *observed donors* are the footprints that have an observed occupancy
class and hold a story count in the merged inventory that [`s3.1_story_draw`] reads,
before any story count is drawn, less two kinds of claim:

- a claim whose occupancy class the budget replaces, such as a bare `RES3`, since
  that occupancy class is not known before the budget;
- a claim whose occupancy class the cut before the budget lowers.

A drawn story count therefore makes no footprint a donor. A claim donates no unit
count, since its unit count before the budget is missing or a minimum. Nor does a
donor whose occupancy class is not a residential occupancy class, since its unit
count counts rooms, beds or nothing the compiler reads ([Features and their values]).

Every footprint that is not an observed donor is a target, holding in each possible
world its values in that world's merged inventory after [`s3.3_unit_budget`].
`ObservedDonorImputer`, with the settings of [The imputer's settings], copies each of
those three features that a target lacks from one observed donor in each world, as
the section [Donors][compilers-donors] of
[`brails/compilers/README.md`][compilers-readme] describes.

For a target whose residential status the budget decided, the imputer takes that
status from the budget: false where any world's budget passed it on, and true where
every world's budget made it a dwelling or a mobile home or took it as a claim. The
status matters only in a world whose budget passed the target on. There it is false
whatever the number of worlds, so the status ties no world's values to another's. For
the other targets, the imputer's own status round decides the status in each world,
with a first draw from the donors within the cap that gives the target a residential
status.

A target that a local record names `NONRESIDENTIAL` draws only from the donors whose
occupancy class is of the nonresidential tier, which excludes lodging (`RES4` to
`RES6`). Where none lies within the cap or in its block group, the target takes
neither an occupancy class nor a story count it lacks, and
[`s5.2_nonresidential_year`] excludes it as `missing_input`.

The imputer checks each copy for an implausible pair of occupancy class and story
count (see [Pair re-draw]). For a target with a local `BuildingType`, it also checks
the copy with the structure type check (see `s3.1_story_draw`). It gives a target
whose copy fails these checks a repair draw of up to `max_attempts` attempts, each
with a donor other than the rejected one and those already tried, and each checked
again. `max_attempts` is 5, a value not calibrated yet, unless `imputer_options` sets
another. A target whose repair finds no donor that passes keeps its first values. An
implausible pair then stays, since `s4.3` only logs a pair with an imputed member
([The action table]). A target left without a structure type is then excluded where
its structure type is drawn.

Three rules apply to the unit counts after the copies, before the midpoint below:

- A target with an observed occupancy class that is not a residential occupancy class
  keeps no imputed unit count.
- A target whose donor is a claim holds no unit count. Neither does a target whose
  residential occupancy class comes from the footprints, if the budget leaves it
  without a unit count and no donor gives it one.
- A target of a residential occupancy class whose donor has another occupancy class
  can copy a unit count outside the range of its own.

In a world where a target of a residential occupancy class holds no unit count, or
holds a unit count copied from a donor and lying outside the range of its occupancy
class, the target takes the midpoint unit count of its occupancy class, rounded to
whole units (`WHOLE_UNIT_MIDPOINTS` in `brails/utils/unit_count_rules.py`), with a
`derived` row in the report. For `RES3F`, whose band has no upper end, that count is
a fixed 100 units, a value not calibrated yet, as the section [The census table and
the occupancy classes][unit-budget-classes] of the budget's page states. The midpoint
is cut to the capacity of the footprint with its story count in that world, as
[`s2.2_nsi_join`] cuts, never below one unit. A unit count that the target copied
within the range of its occupancy class is cut to the same capacity where it exceeds
it, with a `derived` row as well. Where the unit count after the cut lies below the
least unit count of the occupancy class, the occupancy class also becomes the
occupancy class whose band contains the capacity, with its own `derived` row. An
occupancy class the target held of its own is then withheld in the record
`s4.1_withheld`.

> [!NOTE]
> For example, at the default 300 square feet per unit, a footprint of one story and
> 1,550 sq ft has a capacity of 5 units. A `RES3E` target without a unit count on
> that footprint takes the midpoint of `RES3E`, 35 units, cut to 5 units. Since the
> least unit count of `RES3E` is 20, the target takes `RES3C`, whose band contains 5
> units.

A target without a story count has no capacity: the midpoint it takes is not cut, and
neither is a unit count it copied within the range of its occupancy class.

The values are frozen as `s4.1_imputation`, a part of the `imputed` source, and the
imputer's draws are the log `imputer`. The step excludes no building.

The run then freezes the view `s4.1_view`. From the imputer's logs it freezes the
computed stage `s4.1_donors`, which [`s6.3_replacement_cost`] reads. In each world,
`s4.1_donors` names for each building:

- the donor of the story count, where the building kept the story count of
  `s3.1_story_draw` and that donor's occupancy class is of the building's tier there
  (housing, lodging or nonresidential);
- no donor, where the building kept that story count from a donor of another tier or
  of none;
- otherwise, the donor whose values `s4.1` copied to it.

#### `s4.2_residential_year`

The step runs once per possible world, on that world's realization of `s4.1_view`.
`ACSYearBuiltSampler` is fitted on that realization from tables B25034 and B25127 and
configured by the compiler's `sampler_options`. The sampler draws a construction year
for each building of a residential occupancy class that has none, from the census
tables of the building's block group and tract, as
[`brails/inferers/acs_year_built_sampler/README.md`][year-sampler] states. Its fits
are the log `year_fit`. The years are frozen, over the worlds, as
`s4.2_residential_year`, a part of the `drawn` source.

The sampler refuses a building whose unit count is missing or unusable, or whose
block group the census tables do not cover. Such a building is excluded from the
world under `s4.2_residential_year`, as `missing_input`.

#### `s4.3_pair_redraw`

The step runs once per possible world, on that world's merged inventory after `s4.2`,
excluded buildings included. In each implausible pair of occupancy class and story
count, `PairRedraw` replaces the member that came from NSI, as the section [Pair
re-draw] states. It draws new values with the imputer of `s4.1`, from donors selected
again in the world's realization of `s4.1_view`: every footprint that holds there a
story count and an occupancy class from the local inventory, NSI or the `derived`
source. Unlike the observed donors of `s4.1_imputation`, these include a footprint
whose story count `s3.1_story_draw` drew. The step gives `PairRedraw` the structure
type check (see [`s3.1_story_draw`]) as its `check`.

The step freezes three stages over the worlds:

- the record `s4.3_withheld` of the values replaced;
- the part `s4.3_pair_redraw` of the re-drawn values, in the `imputed` source;
- the part `s4.3_derived` of the story counts from the footprint height that replace
  NSI's, in the `derived` source.

Under `s4.3_pair_redraw`, the report holds a `withheld` row for each value replaced
and a `redrawn` or `derived` row for each new value. The re-draw's plan and outcomes
are the log `pair_redraw`. The step excludes no building. After it, no step changes a
story count.

### `s5` Structure

#### `s5.1_structure`

The step runs once per possible world, on that world's merged inventory after `s4.3`,
and it skips the buildings already excluded from the world. The design level and the
structure type go to the buildings that hold a construction year by then: those that
`s4.2` gave a year and those whose year comes from the local inventory. The height
class goes to every building that holds a structure type. The step runs five
operations in this order, each filing its rows under its own report stage:

1. **The design level.** `HazusEQDesignLevelInferer`, with the compiler's
   `design_level_method`, `state` and `seismic_zone`, derives a design level from the
   construction year for each building that has a year and no design level. A
   building it refuses is excluded under `s5.1_design_level`. The design level
   inferer in BRAILS refuses a building only for a missing or unreadable year, such
   as a local `YearBuilt` that is not a number, and the step files that refusal as
   `missing_input`. The step files an infeasible refusal, which that inferer does not
   give, as `missing_input` too. The composed screen files such a refusal as
   `undetermined` instead (see [The exclusion category]).
2. **The composed screen and the resolution loop.** Each building that has a year and
   no structure type passes through `ComposedScreen` and `ResolutionLoop`, as the
   sections [Composed screen] and [Resolution loop] state. The screen asks the design
   level and structure type inferers whether they can accept the building. Where the
   structure type inferer refuses it because of a building type that NSI gave, the
   loop withholds that building type and screens the building again. The report holds
   the loop's `withheld` and `restored` rows under `s5.1_resolution`. The loop files
   an exclusion under the report stage of the check that refused the building,
   `s5.1_design_level` or `s5.1_structure_type`, or under `s5.1_resolution` where the
   loop acted and the building was refused again, in the category that [The exclusion
   category] gives.
3. **The structure type.** `HazusEQStructureTypeInferer` draws a structure type for
   each building the loop admits. The compiler builds the inferer with the study
   area's state, the run's seed and the world's index. It sets
   `complete_tables=True`, so that a building also draws in the cells of its region's
   tables that the Hazus manual leaves without a distribution ([The exclusion
   category] defines a cell). It names in `trusted_building_type_assets` the
   buildings whose building type comes from the local inventory (see [Replacement
   cost and building type]). A building type the building holds, such as NSI's
   building type `W`, restricts the draw to its structure types. The inferer's
   README, [`brails/inferers/hazus_inferer_earthquake/README.md`][hazus-tables],
   states which editions of the manual its tables come from and what the draw takes
   where they give the building type no weight. A `RES3` building whose housing
   records in NSI are all mobile homes keeps the building type of its governing
   record, `MH` where NSI gives the code `H`. It therefore draws the structure type
   `MH` where the tables give `MH` weight on `RES3`, and otherwise the resolution
   loop withholds the building type.
4. **The height class.** `HazusEQHeightClassInferer` gives a height class to each
   building that holds a structure type and no height class, whether this step drew
   the structure type or the building already held it. A building whose structure
   type has no height class in Hazus gets none. The inferer refuses a building whose
   structure type is not a Hazus structure type, such as a local `W1X`, or whose
   story count is missing or not a whole number of one or more where its structure
   type needs one. Such a building is excluded under `s5.1_height_class`, as
   `missing_input`.
5. **The W1 carve-out.** The carve-out applies in the state `CARVE_OUT_STATE` under
   the design level method `CARVE_OUT_METHOD`, which are the state and the edition of
   Table C-10 of the Hazus manual. There, a building whose structure type this step
   drew as `W1` and whose design level this step derived as Pre-Code is raised to
   Moderate-Code, as that table assumes. The report holds a `derived` row under
   `s5.1_carve_out` for each such building.

A building without a construction year therefore receives only a height class in this
step, and only where it holds its own structure type. A building excluded within the
step keeps what the step gave it before the refusal, such as a design level derived
before its height class was refused. The design levels, height classes and carve-out
levels are frozen, over the worlds, as `s5.1_derived`, a part of the `derived`
source, and the structure types as `s5.1_structure`, a part of the `drawn` source.
The loop's counts per world are the log `resolution`. The run then freezes the view
`s5.1_view`.

#### `s5.2_nonresidential_year`

Steps `s5.2` and `s5.3` run together, once per possible world, on that world's
realization of `s5.1_view`. `s5.2` gives a construction year to each building that is
not excluded from the world and has no year, where the building's occupancy class is
missing or is not one of the residential occupancy classes.
`ResidentialNeighborYearSampler`, with the `k` and `cap_m` of the imputer of `s4.1`
([The imputer's settings]), copies to each such building the year of a nearby
residential building that holds one in that world, as the page [Residential neighbor
year sampler][neighbor-year-sampler] states. Its picks are the log `neighbor_year`.
The years are frozen, over the worlds, as `s5.2_nonresidential_year`, a part of the
`imputed` source.

The sampler refuses a building that has no occupancy class or no residential building
with a year to copy, and the building is excluded from the world under
`s5.2_nonresidential_year`:

- a building that has no occupancy class, as `missing_input`;
- a building that has no residential building with a year within `cap_m` or in its
  block group, as `no_plausible_value`, with the sampler's diagnosis `no_donor`.

#### `s5.3_nonresidential_structure`

In each possible world, the step runs the five operations of [`s5.1_structure`] for
the buildings that `s5.2` gave a year, on the same realization with those years
written in. It files its rows under report stages of its own, `s5.3_design_level`,
`s5.3_resolution`, `s5.3_structure_type`, `s5.3_height_class` and `s5.3_carve_out`,
so the report keeps the buildings of `s5.3` apart from those of `s5.1`. A building
that one of the operations refuses is excluded from the world under the report stage
of that operation, in the same category as in `s5.1`. The structure types are frozen
as `s5.3_nonresidential_structure`, a part of the `drawn` source, and the design
levels, height classes and carve-out levels as `s5.3_derived`, a part of the
`derived` source. The loop's counts per world are the log
`nonresidential_resolution`. The step runs inside the loop of `s5.2` over the worlds,
and the report times it in each world under its own label.

### `s6` Derived values

#### `s6.1_schema_check`

Steps `s6.1` to `s7.1` run one possible world at a time. In each world the run merges
the world's sources once. `s6.1`, `s6.4` and `s7.1` read that merged inventory, which
`s7.1` completes, and `s6.2` and `s6.3` read the world's realization of `s5.1_view`.
Before the first of these merged inventories, right after `s5.3`, the run freezes six
records of withheld values. Each removes from every later merged inventory a value
that a later step replaces, and each is named after the step whose value takes its
place:

- `s6.2_withheld_local`: a local `GrossArea`;
- `s6.2_withheld_join`: the `GrossArea` of the NSI join, one NSI record's `GrossArea`
  or the sum of several;
- `s6.2_withheld_footprint`: a `GrossArea` the footprints carry;
- `s6.3_withheld`: the join's `ReplacementCost` of each building without a local one;
- `s6.4_withheld`: NSI's `BuildingType`;
- `s6.4_withheld_footprint`: a `BuildingType` the footprints carry.

Every step before `s6.1` merged its sources before these records existed. The
structure type draw ([`s5.1_structure`]) therefore reads these values, and so does
[`s6.3_replacement_cost`] when it computes its rates, since it reads `s5.1_view`. The
unit budget reads none of them ([`s3.3_unit_budget`]). The local and NSI gross areas
stay in every merged inventory as `LocalGrossArea` and `NSIGrossArea`.

`s6.1` checks every building not yet excluded from the world against the Hazus input
schema of the damage and loss model library, `DLML_DATASET`. The schema states the
features the assessment reads and the values it accepts, such as the design levels it
accepts for each structure type. A building the schema refuses is excluded from the
world under `s6.1_schema_check`, as `fails_schema`, with the diagnosis `invalid` and
the schema's messages as the detail. The log `schema_check` has a row for each
message, with the building, the world and the location at which the schema reports
it, and the report's summary holds the dataset and the number of buildings refused in
each world. The schema reads none of `GrossArea`, `ReplacementCost` and
`BuildingType`, which the next steps give, so the check does not depend on them.

#### `s6.2_gross_area`

In each possible world after the check, the step computes the gross area of every
building of `s5.1_view`, excluded buildings included, from the world's realization of
`s5.1_view`. `footprint_gross_area` of the replacement cost imputer's module gives
the plan area of the footprint's outline times the story count in that world, or the
plan area alone where the building has no positive story count. The area therefore
differs between worlds where the story count does.

For a merged footprint with rows in the log `stacked_floors` ([`s1.2_footprints`])
and a positive story count, the area adds each floor once: the floors that every part
reaches cover the merged outline, and each floor above covers only the parts that
reach it and the parts of no known floor count. The tallest parts take the building's
story count, and the other parts keep their floor counts, capped at it, so the area
never exceeds the plan area times the story count. `gross_area` of
`brails/utils/unit_count_rules.py` computes this area. Row $`k`$ of the $`K`$ rows,
in ascending order of floor count, gives a floor count $`n_k`$ (`floors`) and the
plan area $`P_k`$ (`area_sqft`) of the parts that reach it or have no known floor
count. The first row's plan area is the merged footprint's. The story count $`s`$
caps the floor counts and replaces the floor count of the last row, so that
$`f_k=\min(n_k,s)`$ for $`k<K`$, $`f_K=s`$ and $`f_0=0`$, and the gross area is

```math
A = \sum_k P_k \, (f_k - f_{k-1})
```

> [!NOTE]
> For example, a podium of 1,000 sq ft in plan with 2 floors carries a tower of 400
> sq ft with 5 floors. The rows of `stacked_floors` are 2 floors over 1,000 sq ft and
> 5 floors over 400 sq ft. At a story count of 5, the gross area is
> $`1{,}000 \times 2 + 400 \times 3 = 3{,}200`$ sq ft, where the plan area times the
> story count would give 5,000 sq ft. At a story count of 3, the tower's floors are
> capped at 3, and the gross area is $`1{,}000 \times 2 + 400 \times 1 = 2{,}400`$ sq
> ft.

The unit budget of [`s3.3_unit_budget`] computes its capacity from an area by the
same rule, with the story counts of each world at `s3.3`. `s6.3` and `s7.1` read each
world's areas as the step gives them, and the areas of every world are frozen as the
computed stage `s6.2_gross_area` after the last world ([`s7.1_output`]). The log
`gross_area` names, for each building and world, whether its area came from the story
count (`stories`), from the floors of the parts (`parts`) or from the plan area alone
(`plan_area`). A building that `s6.1` excludes from a world keeps its row there. The
step excludes no building.

#### `s6.3_replacement_cost`

The step gives every building of `s5.1_view` its replacement cost in each possible
world, excluded buildings included. `ReplacementCostImputer` takes the `k`, `cap_m`
and distance weights of the imputer of `s4.1`, as [The imputer's settings] states. It
reads the world's realization of `s5.1_view` and the donors of `s4.1_donors`. It
computes each building's replacement cost as a rate per square foot times the gross
area that [`s6.2_gross_area`] computes for it in the world, as
[`brails/imputers/replacement_cost/README.md`][replacement-cost] states. A *rate* is
a replacement cost divided by `NSIGrossArea`, the `GrossArea` of the building's NSI
records. The replacement cost in a rate is NSI's, the join's sum of NSI's or a local
one. A building takes the first of these rates that exists:

1. its own rate;
2. the rate of the donor that `s4.1_donors` names for it in the world, as
   [`s4.1_imputation`] states;
3. where `s4.1_donors` names none, or the donor has no rate, the rate of a nearby
   building of the same occupancy class.

A local `ReplacementCost` therefore gives a rate only to a building whose NSI records
state a `GrossArea`, and a local `GrossArea` enters neither a rate nor the area a
rate multiplies. The step keeps a local `ReplacementCost` as it is. Where a local
`ReplacementCost` gives a rate, that rate also serves each building that takes its
rate from the local building.

A building not yet excluded for which the imputer gives no replacement cost is
excluded from the world under `s6.3_replacement_cost`, and a building excluded
earlier is not filed again. The table gives the category and the diagnosis of each
outcome without a value. Only the first is reached:

| The imputer gives no value | Category | Diagnosis | Reached |
|---|---|---|---|
| for want of a donor | `no_plausible_value` | `no_donor` | yes |
| for want of an occupancy class or of an area | `missing_input` | `invalid` | no: a building not yet excluded has an occupancy class, which the schema requires, and a footprint that encloses an area |
| for any other reason | `no_plausible_value` | `infeasible` | no: the imputer gives no other outcome without a value |

The imputer's log is the log `value`, and the replacement costs that are not local
ones are frozen, over the worlds, as the computed stage `s6.3_replacement_cost`
([`s7.1_output`]).

#### `s6.4_building_type`

In each possible world, the step gives every building without a local `BuildingType`,
excluded buildings included, the building type of its structure type: `W`, `S`, `C`,
`M` or `MH`. The building type follows the pairing of
`get_hazus_general_type_membership` in
`brails/inferers/hazus_inferer_earthquake/hazus_rulesets.py`, the same pairing that
the structure type draw ([`s5.1_structure`]) restricts itself with:

| Building type | Structure types |
|---|---|
| `W` | `W1`, `W2` |
| `S` | `S1`, `S2`, `S3`, `S4`, `S5` |
| `C` | `C1`, `C2`, `C3`, `PC1`, `PC2` |
| `M` | `RM1`, `RM2`, `URM` |
| `MH` | `MH` |

A building without a structure type gets no building type. NSI's building type, which
the draw read, is not written. A local building type is kept.

A building not yet excluded can have a local building type that is not the building
type of its structure type in a world, such as a local `W` beside a `C1`. The step
excludes such a building from that world under `s6.4_building_type`, as `conflict`,
with the diagnosis `infeasible`. The structure type draw keeps to a local building
type, so a local building type can contradict only a structure type that the building
held before the draw: a local structure type, or one its footprint carries. Every
earlier step has run in that world by then, so such a building has served as a donor
like any other. The building types are frozen, over the worlds, as the computed stage
`s6.4_building_type` ([`s7.1_output`]).

### `s7` Output

#### `s7.1_output`

The step writes the values of the last steps into the merged inventory of each
possible world. Every building receives `Excluded`, true where the report lists it as
excluded from the world, and the building type of [`s6.4_building_type`]. Each
building not excluded that has no local replacement cost also receives its
replacement cost of [`s6.3_replacement_cost`], with its source code in the source
string, as the section [The source string][compilers-source-string] of
[`brails/compilers/README.md`][compilers-readme] defines it. By `OUTCOME_VALUE_CODES`
of `brails/imputers/replacement_cost/replacement_cost_imputer.py`, the code is `R`
for a replacement cost from the building's own rate and `I` for one from another
building's rate. Each building not excluded, one with a local `ReplacementCost`
included, receives its area of [`s6.2_gross_area`] as `GrossArea`.

A building excluded from the world receives no computed replacement cost and no gross
area there. It keeps a local `ReplacementCost`, its `LocalGrossArea` and
`NSIGrossArea`, its local building type or that of its structure type, and every
other value its sources hold in that world. Steps `s5.1`, `s5.2` and `s5.3` gave it
nothing in a world it was excluded from before them, so a building excluded at `s4.2`
has, for example, no structure type drawn in that world.

Every building not excluded must hold each property of `DEFAULT_PROPERTIES` that
applies to it, from the list of [The inventory and its inputs]. `NumberOfUnits`
applies to the residential occupancy classes only, and `HeightClass` to the structure
types for which Hazus defines one, which are all but `W1`, `W2`, `S3`, `PC1` and
`MH`. A building that lacks one is a defect of the run. The log
`MISSING_DEFAULTS_LOG` (`missing_defaults`) lists each such building, world and
property, a notice in the report counts them, and `write` refuses to write the
GeoJSON ([A refused file]).

> [!NOTE]
> For example, a `COM1` building of structure type `W1` needs neither a unit count
> nor a height class, and a `RES3A` building of structure type `C1` needs both.

The worlds are added one by one to the compiled inventory with
`AssetInventory.add_world`, and the compiled inventory is frozen as the view
`s7.1_output`. The computed stages `s6.2_gross_area`, `s6.3_replacement_cost` and
`s6.4_building_type` are frozen at the same time, from the values `s6.2` to `s6.4`
gave in every world. No step reads them.

## Results

`compile` returns a `CompilationResult`, whose attributes the table below names. The
subsections that follow state the frozen stages, what can differ between possible
worlds and the files that `write` saves. The last two subsections are tables of the
logs and of the exclusions.

| Attribute | Content | Section |
|---|---|---|
| `inventory` | The compiled inventory over every possible world, with each building's `Excluded` true in the worlds it is excluded from. Given a boundary, the buildings inside it | [`s7.1_output`], [A boundary] |
| `report` | A `CompilationReport`: one row for each change a step made to a value, and one row for each building a step excluded from a world, as the section [The compilation report][compilers-compilation-report] of [`brails/compilers/README.md`][compilers-readme] states | [Rows][compilers-rows], [Exclusions] |
| `freeze` | Every frozen stage of the run | [Frozen stages] |
| `manifest` | The digests of the frozen stages | [Frozen stages] |
| `logs` | By name, the logs of the components and those the compiler writes itself, such as `gross_area` and `schema_check` | [The logs] |
| `seed` | The seed of the run's random draws | [The inventory and its inputs] |
| `area_inventory` | Given a boundary, every building; without one, `inventory` itself | [A boundary] |
| `boundary_assets` | Given a boundary, the ids of the footprints inside it; without one, `None` | [A boundary] |

`write` saves the inventory as GeoJSON, with the report's summary and exclusion rows
and the manifest beside it, and, with `detailed=True`, the report's action rows and
the logs too. A call that refuses the GeoJSON for a missing default property saves
all of these without it ([A refused file]). [The written file] states the rest.

### Frozen stages

The run freezes each stage once, under its name, in the order of the step sections
above, with three exceptions:

- the part `s3.1_story_draw`, which it freezes after the stages of
  [`s3.3_unit_budget`], as [`s3.1_story_draw`] states;
- the six records of withheld values named after `s6.2` to `s6.4`
  ([`s6.1_schema_check`]), which it freezes before `s6.1`;
- the computed stages of `s6.2` to `s6.4`, which it freezes with `s7.1_output`, after
  the last world of `s7.1`.

The names are the module's `STAGE_` constants. The stages fall into the four kinds
that the section [Stages and freezing][compilers-stages-and-freezing] of
[`brails/compilers/README.md`][compilers-readme] defines. A part holds the values
that one step adds to one source, and no merge takes the values of a computed stage.
The table gives the stages of each kind, and the parts by their source:

| Kind | Source | Stages |
|---|---|---|
| Part | `footprint` | `s1.2_footprints` |
| Part | `local` | `s1.2_local` |
| Part | `nsi` | `s2.2_nsi_join` |
| Part | `derived` | `s2.2_derived`, `s2.2_count_class`, `s2.2_group_class`, `s2.2_unit_cut`, `s2.3_rank_story_counts`, `s4.3_derived`, `s5.1_derived`, `s5.3_derived` |
| Part | `imputed` | `s3.2_unit_cut`, `s3.3_unit_budget`, `s3.1_story_draw`, `s4.1_imputation`, `s4.3_pair_redraw`, `s5.2_nonresidential_year` |
| Part | `drawn` | `s4.2_residential_year`, `s5.1_structure`, `s5.3_nonresidential_structure` |
| Record of withheld values | | `s2.2_withheld`, `s2.2_withheld_join`, `s2.3_withheld`, `s3.2_unit_withheld`, `s3.2_unit_withheld_join`, `s3.3_withheld`, `s3.3_withheld_join`, `s4.1_withheld`, `s4.3_withheld`, and the six frozen right after `s5.3` |
| View | | `s4.1_view`, `s5.1_view`, and `s7.1_output`, the compiled inventory |
| Computed stage | | `s4.1_donors`, the donors named from the logs of `s4.1` and `s3.1_story_draw`, which `s6.3` reads; `s6.2_gross_area`, `s6.3_replacement_cost` and `s6.4_building_type`, the gross areas, replacement costs and building types that `s6.2` to `s6.4` give, which no step reads |

Without a local inventory, the run does not freeze `s1.2_local`, `s2.2_count_class`,
`s2.2_group_class`, `s2.2_unit_cut`, `s2.2_withheld`, `s2.2_withheld_join`,
`s3.2_unit_withheld_join` or `s3.3_withheld_join`, and `freeze` holds none of them.

Every part other than the footprints, every record of withheld values and every
computed stage other than `s4.1_donors` holds each footprint's centroid as its
coordinates. The footprints, the views and `s4.1_donors` hold the footprint polygons.
The run ends with the manifest, which checks that no frozen stage changed after it
was frozen.

### Possible worlds

A run computes the possible worlds 0 to `n_worlds - 1`, numbered as the section
[Possible worlds][compilers-possible-worlds] of
[`brails/compilers/README.md`][compilers-readme] describes. The footprints, the NSI
values, the local values as the local inventory states them and the story counts of
[`s2.3_rank_story_counts`] are the same in every world. The values that the steps
from `s3.1` on draw or copy can differ between worlds:

- the story count that [`s3.1_story_draw`] draws, and the unit counts and occupancy
  classes cut to the capacity it gives;
- the occupancy class and unit count that the unit budget gives, and which of its
  targets it makes dwellings, and with that choice whether `s4.2` or `s5.2` gives the
  building its year;
- the values the imputer copies;
- the residential status of a target of the budget in a block group without B25024
  counts ([`s3.3_unit_budget`]), and with it whether `s4.2` or `s5.2` gives the
  building its year;
- the construction year, and with it the design level, the structure type and the
  height class;
- the values of a re-drawn pair;
- the gross area, the replacement cost and the building type that follow from these
  values.

A building can be excluded from some worlds and not others.

The draws are keyed by the building, the seed and the world, and a world's values do
not depend on how many worlds the run computes. A run always computes the worlds from
0 on. A single world `w` is therefore written from a run of at least `w + 1` worlds,
with `write` and its `world` argument ([The written file]).

> [!NOTE]
> For example, world 2 of a run of three worlds equals world 2 of a run of ten, and
> so do its exclusions.

### The written file

`CompilationResult.write` writes the compiled inventory as GeoJSON, one feature per
building with its asset id and its footprint, and saves beside it the files that [The
files of a write] lists. Each building holds the properties of `DEFAULT_PROPERTIES`
that apply to it: [The inventory and its inputs] lists them, and [`s7.1_output`]
states which apply. A building's `ReplacementCost` divided by its `GrossArea` is the
rate per square foot that [`s6.3_replacement_cost`] gave it, except for a building
that keeps a local `ReplacementCost`, whose rate the step computes from
`NSIGrossArea`.

The arguments of `write` decide which possible worlds, buildings and properties it
writes:

- **`world`.** Without it, `write` writes every world the run computed, and a
  property whose value differs between worlds is written as a list of values, one per
  world in world order. Given `world`, it writes that one world alone. A one-world
  file leaves out a property whose value is `None` in that world, so its buildings
  and properties are the same whatever number of worlds the run computed.
- **`keep_partly_excluded`.** A building excluded from every written world is not
  written. A building excluded from some of them is written only with
  `keep_partly_excluded`, which also writes `Excluded`. Such a building may lack its
  default properties in the worlds it is excluded from.
- **`integer_ids`.** The file takes the form the R2D tools read: the features are
  numbered within each value of `type`, which each footprint must carry, and each
  building holds its asset id as `unique_id`.
- **`extra_properties`.** It adds other features of the compiled inventory, or, with
  `ALL_PROPERTIES`, every one of them except `Excluded`, which only
  `keep_partly_excluded` writes. Among them are the footprint's own features and its
  provenance, such as `footprint_provider` and `height`; the values the NSI join
  adds, such as `NSIOccupancyClass`, `NSIRecords`, `NSIReach` and `NSIGrossArea`;
  `StoriesFromHeight`; and `LocalGrossArea`. An extra property changes no value of a
  default one.
- **`keep_outside`.** After a compilation with a boundary, the GeoJSON and the report
  rows that a call saves cover only the buildings inside the boundary, and the
  summary counts the actions, exclusions and schema refusals of those buildings, as
  [A boundary] states. Its notices and timings stay those of the whole run. With
  `keep_outside=True`, the GeoJSON, the summary and the report rows cover every
  building and every row. The logs that `detailed=True` saves cover every building
  either way, since several of them are keyed by block group. A call refuses a file
  only for a missing default property of the buildings inside, unless `keep_outside`
  is given ([A refused file]). Without a boundary, `keep_outside` changes nothing.

#### The files of a write

`write` names each file it saves beside the GeoJSON after the stem of the GeoJSON's
path, its file name without the extension: given `out/berkeley.geojson`, it saves the
summary as `out/berkeley_report_summary.json`. A call whose `world` or
`extra_properties` is refused writes nothing. Otherwise a call writes the files
below, and [The written file] states what a boundary changes in them:

- **The path given (`<stem>.geojson` in the example).** The buildings, as [The
  written file] states. Every call writes it, unless it refuses the file ([A refused
  file]). It is written under a temporary name that then replaces the file.

- **`<stem>_report_summary.json`.** The report's summary, whose keys the section [The
  summary][compilers-summary] of [`brails/compilers/README.md`][compilers-readme]
  lists. Its counts of actions and exclusions are those of the written possible
  worlds, and its notices, timings and schema check those of every world the run
  computed. Every call writes it.

- **`<stem>_report_exclusions.parquet`.** The report's exclusion rows of the written
  worlds: each excluded building with its reason in each written world, whether or
  not the GeoJSON includes the building. Every call writes it.

- **`<stem>_manifest.json`.** The manifest: the digest of each frozen stage, in the
  order the stages were frozen. Every call writes it last. A call that finds a frozen
  stage changed after it was frozen raises `RuntimeError` in place of the manifest,
  once the other files are written.

- **`<stem>_report.parquet`.** The report's action rows of the written worlds, as the
  section [Rows][compilers-rows] of [`brails/compilers/README.md`][compilers-readme]
  states. A call writes it with `detailed=True`, and a refused call writes it in any
  case.

- **`<stem>_<name>.parquet`.** The log `<name>` of the result's `logs`, one file for
  each log the result holds, such as `<stem>_gross_area.parquet`,
  `<stem>_local_records.parquet` of a local inventory and
  `<stem>_local_overlaps.parquet` of one read by polygon ([`s1.1_local_join`]). A log
  with a `world` column keeps the rows of the written worlds and its rows without a
  world, which apply to every world, and a log without one is written whole. A call
  writes the logs with `detailed=True`, and a refused call writes them in any case.
  The result holds every log in memory either way.

#### The files a call removes

Before it writes anything, a call removes the files of action rows and of logs at the
stem that it will not write, whoever wrote them:

- Every call removes `<stem>_<name>.parquet` for each name of `LOG_NAMES` (every log
  a run can hold) that its result does not hold.
- A call without `detailed` that is not refused ([A refused file]) also removes
  `<stem>_report.parquet` and the files of every other name of `LOG_NAMES`.

No file of action rows or of a log then remains at the stem besides those of that
call. A call removes no other file, and it replaces the GeoJSON, the summary, the
exclusion rows and the manifest as it writes them.

A file that cannot be removed stops the call with `OSError` before the call writes
anything, and the files removed before that file stay removed. A call that fails
after the removal leaves the files it has written so far beside those an earlier call
wrote, less the removed files.

#### A refused file

`write` refuses the GeoJSON when the log `MISSING_DEFAULTS_LOG` names a default
property that a compiled building lacks in a possible world the call writes
([`s7.1_output`]). After a compilation with a boundary, only the buildings inside it
count, unless `keep_outside` is given. A refused call writes the summary, the
exclusion rows, the action rows, every log the result holds and the manifest,
whatever `detailed` says, since the action rows and the logs show how a building came
to lack the property. It then raises `RuntimeError`, whose message counts the missing
values by property and names up to ten of them, and it writes no GeoJSON. A GeoJSON
that an earlier call wrote at the path stays there.

### The logs

The table lists every log of `LOG_NAMES`, in that order, with the section that states
it and the runs whose result holds it. `write` saves each log the result holds with
`detailed=True`, and a refused call saves each one in any case ([The files of a
write]).

| Log | Section | Held |
|---|---|---|
| `local_records` | [`s1.1_local_join`] | with a local inventory, in either reading |
| `local_overlaps` | [`s1.1_local_join`] | with a local inventory read by polygon |
| `stacked_parts` | [`s1.2_footprints`] | with `merge_stacked` |
| `stacked_asset_ids` | [`s1.2_footprints`] | with `merge_stacked` |
| `stacked_floors` | [`s1.2_footprints`] | with `merge_stacked`; rows only for a merged footprint whose parts give two or more floor counts |
| `stacked_local_fold` | [The records of a merged footprint] | with a local inventory and `merge_stacked` |
| `footprint_ties` | [`s1.2_footprints`] | every run |
| `story_count_corrections` | [`s1.2_footprints`] | every run |
| `join_links`, `join_unlinked`, `join_branch_counts` | [`s2.2_nsi_join`] | every run |
| `join_masked` | [`s2.2_nsi_join`] | with any local inventory |
| `unit_cut` | [`s2.2_nsi_join`] (rows of `s2.2`, `s3.2` and the claims of `s3.3`) | every run |
| `stories` | [`s2.1_infer_story_counts`] | every run |
| `story_draw` | [`s3.1_story_draw`] | every run |
| `local_heights` | [`s2.3_rank_story_counts`] | with any local inventory |
| `budget`, `budget_diagnostic`, `budget_gaps`, `budget_nonresidential` | [`s3.3_unit_budget`] | every run |
| `imputer` | [`s4.1_imputation`] | every run |
| `year_fit` | [`s4.2_residential_year`] | every run |
| `pair_redraw` | [`s4.3_pair_redraw`] | every run |
| `resolution` | [`s5.1_structure`] | every run |
| `neighbor_year` | [`s5.2_nonresidential_year`] | every run |
| `nonresidential_resolution` | [`s5.3_nonresidential_structure`] | every run |
| `schema_check` | [`s6.1_schema_check`] | every run |
| `gross_area` | [`s6.2_gross_area`] | every run |
| `value` | [`s6.3_replacement_cost`] | every run |
| `MISSING_DEFAULTS_LOG` (`missing_defaults`) | [`s7.1_output`] | every run |

### Exclusions

For each report stage under which a step excludes a building from a possible world,
the table names the step's section and the categories it files there, with the
diagnosis where the section names one. The section [Exclusion
categories][compilers-exclusion-categories] of
[`brails/compilers/README.md`][compilers-readme] defines the categories, and [The run
in outline] states from which step on a building can be excluded and which steps skip
an excluded one.

| Report stage | Section | Category |
|---|---|---|
| `s4.2_residential_year` | [`s4.2_residential_year`] | `missing_input` |
| `s5.1_design_level` | [`s5.1_structure`] | the design level operation: `missing_input`; the composed screen's design level check: the category that [The exclusion category] gives |
| `s5.1_structure_type` | [`s5.1_structure`] | the category that [The exclusion category] gives; a local `BuildingType`: `missing_input` or `conflict`, as [Limits] states |
| `s5.1_resolution` | [`s5.1_structure`], [Resolution loop] | refused again after the loop withheld NSI's building type, as `conflict` where the first refusal was infeasible; with the structure type inferer in BRAILS this path is not reached ([Scope][loop-scope]) |
| `s5.1_height_class` | [`s5.1_structure`] | `missing_input` |
| `s5.2_nonresidential_year` | [`s5.2_nonresidential_year`] | `missing_input`; `no_plausible_value`, diagnosis `no_donor` |
| `s5.3_design_level`, `s5.3_resolution`, `s5.3_structure_type`, `s5.3_height_class` | [`s5.3_nonresidential_structure`] | as the `s5.1` stage of the same operation |
| `s6.1_schema_check` | [`s6.1_schema_check`] | `fails_schema`, diagnosis `invalid` |
| `s6.3_replacement_cost` | [`s6.3_replacement_cost`] | `no_plausible_value`, diagnosis `no_donor`; the other two outcomes that the section names are not reached |
| `s6.4_building_type` | [`s6.4_building_type`] | `conflict`, diagnosis `infeasible` |

## Scope

The compiler draws structure types from the completed tables of the study area's
Hazus region, as the section [The completed tables][hazus-completed-tables] of
[`brails/inferers/hazus_inferer_earthquake/README.md`][hazus-tables] describes them.
It accepts every state, the District of Columbia, Puerto Rico and the U.S. Virgin
Islands. No compilation completes in Puerto Rico or the U.S. Virgin Islands: the NSI
service that BRAILS reads returns no points there, and the American Community Survey
does not cover the U.S. Virgin Islands. In Puerto Rico a compilation stops at
[`s2.2_nsi_join`], which refuses inputs without an NSI point. In the U.S. Virgin
Islands it stops earlier, when `CompilerInputs.from_place` or `compile` reads the ACS
tables before the join ([The census tables]). American Samoa, Guam and the Northern
Mariana Islands are refused: the Hazus tables give them a `RES1` row from 1970 on
only, and the compiler needs one in every era.

The compiler is benchmarked against the local inventories of the San Francisco Bay
Area, California, and of Clatsop County, Oregon. Everywhere else, the rest of the
West Coast region included, it is not benchmarked.

A building type that NSI gives is withheld where neither the building's row nor a
within-type split gives it weight at the building's design level ([Resolution loop];
the rows and the within-type splits are those of
[`brails/inferers/hazus_inferer_earthquake/README.md`][hazus-tables]). The building
then draws its structure type as a building without a building type does, from the
row of its cell, the combination of occupancy class, story band and, in the West
Coast tables, era ([The exclusion category]). A local building type without that
weight excludes the building ([Limits]). The two cases a user meets most are a steel
single-family home, in every region, and a masonry single-family home at a design
level above Low-Code outside the West Coast, where the `RES1` type list names `W1`,
`C2` and `URM` alone ([Building types without weight on RES1][hazus-res1-weight]). On
the West Coast a steel single-family home from a local inventory draws a steel
structure type from a fallback instead ([Replacement cost and building type]).

The compiler has these other limits, each stated in the section named:

- The compiler checks the buildings against one input schema, `DLML_DATASET`
  ([`s6.1_schema_check`]).
- The W1 carve-out of [`s5.1_structure`] applies only in `CARVE_OUT_STATE` under
  `CARVE_OUT_METHOD`, that is, in California under the design level method `'5.1'`.
- `merge_stacked` merges Overture footprints only. [`s1.2_footprints`] states which
  local polygons and remainders of cut outlines it passes through.
- A local inventory holds one possible world ([Local inputs]).
- The implausible pairs of occupancy class and story count are one list for all three
  regions (the section [Scope][pair-redraw-scope] of [Pair re-draw]).
- In a block group with census counts of housing units (table B25024), small
  footprints without a dwelling, many of them garages and sheds, stay in the compiled
  inventory and take the occupancy class of a lodging or nonresidential donor, that
  donor's story count where they had none before `s3.1_story_draw`, and that donor's
  replacement cost per square foot ([`s3.3_unit_budget`], [`s6.3_replacement_cost`]).
- A compilation can hold fewer housing units than the census counts in a block group
  ([Housing units placed and the census count]).

### Housing units placed and the census count

A compilation gives a story count to every footprint it can before the unit budget
runs ([`s3.1_story_draw`]). Each building then has space for one housing unit per
`min_unit_area_sqft` square feet of gross area, 300 square feet by default, with the
gross area computed from the plan area and the story count. That number of housing
units is the building's capacity, which [`s2.2_nsi_join`] defines. A unit count above
the capacity is cut, and the occupancy class follows the units that remain, whether
NSI or a local inventory states the unit count (`s2.2_nsi_join`, [`s3.2_unit_cut`]
where the story count is drawn, and [`s3.3_unit_budget`] for a claim) or a building
copies it in [`s4.1_imputation`]. No unit count is cut on a building without a story
count, and neither is a local count of rooms or beds or a local unit count of a use
other than housing ([Features and their values]). The section [The
defaults][unit-budget-defaults] of the budget's page states the benchmark and the
basis of the default of 300 square feet.

On a footprint whose local record is a mobile home (`RES2`), a unit count the record
states is one, which no cut lowers, since a cut never goes below one unit. A larger
unit count that NSI's points give the footprint lies outside the range of `RES2`, so
the NSI join does not write it ([Occupancy class and unit count]), and no step cuts
it. A walking NSI point of two units or more, other than a `RES2`, joins only a
footprint with room for all its units, and it stays unlinked where no footprint
within the distance cap both accepts it and has room for its units (`s2.2_nsi_join`).

The housing units that a cut removes, and the units of a point left unlinked, return
to the census counts that the unit budget places (`s3.3_unit_budget`). The budget
places them only as far as the census count of their size bin in the block group
goes, and on each building only up to its capacity, or up to the greatest unit count
of the size bin where that is smaller, though never below a claim's least unit count.
Housing units of the census count that the claims and dwellings of their size bin
cannot take within these limits are left unplaced, and the report counts them by
block group under `over_capacity` of `unit_maximum` (the section [The
summary][compilers-summary] of [`brails/compilers/README.md`][compilers-readme]). A
compilation can therefore hold fewer housing units than the census counts in a block
group. Housing units also go unplaced where a block group has too few footprints for
the buildings its units need. The notice and the log `budget_gaps` of
`s3.3_unit_budget` count the units lost in either way.

The census counts that the budget places are estimates from a sample of the American
Community Survey. In each block group the budget places at most the housing units by
which the estimate exceeds the units of the buildings with an observed occupancy
class, and none where the estimate falls short. An estimate that runs high therefore
adds units to place, and one that runs low removes none. Because this rule keeps the
units of a high estimate and drops the shortfall of a low one, the units left
unplaced gather where the estimate runs high.

> [!NOTE]
> The shortfall, the housing units left unplaced, was measured on the 2,166 block
> groups wholly inside eleven cities of the San Francisco Bay Area. Over all of them,
> the estimate of all housing units lies 0.9 percent above the 2020 census count.
> Where this was measured, the estimate in the block groups where housing units were
> left unplaced exceeded the 2020 count by 11.5 percent. These are 598 of the 2,166
> block groups, and in the others the estimate lies 3.7 percent below the 2020 count.
> The 11.5 percent covers only the block groups where units were left unplaced, so it
> selects those where the estimate runs high. The difference from the 2020 count also
> holds some growth since 2020. In 489 of the 598, the 2020 count also exceeds the
> housing units the inventory counts, so the estimate is not the whole cause. In the
> 598 block groups NSI also placed housing units in buildings that the local data
> recorded as hotels, as owned by a government or as commercial. The budget neither
> counts nor places housing units on such buildings, so the census units housed there
> were left unplaced too. The measurement ran on an earlier build of the compiler,
> before the story draw, the cut in the NSI join and the cut of local unit counts
> took the form this section states. The local inventory files of the measurement
> were built before the Bay Area testbed read San Francisco's residential hotels and
> some public-agency housing as dwellings. The 11.5 percent and the finding on
> hotels, government-owned and commercial buildings describe that build and those
> files.

## Pair re-draw

`PairRedraw` reads a merged inventory and finds the assets whose occupancy class and
story count form an implausible pair, such as a ten-story agricultural building. For
each, it decides from the sources of the two values which one gives way, and it
replaces or re-draws that value. The re-draw takes an inventory of one possible
world, and [`s4.3_pair_redraw`] runs it in each world. The names of its actions and
the columns of its plan and log are constants in `pair_redraw.py` beside this page.
The subsections state which pairs are implausible, which value gives way, and how the
re-draw runs.

### Pairs and their sources

The re-draw reads the occupancy class from `OccupancyClass` and the story count from
`NumberOfStories`, the default feature names. It reads the story count with
`get_hazus_story_count`, as the structure type inferer reads it, so a story count
stored as `'10'` reads as 10. An asset whose occupancy class is not a string, or
whose story count that function refuses, forms no pair. The re-draw leaves such an
asset unchanged, and the structure type inferer refuses it.

Each story count falls in one of the three story bands of the Hazus Appendix A
tables, which `get_hazus_sampling_height_bands` returns and the plan's `band` column
prints. An occupancy class and a story count form an implausible pair when
`is_implausible` finds the occupancy class and the story count's band in
`IMPLAUSIBLE_PAIRS`. The table gives each band and the occupancy classes the list
names in it:

| Story band | Story counts | Implausible occupancy classes |
|---|---|---|
| `low_rise` | 1 to 3 | No occupancy class |
| `mid_rise` | 4 to 7 | `RES2` and `AGR1` |
| `high_rise` | 8 or more | `RES2` and `AGR1`, and `IND1` to `IND4`, `IND6`, `EDU1`, `GOV2` and `REL1` |

`get_hazus_story_count` and `get_hazus_sampling_height_bands` are in
`hazus_rulesets.py`, and `is_implausible` and `IMPLAUSIBLE_PAIRS` in
`hazus_table_completion.py`, both in `brails/inferers/hazus_inferer_earthquake/`.

The story count the footprint height gives, the *height count*, comes from
`StoriesFromHeightInferer.stories_of`
([`brails/inferers/stories_from_height_inferer/README.md`][stories-from-height]). An
NSI story count is *corroborated* when the height count falls in the same story band.
The asset has no height count wherever `StoriesFromHeightInferer.check` would not
return `OK`. Among other cases, it has none:

- where the height is missing, is not a positive finite number, or is one value per
  world;
- where the inferer's table of meters per story has no scale for the footprint
  provider or the height's source;
- where the story count exceeds the most stories the inferer trusts from that source.

The re-draw reads the codes of the occupancy class and the story count from the
asset's source string (the section [The source string][compilers-source-string] of
[`brails/compilers/README.md`][compilers-readme]). It never changes a value from a
local or footprint source, the sources of `FIXED_SOURCES`. A pair with a local or
footprint occupancy class is only logged, whatever the source of its story count. A
derived story count is the one `StoriesFromHeightInferer` gives from the footprint
height or the local height, so it is kept like a local one. An imputed value is left
to the validation that `ObservedDonorImputer.impute_stage`, when given `validate`,
runs on the values it copies. That validation can re-draw a rejected target of the
imputer, so a pair with an imputed member is only logged. That leaves the pairs with
an NSI occupancy class. Of these, an NSI story count gives way where the height count
falls in another story band, and the occupancy class is then re-drawn only if the
pair stays implausible at that story count. Where the height gives no story count,
the occupancy class and the NSI story count are re-drawn together. In every other
case the occupancy class gives way.

### The action table

Each row names the sources of the occupancy class and the story count and the action
the plan records for them, as its `action` column prints it. In the last row the
occupancy class may come from NSI, a local or footprint source, or imputation.

| Occupancy class | Story count | Action |
|----|----|----|
| NSI | local, footprint or derived | `redraw_occupancy` |
| NSI | NSI, corroborated | `redraw_occupancy` |
| NSI | NSI, not corroborated, with a height count that makes the pair plausible | `replace_stories` |
| NSI | NSI, not corroborated, with a height count that leaves the pair implausible | `replace_stories_redraw_occupancy` |
| NSI | NSI, with no height count | `redraw_pair` |
| local | local, footprint, NSI or derived | `log_local` |
| footprint | local, footprint, NSI or derived | `log_local` |
| imputed | local, footprint, NSI or derived | `log_imputed` |
| any | imputed | `log_imputed` |

`redraw_occupancy` re-draws the occupancy class against the story count the asset
keeps. `redraw_pair` re-draws the occupancy class and the story count together, from
one donor. `replace_stories` puts the height count in place of the NSI story count
and draws nothing, and `replace_stories_redraw_occupancy` does the same and then
re-draws the occupancy class against the height count. `log_local` and `log_imputed`
change nothing.

> [!NOTE]
> For example, take an asset of the occupancy class `RES2` with a story count of 5,
> both from NSI. Five stories lie in `mid_rise`, where `RES2` is implausible. Where
> the footprint height gives 6 stories, also `mid_rise`, the NSI story count is
> corroborated, and the action is `redraw_occupancy`. Where it gives 2 stories, at
> which `RES2` is plausible, the action is `replace_stories`. Where it gives 9
> stories, `RES2` stays implausible in `high_rise`, and the action is
> `replace_stories_redraw_occupancy`. Where the height gives no story count, the
> action is `redraw_pair`. Had the local inventory given the `RES2`, the action would
> be `log_local` whatever the height gives.

Any other combination of codes on an implausible pair raises `ValueError`: an
occupancy class that is derived, drawn or held by no source (`R`, `D` or `-`), or a
story count that is drawn or held by no source (`D` or `-`).

### The procedure

The re-draw runs in two passes:

1. `plan` lists the assets with an implausible pair and the action the table above
   gives each.
2. `redraw` carries the actions out: it puts the height count in place of an NSI
   story count, or draws new values for the asset from one of the donors it is given
   (the section [Donors][compilers-donors] of
   [`brails/compilers/README.md`][compilers-readme]). `redraw` returns the new
   values, the values they replace and a log, and leaves the inventory unchanged.

`plan` reads the inventory and changes nothing. It refuses an inventory of more than
one possible world, and it visits the assets in ascending order of the asset id as a
string. Every asset must carry a source string with one code for each source feature,
whether or not its pair is implausible. For each asset with an implausible pair, the
plan records one row of `PLAN_COLUMNS`: the occupancy class and the story count as
read, the story count's band, the two source codes, the height count, whether the
height count corroborates the story count, and the action.

`redraw` runs the plan and takes its rows in order. Where the action replaces the
story count, the height count goes into the result's `derived` values and the NSI
story count is withheld. Where the action re-draws, the re-draw calls
`ObservedDonorImputer.draw` once for the asset, and `draw` copies the re-drawn values
from one donor. The imputer's `pool` builds the donor pool from the donors given to
`PairRedraw` and from the inventory, once for each call of `redraw` and only if some
asset is re-drawn. The draw runs in the world given to `PairRedraw`, from iteration
0, under purpose labels prefixed with `PURPOSE_PAIR_REDRAW`, so that its random
numbers differ from those of the imputation step. The draw is given the asset's
residential status, and it must leave the asset's local and footprint features
unchanged. Once its attempts are spent, or no untried candidate is left, it scans the
nearest donors.

An asset is residential when its occupancy class is one of the residential occupancy
classes that [The inventory and its inputs] names. A candidate donor passes when all
of the following are true:

- Its values hold every re-drawn feature.
- Its occupancy class is a string with the same residential status as the asset.
- Its occupancy class and the story count form a plausible pair. The story count is
  the donor's own where the story count is re-drawn, and the donor fails if
  `get_hazus_story_count` refuses it. Otherwise the story count is the one the asset
  keeps: its own, or the height count that replaces it.
- For a residential asset, the donor's occupancy class agrees with the asset's unit
  count (`NumberOfUnits` by default) under the count rule that the NSI join applies,
  `point_class` in `brails/utils/unit_count_rules.py`. Under that rule a `RES1` or a
  `RES3A` to `RES3F` occupancy class must be the occupancy class whose band contains
  the unit count, and a missing or non-positive unit count agrees with every
  occupancy class.
- Given `check`, the candidate passes it. `check` is called with the asset id and the
  asset's features, into which the candidate's occupancy class and the story count of
  the third condition are put. The compiler's [`s4.3_pair_redraw`] gives the
  structure type check of [`s3.1_story_draw`] as `check`.

The height count that replaces an NSI story count is taken without a draw, so `check`
cannot refuse it. Under `replace_stories_redraw_occupancy`, `check` reads the height
count with each candidate's occupancy class.

A draw that finds a donor gives the asset new values for the re-drawn features, and
the values they replace are withheld, each with the label of its source. A draw that
finds none adds no new value, and a story count already replaced stays replaced. If a
donor's values lack a re-drawn feature, a case that the test above rules out,
`RuntimeError` is raised.

Every planned asset takes one row of `LOG_COLUMNS` in the log: its plan row, which
names the occupancy class it had, then the world and the draw's outcome, attempts,
iteration and donor. An asset that takes no draw is logged with the outcome
`OUTCOME_LOGGED`, no attempts, no iteration and no donor. The re-draw leaves the
inventory unchanged, and the caller writes the result into the sources as the
`PairRedrawResult` docstring states. When the sources are merged again, a re-drawn
value carries the imputed code and a height count carries the derived code.

### Scope

The implausible pairs are one list, which applies in all three regions.
`IMPLAUSIBLE_PAIRS` is a module constant, so another list is a change to the code,
not an argument. A pair the re-draw only logs stays implausible. The structure type
inferer still draws a structure type for such an asset under `complete_tables=True`:
from the printed row where the tables print one, as they do for `AGR1` above low-rise
in the Mid-West and the East Coast and for `AGR1` at mid-rise before 1950 on the West
Coast, and otherwise from the filled cells that the section [The completed
tables][hazus-completed-tables] of
`brails/inferers/hazus_inferer_earthquake/README.md` describes.

A re-drawn asset keeps its other features, so a `RES2` asset re-drawn to another
occupancy class keeps the year drawn for it as `RES2`.

A `PairRedraw` works on one world: the inventory it reads holds one possible world,
the donors it is given are that world's, and its draws run in the world it is given.
Each world of a study takes its own `PairRedraw`. The plan and the result do not
depend on the order of the inventory's assets.

## Composed screen

`ComposedScreen` asks the Hazus earthquake inference chain whether the chain can
accept an asset before a structure type is drawn for it. [`s5.1_structure`] and
[`s5.3_nonresidential_structure`] run it through the resolution loop ([Resolution
loop]). The chain runs two checks. In the design level check, the design level
inferer reads `YearBuilt` and writes `DesignLevel`. In the screen's structure type
check, the structure type inferer reads both features, with the occupancy class, the
story count and the building type. The report stages of the two checks are
`STAGE_DESIGN_LEVEL` and `STAGE_STRUCTURE_TYPE`, constants in `resolution_loop.py`
beside this page. The screen reads an inventory of one possible world, such as the
realization that `get_world_realization` returns, and `screen_inventory` raises
`ValueError` for an inventory of any other number of worlds.

### The procedure

The screen runs the two checks in the order the chain runs them and returns a verdict
for each asset: a pass, or the refusal of the first check that refused it, with the
features whose change would let that check produce a value.

After checking that the inventory holds one world, `screen_inventory` passes it to
the design level inferer's `check`. An asset the design level inferer refuses keeps
that refusal and is not screened further. Each other asset is copied into a new
inventory under its own id. Every copy is placed at `SCREEN_COORDINATES`, since
neither inferer reads a location. Where a copy holds a construction year and no
design level, the design level inferer's `draw` writes on the copy the level that the
year implies. The structure type inferer's `check` then runs over the copies, and an
asset it refuses receives that refusal. The screen writes on the copies only, so the
inventory it is given does not change. Each inferer's `check` runs once per call.
`screen` runs the same procedure on an inventory that contains the one asset under
the id `SCREEN_ASSET_ID`.

A refusal names each feature whose change alone would let its check produce a value.
These features are the `resolvable_by` of the inferer's diagnosis, and the screen
returns them as the verdict's `candidates`, in the order the inferer named them.
Neither inferer of the chain names the design level. If one did, the screen would
return the construction year in its place, since the level is derived from the year.
It would list the year once even where the inferer also named it.

### The exclusion category

A refused asset that the caller excludes is filed under one of the categories in
`EXCLUSION_CATEGORIES` of `hazus_eq_inventory_compiler.py`, which the section
[Exclusion categories][compilers-exclusion-categories] of
[`brails/compilers/README.md`][compilers-readme] defines. The category follows from
the refusal's diagnosis, the check that refused the asset and what the caller did.
The first row of this table that fits a refusal gives its category:

| Diagnosis | Check | Condition | Category |
|---|---|---|---|
| `unsupported`, which an inferer gives for a feature holding a list of values | Either | Every refusal | `unsupported` |
| `invalid` | Either | Every refusal | `missing_input` |
| `infeasible` | Either | The caller acted on a feature the refusal named, and the asset was refused again | `conflict` |
| `infeasible` | The screen's structure type check | The cell has neither a printed nor a filled distribution | `no_plausible_value` |
| `infeasible` | The screen's structure type check | The cell has a printed or a filled distribution | `conflict` |
| `infeasible` | The design level check | Every other refusal | `undetermined` |

The resolution loop below is such a caller, one that acts on a feature the refusal
named, but with the structure type inferer in BRAILS it never reaches the third row
([Scope][loop-scope]). An asset's *cell* is the combination of occupancy class, story
band and, in the West Coast tables, era that selects a distribution of structure
types. The Hazus manual prints that distribution for some cells, and BRAILS's
completed tables fill others. The structure type inferer's `cell_fill` and
`cell_is_unpublished` report which applies. Any other infeasible refusal at the
screen's structure type check is `conflict` where the cell has a distribution, since
the asset's own features then rule out every structure type in it.

The design level operation of [`s5.1_structure`], which runs the same inferer outside
the screen, files an infeasible refusal as `missing_input` instead of `undetermined`.
The design level inferer in BRAILS never refuses an asset as infeasible, as
`s5.1_structure` states.

## Resolution loop

`ResolutionLoop` decides, for each asset of one world's merged inventory, whether the
asset goes on to the structure type draw or is excluded from that world. The loop has
one action by which it can admit a refused asset: it withholds the building type,
`BuildingType`, where NSI holds it. The source it acts on and the report stage it
records under are `WITHHELD_SOURCE` and `STAGE_RESOLUTION`, constants in
`resolution_loop.py`. The loop reads the realization of one world, as the composed
screen does, and `resolve` raises `ValueError` for an inventory of any other number
of worlds. The loop records its actions and exclusions under the world of the
screen's structure type inferer. A caller with several worlds therefore builds a
screen and a loop for each world, as the compiler does. With its `report_stages`
argument, the loop files the rows of each of its report stages under another report
stage. The compiler uses this argument to file the rows of `s5.3` under that step's
own report stages ([`s5.3_nonresidential_structure`]).

### The procedure

The loop screens the inventory once and admits every asset the screen passes. Where a
refusal other than an unsupported one names `BuildingType` among its candidates, and
NSI gave the asset that type, the loop withholds the type, screens the asset again
and admits it if it then passes. Every other refused asset, and one still refused
without its type, is excluded from the world, and the report records each withholding
and each exclusion.

`resolve` first checks that the inventory holds one world and that
`building_type_sources` gives a source for each asset that holds a building type and
for no other. It then screens the inventory once, through `screen_inventory`. An
asset the screen passes is admitted as it is, and an asset refused as unsupported is
excluded without action. Where another refusal names `BuildingType` among its
candidates and `WITHHELD_SOURCE` holds the type, the report records the type with the
action `withheld`, and the asset is screened again without it. An asset that then
passes is admitted without the type. A type held by any other source is never
withheld, nor is one the refusal does not name.

A refused asset the loop did not act on is excluded under the report stage of the
check that refused it, in the category that [The exclusion category] gives. An asset
still refused once its building type is withheld is the case that [Scope][loop-scope]
below describes. The report records its building type again, with the action
`restored`. The asset's exclusion is recorded at `STAGE_RESOLUTION`, with a detail
that contains both refusals, and its category is `conflict` where the first refusal
was infeasible. Every exclusion records the world and the diagnosis and candidates of
the first refusal. Every `withheld` and `restored` row of the report holds the world
and the source.

### Scope

The structure type inferer in BRAILS names `BuildingType` exactly when the asset
passes without it. With that inferer, withholding the type therefore always admits
the asset, and the `restored` path is not reached. The path serves a structure type
inferer for which the building type is a required input, and BRAILS has no such
inferer. When the structure type inferer in BRAILS is given a building type other
than `W`, `S`, `C`, `M` or `MH`, it refuses the asset as invalid and names no
feature. The type is then not withheld, and the asset is filed as `missing_input`.

## References

M. Lochhead, Á. Zsarnóczay and G. G. Deierlein, "Exposure matters: A synthesis
framework for high-resolution building inventory development", *International Journal
of Disaster Risk Reduction* 139 (2026) 106148,
[https://doi.org/10.1016/j.ijdrr.2026.106148].

[Inputs]: #inputs
[The inventory and its inputs]: #the-inventory-and-its-inputs
[The imputer's settings]: #the-imputers-settings
[The census tables]: #the-census-tables
[The mobile-home parks]: #the-mobile-home-parks
[Block groups]: #block-groups
[A boundary]: #a-boundary
[Local inputs]: #local-inputs
[Records by id and by polygon]: #records-by-id-and-by-polygon
[Features and their values]: #features-and-their-values
[The checks]: #the-checks
[Precedence and its exceptions]: #precedence-and-its-exceptions
[Occupancy class and unit count]: #occupancy-class-and-unit-count
[The records of a merged footprint]: #the-records-of-a-merged-footprint
[Replacement cost and building type]: #replacement-cost-and-building-type
[Limits]: #limits
[A compilation from a place]: #a-compilation-from-a-place
[Method]: #method
[The run in outline]: #the-run-in-outline
[`s1` Footprints]: #s1-footprints
[`s1.1_local_join`]: #s11_local_join
[`s1.2_footprints`]: #s12_footprints
[`s2` Observed values]: #s2-observed-values
[`s2.1_infer_story_counts`]: #s21_infer_story_counts
[`s2.2_nsi_join`]: #s22_nsi_join
[`s2.3_rank_story_counts`]: #s23_rank_story_counts
[`s3` Housing units]: #s3-housing-units
[`s3.1_story_draw`]: #s31_story_draw
[`s3.2_unit_cut`]: #s32_unit_cut
[`s3.3_unit_budget`]: #s33_unit_budget
[`s4` Completion]: #s4-completion
[`s4.1_imputation`]: #s41_imputation
[`s4.2_residential_year`]: #s42_residential_year
[`s4.3_pair_redraw`]: #s43_pair_redraw
[`s5` Structure]: #s5-structure
[`s5.1_structure`]: #s51_structure
[`s5.2_nonresidential_year`]: #s52_nonresidential_year
[`s5.3_nonresidential_structure`]: #s53_nonresidential_structure
[`s6` Derived values]: #s6-derived-values
[`s6.1_schema_check`]: #s61_schema_check
[`s6.2_gross_area`]: #s62_gross_area
[`s6.3_replacement_cost`]: #s63_replacement_cost
[`s6.4_building_type`]: #s64_building_type
[`s7` Output]: #s7-output
[`s7.1_output`]: #s71_output
[Results]: #results
[Frozen stages]: #frozen-stages
[Possible worlds]: #possible-worlds
[The written file]: #the-written-file
[The files of a write]: #the-files-of-a-write
[A refused file]: #a-refused-file
[The logs]: #the-logs
[Exclusions]: #exclusions
[Scope]: #scope
[Housing units placed and the census count]: #housing-units-placed-and-the-census-count
[Pair re-draw]: #pair-re-draw
[The action table]: #the-action-table
[pair-redraw-scope]: #scope-1
[Composed screen]: #composed-screen
[The exclusion category]: #the-exclusion-category
[Resolution loop]: #resolution-loop
[loop-scope]: #scope-2
[compilers-readme]: ../README.md
[compilers-concepts]: ../README.md#concepts
[compilers-possible-worlds]: ../README.md#possible-worlds
[compilers-stages-and-freezing]: ../README.md#stages-and-freezing
[compilers-source-string]: ../README.md#the-source-string
[compilers-donors]: ../README.md#donors
[compilers-composition-and-assembly]: ../README.md#composition-and-assembly
[compilers-compilation-report]: ../README.md#the-compilation-report
[compilers-rows]: ../README.md#rows
[compilers-exclusion-categories]: ../README.md#exclusion-categories
[compilers-summary]: ../README.md#the-summary
[stacked-footprints]: ../../aggregators/stacked_footprints/README.md
[stacked-footprints-method]: ../../aggregators/stacked_footprints/README.md#method
[stacked-footprints-thresholds]: ../../aggregators/stacked_footprints/README.md#the-thresholds
[points-to-polygons]: ../../aggregators/points_to_polygons/README.md
[join-record-class]: ../../aggregators/points_to_polygons/README.md#the-occupancy-class-of-a-record
[join-capacity]: ../../aggregators/points_to_polygons/README.md#the-capacity-and-the-cut
[join-known-use]: ../../aggregators/points_to_polygons/README.md#footprints-of-known-use
[join-walk]: ../../aggregators/points_to_polygons/README.md#the-walk
[join-scope]: ../../aggregators/points_to_polygons/README.md#scope
[unit-budget]: ../../inferers/acs_unit_budget/README.md
[unit-budget-claims]: ../../inferers/acs_unit_budget/README.md#claims
[unit-budget-defaults]: ../../inferers/acs_unit_budget/README.md#the-defaults
[unit-budget-classes]: ../../inferers/acs_unit_budget/README.md#the-census-table-and-the-occupancy-classes
[year-sampler]: ../../inferers/acs_year_built_sampler/README.md
[hazus-tables]: ../../inferers/hazus_inferer_earthquake/README.md
[hazus-completed-tables]: ../../inferers/hazus_inferer_earthquake/README.md#the-completed-tables
[hazus-res1-weight]: ../../inferers/hazus_inferer_earthquake/README.md#building-types-without-weight-on-res1
[hazus-wood-mid-rise]: ../../inferers/hazus_inferer_earthquake/README.md#wood-at-mid-rise
[neighbor-year-sampler]: ../../imputers/residential_neighbor_year_sampler/README.md
[replacement-cost]: ../../imputers/replacement_cost/README.md
[replacement-cost-neighbor-draw]: ../../imputers/replacement_cost/README.md#the-same-class-neighbor-draw
[observed-donor]: ../../imputers/observed_donor_imputer/README.md
[observed-donor-defaults]: ../../imputers/observed_donor_imputer/README.md#defaults
[census-scrapers]: ../../scrapers/us_census_scrapers/README.md
[census-api-key]: ../../scrapers/us_census_scrapers/README.md#the-census-api-key
[mh-park-scraper]: ../../scrapers/mobile_home_park_scraper/README.md
[stories-from-height]: ../../inferers/stories_from_height_inferer/README.md
[lochhead-2026]: #references
[https://doi.org/10.5281/zenodo.24995299]: https://doi.org/10.5281/zenodo.24995299
[https://doi.org/10.5281/zenodo.24994898]: https://doi.org/10.5281/zenodo.24994898
[https://doi.org/10.1016/j.ijdrr.2026.106148]: https://doi.org/10.1016/j.ijdrr.2026.106148
