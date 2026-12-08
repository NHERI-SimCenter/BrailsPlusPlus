# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [5.0.0] - 2026-12-08

This release adds a compiler for Hazus earthquake inventories. The compiler builds
the building inventory that a Hazus earthquake assessment reads, over several
possible worlds. The release also adds the scrapers, inferers and imputers that the
compiler runs. The README beside each module describes that module in full.

### Added
- **Hazus earthquake inventory compiler** (`HazusEQInventoryCompiler` and
  `CompilerInputs` in `brails.compilers`). It compiles a building inventory over
  several possible worlds from footprints, NSI records, census tables and mobile-home
  parks. It reads NSI points under the SimCenter names that `to_simcenter` gives, and
  a field that `to_simcenter` renames and that is left under NSI's own name is not
  read. The log `join_unlinked` gives the `OccupancyClass` and `NumberOfUnits` of
  each point left unlinked, and `join_branch_counts` counts these points by reason. A
  local inventory takes precedence over every other source. `compile` returns a
  `CompilationResult`, and `brails/compilers/hazus_earthquake/README.md` states the
  run step by step. Where the inputs leave the block groups, the ACS tables or the
  mobile-home parks as `None`, the compiler reads them: the block groups from the
  TIGER/Line files, the ACS tables from the Census Data API and the parks from HIFLD.
  `seismic_zone`, the 1997 UBC zone of the study area, is required. The compiler
  draws structure types from the completed tables of the study area's Hazus region.
  It accepts every state, the District of Columbia, Puerto Rico and the U.S. Virgin
  Islands, within the limits that the section "Scope" of its README states. No
  compilation completes in Puerto Rico or the U.S. Virgin Islands: the NSI service
  returns no points there, and the American Community Survey does not cover the U.S.
  Virgin Islands. It is benchmarked against the local inventories of the San
  Francisco Bay Area, California, and of Clatsop County, Oregon; everywhere else, the
  rest of the West Coast region included, it is not
  benchmarked. Unless the compiler or the inputs name the state, the compiler takes
  it from the block groups. In that case, it refuses inputs whose block groups lie in
  two states. With `merge_stacked`, the compiler first merges the stacked Overture
  footprints of one building, and the gross area of a merged footprint counts each
  floor of its parts once. A notice of the report gives the block groups where the
  footprints cannot hold the housing units the census counts, or the buildings those
  units need.
- **Checks of a local inventory.** `compile` checks a local inventory before any step
  runs. A local record without an occupancy class may state its use in
  `OccupancyGroup`: `HOUSING`, `RES4`, `RES5`, `RES6` or `NONRESIDENTIAL`. The
  compiler refuses an occupancy class that the Hazus tables do not hold, such as
  `res1` or `HOUSING`, though it accepts a bare `RES3`. It refuses an
  `OccupancyGroup` outside these five values or one that contradicts the occupancy
  class, a story count or unit count that is not a whole number of 1 or more, and a
  unit count outside the range of its housing occupancy class, though a unit count
  that `NumberOfUnitsIsMinimum` marks as a lower bound may lie below it. It also
  refuses a local inventory that holds RES2 records with more than one unit or unit
  counts below 1 on a housing occupancy class. A local inventory of more than one
  possible world is refused, since a local value is the same in every world.
- **Local buildings with their own polygons.** With
  `CompilerInputs.local_polygons=True`, `compile` reads a local inventory as
  buildings with their own polygons, so its records need not carry the ids of the
  footprints. A footprint is left out where a local polygon repeats its outline or,
  touching it, carries its Overture id, or where the local polygons cover more of it
  than the compiler's `local_overlap_share`, 0.5 by default. Where a footprint is
  left out for its Overture id, its parts that no local polygon covers return as
  footprints of their own. The compiler refuses a polygon that is not valid and two
  records with the same outline. The log `local_overlaps` lists the footprints the
  polygons touch. Every compilation with a local inventory writes the log
  `local_records`, which names the building each record reaches.
- **Story counts from local heights.** A local polygon may give a `height` in meters,
  with a `height_source` that names a scale packaged with `StoriesFromHeightInferer`,
  such as `sbfo_1.1_roof_mean`. Where its record states no story count, the height
  gives one. That story count replaces NSI's on every occupancy class, `RES1`
  included. The log `local_heights` and a notice say what each height gave.
- **Local occupancy and unit counts.** A local record's occupancy class or occupancy
  group picks the NSI points that give its footprint values, and the NSI join masks
  the others, which the log `join_masked` lists. A unit count without an occupancy
  class, or on a bare `RES3`, gives the occupancy class whose band holds it. The unit
  budget sets the unit count of a housing record that states none and takes none from
  NSI, or, unless it is a mobile home (`RES2`), whose unit count
  `NumberOfUnitsIsMinimum` marks as a lower bound. It ranks a record that states no
  use and has no NSI occupancy class ahead of the other targets, and it never makes a
  `NONRESIDENTIAL` record without an NSI occupancy class a dwelling. Such a record
  takes its occupancy class, and a story count it lacks, from a donor of the
  nonresidential tier, which excludes lodging (`RES4` to `RES6`). Where no such donor
  lies within the distance cap or in its block group, it takes neither and is
  excluded. Notices count the local unit counts of lodging and of nonresidential
  records, which the budget does not read, and the units that local records take
  beyond the census.
- **Local records on stacked footprints.** With `merge_stacked`, a compilation with a
  local inventory merges stacked footprints as one without does. Local polygons that
  are not Overture footprints, or that hold a `FootprintEdit` or a `LocalHeight`,
  pass through unmerged. The records of a merged footprint's parts become one record.
  Its occupancy class, occupancy group and unit count come from the records of the
  highest tier: housing, then lodging, then nonresidential. The log
  `stacked_local_fold` lists the local values that the merged record does not keep.
- **Story counts in a compilation.** The compiler reads each story count of the
  footprints, each story count of the NSI points, and the floor count of each part of
  a merged footprint, as a whole number of 1 or more. Text that is a plain decimal
  number is read as that number, a number that is not whole is rounded down, and a
  value below 1, infinite or not a number is treated as missing. A single-family
  house (`RES1`) keeps NSI's story count only up to four stories. Above four, it
  takes the story count of its footprint height, or one drawn as for a building
  without a story count. A warning counts the story counts changed as they are read,
  and the log `story_count_corrections` lists them, those of NSI by the record's
  `fd_id`. A notice counts the `RES1` buildings whose NSI story count was above four.
  The report's summary holds both counts under `story_counts`.
- **Story counts before the unit budget, and a budget per world.** Each footprint
  without a story count draws one from observed donors before the unit budget, so
  that the budget reads every building's capacity from its gross area. The draw
  chooses its donors without the footprint's occupancy class, which only refuses an
  implausible story count or one that the structure type check (below) refuses. The
  log `story_draw` lists the draws. The budget runs once per world on that world's
  gross areas, so the dwellings, their occupancy classes and their unit counts can
  differ by world, though a world's values do not depend on the number of worlds
  compiled. A `GrossArea` that NSI, a local inventory or the footprints give does not
  set the capacity. The logs `budget`, `budget_gaps` and `budget_nonresidential` hold
  the rows of every world, with the column `world`. The log `budget` gives every
  gross area the source `caller`, so its column `stories` is empty.
- **Footprints that the unit budget makes no dwelling.** The unit budget drops no
  footprint for its plan area. The compiler gives `ACSUnitBudget`, which by default
  drops a footprint under 1,000 sq ft that it makes no dwelling, a `threshold_sqft`
  of 0, and `budget_options` may not hold `threshold_sqft` or `drop_without_acs`. In
  a block group with census counts, a footprint of any plan area that the budget
  makes no dwelling stays in the inventory as a building of a lodging or
  nonresidential occupancy class, which it takes from a donor. Many of those under
  1,000 sq ft are garages and sheds, which the plan area alone cannot tell apart from
  other small buildings. In a block group without census counts, s4.1 draws whether a
  footprint is a dwelling, in each world.
- **The unit maximum.** Every compilation, with a local inventory or without one,
  limits the housing units of a building to its capacity, the units its gross area
  holds at the compiler's `min_unit_area_sqft`, 300 sq ft by default, which
  `budget_options` may not hold. A housing unit count above the capacity is cut to
  it, never below one unit, whether NSI or a local inventory states it, and the
  occupancy class follows the units that remain. No unit count is cut on a building
  without a story count, and neither is a local count of rooms or beds or a local
  unit count of a use other than housing. On a footprint whose local record is a
  mobile home (`RES2`), a unit count the record states is one, and a larger unit
  count from NSI is cut where the story count is drawn, not where it is stated. A
  walking NSI point of two units or more, other than a `RES2`, joins only a footprint
  with room for all its units, and it stays unlinked where no footprint within the
  distance cap that accepts it has room. The units cut, and those of such a point,
  return to the census counts that the unit budget places, and the budget places them
  only on a building with room for them. A compilation can therefore hold fewer
  housing units than the census counts in a block group. The log `unit_cut` lists
  each cut. The summary's section `unit_maximum` and a notice count the cuts, the
  points left unlinked (`no_room`) and the census units that no building had room for
  (`over_capacity`).
- **A compilation from a place name** (`CompilerInputs.from_place`,
  `HazusEQInventoryCompiler.compile_place`). The place can be a census place or
  county named with its state, an OpenStreetMap name, a region or a polygon. It gives
  every input of the area, with one Overture read. `CompilerInputs.boundary` keeps
  the buildings inside the place in `CompilationResult.inventory`, and
  `area_inventory` holds every building compiled. `CompilerInputs.area` holds the
  area compiled. `from_place` and `compile_place` take `local`, one or several local
  inventories or GeoJSON files, whose records they read by polygon and cut to the
  area compiled. They refuse a local source of more than one possible world before
  they read the footprints. With `read_census=True` and a compiler, `from_place` also
  reads the census tables and the mobile-home parks, so that a compilation of the
  saved inputs makes no request to the Census Data API or the HIFLD archive, unless a
  remainder of a cut outline lies in another county.
- **The compiler's file and report.** `CompilationResult.write` writes every world,
  or the one that `world` names. With `integer_ids=True`, it writes the integer-id
  form that R2D reads. Beside the GeoJSON, it writes the report's summary, its
  exclusion rows and the manifest of the frozen stages. `detailed=True` adds the
  action rows and every log. A write removes the log files of an earlier write that
  it does not write again. In the report (`CompilationReport`), every building
  excluded from a world carries a diagnosis.
- **The report of a local inventory.** The summary of a compilation with a local
  inventory holds the section `local`, and a notice gives its main counts. It counts
  what became of the records: how each found its footprint, which were excluded, and
  which the unit budget holds as claims. It counts their housing units by world,
  apart from the rooms and beds of lodging, and their local heights. For each
  feature, it counts the local values kept, set aside and withheld, and how many
  equal NSI's value of the same building. It also counts the NSI points of the area,
  among them those that local footprints masked. `CompilationReport.set_local` and
  `set_unit_maximum` fill the sections `local` and `unit_maximum`.
- **Pieces of the compiler that other compilers can use.** `StageFreeze`
  (`brails/utils/stage_freeze.py`) freezes each stage's output with a digest, and it
  raises when a frozen output changes. `brails.compilers` holds `PairRedraw`, which
  re-draws implausible pairs of occupancy class and story count and takes a `check`
  that a candidate donor must also pass, and `ComposedScreen` and `ResolutionLoop`.
- **Hazus earthquake inferers** (`brails/inferers/hazus_inferer_earthquake/`).
  `HazusEQStructureTypeInferer`, `HazusEQDesignLevelInferer` (with
  `assign_design_levels` and `apply_w1_carveout`) and `HazusEQHeightClassInferer`
  draw from tables of the Hazus Inventory Technical Manual. The structure type
  weights come from its 6.0 edition, the only one that prints them. BRAILS cites the
  7.0 edition for the within-type splits, whose tables equal those of 6.1, and 6.1 or
  7.0 for its other tables, as each getter's docstring states. The tables do not
  print 71 West Coast, 26 Mid-West and 26 East Coast mid-rise and high-rise cells,
  and `complete_tables=True` fills them.
  Where a printed West Coast row gives a building type no weight,
  `HazusEQStructureTypeInferer` draws from the within-type split of that building
  type, where `get_hazus_within_type_splits` holds one, whatever the
  source of the building type. A compilation without a local inventory therefore
  draws from these splits for the building types that NSI gives. The getter holds 36
  within-type splits from the West Coast tables of the 7.0 edition, 21 from the
  Mid-West tables and 2 from the East Coast tables. Three of the West Coast ones are
  for `RES1`, on which the building type C (concrete) divides as `C2` at 100 percent
  in each era. A West Coast `RES1` of building type C draws `C2` whatever the source
  of its building type, NSI included, and so does a concrete `RES1` in the 16
  Mid-West and 14 East Coast states whose row gives `C2` none. A masonry `RES1` in
  Texas, whose row gives `URM` none, draws `URM` at Pre-Code and Low-Code.
  Two West Coast tables of the 7.0 edition are
  misprinted, that of `RES1` before 1950 and that of low-rise for 1950 to 1970. The
  getter therefore holds the split of the later eras for `RES1` before 1950, and none
  for steel on `GOV2` at low-rise for 1950 to 1970. `yields_structure_type` says
  whether an occupancy class, a story count and a building type leave a structure
  type to draw, with a year and a design level where given, and with the fallbacks
  under `trusted_building_type=True` on the West Coast. A state is given by its full
  name.
- **A structure type for a building type the tables give no weight.**
  `HazusEQStructureTypeInferer` takes `trusted_building_type_assets`, the ids of the
  assets whose building type the caller trusts. On the West Coast these assets draw
  from `STRUCTURE_TYPE_FALLBACKS`, and in the Mid-West and East Coast regions no
  fallback applies. On the West Coast, whose tables give building type S no
  weight on `RES1`, a trusted `RES1` of building type S draws `S3` or `S5` with equal
  weight at Pre-Code and `S3` at later design levels. A trusted asset of building
  type W at mid-rise draws the wood structure type of the low-rise cell of its
  occupancy class and era (`FALLBACK_STORY_BANDS`), except in an implausible pair,
  such as `AGR1` at mid-rise, and on `COM10`, whose low-rise cells give wood no
  weight. Where the tables print no mid-rise row, the asset draws only under
  `complete_tables`. Wood at high-rise has no structure type.
  `HazusEQInventoryCompiler` passes the ids of the buildings whose building type
  comes from the local inventory.
- **The structure type check.** For a building whose building type comes from the
  local inventory and that holds no structure type, the compiler checks three values
  with `yields_structure_type`: a story count drawn before the unit budget where the
  footprint has its own occupancy class, an occupancy class or story count copied at
  s4.1, and a value re-drawn at s4.3. It refuses a value that leaves no structure
  type and tries another donor. The check reads the era of a year and a design level
  that the building holds or that its year gives. A building that no tried donor
  passes keeps its first draw, or at s4.3 the values it had, and is excluded where
  its structure type is drawn, and so is one whose year, given later, selects an era
  or a design level without a structure type. A compilation without a local building
  type draws as it would without the check.
- **Census and footprint inferers.** `ACSUnitBudget` places the ACS B25024 housing
  units of a block group on its footprints. Its `allocate` takes claims (`UnitClaim`,
  also in `brails.inferers`), reached footprints whose unit count the budget sets,
  and targets to rank first (`priority`) or to keep nonresidential
  (`nonresidential`). It computes one possible world alone with `world`, and it takes
  the gross areas of footprints from the caller with `gross_areas`, which then set
  their capacity and their weight in each world's order. The budget's options bound
  the plan areas of the footprints that may become mobile homes (`mh_min_area_sqft`
  and `mh_max_area_sqft`, 450 to 4,000 sq ft by default) and turn off its warning of
  gaps (`warn_gaps`). `ACSYearBuiltSampler` and `YearBuiltSampler` draw construction
  years from ACS tables or around a tract median. `StoriesFromHeightInferer` converts
  a footprint height to a story count, with packaged scales for Overture's height
  sources and for the lidar roof heights of the Statewide Building Footprints for
  Oregon (`sbfo_1.1_roof_mean`), which give one or two stories.
- **Per-asset diagnoses** (`brails/inferers/inference_diagnosis.py`). Every inferer
  the compiler runs, except `ACSUnitBudget`, has `check()`, `draw()` and `infer()`.
  `check()` classifies each asset and names the features that would let the inferer
  produce a value. `infer()` runs both `check()` and `draw()`, and it names every
  failing asset.
- **Imputers.** `ObservedDonorImputer` copies a building's missing occupancy class,
  unit count and story count from one nearby observed donor per world.
  `ReplacementCostImputer` values every building as a rate per square foot times its
  gross area, and it keeps a local value. `ResidentialNeighborYearSampler` copies the
  year of a nearby residential building to a non-residential one. In a compilation,
  no building copies a unit count from a donor whose occupancy class is not a housing
  one, and a dwelling left without a unit count, or with a copied one outside the
  range of its occupancy class, takes the midpoint of that range. That midpoint and a
  unit count copied within the range are cut to the dwelling's capacity where it has
  one.
- **U.S. Census scrapers and the Census API key.** `ACSTableScraper` scrapes ACS
  five-year tables per block group or tract, and `TIGERLineScraper` scrapes the block
  groups that overlap a region. `read_tiger_file` is also new.
  `CensusTractScraper.get_census_geographies` writes each asset's tract and
  block-group GEOIDs. `save_census_api_key` stores the key from a prompt that does
  not echo. `find_census_api_key` and `resolve_census_api_key` find the key in the
  environment variable `CENSUS_API_KEY`, a Google Colab secret or the file
  `~/.brails/census_api_key`.
- **Other scrapers.** `MobileHomeParkScraper` scrapes HIFLD mobile-home parks.
  `NSIFileReader` reads NSI records from a parquet table, such as one that
  `NSI_Parser.get_raw_data(raw_parquet_path=...)` writes. The new `simcenter_format`
  on `get_raw_data` maps NSI records to SimCenter names, among them `resunits` to
  `NumberOfUnits`, `sqft` to `GrossArea`, `fullrep` to `ReplacementCost` and
  `med_yr_blt` to `YearBuiltTractMedian`. `to_simcenter`, which maps them, refuses a
  record that holds a field under both its NSI name and its SimCenter name. The
  legacy map is unchanged. `OvertureMapsFootprintScraper` gains `'local_path'` and
  `download`.
- **Footprints and asset ids.** `assign_asset_ids` keys footprints by the geohash of
  their centroid. The USA Structures, Microsoft, OpenStreetMap and Overture scrapers
  use it with `'id_scheme': 'geohash'`, but the default stays `'index'`. The geohash
  scheme also drops footprints under `min_area`, 450 sq ft by default
  (`DEFAULT_MIN_AREA_SQFT` in `brails.constants`). `StackedFootprintMerge` merges the
  stacked Overture footprints of one building. Its `merge` returns the assets named
  in `pass_through` unchanged, and with `keep_keys` only the assets merged by the
  stacking rule take new ids. A merged asset whose id a kept key holds takes the id
  that `assign_free_ranked_id` gives. `NSIFootprintJoin` joins NSI points under the
  SimCenter names to footprints, and it drops none. A footprint that holds several
  points takes its story count and building type from a point of a housing occupancy
  class first, then of lodging or group quarters, then of any other use. Where it
  holds housing points, its occupancy class is the count band of their summed unit
  counts, `RES1` for one unit and `RES3A` to `RES3F` above, except that a lone mobile
  home (`RES2`) of one unit stays `RES2`; otherwise it takes the occupancy class of
  the point it takes its story count from. `join` takes `local_occupancy`, the
  occupancy class of a footprint's local record or, where it has none, its occupancy
  group (`HOUSING` or `NONRESIDENTIAL`). A footprint it names takes values only from
  the points of the same one of these three uses as its local record. The other
  points inside it stay linked to it and are masked. With `min_unit_area_sqft`, the
  join reads each footprint's capacity from the plan areas, story counts and floors
  that `join` takes. It cuts the housing units above the capacity, never below one
  unit, except on a footprint known as `RES2` or named in `local_units`, and lists
  the footprints cut in `cut`. A walking point of two units or more, other than a
  `RES2`, joins only a footprint with room for its units, or stays unlinked with the
  reason `no_room_within_cap` where none within the cap that accepts it has room.
  It refuses points without a readable `OccupancyClass`, and its message points to
  `to_simcenter`.
- **`AssetInventory`.** `merge` takes each feature from the first source, in an order
  of precedence, that holds a value. It records the source of each feature in
  `SourceString`, which `read_source_string` and `SOURCE_LABELS` read. The inventory
  also gains `validate_possible_worlds`, `add_world`, `has_area` and
  `centroid_and_plan_area`. For R2D's integer ids, `write_to_geojson` takes
  `integer_ids=True` and `read_from_geojson` takes `key_by_unique_id=True`.
  `write_to_geojson(asset_type=...)` writes assets without a `type`, in either id
  form. A new file member, `n_worlds`, gives the number of possible worlds.
  `write_to_geojson` writes it, and `read_from_geojson` reads it.
- **Regions.** `filter_to_region` (`brails/utils/region_filter.py`) keeps the assets
  inside a place name, a region or a polygon, with their possible worlds. It takes an
  inventory, a GeoJSON file or several files. `CensusBoundary` is a census place or
  county of the TIGER/Line files, looked up by name with its state. `GeometryRegion`
  is a region made from a Shapely polygon.
- **Inventory validation against DLML input schemas** (`brails/validators/`). A
  validator reports whether an inventory meets the input requirements of a method. It
  changes nothing.
- **Reproducible sampling** (`brails/utils/deterministic_sampling.py`). Per-asset
  uniforms are keyed, so a draw survives the reordering and subsetting of an
  inventory.
- **The unit limit and a building's capacity** (`brails/utils/unit_count_rules.py`).
  `MIN_UNIT_AREA_SQFT`, 300 sq ft, is the least gross area of a housing unit.
  `gross_area` computes a building's gross area, each floor counted once over
  stacked footprints. `unit_capacity` gives the housing units that area holds, and
  `fit_to_capacity` cuts a dwelling's occupancy class and unit count to them, never
  below one unit. `compute_footprint_capacity` gives the housing units a footprint
  holds at a given least gross area per unit, from its plan area, its story count
  and, for a merged footprint, the floor counts of its parts. It gives `None` where
  the plan area or the story count is missing.
- **Example notebooks** in `examples/hazus_eq_compiler/`.
  `compile_city_inventory.ipynb` stores the Census API key and compiles a hybrid
  inventory of Berkeley, California, with `compile_place(..., local=...)` and
  Berkeley's local inventory, or a synthetic one without it. It then writes the
  result and maps it, and it counts the local values kept and withheld and the
  buildings of one world by the source of each value.
  `filter_county_file_for_r2d.ipynb` cuts the hybrid inventory of Alameda County to
  Berkeley with `filter_to_region` and takes one world. It counts the buildings of
  that world by the source of each value and maps the source of the year built. It
  writes that world for R2D with integer ids, the asset type `building` and the
  class `RES3` in place of `RES3A` to `RES3F`.

### Changed
- **Python 3.9 is no longer supported.** BRAILS++ requires Python 3.10, 3.11 or 3.12.
- **`simcenter-dlml` and `scipy` are core dependencies.**
- **BRAILS reads the records of the NSI 2026 Base only.**
- **`HazusInfererEarthquake`, `HazusInferer` and `SimCenterInferer` take
  `grossArea_key` in place of `planArea_key`**, because the replacement cost needs a
  gross area. The new key defaults to `GrossArea`, and passing `planArea_key` raises
  `TypeError`. An inventory that holds only `PlanArea` therefore gets no
  `ReplacementCost` and a warning, unless the caller passes
  `grossArea_key='PlanArea'`. `HazusInfererWind` keeps `planArea_key`.
- **The Hazus earthquake rulesets moved** from
  `brails/inferers/hazus_inferer/hazus_rulesets.py` to
  `brails/inferers/hazus_inferer_earthquake/hazus_rulesets.py`. Code that imports
  them from the old module needs the new path.
- **`is_inventory` moved to `InputValidator`** and is no longer on
  `InventoryValidator`. Call `InputValidator.is_inventory`.
- **Footprint assets carry their provider.** Every footprint scraper writes
  `footprint_provider`. USA Structures assets also carry `usa_build_id` and
  `usa_uuid`, and OpenStreetMap assets carry `osm_id`. `KnnImputer` leaves
  `footprint_provider`, these three ids and `overture_id` out of its predictors. The
  predictors for an existing Overture inventory therefore change, and
  `exclude_provider_ids=False` restores them.
- **`OvertureMapsFootprintScraper` reads Overture's `building` type only.** Building
  parts therefore no longer become assets, and `building_id` no longer appears. The
  scraper derives from `FootprintScraper`, as the other footprint scrapers do.
- **GeoJSON files of several possible worlds.** `write_to_geojson` writes `n_worlds`.
  It raises `ValueError` where `n_pw` is not an integer of at least 1, and it refuses
  a list that holds a number of values other than `n_pw`. On reading,
  `read_from_geojson` refuses a list whose length differs from the file's `n_worlds`.
  In a file without `n_worlds`, it refuses lists of different lengths. An inventory
  that already holds assets refuses a file of another number of worlds.
  `all_elevations` is a vector feature by default (`DEFAULT_VECTOR_FEATURES`), so its
  list is one value, not one per world.
- **`write_to_geojson` and `HousingUnitInventory.to_json` write NaN as `null`**, and
  they raise on an infinite value. `write_to_geojson` also writes a temporary file
  and then replaces the output with it. The output is therefore a new file, not the
  old one written over, and its directory must be writable.
- **`get_world_realization`** returns the world of a single-world inventory for any
  index, instead of raising. It copies coordinates and the housing-unit inventory,
  and it copies list and dict values one level deep. Other values are shared with the
  source inventory. A realization has `n_pw` 1, so `get_dataframe` accepts one that
  holds a vector feature such as `HousingUnits`.
- **`CensusTractScraper.get_census_tracts` raises** for an asset outside every tract,
  a client error or exhausted retries. It previously printed an error and returned
  the tracts fetched so far. When it raises, it writes nothing. A footprint is
  located by the centroid of its exterior rings. An asset on an edge shared by two
  tracts takes the lower GEOID.
- **`PyncodaHousingUnitAllocator.allocate` assigns no housing units under pandas
  3.** There `simcenter-pyncoda-fork` 3.0.0.post2 fails with "Invalid value '0.5'
  for dtype 'int64'". pandas 3 requires Python 3.11 or later, and neither BRAILS nor
  its dependencies bound pandas from above. New installs on Python 3.11 and 3.12
  resolved pandas 3.1.1 in tests of 2026-11-20. To assign housing units in such an
  environment, run `pip install "pandas<3"` there. When pyncoda fails, `allocate`
  raises `RuntimeError` with the pyncoda error as its cause, and under pandas 3 its
  message names this limitation. It previously printed the error and returned.

### Fixed
- **`read_from_geojson` reads the possible worlds of a file without `n_worlds`** from
  its lists. It previously left `n_pw` at 1. When it takes a number above 1 this way,
  it prints a line naming that number.
- **NSI points stand at their records' `x` and `y`**, which are not rounded. They
  previously stood at the point NSI serves, which is rounded to six decimals and
  could fall across a footprint's edge. `GetNSIData` and
  `get_filtered_data_given_inventory` also match footprints by `x` and `y`. A record
  without `x` or `y` keeps the served point.
- **NSI records sharing a coordinate are kept.** Records are keyed by `fd_id`, so a
  mixed-use structure keeps one record per occupancy. A pull can therefore return
  more assets than before, several of them at one coordinate.
- **`BasicPointsToPolygonsAllocator` buffers in ground meters**, in a projected CRS
  estimated from the polygons. Before, a `buffer_dist` of 10 m reached 7.91 m in San
  Francisco. Candidates are ranked before they are taken, so matching does not depend
  on order.
- **Overture releases resolve against the S3 bucket** instead of the published list.
- **`OvertureMapsFootprintScraper.get_footprints` returns an empty inventory** for a
  region without buildings. It previously raised `KeyError`.
- **NSI merge coordinates.** Before the fix, every matched building recorded the
  coordinates of the last footprint processed.
- The NSI basement flag decode was inverted.
- The Hazus state region mapping lacked Washington and the Northern Mariana Islands.
  Its key `Virgin Islands` is now `U.S. Virgin Islands`, as in the weight tables.
- **`OvertureMapsFootprintScraper.get_footprints` and `KnnImputer` no longer print a
  `Pandas4Warning` under pandas 3.1 or later.** They no longer pass `inplace=True` to
  pandas, which pandas 3.1 deprecates.
- **The package ships the housing unit inventory schema and three module READMEs.**
  Without the schema, `HousingUnitInventory.read_from_json` raised
  `FileNotFoundError` in a package installed from a wheel, `pip install .` included,
  though not in an editable install. The READMEs of `points_to_polygons`,
  `mobile_home_park_scraper` and `us_census_scrapers`, to which docstrings in those
  modules point, are installed beside their modules.

---

## [4.3.1] - 2026-10-12

### Changed
- **`NSI_Parser` gives its assets the `type` `'building'`**, in lower case. It gave
  them `'Building'` before.
- **The example `brails_eq_building_inventory_creation.ipynb` adjusts its inventory
  for Pelicun.** It replaces the occupancy classes `RES3A` to `RES3F` with `RES3`. It
  sets the `DesignLevel` of buildings of the `S5`, `C3` and `URM` structure types to
  `Low-Code` unless it is `Pre-Code`. It also sets the `HeightClass` of `RM1` and
  `URM` buildings to `Mid-Rise` unless it is `Low-Rise` or `Mid-Rise`.

### Fixed
- **`OvertureMapsScraper.fetch_release_names` reads Overture's release catalog**, the
  SpatioTemporal Asset Catalog (STAC) at `OVERTURE_RELEASES_URL`, because the YAML
  list of releases it read is no longer available. It returns the latest release
  first, and `OvertureMapsFootprintScraper` reads that release when none is given.

---

## [4.3.0] - 2026-05-23

### Added
- **Housing unit summarizer** (`PyncodaHousingUnitSummarizer`), which aggregates household-level data produced by pyncoda into building-level attributes: population, vacancy, tenure, and demographics such as income, race, and social characteristics. Vacant units are excluded from statistics and missing values serialize cleanly to JSON.
- **Inventory validators framework** with the first concrete implementation, `HazusEarthquakeValidator`, for checking and repairing building inventories against Hazus earthquake requirements. `InventoryValidator` became an abstract base with a method for fixing inventories.
- **User-supplied housing unit counts:** the pyncoda allocator accepts an optional `unit_count_col`, so per-building counts can be given directly instead of inferred from occupancy type.
- Mirror fallback and a `BRAILSv2` User-Agent for the Overpass API, plus a `safe_overpass_json` helper and a `get_safe_json` helper now used by `region_boundary` and the OSM footprint scraper.

### Changed
- Python is capped at 3.12 for torch compatibility, `torchaudio` is pinned to fix Google Colab installs, and the required NumPy version was updated.
- `is_inventory` became a static method, with clearer `TypeError` reporting in the validator base class.
- Improved handling of varied and multi-polygon footprint geometries, and of missing `input_dict` values during initialization.
- Updated DOI and contributor list.

### Fixed
- `parse_geojson_geometry` strips altitude and extra dimensions, so GeoJSON files with 3D positions no longer fail coordinate validation and lose geometry.
- A vertex-order bug in `is_box`, and a regression where `None` headers were rejected.
- A bug in the `gpt_base_model` utilities.

---

## [4.2.0] - 2025-12-03

### Added
- **Housing unit allocation** (`PyncodaHousingUnitAllocator`), a model that assigns households to building inventories, built on pyncoda by Nathanael Rosenheim (Texas A&M). Python scripts and notebooks are in `examples/housing_units/`.
- Methods for merging asset inventories and for spatially aggregating point features onto them (`brails/aggregators/points_to_polygons`).
- Reading an `AssetInventory` from an existing GeoJSON file.
- `AssetInventory.get_all_asset_features`, which simplifies data retrieval.

### Changed
- Type hints across types, scrapers, and aggregators modernized to Python 3.9 syntax.
- `ruff format` applied to selected files.
- The legacy `runTests` workflow was deprecated in favor of the `tests` workflow, and project imports were modernized.

### Fixed
- Error handling in the NSI scraper, and multi-geometry support in `get_geojson`.
- GeoJSON attribute extraction in `read_from_geojson`, and MultiPolygon handling in `extract_aerial_imagery`.

---

## [4.1.4] - 2025-09-25

### Added
- Scrapers for Land Cover, Land Use, and FIRM datasets.
- BRAILS++ examples and API documentation in the public-facing documentation.

### Changed
- Updated the supported Python versions.

---

## [4.1.3] - 2025-08-20

### Added
- A USGS elevation service scraper, and RAPIDTools functionality integrated into BRAILS++.
- Overture Maps enhancements, including footprint scrapers.
- An `ImageSet` plotting method, notebook examples for image downloads, and examples for extracting aerial imagery from orthomosaic data.
- Centroid calculation for `Asset` objects, a `bbox2poly` method, and Shapely-to-BRAILS++ geometry conversion utilities.
- Power network inventory support with sample data.

### Changed
- Constants and unit defaults refactored, with added precision options.
- `remove_features` made more flexible, and `ImageSet.set_directory` more stable.
- `rasterio` added to the requirements.
- Extensive docstring work for Sphinx, doctest examples, better example organization, and updated Sphinx settings and Autosummary references.

### Fixed
- The NTI API endpoint, the geometry validators, and plan area unit conversion.

---

## [4.1.1] - 2025-07-16

### Fixed
- Bug fixes for the inferers.

---

## [4.1.0] - 2025-06-06

### Added
- Scrapers for ASCE hazard data, OSM power network inventories, and Overture Maps footprints.
- Expanded multi-hazard inference for hurricane wind, flood, and earthquake features.
- An image-based module for assessing structural damage from panoramic street-level imagery.
- Spatial join strategies for building inventories from diverse geospatial sources.
- Example notebooks for the image classifiers (roof shape, year built, foundation elevation), the GPT and VLM classifiers, `ChimneyDetector`, `FacadeParser`, street-level damage detection, and inventory creation pipelines.

### Changed
- PEP 561 compliance for static type checking, and more consistent internal data structures.

---

## [4.0.0] - 2024-10-01

### Added
- A new modular architecture.
- Attribute prediction modules built on CLIP, GroundingDINO, SAM, and GPT-4 vision language models.
- Imputers that fill data gaps in generated inventories.
