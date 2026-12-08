Hazus earthquake inventory compiler
===================================

``HazusEQInventoryCompiler`` builds the building inventory that a Hazus
earthquake damage and loss assessment reads, for one study area and over
several possible worlds. It is in ``hazus_eq_inventory_compiler.py`` beside
this page, with ``CompilerInputs``, which holds the data of the study area, and
``CompilationResult``, which holds what a run produces. Three classes in the
same folder carry out pieces of the run: ``PairRedraw`` in ``pair_redraw.py``,
and ``ComposedScreen`` and ``ResolutionLoop`` in ``resolution_loop.py``. This
page states what the compiler produces and from which inputs, the settings it
gives the observed-donor imputer, the run step by step in the order of the steps'
labels, the frozen stages, the possible worlds, the local inputs, the block
groups, a boundary, a compilation from a place, the written file and the scope, then
the three classes. The terms this page shares with the general compilers page, such
as possible world, stage, part, record, view, computed stage, source and donor, are
defined in the section "Concepts" of ``brails/compilers/README.rst``. Its section
"Composition and assembly" states how a source is put together from frozen stages.
The docstrings state what a caller passes and receives.

The inventory and its inputs
----------------------------

A run produces one building for each footprint it keeps. A feature whose
value is uncertain, such as a construction year drawn from census tables, can
take a different value in each possible world. The run computes the
compiler's ``n_worlds`` worlds. A building that a step cannot complete in a
world, or finds inconsistent there, is excluded from that world: it stays in
the inventory, its feature ``Excluded`` is true in that world, and the run's
report names the step that excluded it and the reason. In each world it is
not excluded from, a building holds the features of ``DEFAULT_PROPERTIES``
that apply to it: its occupancy class, unit count, story count, construction
year, design level, structure type, height class, replacement cost, census
block group, plan area, gross area, general building type and source string.
It also holds the other features the run gave it, such as the values of the
NSI records joined to it.

On this page, the residential occupancy classes are those of
``UNIT_COUNT_CLASSES`` in ``brails/utils/unit_count_rules.py``: RES1, RES2
and RES3A to RES3F. RES4 to RES6, such as hotels and nursing homes, are not
among them, so the run gives them the years of residential neighbors and not
census years (see ``s4.2_residential_year`` and ``s5.2_nonresidential_year``).

The caller gives the data of the study area in a ``CompilerInputs``:

- the building footprints, as polygons, each carrying ``type`` where the file
  is to be written with ``integer_ids``;
- the points of the National Structure Inventory (NSI) under the SimCenter names,
  as the NSI reader returns them with ``simcenter_format=True``. A field that
  ``to_simcenter`` of ``brails/scrapers/nsi_parser/nsi_conventions.py`` renames, a
  key of ``NSI_TO_SIMCENTER``, is not read while it keeps its NSI name; ``fd_id``
  and ``cbfips``, which ``to_simcenter`` passes through, are read under their NSI
  names;
- optionally, three tables of the American Community Survey: B25024, the housing
  units by the number of units in their building, per block group; B25034, the
  housing units by the year their building was built, per block group and per tract;
  and B25127, the occupied housing units by year built and building size, per tract.
  A table left as ``None`` is read from the Census Data API (see
  ``s1.2_footprints``);
- optionally, the points of the mobile-home parks, which are read from HIFLD where
  they are left as ``None`` (see ``s1.2_footprints``);
- optionally, a local inventory of values known locally, which takes
  precedence over every other source (see "Local inputs" below);
- optionally, the polygons of the census block groups (see "Block groups"
  below);
- optionally, a boundary, the place to compile inside the area the footprints
  cover (see "A boundary" below);
- optionally, the state of the study area and whether to merge its stacked
  footprints, which a compiler built without these settings applies;
- the Overture release of the footprints, the length unit of their heights
  and a label of the study area for the report.

The constructor of the compiler takes the settings of the run: the seed of every
random draw, the number of worlds, the state, the seismic zone (the 1997 UBC seismic
zone of the study area, which the user supplies) and the design level method that the
Hazus inferers read, the distance cap of the NSI join and the projected coordinate
system of its distances, ``min_unit_area_sqft``, the least gross area of a housing
unit, the options of three components, whether to merge stacked footprints first,
``acs_vintage``, the ACS release of the census tables the run reads,
``block_group_vintage``, the TIGER/Line release of the block groups it reads,
and ``local_overlap_share``, the share of a footprint's area above which local
polygons remove it (see "Local inputs"). Given no seed, the compiler draws one,
which ``CompilationResult.seed`` and the report's summary hold, so that the run can
be repeated with the same inputs (see ``s1.2_footprints`` for those the compiler
reads). The constructor checks the settings. It also builds four of the components,
so that each can refuse its own settings and a bad setting raises an error in the
constructor, before any data is read.

The seismic zone has no default: it is one of ``'4'``, ``'3'``, ``'2B'``, ``'2A'``,
``'1'`` and ``'0'``, and ``'3'`` or ``'4'`` in California, and the constructor
refuses any other value, ``None`` included. The state and ``merge_stacked`` default
to ``None``. A compilation then applies the state the inputs name or, where they name
none, the state of their block groups, which the first two digits of each GEOID give,
or the compiler's state where one of them lies in it; and the inputs'
``merge_stacked``, which is off unless set. Before it reads any data, ``compile``
refuses, in this order, a state the inputs name other than by its full name, inputs
whose block groups lie in two states where neither they nor the compiler name one,
inputs that name a state in which none of their block groups lies, a state other than
the compiler's, and a state the compiler cannot take with its zone. Block groups the
compiler reads itself are checked as soon as they are read.

``compile`` returns a ``CompilationResult``. Its ``inventory`` is the compiled
inventory over every world, with each building's ``Excluded`` true in the
worlds it is excluded from. Its ``report`` is a ``CompilationReport``: one row
for each change a step made to a value and one row for each building a step
excluded from a world, as the section "The compilation report" of
``brails/compilers/README.rst`` states. Its ``freeze`` holds every frozen
stage of the run and its ``manifest`` their digests. Its ``logs`` hold, by
name, the logs of the components and those the compiler writes itself, such
as ``gross_area`` and ``schema_check``. Its ``seed`` is the seed of the run's
random draws. ``write`` saves the inventory as GeoJSON with the report's
summary and exclusions and the manifest beside it, and with ``detailed=True``
the report's actions and the logs too (see "The written file" below).
Given a boundary, ``inventory`` holds the buildings inside it and
``area_inventory`` every building (see "A boundary" below).

The imputer's settings
----------------------

The compiler gives ``ObservedDonorImputer`` its own values of three settings
in place of the imputer's defaults: the number of nearest donors from which
one is picked (``k``), the meters of separation counted as one unit of donor
distance (``location_scale_m``) and the weight of the difference of log plan
areas (``area_weight``). ``DEFAULT_IMPUTER_OPTIONS`` holds ``k`` of 10, a
``location_scale_m`` of 500 and an ``area_weight`` of 2. They come from a
SimCenter masking test on the buildings with an NSI record in San Francisco
and Richmond, California, in which the occupancy class, unit count and story
count of about a fifth of them were hidden and imputed again from the others.
Compared with the test's starting values (``k`` of 5, 100 m and a weight of
1), these values gave better overall occupancy class, story and unit scores
in both cities and a lower exact-label agreement for non-residential
buildings. The test measured donor distance on footprint heights, whereas
the imputer compares story counts. The test is therefore a comparison of
settings, and the three values are not calibrated yet. ``imputer_options``
overrides them one by one. The compiler gives the imputer its donors
directly, so the imputer runs without batch feedback, in which targets
filled in one batch become donors for later batches, and ``n_batches`` is
refused. ``ResidentialNeighborYearSampler`` takes the imputer's ``k`` and
``cap_m``, and ``ReplacementCostImputer`` takes those and the imputer's
``location_scale_m``, ``area_weight`` and ``stories_weight``.

The run in outline
------------------

The run has nineteen steps in seven groups, labeled ``s1.1`` to ``s7.1`` in the order
they run: ``s3.2_unit_cut`` is the second step of the group ``s3``.

==================================  ========================================
Step                                What it gives the buildings
==================================  ========================================
``s1`` Footprints
``s1.1_local_join``                 local polygons in place of the
                                    footprints they cover, where a local
                                    inventory is read by polygon
``s1.2_footprints``                 block group, plan area and footprint
                                    provenance
``s2`` Observed values
``s2.1_infer_story_counts``         story counts from the footprint height
                                    or the local height, not yet written
``s2.2_nsi_join``                   the values of the NSI records joined to
                                    them, and unit counts cut to what their
                                    gross area holds
``s2.3_rank_story_counts``          those story counts, written and ranked
                                    against NSI's
``s3`` Housing units
``s3.1_story_draw``                 story counts of the footprints still
                                    without one, from observed donors
``s3.2_unit_cut``                   unit counts cut to the capacity that a
                                    drawn story count gives
``s3.3_unit_budget``                occupancy classes and unit counts from
                                    the census counts of housing units
``s4`` Completion
``s4.1_imputation``                 what is still missing, from observed
                                    donors
``s4.2_residential_year``           construction years of the residential
                                    buildings
``s4.3_pair_redraw``                new values for implausible pairs of
                                    occupancy class and story count
``s5`` Structure
``s5.1_structure``                  design level, structure type and height
                                    class
``s5.2_nonresidential_year``        construction years of the other
                                    buildings
``s5.3_nonresidential_structure``   what ``s5.1`` gives, for those buildings
``s6`` Derived values
``s6.1_schema_check``               the check against the Hazus input schema
``s6.2_gross_area``                 gross area
``s6.3_replacement_cost``           replacement cost
``s6.4_building_type``              general building type
``s7`` Output
``s7.1_output``                     the compiled inventory
==================================  ========================================

The steps up to ``s4.1`` place the footprints and complete the occupancy class,
the unit count and the story count of each one. Steps ``s1.1`` to ``s2.3`` give
the same values in every world. From ``s3.1`` on, a step can give a building a
different value in each world. ``s4.2`` gives a construction year from the
census tables to each residential building without one, and ``s4.3`` replaces
implausible pairs of occupancy class and story count. ``s5.1`` gives a design
level and a structure type to every building that holds a year by then, and a
height class to every building with a structure type. ``s5.2`` and ``s5.3`` do
the same for the other buildings, whose years are copied from residential
neighbors. The last five steps check each building against the input schema
of the assessment, compute its gross area, give it its replacement cost and its
general building type, and assemble the output.

Each step adds its values to the run as frozen stages, and the steps after it
read them from there. Many steps read each world's merged inventory: the
values of every source in that world, merged in the order of precedence of the
sources, so that each feature takes the value of the source of highest
precedence that holds one. Between steps, the run also freezes two views,
``s4.1_view`` after ``s4.1`` and ``s5.1_view`` after ``s5.1``. They hold the
merged inventory of every world as it stands, and later steps read them. The
section "Frozen stages" below lists the stages.

The names of most of the stages a step freezes, of the report stages it files
rows under, and of its timings in the report's summary begin with the step's
label. The exception is the six records frozen right after ``s5.3``: three are
named after ``s6.2`` and the other three after ``s6.3`` and ``s6.4``, because the
values of those steps replace what the records withhold.

From ``s4.2`` on, a step that cannot complete a building in a world, or finds it
inconsistent, excludes it from that world. Steps ``s5.1``, ``s5.2``, ``s5.3`` and
``s6.1`` then skip the building in that world. The other steps compute their
values for it as for any building, and ``s7.1`` leaves the computed gross area
and replacement cost out of its output. The report files each exclusion under
one of the categories that the section "Exclusion categories" of
``brails/compilers/README.rst`` defines, with a diagnosis, as that section
states. The subsections below name the diagnosis of each exclusion.

The run
-------

Each subsection below states what the step reads, what it does, what it
freezes, and which exclusions it files under which report stage.

``s1`` Footprints
~~~~~~~~~~~~~~~~~

``s1.1_local_join``
^^^^^^^^^^^^^^^^^^^

With ``local_polygons``, the step joins the local polygons with the footprints, as
the section "Local inputs" states. A local inventory read by id is only logged, in
``local_records``, and without a local inventory the step does not run.

``s1.2_footprints``
^^^^^^^^^^^^^^^^^^^

The step gives each footprint its census block group and its plan area.
``CensusTractScraper`` gives each footprint the GEOID of the census block group
that holds the centroid of its outline, as ``BLOCKGROUP_GEOID``. The footprints
whose centroid lies on an edge or a corner shared by several block groups are
listed in the log ``footprint_ties``. A footprint outside every block group, or
one whose outline encloses no area, stops the run with ``ValueError``. Each
footprint also receives its plan area in square feet as ``PlanArea``. An
Overture footprint also receives the release and the datasets of its sources. A
local polygon keeps the ``footprint_release`` and ``footprint_datasets`` it gives.
The release, the datasets and the caller's ``footprint_provider`` make up
``FOOTPRINT_PROVENANCE_FEATURES``.

The step freezes the footprints as ``s1.2_footprints``, the one part of the
source labeled ``footprint``, which holds every building of the run and its
outline. Where a local inventory is given, the step freezes it as
``s1.2_local``, the one part of the source labeled ``local``. A local asset
in it takes its footprint's centroid as its coordinates, and a ``GrossArea``
it holds is copied to ``LocalGrossArea``, which the output keeps (see
``s6.2_gross_area``). On a local record of lodging or group quarters, a unit count is
a count of rooms or beds, and on a record of a nonresidential use it counts no
housing units. The unit budget reads neither, the output keeps both, and a notice
counts the records of each kind that hold one. The step files no row in the report.

The step reads each story count that the footprints state in ``NumberOfStories`` as a
whole number of one or more, or as missing. Text that is a plain decimal number, such
as ``'3'`` or ``'2.5'``, surrounding blanks ignored, is read as that number, and
other text, such as ``'1e3'`` or ``'nan'``, as no number. A number of one or more
that is not whole, such as 2.5, is rounded down, to 2. A value below one, infinite or
not a number is treated as missing, so that the building takes a story count as a
building without one does. A missing value, such as NaN, an empty string or a blank
one, stays missing. ``s2.2_nsi_join`` reads NSI's story counts by the same rule, and
so does this step for the ``num_floors`` of each part of a merged footprint, which
``stacked_floors`` and ``s6.2_gross_area`` read. A part whose floor count is not a
positive number takes the story count of its height, and its floor count is not
counted as a change. The log ``story_count_corrections`` lists each story count so
changed, a part's floor count among them: its ``source`` (``footprint`` or ``nsi``),
the ``id`` of the footprint or the part, or the NSI record's ``fd_id``, all as text,
the ``feature`` that held the value, the ``value`` given, as text, and the ``count``
written in its place, which is empty where the value was treated as missing. The
compilation issues one warning that counts these changes by source, a part's floor
count under the footprints, and the report's summary holds the same counts under
``story_counts``.

With ``merge_stacked``, which is off by default, ``StackedFootprintMerge``
first merges the stacked Overture footprints of one building, such as a podium
and the towers drawn on it, into one footprint, as the section "The method" of
``brails/aggregators/stacked_footprints/README.rst`` states. A footprint takes part
where its ``footprint_provider`` is ``overture``, it holds an ``overture_id`` and no
``FootprintEdit``, and, for a local polygon, no ``LocalHeight``. Every other local
polygon and every remainder of a cut outline passes through the merge as it is, and
the merge refuses any other footprint. Every later step reads the merged footprints
under their new geohash ids. With a local inventory, a footprint that the merge does
not join keeps its id, a local polygon's own id included, and only a merged footprint
takes a new one. The local records of a merged footprint's parts become one record,
as the section "Local inputs" states. A merged footprint takes the height of the
tallest of the footprints it merges, over the union of their outlines, so a story
count from that height is the tallest part's. ``s6.2_gross_area`` then adds the area
of each floor once, from the parts that reach it. The merge's table of the footprints
it merged, its log of ids and, for a merged footprint whose parts give different
floor counts, the plan area that reaches each floor count are written as the logs
``stacked_parts``, ``stacked_asset_ids`` and ``stacked_floors``, and a notice in the
report counts the merges. Without the option the footprints are taken as given, keyed
by the caller's asset ids.

The log ``stacked_floors`` holds rows for a merged footprint whose parts give at
least two different floor counts. A part's floor count is its local
``NumberOfStories``, or else its ``num_floors``, read by the rule above for a story
count of the footprints, or else the story count its height gives by the rule of
``s2.1_infer_story_counts``; a part without any has no known floor count. For each
floor count among the parts, in ascending order, one row holds the merged footprint's
``asset_id``, the count as ``floors`` and, as ``area_sqft``, the plan area in square
feet of the union of the parts that reach that count or have no known one. The first
row's area is the merged footprint's plan area. Where a part's floor count from its
``num_floors`` or its height exceeds the story count of the merged footprint's local
record, the building is compiled at the local story count, and the log
``stacked_local_fold`` holds a row of action ``capped`` for the part.

Where a census table of ``CompilerInputs`` is ``None``, ``ACSTableScraper`` reads it
from the Census Data API, from the ACS five-year release that the compiler's
``acs_vintage`` names. A table that is given is not requested, and given B25024 and
B25127 tables are used as they are. The requests cover every block group or tract of
each county that holds one of the footprints' block groups, so a single footprint
across a county line brings in the whole of that county. Reading a table needs a
Census API key, which ``find_census_api_key`` in ``brails/utils/census_api_key.py``
looks up. Before ``s1.2_footprints`` starts, ``compile`` asks the API whether it
accepts the key. Without a key, or with one the API refuses, the run stops there. The
year sampler receives the rows of B25034 for the footprints' block groups and their
tracts, whether the table is given or read, and every tract of B25127, whose county
totals it sums. The run stops if one of those rows holds an estimate the Census
Bureau does not publish. The report records the release among its settings and, in a
notice, the tables and the counties read, and it times the reading as
``s1.2_acs_tables``.

Where ``CompilerInputs.mh_park_points`` is ``None``, ``MobileHomeParkScraper`` reads
the mobile-home park points of HIFLD that lie within the unit budget's
``mh_park_radius_m`` of the footprints' bounding box, before ``s1.2_footprints``. The
read needs network access. The run passes the points' longitude and latitude to the
budget, as it does for an ``AssetInventory`` of points given in the field. A notice
counts the points, and the report times the reading as ``s1.2_mh_park_points``. The
archive names no release, and a later write replaces its points. The settings
therefore record the write that was read, and a run repeats exactly only with the
points given in ``CompilerInputs``.

``s2`` Observed values
~~~~~~~~~~~~~~~~~~~~~~

``s2.1_infer_story_counts``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

After ``s1.2_footprints``, before NSI's points are joined, the step computes the
story count that each footprint's height gives, and ``s2.3_rank_story_counts`` writes
these story counts after the join. The story counts of the heights depend only on
what the join does not change: each footprint's height, provider and sources, and a
local polygon's own height and its source. The step reads world 0's merged inventory
as the sources stand then. These sources hold one world, so the step gives the same
counts in every world. ``StoriesFromHeightInferer`` checks each footprint's height,
in the length unit the caller gives, and its verdicts are the log ``stories``. For
each footprint it accepts, it converts the height to a story count. The verdicts on
local heights and their story counts pass to ``s2.3_rank_story_counts``, which
completes them as the log ``local_heights``. The step freezes nothing and files no
row in the report.

``s2.2_nsi_join``
^^^^^^^^^^^^^^^^^

The step joins the NSI records to the footprints with ``NSIFootprintJoin``, which
takes the compiler's ``join_cap_m`` as its cap and measures distances in its
``projected_crs``. Before the join, the step reads each NSI record's
``NumberOfStories`` as ``s1.2_footprints`` reads a story count of the footprints, so
that every story count NSI gives the compilation is a whole number of one or more or
missing. The method, which record goes to which footprint and which record governs,
is stated in ``brails/aggregators/points_to_polygons/README.rst``. Where a local
inventory is given, the step passes ``local_occupancy``, which names each local
footprint whose record states a use. A record with an occupancy class is passed as
that occupancy class, a bare ``RES3`` included: the occupancy class ``RES3`` without
a subclass letter. A record without one is passed as its occupancy group
(``OccupancyGroup``) where that is ``NONRESIDENTIAL``, ``RES4``, ``RES5`` or
``RES6``. A record of the group ``HOUSING`` or of no group is passed as the occupancy
class whose band holds its unit count, or as ``HOUSING`` where that unit count is
flagged as a minimum or where the record states the group ``HOUSING`` and no unit
count. The join's README sorts uses into three tiers: housing, lodging and group
quarters, and nonresidential uses. On a footprint it names, the join *masks* the NSI
records of a tier other than the record's: a commercial NSI record inside a local
house, for one. A masked record gives the footprint no occupancy class, unit count,
story count, area or value, though ``NSIOccupancyClass`` and ``NSIRecords`` can still
name it, and the log ``join_masked``, written with any local inventory, lists the
masked records, which the report's section ``local`` and its notice count as masked
NSI points with their housing units. Their housing units reach no building. The
census counts of the block group still include them, so ``s3.3_unit_budget`` can
place them on other footprints, and they are lost where no footprint can take them.

The join returns the values of each footprint in two inventories. One holds the
values as the NSI records state them, and it is frozen as ``s2.2_nsi_join``, the one
part of the source labeled ``nsi``. These values include the story count and building
type of the footprint's governing record, its occupancy class where the footprint
takes that of the governing record, and, where one record states them, the gross area
and the replacement cost. The other inventory holds the values the join computes: the
occupancy class of the band of a footprint's summed housing units, such as ``RES3C``
for three ``RES3A`` records of 2 units each, a unit count that gives a record without
a positive ``NumberOfUnits`` the midpoint of its occupancy class, and the sums of the
areas and replacement costs of several records. It is frozen as ``s2.2_derived``, a
part of the source labeled ``derived``. A ``GrossArea`` in either inventory is copied
to ``NSIGrossArea``, which ``s6.3_replacement_cost`` divides by. The join's links,
unlinked records and counts of records by branch are the logs ``join_links``,
``join_unlinked`` and ``join_branch_counts``.

The step passes the join each footprint's plan area and the story count it holds
before the join (one that the local record or the footprint states, or else one that
a local height or a footprint height gives), the floors of a merged building, and the
least gross area of a housing unit, the compiler's ``min_unit_area_sqft``,
300 square feet unless set otherwise, so that the join reads each footprint's
*capacity*, the housing units its gross area holds, cuts NSI's units above it and
lets a walking NSI point of two units or more, other than a ``RES2``, join only a
footprint with room for its units, as the section "The capacity and the cut" of the
join's README states. A footprint without such a story count takes that of its
governing NSI record. Where a local inventory is given, the step also passes the unit
count of each local record of housing that holds one, which counts against the
footprint's room, and the join cuts no unit count of that footprint. A walking NSI
point that no footprint within the cap both accepts and has room for is in
``join_unlinked`` with the reason ``no_room_within_cap``, and its units are not among
the units the footprints of its block group hold. A cut unit count is derived, coded
``R``, with a ``derived`` row under ``s2.2_nsi_join`` in every world, and so is the
occupancy class that follows it where the join writes one: two ``RES3A`` records of 2
units each on a footprint whose gross area holds 1 unit give ``RES1`` with 1 unit.

Then a local unit count above the capacity of its footprint is cut in the same way,
never below one unit, and a local occupancy class whose least unit count the capacity
does not hold is lowered to the occupancy class the capacity holds: a ``RES3C`` of 8
units on a footprint of one story and 1,550 sq ft becomes a ``RES3C`` of 5 units, and
a ``RES3D`` of 12 units on 2,110 sq ft a ``RES3C`` of 7. This cut reads the record's
own unit count, on ``RES1``, ``RES3A`` to ``RES3F``, a bare ``RES3`` or a record of
the group ``HOUSING`` or of no group, and only where the footprint holds a story
count: the story count passed to the join, or else NSI's. The cut values are frozen
as ``s2.2_unit_cut``, a part of the ``derived`` source, except the occupancy class of
a record without an occupancy class of its own or of a bare ``RES3``, which
``s2.2_count_class`` holds. The local values they replace are withheld in
``s2.2_withheld``, and the unit count NSI states for the footprint in
``s2.2_withheld_join``, each with a ``withheld`` row under ``s2.2_nsi_join`` in every
world. The log ``unit_cut`` holds one row per cut, of this step, of
``s3.2_unit_cut`` and of the local records that ``s3.3_unit_budget`` passes as claims
(see below): the ``asset_id``, the ``world``, empty for a cut of this step, which
holds in every world, the ``stage``, the ``origin`` of the values cut (``nsi`` or
``local``), the occupancy class and unit count before and after the cut
(``class_before``, ``units_before``, ``class_after``, ``units_after``), the
``capacity``, and whether the cut value was ``written``, false only where the join
leaves a cut unit count unwritten. The report's summary counts these cuts, and the
walking NSI points left unlinked for lack of room, under ``unit_maximum`` (the
section "The summary" of ``brails/compilers/README.rst``).

Where a local record holds no occupancy class, no occupancy group other than
``HOUSING`` and a unit count not flagged as a minimum, the step gives it the
occupancy class whose band holds that unit count, as the join does for NSI's unit
counts: a unit count of 5 gives ``RES3C``. A bare ``RES3`` whose unit count is not
flagged as a minimum takes its occupancy class in the same way, from its own unit
count or, where it holds none, from the unit count NSI states for its footprint.
These occupancy classes are frozen as ``s2.2_count_class``, a part of the ``derived``
source, and each bare ``RES3`` they replace is withheld in the record
``s2.2_withheld``, with a ``withheld`` row under ``s2.2_nsi_join`` in every world. A
record whose only occupancy is the group ``RES4``, ``RES5`` or ``RES6`` takes that
occupancy class in ``s2.2_group_class``, another part of the ``derived`` source. The
step files no other row in the report.

A footprint whose only housing record in NSI holds one unit takes the occupancy class
``RES1`` of a single-family house, or ``RES2`` where that record is a mobile home,
however large the footprint is and whatever other records it holds. A large
footprint of this kind can be a mixed building whose housing units NSI records as
one, or a building of another use.

``s2.3_rank_story_counts``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Right after the join, the step writes the story counts of ``s2.1_infer_story_counts``
and ranks them against NSI's, deciding which of the two each footprint keeps. It
writes them where no source holds one and, as the next paragraph states, in place of
NSI's story counts except on a single-family house of four stories or fewer and, from
a local height, on every occupancy class. The step reads each footprint's occupancy
class as it was before the cuts of ``s2.2_nsi_join``, so that a building the cut
makes ``RES1`` keeps the story count it would have kept uncut.

Like ``s2.1_infer_story_counts``, the step reads world 0's merged inventory and gives
the same counts in every world. Each story count of a height is kept as
``StoriesFromHeight``. That count becomes the footprint's ``NumberOfStories`` where
no source holds one. The count of a footprint height also replaces a story count from
NSI, except on a footprint of the occupancy class ``NSI_STORIES_CLASS``, the
single-family house, whose NSI story count is kept up to ``NSI_STORIES_MAX``, four
stories. On such a footprint NSI's story count above four is not used: the footprint
takes the story count of its height where it has one, and otherwise it leaves this
step without a story count and takes one as a building without a story count does, at
the early draw, ``s3.1_story_draw``. A notice counts these footprints. A local story
count is never replaced. The counts are frozen as ``s2.3_rank_story_counts``, a part
of the ``derived`` source, and the NSI counts replaced or not used as the record
``s2.3_withheld``. The report holds a ``withheld`` row under
``s2.3_rank_story_counts`` for each of these NSI counts, in every world. The step
excludes no building.

A local polygon that gives a height of its own, ``LocalHeight`` in meters, takes its
story count from that height where the local record states no story count. Its
``height_source`` names the scale, one of those packaged with
``StoriesFromHeightInferer``. ``s2.1_infer_story_counts`` computes the story count,
and this step writes it as ``StoriesFromHeight`` and ``NumberOfStories``, coded
``R``. It replaces NSI's story count on every occupancy class, ``RES1`` included,
while a story count from a footprint height leaves NSI's story count of four or fewer
on ``RES1`` in place: a ``RES1`` with NSI's 1 story and a local height of 6.0 m on
the scale ``sbfo_1.1_roof_mean`` takes 2 stories. The NSI story count so replaced is
withheld with the others, its report rows giving the reason that the local height
gives the story count, and it is not counted among those above four. A height whose
story count exceeds the most its scale trusts, or whose ``height_source`` names no
packaged scale, gives no story count. The log ``local_heights``, written with any
local inventory, lists every local height: the ``asset_id``, the height as
``local_height_m``, its ``height_source``, the inferer's ``diagnosis`` and
``detail``, the story count it gives as ``stories``, ``written``, whether that story
count became ``NumberOfStories``, and ``replaced``, ``nsi`` where it replaced NSI's
story count. A notice counts them.

``s3`` Housing units
~~~~~~~~~~~~~~~~~~~~

``s3.1_story_draw``
^^^^^^^^^^^^^^^^^^^

The step gives every footprint that still holds no story count one, in each world,
before the unit budget runs, so that every building reaches the budget with a story
count, from which the budget computes its gross area. It reads world 0's merged
inventory after ``s2.3``. It runs ``ObservedDonorImputer`` with the compiler's
settings on those footprints, without their occupancy class, unit count or
residential status, so that the occupancy class does not rank the donors, and it
keeps only the story count. The imputer's own status round filters the donors, as in
``s4.1_imputation``, by the residential status it draws. The donors are those of
``s4.1_imputation``. Where the footprint holds an occupancy class of its own, a drawn
story count that this occupancy class makes implausible (see "Pair re-draw" below) is
refused. So is a story count with which that occupancy class and a local
``BuildingType`` of the footprint yield no structure type, unless the footprint
holds a ``StructureType``. A footprint without an occupancy class of its own is not
checked here, since the class it would be checked with is not the one it keeps.
Where the unit budget gives it an occupancy class, it keeps the drawn story count,
which no check reads, and it is excluded where that pair leaves its local building
type no structure type. Elsewhere ``s4.1_imputation`` copies its occupancy class and
story count together and checks them. The compiler asks
``HazusEQStructureTypeInferer.yields_structure_type``, which reads the completed
tables of the study area's state, the within-type splits and the fallbacks for a
building type from the local inventory. Where the footprint holds a year, it reads
that year's era and the design level the footprint holds, or else the one that the
design level inferer of ``s5.1`` gives the year. Without a year it accepts any era,
and any design level unless the footprint holds one. This is the *structure type
check*. After a refusal the imputer's repair tries other donors, up to
``max_attempts``. A footprint whose repair finds none keeps its first draw, and where
that leaves it no structure type, it is excluded where its structure type is drawn
(``s5.1`` or ``s5.3``). A building that passes the check without a year can still be
excluded there, where the year that ``s4.2`` or ``s5.2`` gives it later selects an
era or a design level without a structure type, since no step draws that year again.
A footprint with no donor within the imputer's cap or in its block group takes the
nearest donors at any distance, in a second run of the imputer without a cap. The log
``story_draw`` holds the rows of both runs, as the log ``imputer`` holds those of
``s4.1``: the rows of the status round, which copy no value, and those of the draw,
with the column ``any_distance`` true for the second run.

The drawn story counts are frozen after the budget, as the part ``s3.1_story_draw``
of the ``imputed`` source: in each world, the drawn story count of each footprint
that holds an occupancy class after the budget there and that the budget does not
pass on there (see ``s3.3_unit_budget``). The other footprints take their story count
in ``s4.1_imputation``, together with their occupancy class from the same donor where
they hold none. Where the study area holds no observed donor at all, a footprint
without a story count keeps none, its unit counts are not cut, the budget reads its
plan area at one story, and a notice counts these footprints. The step excludes no
building.

``s3.2_unit_cut``
^^^^^^^^^^^^^^^^^

The step cuts, in each world, the unit counts and occupancy classes of buildings
whose story count was drawn, as ``s2.2_nsi_join`` cuts the others, on the capacity
that the drawn story count gives. It cuts a local unit count as ``s2.2_nsi_join``
does, and a unit count the NSI join wrote, stated or computed, for a footprint
without a story count, which the join could not cut. A value it changes is coded
``I`` and can differ by world. The values are frozen as ``s3.2_unit_cut``, a part of
the ``imputed`` source, and the values they replace, in the worlds where they are
replaced, as the record ``s3.2_unit_withheld`` and, for NSI's unit count beneath a
local one, ``s3.2_unit_withheld_join``. The report holds a ``withheld`` row under
``s3.2_unit_cut`` for each replaced value in each world where it is replaced. A claim
of ``s3.3_unit_budget`` is not cut here. The step excludes no building.

``s3.3_unit_budget``
^^^^^^^^^^^^^^^^^^^^

The step reads world 0's merged inventory after ``s2.3``, with each world's story
counts of ``s3.1_story_draw`` and values of ``s3.2_unit_cut``, and the source of each
footprint's occupancy class. A footprint has an observed occupancy class when
the local inventory, NSI, the NSI join's derived values or the occupancy classes that
``s2.2_nsi_join`` derives from local values give it one. With a local inventory, the
step also gives the budget its *claims*: local records whose unit count, and in some
cases occupancy class, the budget sets (see "Local inputs" below). The other
footprints are the budget's targets. ``ACSUnitBudget``, configured by the compiler's
``budget_options``, distributes among the targets and the claims the housing units
that table B25024 counts in their block group, less the units of the footprints that
already have an occupancy class, as ``brails/inferers/acs_unit_budget/README.rst``
states. Near a mobile-home park point, it makes some footprints mobile homes. It
converts only targets and footprints whose single-family occupancy class came from
NSI or the join, other than claims. It converts no footprint whose occupancy class
``s2.2_nsi_join`` derives from a local value, no footprint whose local unit count
``s2.2_nsi_join`` cuts, and no footprint whose values ``s3.2_unit_cut`` cuts. It
gives other targets a residential occupancy class and a unit count, and it passes on
the targets that it does not make dwellings. With a local inventory, the step names
two kinds of target: records that state no use and records of the group
``NONRESIDENTIAL``, each without an NSI occupancy class. The budget ranks the first
ahead of every other target, and it never makes the second dwellings.

The step calls the budget once per world, with the story counts of that world, those
of ``s3.1_story_draw`` included, and the values of ``s3.2_unit_cut`` in that world.
To judge how many units a footprint can hold, the budget takes the gross area the
compiler gives it: the plan area of the footprint's outline times its story count, or
for a merged footprint the area of its floors, as ``s6.2_gross_area`` computes it,
and the plan area alone for a footprint without a story count. A ``GrossArea`` that
NSI, a local inventory or the footprints give is not read for it. The compiler's
``min_unit_area_sqft``, 300 square feet unless set otherwise, is the least gross area
of a housing unit, and ``budget_options`` may not hold it. Before each call, a claim
is cut to the capacity of its footprint in that world: a unit count flagged as a
minimum becomes at most the capacity, never below one unit, and a claim none of whose
occupancy classes has a least unit count within the capacity takes the occupancy
class the capacity holds. A ``RES3D`` without a unit count on a footprint that holds
7 units is a ``RES3C`` claim, and a bare ``RES3`` on one that holds 1 unit a ``RES1``
claim of one unit. The occupancy class so replaced is withheld, with the reason that
the occupancy class is lowered to the occupancy class whose least unit count its
gross area holds, and each claim cut gives a row of the log ``unit_cut`` in that
world. A footprint without a story count is not cut. Since the story counts and so
the gross areas can differ between worlds, so can the dwellings and the units each
bin places.

The compiler gives the budget a ``threshold_sqft`` of 0, and ``budget_options`` may
hold neither ``threshold_sqft`` nor ``drop_without_acs``, so the budget drops no
footprint, whatever its plan area. In a block group with B25024 counts, a small
footprint that the budget makes no dwelling is passed on like a larger one, and
``s4.1_imputation`` gives it the occupancy class of a donor outside ``RES1`` to
``RES3F``, with the story count it lacks. Small footprints without a dwelling
therefore stay in the compiled inventory as buildings without housing units, of a
lodging or nonresidential occupancy class. Many of them are accessory buildings,
such as garages and sheds, which a compilation cannot tell apart from other small
nonresidential buildings by their plan area alone.

In a block group without B25024 counts, the budget decides no target's residential
status. ``s4.1`` decides it in each world, so it can differ between worlds.

The step freezes two stages, and a third with a local inventory. ``s3.3_withheld`` is
the record of the occupancy classes the mobile-home rule replaces and of the local
values that a claim replaces, each withheld from its source in the worlds where it is
replaced, and ``s3.3_withheld_join`` the record of the join's values that a claim
replaces. ``s3.3_unit_budget`` is a part of the ``imputed`` source and holds the
budget's values in each world. The report holds a ``withheld`` row under
``s3.3_unit_budget`` for each replaced value in each world where it is replaced. The
budget's logs are ``budget``, ``budget_diagnostic``, ``budget_gaps`` and
``budget_nonresidential``, which hold the rows of every world's budget with the
column ``world``; ``budget_nonresidential`` names each footprint passed on and the
world. Where the footprints of a block group cannot hold the housing units the census
counts, or the buildings those units need, a notice in the report says how many
housing units, mobile homes included, found no footprint and how many of the
buildings found none, in how many block groups and, with a boundary, in how many of
them with footprints inside it and with how many of those units. The census counts
housing units by the number of units in their building, and the buildings are those
the units need at the middle of each size bin. The log ``budget_gaps`` lists them.
Where claims take units beyond the census counts of their size bins, another notice
gives how many local records do, how many such units they take and in how many block
groups, and ``budget_gaps`` records them under ``units_beyond_census``. Each count in
these notices is its largest value in any one world.

``s4`` Completion
~~~~~~~~~~~~~~~~~

``s4.1_imputation``
^^^^^^^^^^^^^^^^^^^

The step fills the occupancy class, the unit count and the story count that are still
missing. The observed donors are the footprints that have an observed occupancy class
and hold a story count in the merged inventory that ``s3.1_story_draw`` reads, before
any story count is drawn, except a claim whose occupancy class the budget replaces,
such as a bare ``RES3``, since that occupancy class is not known before the budget,
and a claim whose occupancy class the cut before the budget lowers. A drawn story
count therefore makes no donor. A claim donates no unit count, since its unit count
before the budget is missing or a minimum. Nor does a donor whose occupancy class is
not a residential occupancy class, since its unit count counts rooms, beds or nothing
the compiler reads. Every other footprint is a target, holding in each world its
values in that world's merged inventory after ``s3.3_unit_budget``.
``ObservedDonorImputer``, with the settings of "The imputer's settings" above, copies
each of those three features that a target lacks from one observed donor in each
world, as the section "Donors" of ``brails/compilers/README.rst`` describes. For a
target whose residential status the budget decided, the imputer takes that status
from the budget: false where any world's budget passed it on, and true where every
world's budget made it a dwelling or a mobile home or took it as a claim. The status
matters only in a world whose budget passed the target on, where it is false
whatever the number of worlds, so it ties no world's values to another's. For the
other targets, the imputer's own status round decides it, in each world: a first draw
from the donors within the cap that gives the target a residential status. A target
that a local record names ``NONRESIDENTIAL`` draws only from the donors whose
occupancy class is of the nonresidential tier, which excludes lodging (``RES4`` to
``RES6``). Where none lies within the cap or in its block group, the target takes
neither an occupancy class nor a story count it lacks, and
``s5.2_nonresidential_year`` excludes it as ``missing_input``. The imputer checks
each copy for an implausible pair of occupancy class and story count (see "Pair
re-draw" below) and, for a target with a local ``BuildingType``, with the structure
type check (see ``s3.1_story_draw``). It gives a target whose copy fails these checks
a repair draw of up to ``max_attempts`` attempts, 5 unless ``imputer_options`` sets
another, each with a donor other than the rejected one and those already tried, and
each checked again. A target whose repair finds no donor that passes keeps its first
values. An implausible pair then stays, since ``s4.3`` only logs a pair with an
imputed member, and a target left without a structure type is excluded where its
structure type is drawn.

A target with an observed occupancy class that is not a residential occupancy class
keeps no imputed unit count. A target whose donor is a claim holds no unit count, and
so does a target whose residential occupancy class comes from the footprints, that
the budget leaves without units and that no donor gives one. A target of such an
occupancy class whose donor has another one can copy a unit count outside its range.
A target of a residential occupancy class that holds no unit count in a world, or
holds there one that it copied from a donor and that lies outside the range of its
occupancy class, takes there the midpoint unit count of its occupancy class, rounded
to whole units (``WHOLE_UNIT_MIDPOINTS`` in ``brails/utils/unit_count_rules.py``),
cut to the capacity of its footprint with its story count in that world, never below
one unit, with a ``derived`` row in the report. A unit count that the target copied
within the range of its occupancy class is cut to the same capacity where it exceeds
it, with a ``derived`` row as well. Where the count after the cut lies below the
least unit count of the occupancy class, the occupancy class becomes the occupancy
class the capacity holds: a ``RES3E`` target on a footprint that holds 5 units takes
``RES3C`` and 5 units. An occupancy class the target held of its own is then withheld
in the record ``s4.1_withheld``. A target without a story count has no capacity: the
midpoint it takes is not cut, and neither is a unit count it copied within the range.

The values are frozen as ``s4.1_imputation``, a part of the ``imputed`` source, and
the imputer's draws are the log ``imputer``. The step excludes no building.

The run then freezes the view ``s4.1_view``. From the imputer's logs it freezes the
computed stage ``s4.1_donors``, which ``s6.3_replacement_cost`` reads: in each world,
the donor of the story count where the building kept the story count of
``s3.1_story_draw`` and that donor's occupancy class is of the building's tier there
(housing, lodging or nonresidential), no donor where the building kept that story
count from a donor of another tier or of none, and otherwise the donor whose values
``s4.1`` copied to it.

``s4.2_residential_year``
^^^^^^^^^^^^^^^^^^^^^^^^^

The step runs world by world on the world's realization of ``s4.1_view``.
``ACSYearBuiltSampler`` is fitted on that realization from tables B25034 and
B25127 and configured by the compiler's ``sampler_options``. It draws a
construction year for each building of a residential occupancy class that
has none, from the census tables of the building's block group and tract, as
``brails/inferers/acs_year_built_sampler/README.rst`` states. Its fits are
the log ``year_fit``. The years are frozen, over the worlds, as
``s4.2_residential_year``, a part of the ``drawn`` source.

The sampler refuses a building whose unit count is missing or unusable, or
whose block group the census tables do not cover. Such a building is
excluded from the world under ``s4.2_residential_year``, as
``missing_input``.

``s4.3_pair_redraw``
^^^^^^^^^^^^^^^^^^^^

The step runs world by world on the world's merged inventory after ``s4.2``,
excluded buildings included. In each implausible pair of occupancy class and
story count, ``PairRedraw`` replaces the member that came from NSI, as the
section "Pair re-draw" below states. It draws new values from the observed
donors of the world's realization of ``s4.1_view``, with the imputer of
``s4.1``. The step gives ``PairRedraw`` the structure type check (see
``s3.1_story_draw``) as its ``check``. The step freezes three stages over the worlds:
the record ``s4.3_withheld`` of the values replaced, the part ``s4.3_pair_redraw`` of
the re-drawn values in the ``imputed`` source, and the part ``s4.3_derived`` of the
story counts from the footprint height that replace NSI's, in the ``derived`` source.
Under ``s4.3_pair_redraw``, the report holds a ``withheld`` row for each value
replaced and a ``redrawn`` or ``derived`` row for each new value. The re-draw's plan
and outcomes are the log ``pair_redraw``. The step excludes no building. After it, no
step changes a story count.

``s5`` Structure
~~~~~~~~~~~~~~~~

``s5.1_structure``
^^^^^^^^^^^^^^^^^^

The step runs world by world on the world's merged inventory after ``s4.3``,
and it skips the buildings already excluded from the world. The design
level and the structure type go to the buildings that hold a construction
year by then: those that ``s4.2`` gave a year and those whose year comes from
the local inventory. The height class goes to every building that holds a
structure type. The step runs five operations in this order, each filing its
rows under its own report stage.

The design level. ``HazusEQDesignLevelInferer``, with the compiler's
``design_level_method``, ``state`` and ``seismic_zone``, derives a design
level from the construction year for each building that has a year and no
design level. A building it refuses is excluded under ``s5.1_design_level``.
The design level inferer in BRAILS refuses a building only for a missing or
unreadable year, such as a local ``YearBuilt`` that is not a number, and the
step files that refusal as ``missing_input``. The step files an infeasible
refusal, which that inferer does not give, as ``missing_input`` too. The
composed screen files such a refusal as ``undetermined`` instead (see "The
exclusion category" below).

The composed screen and the resolution loop. Each building that has a year
and no structure type passes through ``ComposedScreen`` and
``ResolutionLoop``, as the sections "Composed screen" and "Resolution loop"
below state. The screen asks the design level and structure type inferers
whether they can accept the building. Where the structure type inferer
refuses it because of a building type that NSI gave, the loop withholds that
type and screens the building again. The report holds the loop's
``withheld`` and ``restored`` rows under ``s5.1_resolution``. It files an
exclusion under the report stage of the check that refused the building,
``s5.1_design_level`` or ``s5.1_structure_type``, or under ``s5.1_resolution``
where the loop acted and the building was refused again.

The structure type. ``HazusEQStructureTypeInferer`` draws a structure type
for each building the loop admits, from the completed West Coast tables of
the Hazus manual. A general building type the building holds, such as NSI's
building type ``W``, restricts the draw to its structure types. Where the weights
give that building type no weight in the building's cell, the draw takes the
*within-type split* of that type from the 7.0 edition of the manual, where
``get_hazus_west_coast_within_type_splits`` holds one, whatever the source
of the building type, as the section "Within-type splits" of
``brails/inferers/hazus_inferer_earthquake/README.rst`` states. A ``RES1`` of
building type ``C`` therefore draws ``C2`` whatever the building's year, and NSI's
``C`` on a ``RES1`` is not withheld. A ``RES3`` building whose housing records in NSI
are all mobile homes keeps the building type of its governing record, ``MH`` where
NSI gives the code ``H``, so it draws the structure type ``MH`` where the tables give
``MH`` weight on ``RES3``, as the West Coast tables do at one to three stories. At
four stories and above they give ``MH`` no weight, and the resolution loop withholds
the building type.

The height class. ``HazusEQHeightClassInferer`` gives a height class to each
building that holds a structure type and no height class, whether this step
drew the structure type or the building already held it. A building whose
structure type has no height class in Hazus gets none. The inferer refuses a
building whose structure type is not a Hazus structure type, such as a local
``W1X``, or whose story count is missing or not a whole number of one or
more where its structure type needs one. Such a building is excluded under
``s5.1_height_class``, as ``missing_input``.

The W1 carve-out. The carve-out applies in the state ``CARVE_OUT_STATE``
under the design level method ``CARVE_OUT_METHOD``, which are the state and
the edition of Table C-10 of the Hazus manual. There, a building whose
structure type this step drew as W1 and whose design level this step derived
as Pre-Code is raised to Moderate-Code, as that table assumes. The report
holds a ``derived`` row under ``s5.1_carve_out`` for each such building.

A building without a construction year therefore receives only a height
class in this step, and only where it holds its own structure type. A
building excluded within the step keeps what the step gave it before the
refusal, such as a design level derived before its height class was refused.
The design levels, height classes and carve-out levels are frozen, over the
worlds, as ``s5.1_derived``, a part of the ``derived`` source, and the
structure types as ``s5.1_structure``, a part of the ``drawn`` source. The
loop's counts per world are the log ``resolution``. The run then freezes the
view ``s5.1_view``.

``s5.2_nonresidential_year``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Steps ``s5.2`` and ``s5.3`` run together, world by world, on the world's
realization of ``s5.1_view``. ``s5.2`` gives a construction year to each
building that is not excluded from the world and has no year, where the
building's occupancy class is missing or is not one of the residential
occupancy classes. ``ResidentialNeighborYearSampler``, with the ``k`` and
``cap_m`` of the imputer of ``s4.1``, copies to each such building the year
of a nearby residential building that holds one in that world, as
``brails/imputers/residential_neighbor_year_sampler/README.rst`` states. Its
picks are the log ``neighbor_year``. The years are frozen, over the worlds,
as ``s5.2_nonresidential_year``, a part of the ``imputed`` source.

The sampler refuses a building that has no occupancy class, or that has no
residential building with a year within ``cap_m`` or in its block group.
Such a building is excluded from the world under
``s5.2_nonresidential_year``: as ``missing_input`` where it has no occupancy
class, and as ``no_plausible_value``, with the sampler's diagnosis
``no_donor``, where it has no such neighbor.

``s5.3_nonresidential_structure``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The step runs the five operations of ``s5.1`` for the buildings that ``s5.2``
gave a year, on the same realization with those years written in. It files
its rows under report stages of its own, ``s5.3_design_level``,
``s5.3_resolution``, ``s5.3_structure_type``, ``s5.3_height_class`` and
``s5.3_carve_out``, so the report keeps the buildings of ``s5.3`` apart from
those of ``s5.1``. A building that one of the operations refuses is excluded
from the world under the report stage of that operation, in the same
category as in ``s5.1``. The structure types are frozen as
``s5.3_nonresidential_structure``, a part of the ``drawn`` source, and the
design levels, height classes and carve-out levels as ``s5.3_derived``, a
part of the ``derived`` source. The loop's counts per world are the log
``nonresidential_resolution``. The step runs inside the loop of ``s5.2`` over
the worlds, and the report times it in each world under its own label.

``s6`` Derived values
~~~~~~~~~~~~~~~~~~~~~

``s6.1_schema_check``
^^^^^^^^^^^^^^^^^^^^^

Steps ``s6.1`` to ``s7.1`` run world by world on one merged inventory of the
world's sources, which ``s7.1`` completes. Before the first of these merged
inventories, right after ``s5.3``, the run freezes six records of withheld
values. Each removes from every later merged inventory a value that a later
step replaces, and each is named by the step whose value takes its place:

- ``s6.2_withheld_local``: a local ``GrossArea``;
- ``s6.2_withheld_join``: the ``GrossArea`` of the NSI join, one record's
  ``GrossArea`` or the sum of several;
- ``s6.2_withheld_footprint``: a ``GrossArea`` the footprints carry;
- ``s6.3_withheld``: the join's ``ReplacementCost`` of each building without a
  local one;
- ``s6.4_withheld``: NSI's ``BuildingType``;
- ``s6.4_withheld_footprint``: a ``BuildingType`` the footprints carry.

Every step before ``s6.1`` merged its sources before these records existed.
The structure type draw therefore reads these values, and so does
``s6.3_replacement_cost`` when it computes its rates, since it reads ``s5.1_view``.
The unit budget reads none of them (see ``s3.3_unit_budget``). The local and NSI
gross areas stay in every merged inventory as ``LocalGrossArea`` and
``NSIGrossArea``.

``s6.1`` checks every building not yet excluded from the world against the Hazus
input schema of the damage and loss model library, ``DLML_DATASET``. The schema
states the features the assessment reads and the values it accepts, such as the
design levels it accepts for each structure type. A building the schema refuses
is excluded from the world under ``s6.1_schema_check``, as ``fails_schema``,
with the diagnosis ``invalid`` and the schema's messages as the detail. The
messages are the log ``schema_check``, and the report's summary holds the
dataset and the number of buildings refused in each world. The schema reads
none of ``GrossArea``, ``ReplacementCost`` and ``BuildingType``, which the next
steps give, so the check does not depend on them.

``s6.2_gross_area``
^^^^^^^^^^^^^^^^^^^

The step computes, in each world after the check, the gross area of every
building of ``s5.1_view``, excluded buildings included, from the world's
realization of ``s5.1_view``. ``footprint_gross_area`` of the replacement cost
imputer's module gives the plan area of the footprint's outline times the
story count in that world, or the plan area alone where the building has no
positive story count. The area therefore differs between worlds where the
story count does. For a merged footprint with rows in the log ``stacked_floors`` and
a positive story count, the area adds each floor once: the floors that every part
reaches cover the merged outline, and each floor above covers only the parts that
reach it and the parts of no known floor count. The tallest parts take the building's
story count, and the other parts keep their floor counts, capped at it, so the area
never exceeds the plan area times the story count. ``gross_area`` of
``brails/utils/unit_count_rules.py`` computes this area. The unit budget of
``s3.3_unit_budget`` reads its capacity from this same area, with each world's story
count. ``s6.3`` and ``s7.1`` read each world's areas as the step gives them, and the
areas of every world are frozen as the computed stage ``s6.2_gross_area`` after the
last world (see ``s7.1_output``). The log ``gross_area`` names for each building and
world whether its area came from the story count (``stories``), from the floors of
the parts (``parts``) or from the plan area alone (``plan_area``). A building that
``s6.1`` excludes from a world keeps its row there. The step excludes no building.

``s6.3_replacement_cost``
^^^^^^^^^^^^^^^^^^^^^^^^^

The step gives every building of ``s5.1_view`` its replacement cost in the
world, excluded buildings included. ``ReplacementCostImputer`` takes the
``k``, ``cap_m`` and distance weights of the imputer of ``s4.1``. It reads the
world's realization of ``s5.1_view`` and the donors of ``s4.1_donors``. It
computes each building's replacement cost as a rate per square foot times
its gross area of ``s6.2_gross_area`` in the world, as
``brails/imputers/replacement_cost/README.rst`` states. A building takes its
own rate where it has one. Otherwise it takes the rate of the donor that
``s4.1_donors`` names in the world: the donor of the story count where the building
kept the story count of ``s3.1_story_draw`` and that donor's occupancy class is of
the building's tier there, no donor where the building kept that story count from a
donor of another tier or of none, and otherwise the donor whose values ``s4.1``
copied to it. Where it names none, or the donor has no rate, the building takes the
rate of a nearby building of the same occupancy class. A rate is a replacement cost
divided by ``NSIGrossArea``, the ``GrossArea`` of the building's NSI records. The
replacement cost is NSI's, the join's sum of NSI's or a local one. A local
``ReplacementCost`` therefore gives a rate only to a building whose NSI records state
a ``GrossArea``, and a local ``GrossArea`` enters neither a rate nor the area a rate
multiplies. The step keeps a local ``ReplacementCost`` as it is. Where a local
``ReplacementCost`` gives a rate, that rate also serves each building that takes its
rate from the local building.

A building not yet excluded for which the imputer finds no donor is excluded
from the world under ``s6.3_replacement_cost``, as ``no_plausible_value``, with
the diagnosis ``no_donor``. A building not yet excluded has an occupancy class,
which the schema requires, and a footprint that encloses an area, so the step
files no other outcome. A building that the step left without a replacement
cost for want of an occupancy class or of an area would be excluded as
``missing_input``, with the diagnosis ``invalid``. The imputer gives no other
outcome without a value; one would be filed as ``no_plausible_value``, with
``infeasible``. A building excluded earlier is not filed again. The imputer's
log is the log ``value``, and the replacement costs that are not local ones are
frozen, over the worlds, as the computed stage ``s6.3_replacement_cost`` (see
``s7.1_output``).

``s6.4_building_type``
^^^^^^^^^^^^^^^^^^^^^^

The step gives every building without a local ``BuildingType``, excluded
buildings included, the building type of its structure type in the world: ``W``,
``S``, ``C``, ``M`` or ``MH``. The building type follows the pairing of
``get_hazus_general_type_membership`` in
``brails/inferers/hazus_inferer_earthquake/hazus_rulesets.py``, the same pairing
that the structure type draw restricts itself with. A building without a
structure type gets no building type. NSI's building type, which the draw read,
is not written. A local building type is kept. A building not yet excluded whose
local building type is not the building type of its structure type in a world,
such as a local ``W`` beside a ``C1``, is excluded from that world under
``s6.4_building_type``, as ``conflict``, with the diagnosis ``infeasible``. The
structure type draw keeps to a local building type. A local building type can
therefore contradict only a structure type that the building held before the
draw: a local structure type, or one its footprint carries. Every earlier step
has run in that world by then, so such a building has served as a donor like any
other. The building types are frozen, over the worlds, as the computed stage
``s6.4_building_type`` (see ``s7.1_output``).

``s7`` Output
~~~~~~~~~~~~~

``s7.1_output``
^^^^^^^^^^^^^^^

The step writes the values of the last steps into the world's merged
inventory. Every building receives ``Excluded``, true where the report lists
it as excluded from the world, and the building type of ``s6.4_building_type``.
Each building not excluded that has no local replacement cost also receives its
replacement cost of ``s6.3_replacement_cost``, with its source code in the
source string. By ``OUTCOME_VALUE_CODES``, the code is ``R`` for a
replacement cost from the building's own rate and ``I`` for one from another
building's rate. Each building not excluded, one with a local
``ReplacementCost`` included, receives its area of ``s6.2_gross_area`` as
``GrossArea``.

A building excluded from the world receives no computed replacement cost and
no gross area there. It keeps a local ``ReplacementCost``, its
``LocalGrossArea`` and ``NSIGrossArea``, its local building type or that of its
structure type, and every other value its sources hold in that world.
Steps ``s5.1``, ``s5.2`` and ``s5.3`` gave it nothing in a world it was excluded
from before them, so a building excluded at ``s4.2`` has, for example, no
structure type drawn in that world.

Last, every building not excluded must hold each property of
``DEFAULT_PROPERTIES`` that applies to it: ``NumberOfUnits`` applies to the
residential occupancy classes only, and ``HeightClass`` to the structure
types for which Hazus defines one. A building that lacks one is a defect of
the run. The log ``MISSING_DEFAULTS_LOG`` names each such building, world and
property, a notice in the report counts them, and ``write`` refuses to write
the GeoJSON. The worlds are added one by one, with
``AssetInventory.add_world``, to the compiled inventory, which is frozen as
the view ``s7.1_output``. The computed stages ``s6.2_gross_area``,
``s6.3_replacement_cost`` and ``s6.4_building_type`` are frozen at the same
time, from the values ``s6.2`` to ``s6.4`` gave in every world. No step reads
them.

Frozen stages
-------------

The run freezes each stage once, under its name, in the order of the
subsections above, except the six records of withheld values, which it
freezes before ``s6.1``, and the computed stages of ``s6.2`` to ``s6.4``, which
it freezes with ``s7.1_output``. The names are the module's ``STAGE_``
constants. The stages fall into the four kinds that the section "Stages and
freezing" of ``brails/compilers/README.rst`` defines:

- Parts, each holding the values one step adds to one source:
  ``s1.2_footprints`` (``footprint``), ``s1.2_local`` (``local``),
  ``s2.2_nsi_join`` (``nsi``), ``s2.2_derived``, ``s2.2_count_class``,
  ``s2.2_group_class``, ``s2.2_unit_cut``, ``s2.3_rank_story_counts``,
  ``s4.3_derived``, ``s5.1_derived`` and ``s5.3_derived`` (``derived``),
  ``s3.2_unit_cut``, ``s3.3_unit_budget``, ``s3.1_story_draw``, ``s4.1_imputation``,
  ``s4.3_pair_redraw`` and ``s5.2_nonresidential_year`` (``imputed``), and
  ``s4.2_residential_year``, ``s5.1_structure`` and ``s5.3_nonresidential_structure``
  (``drawn``).
- Records: the records of withheld values ``s2.2_withheld``, ``s2.2_withheld_join``,
  ``s2.3_withheld``, ``s3.2_unit_withheld``, ``s3.2_unit_withheld_join``,
  ``s3.3_withheld``, ``s3.3_withheld_join``, ``s4.1_withheld``, ``s4.3_withheld`` and
  the six frozen right after ``s5.3``.
- Views: ``s4.1_view``, ``s5.1_view`` and ``s7.1_output``, the compiled
  inventory.
- Computed stages, whose values no merge takes: ``s4.1_donors``, the donors
  named from the logs of ``s4.1`` and ``s3.1_story_draw``, which ``s6.3`` reads; and
  ``s6.2_gross_area``, ``s6.3_replacement_cost`` and ``s6.4_building_type``, the
  gross areas, replacement costs and building types that ``s6.2`` to ``s6.4`` give,
  which the run freezes after ``s7.1`` and which no step reads.

Every part other than the footprints, and every record and computed stage other
than ``s4.1_donors``, holds each footprint's centroid as its coordinates. The
footprints, the views and ``s4.1_donors`` hold the footprint polygons. The run
ends with the manifest, which checks that no frozen stage changed after it was
frozen.

Possible worlds
---------------

A run computes the worlds 0 to ``n_worlds - 1``, numbered as the section
"Possible worlds" of ``brails/compilers/README.rst`` describes. The footprints, the
NSI values, the local values as the local inventory states them and the story counts
of ``s2.3`` are the same in every world. The values that the steps from ``s3.1`` on
draw or copy can differ between worlds:

- the story count that ``s3.1_story_draw`` draws, and the unit counts and occupancy
  classes cut to the capacity it gives;
- the occupancy class and unit count that the budget gives, and which targets it
  makes dwellings, and with it whether ``s4.2`` or ``s5.2`` gives the building its
  year;
- the values the imputer copies;
- the residential status of a target in a block group without B25024
  counts, and with it whether ``s4.2`` or ``s5.2`` gives the building its
  year;
- the construction year, and with it the design level, the structure type
  and the height class;
- the values of a re-drawn pair;
- the gross area, the replacement cost and the general building type that
  follow from these values.

A building can be excluded from some worlds and not others.

The draws are keyed by the building, the seed and the world, and a world's
values do not depend on how many worlds the run computes: world 2 of a run of
three worlds equals world 2 of a run of ten, and so do its exclusions. A run always
computes the worlds from 0. A single world ``w`` is therefore written from a run of
at least ``w + 1`` worlds, with ``write`` and its ``world`` argument.

Local inputs
------------

A local inventory holds values known locally, in one possible world.
``CompilerInputs.local_polygons`` selects how its records are read. By default they
are read by id: each record is keyed by the id of a footprint, and its geometry is
not read. With ``local_polygons=True`` they are read by polygon: each record is a
building with its own polygon, the footprint of that building, and the inventory need
not hold every building of the area, since ``CompilerInputs.footprints`` adds the
buildings it lacks. ``from_place`` sets ``local_polygons`` when given ``local``. The
records use the feature names of the compiled inventory, such as ``OccupancyClass``,
``NumberOfUnits`` and ``NumberOfStories``, and a record holds a feature only where
its value is known.

The compiler reads a value that BRAILS++ treats as missing (``None``, NaN, an empty
string or ``NA``) as no value, and the building then takes the feature from the next
source. In each merged inventory the sources take precedence in the order of
``PRECEDENCE``: local values first, then the footprints, NSI, the derived values (the
NSI join's sums and the values later steps compute from a building's other features),
the imputed values and the drawn values. A local value therefore stays in every
merged inventory, and no step replaces one with a value of its own. There are six
exceptions. The records of the parts that the stacked merge joins become one record,
which keeps only some of their values, as stated below. A bare ``RES3`` takes a
``RES3`` subclass, and a unit count flagged as a minimum on ``RES1``, ``RES3A`` to
``RES3F``, a bare ``RES3`` or a record of the group ``HOUSING`` or of no group is
replaced by the unit budget's unit count, which is at least as large, or equal to the
capacity of the building where the minimum exceeds it, as the table below states. A
local unit count of housing above the capacity of its footprint, the housing units
its gross area holds at ``min_unit_area_sqft`` per unit, is cut to it, never below
one unit, and a local occupancy class whose least unit count the capacity does not
hold is lowered to the occupancy class the capacity holds (``s2.2_nsi_join``,
``s3.2_unit_cut`` and ``s3.3_unit_budget``). A footprint without a story count is not
cut. From ``s6.1`` on, the merged inventory leaves a local ``GrossArea`` out, the
output's ``GrossArea`` is the area of ``s6.2``, and the local one is kept as
``LocalGrossArea``. And ``s7.1`` writes ``Excluded`` for every building in every
world, over a local one.

With ``local_polygons``, ``compile`` joins the local polygons with the footprints
before ``s1.2_footprints``. A footprint is left out where its outline equals a local
polygon's, where it carries the Overture id (``overture_id``) of a local polygon it
touches, or where the local polygons that touch it cover more than
``local_overlap_share`` of its area. That setting of the compiler defaults to
``DEFAULT_LOCAL_OVERLAP_SHARE``, 0.5, and must lie below the stacked merge's
``COPY_IOU``, 0.75. The stacked merge reads two outlines whose intersection over
union is ``COPY_IOU`` or more as copies and keeps one of them. Since the share of a
footprint that a polygon covers, their intersection over the footprint's area, is at
least their intersection over union, a setting below ``COPY_IOU`` lets the local
polygon join remove every footprint that copies a local polygon before the merge can
drop the polygon. Outlines are compared vertex by vertex, so a polygon that repeats
a vertex matches only by Overture id or by the share. A footprint without an Overture
id that contains a local polygon covering no more than ``local_overlap_share`` of it
stays, as a building beside the polygon. A local polygon is read by its outer ring:
its interior rings are not read, so its plan area is that of its outline, and what
lies inside the outline counts as covered. A polygon whose parts overlap once its
interior rings are left out, such as an island drawn inside a courtyard, is therefore
refused. Where a footprint is left out for its Overture id, as when the local
inventory holds its outline in pieces cut along parcel lines, each part of it that no
local polygon covers and that reaches ``DEFAULT_MIN_AREA_SQFT``, 450 sq ft, returns
as a footprint of its own, with the footprint's features and ``FootprintEdit`` set to
``remainder_of_cut_outline``. A part of that size that surrounds a local polygon does
not return, since a footprint holds no interior ring, and the notice of the join
counts it. The area of a part that does not return is counted in ``uncovered_sqft``
of the log ``local_overlaps``.

A local polygon takes the features of the footprint whose outline it repeats, or of
the footprint it touches whose Overture id it carries, such as the height, Overture's
building class and the sources. A footprint provider, Overture id, release, datasets,
``FootprintEdit``, sources or ``type`` that the record gives replaces the
footprint's. A polygon for which neither names a provider takes ``LOCAL_PROVIDER``,
``local``, and one for which neither gives a ``type`` takes ``building``. A local
polygon keeps the id of its record unless a footprint kept holds that id, and
``LocalAssetId`` holds the record's id either way. The log ``local_records``, written
in either reading, holds one row per record: its id (``local_id``), the asset id of
the building it reaches (``asset_id``), the asset id the join gives it
(``joined_asset_id``, the same but for a footprint the stacked merge joins), how it
was read (``reading``, ``id`` or ``polygon``), the footprint it is matched to
(``footprint_id``), the rule that matched them (``matched_by``: ``outline`` or
``overture_id``; both empty where no footprint matched a polygon, and ``matched_by``
empty where the record is read by id) and whether it took an asset id other than its
own (``rekeyed``). The log ``local_overlaps`` lists each footprint that the local
polygons touch or name by Overture id, with the share of it they cover and the rule
that removed it. The report's settings record ``local_overlap_share`` with any local
inventory, and the report times the join as ``s1.1_local_join``.

With ``local_polygons``, a ``height`` a local record gives, in meters, is kept as
``LocalHeight``, and its ``height_source``, which names the source and method of the
height, as ``LocalHeightSource``. The compiler renames them, since a feature named
``height`` is read as a height the footprint source gives. The polygon then takes
none of the footprint's ``height``, ``num_floors``, ``min_height`` and ``sources``.
``s2.1_infer_story_counts`` derives a story count from ``LocalHeight`` with the scale
that ``LocalHeightSource`` names, and a height without such a scale gives none, which
a notice counts.

Beside the local values, the compiler writes a few features of its own, which a local
inventory may not hold. They are listed in ``RESERVED_LOCAL_FEATURES``:
``BLOCKGROUP_GEOID``, the block group of the building; ``NSIGrossArea``, the gross
area of its NSI records; ``SourceString``, the source of each of its values; and
``LocalGrossArea``, the copy of a local ``GrossArea``. With ``local_polygons``, it
also writes ``LocalAssetId``, ``LocalHeight`` and ``LocalHeightSource``, which the
paragraphs above describe. A local value under one of these names would take the
place of the compiler's.

``OccupancyClass`` holds an occupancy class of the Hazus tables, a bare ``RES3``
included. The housing occupancy classes are ``RES1``, ``RES2``, ``RES3`` and
``RES3A`` to ``RES3F``. Where a building's occupancy class is unknown,
``OccupancyGroup`` can state its use: ``HOUSING`` for a building of dwelling units,
a mobile home included; ``RES4``, ``RES5`` or ``RES6`` for lodging or group
quarters; and ``NONRESIDENTIAL`` for any other use. Only the occupancy class
``RES2`` states that a building is a mobile home. Where a record holds both, the
occupancy class is read, and the occupancy group must agree with it: ``HOUSING``
with a housing occupancy class, ``RES4`` to ``RES6`` with the same occupancy class,
and ``NONRESIDENTIAL`` with any other occupancy class.

A story count ``NumberOfStories`` and a unit count ``NumberOfUnits`` are whole
numbers of 1 or more. A whole number held as a float, such as ``2.0``, is read as
that number. ``NumberOfUnitsIsMinimum`` is true or false. A unit count on a housing
occupancy class lies in the range of that occupancy class: one unit on ``RES1`` and
``RES2``, the band of the occupancy class on ``RES3A`` to ``RES3F``, and at least two
units on a bare ``RES3``. A unit count flagged by ``NumberOfUnitsIsMinimum`` is a
lower bound, so it may lie below that range but not above it: at least three units
agrees with ``RES3C``, whose band is 5 to 9 units, while at least two units
contradicts ``RES1``. A unit count on ``RES4``, ``RES5`` or ``RES6`` is a count of
rooms or beds and has no range, nor has a unit count on any other occupancy class or
on a record without one.

``compile`` checks a local inventory before any step runs. It refuses one that is not
an ``AssetInventory``, holds more than one possible world, an asset id that is not a
string, or a feature of ``RESERVED_LOCAL_FEATURES``. Where the local inventory is
read by id, it refuses a record whose id no footprint holds. Where it is read by
polygon, it refuses a record with vertices that are not lists of two finite
floating-point numbers, with vertices outside longitude and latitude, without a
polygon that encloses an area, or with a polygon that is not valid, such as one whose
outline crosses itself or is not closed, and two records whose outlines are equal. A
record built as an ``Asset`` with vertices outside longitude and latitude holds no
coordinates and is refused as one without a polygon. In both readings it refuses a
local inventory that holds an ``OccupancyClass`` that the Hazus tables do not hold,
an ``OccupancyGroup`` outside its five values or one that contradicts the record's
occupancy class, a story count or unit count that is not a whole number of 1 or more,
a ``NumberOfUnitsIsMinimum`` that is neither true nor false, or a unit count outside
the range of its housing occupancy class. Each message says why the local inventory
is refused. The compiler repairs no record. ``from_place`` keeps the records of each
source whose outline has its centroid in the area read, and only then checks them, so
no check reaches a record whose centroid lies outside it. A polygon whose outline
crosses itself can have its centroid outside the area read while the outline lies in
it, and it is then left out without a word.

The compilation reads a record's occupancy class, occupancy group and unit count
together, in ``s2.2_nsi_join`` and ``s3.3_unit_budget``, as the table below states.
The unit budget takes a claim's units from the census counts of its block group where
they leave units for it, and otherwise gives it units beyond the census, as the
section "Claims" of ``brails/inferers/acs_unit_budget/README.rst`` states. A
*minimum* is a unit count that ``NumberOfUnitsIsMinimum`` flags as a lower bound. A
unit count NSI states for a footprint is one the NSI join writes from the counts that
every housing record states, not a total it fills at the midpoint of an occupancy
class.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Local record
     - Read as
   * - **With an occupancy class.** The unit count is the record's own or, where it
       has none, the one NSI states for its footprint.
     -
   * - ``RES2`` with a unit count, or ``RES1`` or ``RES3A`` to ``RES3F`` with a unit
       count that is not a minimum
     - that occupancy class and that unit count
   * - ``RES1`` or ``RES3A`` to ``RES3F`` with a minimum
     - a claim of that occupancy class, with at least the minimum and the least unit
       count of the occupancy class: a ``RES3C`` flagged at 3 takes at least 5 units
   * - ``RES1``, ``RES2`` or ``RES3A`` to ``RES3F`` without a unit count
     - a claim of that occupancy class
   * - bare ``RES3`` with a unit count that is not a minimum
     - the occupancy class whose band holds the unit count
   * - bare ``RES3`` with a minimum
     - a claim of the ``RES3`` subclasses whose greatest unit count, if they have
       one, is not below the minimum, with at least the minimum
   * - bare ``RES3`` without a unit count
     - a claim of ``RES3A`` to ``RES3F``
   * - any other occupancy class
     - that occupancy class. A unit count is kept and not read.
   * - **Without an occupancy class, of the group** ``RES4``, ``RES5``, ``RES6``
       **or** ``NONRESIDENTIAL``.
     -
   * - ``RES4``, ``RES5`` or ``RES6``
     - that occupancy class. A unit count is kept and not read.
   * - ``NONRESIDENTIAL``
     - the occupancy class of its nonresidential NSI records, or, without one, a
       target that the budget never makes a dwelling and whose donor at
       ``s4.1_imputation`` is of the nonresidential tier. A unit count is kept and
       not read.
   * - **Without an occupancy class, of the group** ``HOUSING`` **or of no
       group.** The unit count is the record's own.
     -
   * - a unit count that is not a minimum
     - the occupancy class whose band holds the unit count
   * - a minimum
     - a claim of the occupancy class the NSI join writes for the footprint where
       that occupancy class can hold the minimum, and otherwise of those of ``RES1``
       and ``RES3A`` to ``RES3F`` whose greatest unit count, if they have one, is not
       below the minimum, with at least the minimum
   * - the group ``HOUSING`` and no unit count
     - the occupancy class and unit count the NSI join writes where NSI states a
       unit count. Where the NSI join writes an occupancy class and no unit count, a
       claim of that occupancy class, which over several NSI records is the
       occupancy class whose band holds the sum of their unit counts, each at the
       midpoint of its occupancy class, and without an occupancy class of the NSI
       join, a claim of ``RES1`` and ``RES3A`` to ``RES3F``.
   * - no group and no unit count
     - the values of its NSI records, or, without an NSI occupancy class, a target
       that the budget ranks ahead of every footprint the local inventory does not
       hold

Each outcome of a housing occupancy class in the table is then cut to the capacity of
the footprint, as ``s2.2_nsi_join``, ``s3.2_unit_cut`` and ``s3.3_unit_budget``
state. A count of rooms or beds and a unit count on another occupancy class are not
cut. Where a claim, a cut or a derived occupancy class replaces a local value or a
value of the NSI join, the value is withheld from its source, with a ``withheld`` row
in the report, as those steps state.

With ``merge_stacked``, the records of the footprints that the stacked merge joins
become one record of the merged footprint, which is one building whatever uses its
records state. A record on a drawing that the merge drops as a copy goes to the
drawing kept and folds with its record by the same rules. The occupancy class,
occupancy group and unit count of the merged record come from the records of the
highest tier they state: housing, then lodging (``RES4`` to ``RES6``), then
nonresidential. The records of a lower tier lose their occupancy class, occupancy
group and unit count, so that a hotel's rooms are not added to the units of the
apartments stacked on it. The *head* of a merged footprint is the footprint that
holds the others of its stack, or the drawing kept of a set of copies. The *lead
record* is the head's record where it is of the highest tier, and otherwise the
record of that tier on the largest part.

A single record of the highest tier keeps its occupancy class and unit count as
given. Where two or more housing records meet, their unit counts are summed where
every one states one, a ``RES2`` without a unit count counting as one unit, and the
sum is a lower bound where one of the counts is. Where these records give different
occupancy classes, the merged record holds no occupancy class, and the compiler
derives one from the summed unit count as for any unit count without an occupancy
class: a ``RES1`` of 1 unit and a ``RES3A`` of 2 units give 3 units and ``RES3B``.
Where they share an occupancy class and the sum lies outside its range, the occupancy
class gives way to the unit count in the same way. Where a record states no unit
count, the merged record keeps the occupancy class the records share, without a unit
count, or, where their occupancy classes differ, takes the occupancy class and unit
count of the lead record. Among lodging records, the occupancy class is the one the
records share, or else the lead record's or the first one stated, and the counts of
rooms or beds are summed where each record states one. Among nonresidential records,
the occupancy class is the lead record's or else the first one stated, and the unit
count is the lead record's. The merged record holds an occupancy group only where it
holds no occupancy class. Its story count is the largest, and every other value is
that of the head's record, or else of the largest part whose record holds one. A
status such as ``YearBuiltStatus`` comes with the value it qualifies, and a summed
unit count takes the status its records share, or ``derived``. Read by polygon, a
merged footprint's ``LocalAssetId`` holds the ids of its records, sorted and joined
by ``;``.

The log ``stacked_local_fold``, written with a local inventory and ``merge_stacked``,
has one row per local value that the merged record does not keep, with its
``action``, the merged footprint's ``asset_id``, the part's asset id before the merge
as ``input_asset_id``, the record's ``local_id``, the ``feature``, the ``value``
given and the value ``kept`` in its place, both as text. The actions are
``lower_tier`` for the occupancy class, occupancy group or unit count of a record of
a lower tier, with the flag and the statuses of these values; ``class_from_count``
for a shared occupancy class whose range the summed unit count leaves; and
``set_aside`` for any other value, differing housing occupancy classes included. A
row of the action ``capped`` names a part whose floor count exceeds the local story
count (see ``s1.2_footprints``). A notice counts the records on the assets of the
merge and the local values not kept.

Some local values act on more than their own feature:

- A local ``ReplacementCost`` is kept, and it gives the other buildings a rate
  only where the building's NSI records state a ``GrossArea``
  (``s6.3_replacement_cost``).
- A local ``BuildingType``, the general building type (``W``, ``S``, ``C``, ``M`` or
  ``MH``), restricts the structure type draw to the structure types of that building
  type, and it is written as it is. A local structure type is never re-drawn. The
  compiler names the buildings whose building type comes from the local inventory
  in the structure type inferer's ``trusted_building_type_assets``; the buildings
  whose building type comes from NSI or from a caller's footprints are not named.
  Where the weights give the building type none for the building's occupancy class
  and story band, the draw takes a within-type split where one is held, whatever the
  source of the building type, as ``s5.1_structure`` states. Where neither gives the
  building type weight, a ``RES1`` whose building type ``S`` comes from the
  local inventory draws from ``STRUCTURE_TYPE_FALLBACKS``, as the section "Building
  types without weight on RES1" of
  ``brails/inferers/hazus_inferer_earthquake/README.rst`` states. A building whose
  building type ``W`` comes from the local inventory draws at mid-rise the wood type
  of the low-rise cell of its occupancy class and era (``FALLBACK_STORY_BANDS``),
  except in an implausible pair such as ``AGR1`` at mid-rise and where neither the
  weights nor a within-type split of that cell gives wood weight, as on ``RES2`` and
  ``COM10`` (the section "Wood at mid-rise" there). A story count or an occupancy
  class that ``s3.1_story_draw``, ``s4.1_imputation`` or ``s4.3_pair_redraw`` draws
  or copies for a building with a local building type (at ``s3.1_story_draw``, only
  where the footprint holds an occupancy class of its own) is refused where the
  structure type check (see ``s3.1_story_draw``) refuses it, and another donor is
  tried, as those sections state. Not every draw is checked, and a building can still
  end excluded, as ``s3.1_story_draw`` states.

The report's summary holds a section ``local`` that counts what became of the local
records (the section "The summary" of ``brails/compilers/README.rst``), and a notice
gives its main counts. The section counts, record by record, the local values of the
default properties other than ``BLOCKGROUP_GEOID`` and ``SourceString``
(``LOCAL_REPORT_FEATURES``), so a record folded by the stacked merge counts its own
values. It compares the occupancy class, the unit count, the story count and the
general building type with NSI's values of the same building: the occupancy class of
the NSI point that governs the footprint, the sum of the unit counts that its housing
points state, where every one of them states one, and the story count and building
type the NSI join gives. NSI's year is a tract median and is not compared, nor is a
story count above ``NSI_STORIES_MAX`` that NSI gives a ``RES1``, which the
compilation does not use, nor any value of a footprint whose NSI points are all
masked. The section and the notice count the masked points and their housing units.
The section's unit counts keep the rooms and beds of lodging apart from housing
units, so that statistics on housing read ``RES1`` to ``RES3`` only.

These limits hold:

- A local ``BuildingType`` that names no Hazus general building type, such as
  ``RM`` or ``URM``, leaves the draw no structure type to choose. A building
  whose structure type would be drawn is then excluded as ``missing_input``
  under ``s5.1_structure_type`` or ``s5.3_structure_type``, in each world from
  which no earlier step excluded it.
- A local ``BuildingType`` that the tables give no weight for the building's
  occupancy class and story band, such as ``MH`` on a ``RES1`` or ``W`` on a
  ``RES2``, leaves the draw no structure type where neither a within-type split nor
  a fallback gives it one, as the sections "Building types without weight on RES1"
  and "Wood at mid-rise" of ``brails/inferers/hazus_inferer_earthquake/README.rst``
  state. The building is excluded as ``conflict`` under ``s5.1_structure_type`` or
  ``s5.3_structure_type``, in each world from which no earlier step excluded it.
- A local ``StructureType`` that is not a Hazus structure type, such as
  ``W1X``, is never drawn, so no draw refuses it. Where the building holds no
  height class, the height class operation of ``s5.1`` excludes it as
  ``missing_input``, with a construction year or without. Where the building
  also holds a local ``HeightClass``, ``s6.1_schema_check`` excludes it as
  ``fails_schema``. Either way, it is excluded in each world from which no
  earlier step excluded it.
- A local ``BuildingType`` that is not the building type of the building's
  structure type, a local one or one its footprint carries, excludes the
  building as ``conflict`` under ``s6.4_building_type``, in each world from
  which no earlier step excluded it.
- A local ``PlanArea`` is written as the output's ``PlanArea``, while ``s6.2``
  computes the gross area from the footprint's outline. A local ``Excluded``
  is overwritten by ``s7.1``.

Housing units placed and the census count
-----------------------------------------

A compilation gives a story count to every footprint it can before the unit budget
runs, and each building can hold one housing unit per ``min_unit_area_sqft`` square
feet of gross area, as the compilation computes it from the plan area and the story
count. A unit count above that capacity is cut, whether NSI or a local inventory
states it or a building copies it in ``s4.1_imputation``, and the occupancy class
follows the units that remain. No unit count is cut on a building without a story
count, and neither is a local count of rooms or beds or a local unit count of a use
other than housing. On a footprint whose local record is a mobile home (``RES2``),
a unit count the record states is one, which every capacity holds, and a larger
unit count that NSI's points give the footprint is cut where its story count is
drawn (``s3.2_unit_cut``), not where it is stated. A walking NSI point of two units
or more, other than a ``RES2``, joins only a footprint with room for all its units,
and stays unlinked where none within the distance cap that accepts it has room.

Units cut, and the units of a point left unlinked, return to the census counts that
the unit budget places. The budget places them only as far as the census count of
their size bin in the block group goes, and only on a building with room for them.
Units of the census count that no building of the block group has room for are left
unplaced, and the report counts them by block group under ``over_capacity``. A
compilation can therefore hold fewer housing units than the census counts in a block
group.

The census counts that the budget places are estimates from a sample of the American
Community Survey. In each block group the budget places at most the units by which
the estimate exceeds the units of the buildings with an observed occupancy class, and
none where the estimate falls short. An estimate that runs high therefore adds units
to place, and one that runs low removes none. Over all 2,166 block groups wholly
inside eleven cities of the San Francisco Bay Area, the estimate of all housing units
lies 0.9 percent above the 2020 census count. Because this rule keeps the units of a
high estimate and drops the shortfall of a low one, the units left unplaced gather
where the estimate runs high: where this was measured, the estimate in those block
groups exceeded the 2020 count by 11.5 percent. There NSI also placed housing units
in buildings that the local data recorded as hotels, as owned by a government or as
commercial. The budget neither counts nor places housing units on such buildings, so
the census units housed there were left unplaced too.

Block groups
------------

``CompilerInputs.block_groups`` holds one polygon per census block group, with a
``GEOID`` column, as a TIGER/Line file holds them. Without it, ``TIGERLineScraper``
reads the block groups that intersect the footprints' bounding box from the
TIGER/Line files of the compiler's ``block_group_vintage``, before
``s1.2_footprints``. The read needs network access. The report's settings record the
release, a notice names the states read, and the report times the reading as
``s1.2_block_groups``. The tables of an ACS release count the block groups of its
decade's census, and a GEOID can carry over from one decade to the next with a
changed boundary. Where the run reads both the census tables and the block groups, it
therefore refuses a ``block_group_vintage`` whose decade differs from that of
``acs_vintage``. Give the polygons to avoid the download, or give nothing. Either
way, every footprint must lie in a block group.

A boundary
----------

``CompilerInputs.boundary`` is a place to compile inside the area the footprints
cover, a Shapely Polygon or MultiPolygon in longitude and latitude whose holes are
kept. A building's values depend on the other buildings of its block group and on
donors within the imputer's ``cap_m``, so the footprints are given for an area around
the place, and the buildings around it are compiled for the sake of those inside.
``buffer_m`` states how far the area reaches past the place, and ``boundary_record``
where the boundary comes from. The report's settings record both, with the boundary
as a GeoJSON geometry.

Right after ``s1.2_footprints``, ``compile`` marks the footprints whose centroid, as
``s1.2_footprints`` computes it, lies strictly inside the boundary. ``find_inside``
in ``brails/utils/region_filter.py`` holds this rule, which ``filter_to_region``
applies too. A run with no footprint inside stops there with ``ValueError``. The
report records the footprints inside, and a notice is added where ``buffer_m`` is not
given or is less than the donor cap. Every step then runs on every footprint, and the
frozen stages and the manifest cover them all.

The result's ``inventory`` holds the buildings inside the boundary, its
``area_inventory`` every building, and its ``boundary_assets`` the ids of the
footprints inside. Its report's summary counts the actions, exclusions and schema
refusals of the buildings inside, holds the number of footprints inside and outside
as ``boundary``, and says in a notice which of its counts are of the inside.
``write`` saves the buildings inside, with their report rows and that summary, and
refuses a file for a missing default property of those buildings only. With
``keep_outside=True`` it saves every building and every row. The logs that
``detailed=True`` saves hold every building either way, since several of them are
keyed by block group.

A compilation from a place
--------------------------

``CompilerInputs.from_place`` gathers the inputs of a place, and the compiler's
``compile_place`` compiles them in one call. The place is a name with its state,
looked up among the census places and counties by ``CensusBoundary``, or in
OpenStreetMap with ``place_source='osm'``; a ``RegionBoundary``; or a Shapely
polygon. ``from_place`` takes these steps, the quick ones and the likely failures
first:

1. It asks the Census Data API whether it accepts the key, before any download, since
   the compiler reads the census tables with it.
2. It reads the boundary, from the TIGER/Line files of ``block_group_vintage`` for a
   census name, and finds its state. A census boundary lies in the state its record
   names; another boundary lies in each state that holds at least
   ``STATE_AREA_SHARE`` of its area. It first refuses a boundary that encloses no
   area, or that lies in no state or in two. Then, without ``compiler``, it refuses a
   state the compiler cannot take, and with it, what the compiler's ``check_state``
   refuses, in this order: a state other than the compiler's, and a state it cannot
   take with its zone.
3. It widens the place, together with the block groups with land that overlap it, by
   ``buffer_m``, and refuses that area read where it intersects more than
   ``max_block_groups`` block groups.
4. Given ``local``, one or several inventories or GeoJSON files, it cuts each source
   to the area read on its own, reading each file once. It refuses a source of more
   than one possible world, since a local value is the same in every world. It also
   refuses sources that declare different ``vector_features``, an id found in two
   sources and a record of the area read that is not a building with a valid polygon
   (see "Local inputs"). A source that is neither an inventory nor a path, and a path
   that is not a file, are refused before the Census API key is checked.
5. It reads the Overture footprints of the area read once, keyed by geohash. The
   place and the block groups that hold a footprint inside it, widened by
   ``buffer_m``, make the area compiled. Footprints outside it are left out, and so
   are those in no block group, with a notice. A notice also names a building inside
   the place whose block group has no land and may reach past the area read. Given
   ``local``, the local records of the area compiled that lie in a block group are
   kept and combined into one inventory, a notice per source counts them, and the
   inputs set ``local_polygons``.
6. It reads the NSI points of the area compiled, widened by ``DEFAULT_JOIN_CAP_M``,
   and asks for them under the SimCenter names.

The inputs carry the boundary, ``buffer_m``, the record of where the boundary comes
from, the state, the area compiled as ``area``, ``merge_stacked`` set on, and the
notices, which the report lists. The block groups are those of the area read. Without
``read_census``, the census tables and the park points are left for the compiler to
read. With it, the inputs hold them, read around the footprints and the local records
together, so that ``compile`` finds all it would read and a compilation of the same
inputs, kept for example with ``pickle``, makes no request to the Census Data API or
the HIFLD archive, unless a remainder of a cut outline lies in another county. The
report of such a compilation names the release and the write read in its notices, not
among its settings. A compiler built without a state or ``merge_stacked`` applies the
inputs'. The docstring of ``compile_place`` states what it adds to the two calls.

The written file
----------------

``CompilationResult.write`` writes the compiled inventory as GeoJSON, one
feature per building with its asset id and its footprint. Without
``world``, it writes every world the run computed, and a property whose
value differs between worlds holds a list of values, one per world in world
order. Given ``world``, it writes that one world alone. A one-world file
leaves out a property whose value is ``None`` in that world, so its buildings and
properties are the same whatever number of worlds the run computed. A building
excluded from every written world is not written. A building excluded from some of
them is written only with ``keep_partly_excluded``, which also writes ``Excluded``.
Such a building may lack its default properties in the worlds it is excluded from.
With ``integer_ids`` the file takes the form the R2D tools read: the features are
numbered within each value of ``type``, which each footprint must carry, and each
building holds its asset id as ``unique_id``. After a compilation with a boundary,
the file holds the buildings inside it unless ``keep_outside`` is given (see "A
boundary" above).

Each building holds the properties of ``DEFAULT_PROPERTIES`` that apply to
it, the features listed under "The inventory and its inputs" above.
``extra_properties`` adds other features of the compiled inventory, or, with
``ALL_PROPERTIES``, every one of them except ``Excluded``, which only
``keep_partly_excluded`` writes. Among them are the footprint's own features
and its provenance, such as ``footprint_provider`` and ``height``; the values
the NSI join adds, such as ``NSIOccupancyClass``, ``NSIRecords``,
``NSIReach`` and ``NSIGrossArea``; ``StoriesFromHeight``; and
``LocalGrossArea``. An extra property changes no value of a default one. A
building's ``ReplacementCost`` divided by its ``GrossArea`` is the rate per
square foot that ``s6.3_replacement_cost`` gave it, except for a building that
keeps a local ``ReplacementCost``, whose rate the step computes from
``NSIGrossArea``.

The files of a write
~~~~~~~~~~~~~~~~~~~~

``write`` names each file it saves beside the GeoJSON after the stem of the GeoJSON's
path, its file name without the extension: given ``out/berkeley.geojson``, it saves
the summary as ``out/berkeley_report_summary.json``. A call whose ``world`` or
``extra_properties`` is refused writes nothing. Otherwise a call writes these files:

The path given (``<stem>.geojson`` in the example)
    The buildings, as stated above. Every call writes it, unless it refuses the file
    (see "A refused file" below). It is written under a temporary name that then
    replaces the file.
``<stem>_report_summary.json``
    The report's summary, whose keys the section "The summary" of
    ``brails/compilers/README.rst`` lists. Its counts of actions and exclusions are
    those of the written worlds, and its notices, timings and schema check those of
    every world the run computed. Every call writes it.
``<stem>_report_exclusions.parquet``
    The report's exclusion rows of the written worlds: each excluded building with
    its reason in each written world, whether or not the GeoJSON holds the building.
    Every call writes it.
``<stem>_manifest.json``
    The manifest: the digest of each frozen stage, in the order the stages were
    frozen. Every call writes it last. A call that finds a frozen stage changed after
    it was frozen raises ``RuntimeError`` in its place, once the other files are
    written.
``<stem>_report.parquet``
    The report's action rows of the written worlds, as the section "Rows" of
    ``brails/compilers/README.rst`` states. A call writes it with ``detailed=True``,
    and a refused call without it too.
``<stem>_<name>.parquet``
    The log ``<name>`` of the result's ``logs``, one file for each log the result
    holds, such as ``<stem>_gross_area.parquet``, ``<stem>_local_records.parquet``
    of a local inventory and ``<stem>_local_overlaps.parquet`` of one read by polygon
    (see "Local inputs" above). A log with a ``world`` column keeps the rows of the
    written worlds and its rows without a world, which hold in every world, and a log
    without one is written whole. A call writes the logs with ``detailed=True``, and
    a refused call without it too. The result holds every log in memory either way.

After a compilation with a boundary, the GeoJSON, the summary and the report rows
hold the buildings inside it unless ``keep_outside`` is given, and the logs hold
every building (see "A boundary" above).

What a call removes
~~~~~~~~~~~~~~~~~~~

Before it writes anything, a call removes the files of action rows and of logs at the
stem that it will not write, whoever wrote them. Every call removes
``<stem>_<name>.parquet`` for each name of ``LOG_NAMES``, every log a run can hold,
that its result does not hold. A call without ``detailed`` that is not refused also
removes ``<stem>_report.parquet`` and the files of every other name of ``LOG_NAMES``.
The stem then holds no action rows and no log beside the files of that call. A call
removes no other file, and it replaces the GeoJSON, the summary, the exclusion rows
and the manifest as it writes them.

A file that cannot be removed stops the call with ``OSError``, before it writes
anything, and the files removed before it stay removed. A call that fails after the
removal leaves the files it has written so far beside those an earlier call wrote,
less the removed files.

A refused file
~~~~~~~~~~~~~~

``write`` refuses the GeoJSON when the log ``MISSING_DEFAULTS_LOG`` names a default
property that a compiled building lacks in a written world (see ``s7.1_output``).
After a compilation with a boundary, only the buildings inside it count, unless
``keep_outside`` is given. A refused call writes the summary, the exclusion rows, the
action rows, every log the result holds and the manifest, whatever ``detailed`` says,
since the action rows and the logs show how a building came to lack the property. It
then raises ``RuntimeError``, whose message counts the missing values by property and
names up to ten of them, and it writes no GeoJSON. A GeoJSON that an earlier call
wrote at the path stays there.

Scope
-----

The compiler draws structure types from the completed West Coast tables, so
its constructor accepts only states of that region with a RES1 distribution.
It checks the buildings against the one input schema ``DLML_DATASET``, and
the W1 carve-out of ``s5.1`` applies only in ``CARVE_OUT_STATE`` under
``CARVE_OUT_METHOD``.
``merge_stacked`` merges Overture footprints only; the section ``s1.2_footprints``
states which local polygons and remainders it passes through. A local inventory
holds one possible world. The implausible pairs of occupancy class and story count
are those of the West Coast tables, as the section "Pair re-draw" states. Small
footprints without a dwelling, many of them garages and sheds, stay in the compiled
inventory and take the occupancy class of a lodging or nonresidential donor, with a
story count they lack, and that donor's replacement cost per square foot, as the
subsections ``s3.3_unit_budget`` and ``s6.3_replacement_cost`` state.

Pair re-draw
------------

``PairRedraw`` reads a merged inventory and finds the assets whose occupancy
class and story count form an implausible pair, such as a ten-story
agricultural building. For each, it decides from the sources of the two
values which one gives way, and it replaces or re-draws that value. The
re-draw takes an inventory of one possible world. The names of its actions
and the columns of its plan and log are constants in ``pair_redraw.py``
beside this page. This section states which pairs are implausible, which
value gives way, and how the re-draw runs.

Pairs and their sources
~~~~~~~~~~~~~~~~~~~~~~~

The re-draw reads the occupancy class from ``OccupancyClass`` and the story
count from ``NumberOfStories``, the default feature names. The count is read
by ``get_hazus_story_count``, as the structure type inferer reads it, so a
count stored as ``'10'`` reads as 10. An asset whose occupancy class is not
a string, or whose count that function refuses, forms no pair. The re-draw
leaves such an asset unchanged, and the structure type inferer refuses it.

Each count falls in one of the three story bands of the Hazus Appendix A
tables, which ``get_hazus_sampling_height_bands`` returns and the plan's
``band`` column prints: ``low_rise`` for 1 to 3 stories, ``mid_rise`` for 4
to 7 and ``high_rise`` for 8 or more. An occupancy class and a count form an
implausible pair when ``is_implausible`` finds the occupancy class and the
count's band in ``IMPLAUSIBLE_PAIRS``. That list holds RES2 and AGR1 in
``mid_rise`` and ``high_rise``, and IND1 to IND4, IND6, EDU1, GOV2 and REL1 in
``high_rise``. ``get_hazus_story_count`` and
``get_hazus_sampling_height_bands`` are in ``hazus_rulesets.py``, and
``is_implausible`` and ``IMPLAUSIBLE_PAIRS`` in ``hazus_table_completion.py``,
both in ``brails/inferers/hazus_inferer_earthquake/``.

The count the footprint height gives, the height count, comes from
``StoriesFromHeightInferer.stories_of``. An NSI story count is corroborated
when the height count falls in the same story band. The asset has no height
count wherever ``StoriesFromHeightInferer.check`` would not return ``OK``:
among other cases, where the height is missing, not a positive finite number or
one value per world, where the inferer's table of meters per story has no scale
for the footprint provider or the height's source, and where the count exceeds
the most stories the inferer trusts from that source.

The re-draw reads the codes of the occupancy class and the story count from
the asset's source string (see the section "The source string" of
``brails/compilers/README.rst``). It never changes a value from a local or
footprint source, the sources of ``FIXED_SOURCES``. A pair with a local or
footprint occupancy class is only logged, whatever the source of its count.
A derived story count is the one ``StoriesFromHeightInferer`` gives from the
footprint height or the local height, so it is kept like a local one. An imputed
value is left to the validation that ``ObservedDonorImputer.impute_stage`` runs, when
given ``validate``, on the values it copies. That validation can re-draw a
target it rejects, so a pair with an imputed member is only logged. That
leaves the pairs with an NSI occupancy class. Of these, an NSI story count
gives way where the height count falls in another story band, and the
occupancy class is then re-drawn only if the pair stays implausible at that
count. Where the height gives no count, the occupancy class and the NSI
count are re-drawn together. In every other case the occupancy class gives
way.

The action table
~~~~~~~~~~~~~~~~

Each row names the sources of the occupancy class and the story count and the
action the plan records for them, as its ``action`` column prints it. In the
last row the occupancy class may come from NSI, a local or footprint source, or
imputation.

=========  ============================  ====================================
Occupancy  Story count                   Action
class
=========  ============================  ====================================
NSI        local, footprint or derived   ``redraw_occupancy``
NSI        NSI, corroborated             ``redraw_occupancy``
NSI        NSI, not corroborated, with   ``replace_stories``
           a height count that makes
           the pair plausible
NSI        NSI, not corroborated, with   ``replace_stories_redraw_occupancy``
           a height count that leaves
           the pair implausible
NSI        NSI, with no height count     ``redraw_pair``
local      local, footprint, NSI or      ``log_local``
           derived
footprint  local, footprint, NSI or      ``log_local``
           derived
imputed    local, footprint, NSI or      ``log_imputed``
           derived
any        imputed                       ``log_imputed``
=========  ============================  ====================================

``redraw_occupancy`` re-draws the occupancy class against the story count the
asset keeps. ``redraw_pair`` re-draws the occupancy class and the story count
together, from one donor. ``replace_stories`` puts the height count in place of
the NSI count and draws nothing, and ``replace_stories_redraw_occupancy`` does
the same and then re-draws the occupancy class against the height count.
``log_local`` and ``log_imputed`` change nothing.

Any other combination of codes on an implausible pair raises ``ValueError``: an
occupancy class that is derived, drawn or held by no source (``R``, ``D`` or
``-``), or a story count that is drawn or held by no source (``D`` or ``-``).

The procedure
~~~~~~~~~~~~~

The re-draw runs in two passes. ``plan`` lists the assets with an
implausible pair and the action the table above gives each, and ``redraw``
carries the actions out: it puts the height count in place of an NSI story
count, or draws new values for the asset from one observed donor (see the
section "Donors" of ``brails/compilers/README.rst``). ``redraw`` returns the
new values, the values they replace and a log, and leaves the inventory
unchanged.

``plan`` reads the inventory and changes nothing. It refuses an inventory of
more than one possible world, and it visits the assets in ascending order of
the asset id as a string. Every asset must carry a source string with one
code for each source feature, whether or not its pair is implausible. For
each asset with an implausible pair, the plan records one row of
``PLAN_COLUMNS``: the occupancy class and the story count as read, the count's
story band, the two source codes, the height count, whether the height count
corroborates the story count, and the action.

``redraw`` runs the plan and takes its rows in order. Where the action
replaces the story count, the height count goes into the result's
``derived`` values and the NSI count is withheld. Where the action re-draws,
the re-draw calls ``ObservedDonorImputer.draw`` once for the asset, and
``draw`` copies the re-drawn values from one observed donor. The imputer's
``pool`` builds the donor pool from the donors given to ``PairRedraw`` and
from the inventory, once for each call of ``redraw`` and only if some asset
is re-drawn. The draw runs in the world given to ``PairRedraw``, from
iteration 0, under purpose labels prefixed with ``PURPOSE_PAIR_REDRAW``, so
that its random numbers differ from those of the imputation step. The draw
is given the asset's residential status, and it may not change the asset's
local and footprint features. Once its attempts are spent, or no untried
candidate is left, it scans the nearest donors.

An asset is residential when its occupancy class is one of the residential
occupancy classes that "The inventory and its inputs" names. A candidate
donor passes when its values hold every re-drawn feature, its occupancy
class is a string with the same residential status as the asset, and its
occupancy class and the story count form a plausible pair. The story count
is the donor's own where the count is re-drawn, and the donor fails if
``get_hazus_story_count`` refuses it. Otherwise the count is the one the
asset keeps: its own, or the height count that replaces it. For a
residential asset, the donor's occupancy class must also agree with the
asset's unit count (``NumberOfUnits`` by default) under the count rule that
the NSI footprint join applies, ``point_class`` in
``brails/utils/unit_count_rules.py``. Under that rule a RES1 or RES3
occupancy class must be the occupancy class of the unit-count band the unit
count falls in, and a missing or non-positive count agrees with every
occupancy class. Given ``check``, a candidate must also pass it, called with the
asset id and the asset's features with the candidate's occupancy class and the story
count the test reads, as above, in place. The height count that replaces an NSI story
count is taken without a draw, so ``check`` cannot refuse it. Under
``replace_stories_redraw_occupancy`` it reads the height count with each candidate's
occupancy class.

A draw that finds a donor gives the asset new values for the re-drawn
features, and the values they replace are withheld, each with the label of
its source. A draw that finds none adds no new value, and a story count
already replaced stays replaced. If a donor's values lack a re-drawn
feature, which the test above rules out, ``RuntimeError`` is raised.

Every planned asset takes one row of ``LOG_COLUMNS`` in the log: its plan
row, which names the occupancy class it had, then the world and the draw's
outcome, attempts, iteration and donor. An asset that takes no draw is logged
with the outcome ``OUTCOME_LOGGED``, no attempts, no iteration and no donor.
The re-draw leaves the inventory unchanged, and the caller writes the result
into the sources as the ``PairRedrawResult`` docstring states. When the
sources are merged again, a re-drawn value carries the imputed code and a
height count carries the derived code.

Scope
~~~~~

The implausible pairs are those of the completed West Coast tables.
``IMPLAUSIBLE_PAIRS`` is a module constant, so a list for another region is
a change to the code, not an argument. A pair the re-draw only logs stays
implausible. The structure type inferer still draws a type for such an
asset under ``complete_tables=True``. Its tables give a distribution of
structure types for each cell, a combination of occupancy class, story band
(none for RES1) and, in the West Coast tables, era. The completed tables fill
the cells of those pairs that the Hazus manual leaves without a distribution,
which in the West Coast tables is every cell of every pair except the pre-1950
cell of ``AGR1`` in the mid-rise band.

A re-drawn asset keeps its other features, so a RES2 asset re-drawn to another
occupancy class keeps the year drawn for it as RES2.

A ``PairRedraw`` works on one world: the inventory it reads holds one
possible world, the donors are that world's observed donors, and its draws
run in the world it is given. Each world of a study takes its own
``PairRedraw``. The plan and the result do not depend on the order of the
inventory's assets.

Composed screen
---------------

``ComposedScreen`` asks the Hazus earthquake inference chain whether the
chain can accept an asset before a structure type is drawn for it. The chain
runs two checks. In the design level check, the design level inferer reads
``YearBuilt`` and writes ``DesignLevel``. In the structure type check, the
structure type inferer reads both features, with the occupancy class, the
story count and the building type. The report stages of the two checks are
``STAGE_DESIGN_LEVEL`` and ``STAGE_STRUCTURE_TYPE``, constants in
``resolution_loop.py`` beside this page. The screen reads an inventory of
one possible world, such as the realization that ``get_world_realization``
returns, and ``screen_inventory`` raises ``ValueError`` for an inventory of
any other number of worlds.

The procedure
~~~~~~~~~~~~~

The screen runs the two checks in the order the chain runs them and returns
a verdict for each asset: a pass, or the refusal of the first check that
refused it, with the features whose change would let that check produce a
value.

After checking that the inventory holds one world, ``screen_inventory`` passes
it to the design level inferer's ``check``. An asset the design level inferer
refuses keeps that refusal and is not screened further. Each other asset is
copied into a new inventory under its own id. Every copy is placed at
``SCREEN_COORDINATES``, since neither inferer reads a location. Where a copy
holds a construction year and no design level, the design level inferer's
``draw`` writes on the copy the level that the year implies. The structure
type inferer's ``check`` then runs over the copies, and an asset it refuses
receives that refusal. The screen writes on the copies only, so the
inventory it is given does not change. Each inferer's ``check`` runs once
per call. ``screen`` runs the same procedure on an inventory holding the one
asset under the id ``SCREEN_ASSET_ID``.

A refusal names each feature whose change alone would let its check produce
a value. These features are the ``resolvable_by`` of the inferer's diagnosis,
and the screen returns them as the verdict's ``candidates``, in the order
the inferer named them. Neither inferer of the chain names the design level.
If one did, the screen would return the construction year in its place,
since the level is derived from the year, listing the year once even where
the inferer also named it.

The exclusion category
~~~~~~~~~~~~~~~~~~~~~~

A refused asset that the caller excludes is filed under one of the categories
in ``EXCLUSION_CATEGORIES`` of ``hazus_eq_inventory_compiler.py``. The section
"Exclusion categories" of ``brails/compilers/README.rst`` defines each one. A
refusal with the diagnosis ``unsupported``, which an inferer gives for a
feature holding a list of values, is filed as ``unsupported``, and one with
the diagnosis ``invalid`` as ``missing_input``. An infeasible refusal, at
either check, is filed as ``conflict`` where the caller acted on a feature
the refusal named and the asset was refused again. The resolution loop below
is such a caller, but with the structure type inferer in BRAILS it never
reaches this case.

Any other infeasible refusal at the structure type check is classified by the
asset's cell: the combination of occupancy class, story band and, in the West
Coast tables, era that selects a distribution of structure types. The Hazus
manual prints that distribution for some cells, and BRAILS's completed tables
fill others. The structure type inferer's ``cell_fill`` and
``cell_is_unpublished`` report which applies. The refusal is
``no_plausible_value`` where the cell has neither a printed nor a filled
distribution. It is ``conflict`` where the cell has one, since the asset's own
features then rule out every structure type in it.

Any other infeasible refusal at the design level check is ``undetermined``.
The design level operation of ``s5.1_structure``, which runs the same inferer
outside the screen, files an infeasible refusal as ``missing_input``
instead. The design level inferer in BRAILS never refuses an asset as
infeasible.

Resolution loop
---------------

``ResolutionLoop`` decides, for each asset of one world's merged inventory,
whether the asset goes on to the structure type draw or is excluded from
that world. The loop has one action by which it can admit a refused asset:
it withholds the general building type, ``BuildingType``, where NSI holds
it. The source it acts on and the report stage it records under are
``WITHHELD_SOURCE`` and ``STAGE_RESOLUTION``, constants in
``resolution_loop.py``. The loop reads the realization of one world, as the
composed screen does, and ``resolve`` raises ``ValueError`` for an inventory
of any other number of worlds. The loop records its actions and exclusions
under the world of the screen's structure type inferer. A caller with
several worlds therefore builds a screen and a loop for each world, as the
compiler does. With its ``report_stages`` argument, the loop files the rows
of each of its report stages under another report stage. The compiler uses
this argument to file the rows of ``s5.3`` under that step's own report
stages.

The procedure
~~~~~~~~~~~~~

The loop screens the inventory once and admits every asset the screen
passes. Where a refusal other than an unsupported one names ``BuildingType``
among its candidates, and NSI gave the asset that type, the loop withholds the
type and screens the asset again, admitting it if it then passes. Every other
refused asset, and one still refused without its type, is excluded from the
world, and the report records each withholding and each exclusion.

``resolve`` first checks that the inventory holds one world and that
``building_type_sources`` gives a source for each asset that holds a building
type and for no other. It then screens the inventory once, through
``screen_inventory``. An asset the screen passes is admitted as it is, and
an asset refused as unsupported is excluded without action. Where another
refusal names ``BuildingType`` among its candidates and ``WITHHELD_SOURCE``
holds the type, the report records the type with the action ``withheld``,
and the asset is screened again without it. An asset that then passes is
admitted without the type. A type held by any other source is never
withheld, nor is one the refusal does not name.

A refused asset the loop did not act on is excluded under the report stage of
the check that refused it, in the category that the section "The exclusion
category" gives. An asset still refused once its building type is withheld
is the case the section "Scope" below describes. The report records its
building type again, with the action ``restored``. The asset's exclusion is
recorded at ``STAGE_RESOLUTION``, with a detail that holds both refusals, and
its category is ``conflict`` where the first refusal was infeasible. Every
exclusion records the world and the diagnosis and candidates of the first
refusal. Every ``withheld`` and ``restored`` row of the report holds the
world and the source.

Scope
~~~~~

The structure type inferer in BRAILS names ``BuildingType`` exactly when the
asset passes without it. With that inferer, withholding the type therefore
always admits the asset, and the ``restored`` path is not reached. The path
serves a structure type inferer for which the building type is a required
input, and BRAILS holds no such inferer. When the inferer cannot read a
building type, it refuses the asset as invalid and names no feature. The
type is then not withheld, and the asset is filed as ``missing_input``.
