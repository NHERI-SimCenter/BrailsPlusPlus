# Points to polygons

The classes in this folder place point assets, such as address points or records of
the National Structure Inventory (NSI), on polygon assets, such as building
footprints, and give each polygon the values of its points. The docstrings state what
each class takes and returns. This page explains how each class decides which polygon
receives a point and what the polygon receives.

| Class | Points | Points per polygon | What a polygon receives |
|---|---|---|---|
| [`BasicPointsToPolygonsAllocator`][The basic allocator] | Any point assets, such as address points | At most one | The features of its point |
| [`NSIFootprintJoin`][The NSI footprint join] | NSI records | Any number | An occupancy class, a unit count and other values derived from its records |

## The basic allocator

`BasicPointsToPolygonsAllocator` takes a polygon inventory and a point inventory. Its
`allocate` method writes the features of each matched point onto its polygon, in
place. A polygon receives at most one point, and a point goes to at most one polygon.
The allocator prints a warning and leaves out any asset of the polygon inventory
whose geometry is neither a polygon nor a multipolygon, and any asset of the point
inventory whose geometry is neither a point nor a multipoint.

The match runs in two passes:

1. **First pass.** A polygon takes a point that lies inside it. A point on the
   polygon's boundary does not count as inside. The allocator ranks every pair of a
   polygon and a point inside it by three keys, each breaking the ties of the one
   before: the polygon's area, smallest first; the point's distance to the polygon's
   centroid, shortest first; and the polygon and point ids. It then takes the pairs
   in that order and skips a pair whose polygon or point is already taken. So a point
   inside several polygons goes to the smallest of them that is still free when the
   allocator reaches its pair. A polygon that contains several points takes the free
   point nearest its centroid.
2. **Second pass.** This pass runs only when `buffer_dist` is above zero. The
   allocator grows each polygon still without a point by `buffer_dist` meters. It
   ranks every pair of a grown polygon and a free point inside it by the point's
   distance to the outline of the polygon before it was grown, shortest first, and
   then by the ids, and it takes the pairs as in the first pass. A polygon that took
   a point in the first pass takes none in the second. A larger `buffer_dist` can
   therefore place a point that a polygon outranked in the first pass only on a
   neighboring polygon that has no point of its own.

> [!NOTE]
> For example:
>
> - A footprint drawn around three attached houses, each with its own address point,
>   receives only the point nearest its centroid.
> - A small polygon lies inside a larger one, and two points lie inside both, one of
>   them at the center of the small polygon. The small polygon takes the point at its
>   center, and the larger polygon takes the other point.

When `use_convex_hull` is true, both passes use each polygon's convex hull in place
of its outline. The allocator measures areas and distances in a UTM zone estimated
from the polygons.

The allocator writes every feature of a matched point except its `id` to the point's
polygon. It replaces a feature that the polygon already holds only when `overwrite`
is true. A point that no polygon takes is not carried into the polygon inventory.

## The NSI footprint join

`NSIFootprintJoin.join` places NSI records on building footprints. Each footprint
that receives a record takes the values of its records: an occupancy class, a unit
count, a story count, a building type, a gross area, a replacement cost and NSI's
other fields. Each record goes to at most one footprint, and a footprint can hold
several records. Every record is either linked to a footprint or returned as unlinked
with a reason, so none is dropped silently.

### Inputs

The join reads only the geometry of the footprints. It reads the fields of the NSI
records under the SimCenter names that `to_simcenter` in
`brails/scrapers/nsi_parser/nsi_conventions.py` gives them. The docstrings and the
error messages call these records points. When the caller gives them, the join also
reads `local_occupancy` and the inputs of a footprint's capacity.

| Argument | What it gives the join | Section |
|---|---|---|
| `cap_m` | The walk's distance cap in meters, 15 m by default | [The walk], [Scope] |
| `seed` | The order of the walk | [The walk] |
| `projected_crs` | The projected coordinate reference system in which the join measures areas and distances | [The walk] |
| `min_unit_area_sqft` | The minimum gross area per housing unit, in square feet | [The capacity and the cut] |
| `plan_areas` | Each footprint's plan area, required with `min_unit_area_sqft` | [The capacity and the cut] |
| `stories` | Each footprint's story count, for computing its capacity | [The capacity and the cut] |
| `floors` | The floors of each building made of stacked parts | [The capacity and the cut] |
| `local_units` | A unit count the caller holds for a footprint | [The capacity and the cut] |
| `local_occupancy` | A footprint's known occupancy class or occupancy group | [Footprints of known use] |

The join accepts `plan_areas`, `stories`, `floors` and `local_units` only together
with `min_unit_area_sqft`. It refuses records held per possible world, so its result
is the same in every possible world. When `min_unit_area_sqft` is set, the join also
refuses:

- A value of `stories` that is not a whole number of one or more.
- Any record whose `NumberOfStories` is neither missing nor a whole number of one or
  more, whether or not a capacity is computed from that record.
- A footprint's rows in `floors` that are not pairs of numbers, whose floor counts
  are not whole numbers of one or more in ascending order, or whose plan areas are
  not above zero.

The docstrings list the join's other refusals.

### Method

The join runs in four steps. Step 3 applies again each time a record joins a
footprint during the walk of step 4:

1. [The occupancy class of a record]: what the join reads from each record.
2. [The records inside a footprint]: which footprint takes a record that lies inside
   one or more footprints or on a boundary.
3. [The governing record and the occupancy class of a footprint]: the values a
   footprint takes from its records.
4. [The walk]: which footprint, if any, takes a record that lies outside every
   footprint.

Two options change these steps. [The capacity and the cut], turned on by
`min_unit_area_sqft`, adds a test of room to step 4, and after step 4 it cuts any
unit count above a footprint's capacity. [Footprints of known use], turned on by
`local_occupancy`, changes steps 2 to 4 on the footprints that `local_occupancy`
names: which of their records give them values, and which walking records they
accept.

#### The occupancy class of a record

A record's occupancy class is the part of its `OccupancyClass` before any hyphen,
with blanks stripped and in upper case. A bare `RES3` is read as `RES3A`. A housing
record is one of `RES1`, `RES2` and `RES3A` to `RES3F`. A housing record *states its
units* when its `NumberOfUnits` is above zero, and its unit count is then that
number. When `NumberOfUnits` is missing or not above zero, the record's unit count is
the midpoint of the unit range of its occupancy class (`UNIT_MIDPOINTS` in
`brails/utils/unit_count_rules.py`), as in the last column of the table below.

The *count band* of a unit count is the occupancy class whose Hazus unit range holds
that count (`point_class`). A `RES1` record, or a record of `RES3A` to `RES3F`, then
takes the count band of its unit count as its *own occupancy class*. A record of any
other occupancy class keeps that occupancy class as its own, so a `RES2` record (a
mobile home) stays `RES2`. The record also keeps the occupancy class read from its
`OccupancyClass`, and the rules of the section [The governing record and the
occupancy class of a footprint] use that one.

The table gives the count band of each occupancy class and the unit count of a
housing record that does not state its units:

| Occupancy class | Units of its count band | Units of a record that does not state them |
|---|---|---|
| `RES1` | 1 | 1 |
| `RES2` | No count band | 1 |
| `RES3A` | 2 | 2 |
| `RES3B` | 3 and 4 | 3.5 |
| `RES3C` | 5 to 9 | 7 |
| `RES3D` | 10 to 19 | 14.5 |
| `RES3E` | 20 to 49 | 34.5 |
| `RES3F` | 50 or more | 100 |

The unit ranges are those of the Hazus Inventory Technical Manual, Hazus 7.0 (FEMA,
June 2025), Table 4-1. A unit count that is not a whole number, such as a sum of
midpoints, takes the count band of its whole part, so 4.5 units are `RES3B`. Any unit
count below 2 is `RES1`. The range of `RES3F` has no upper bound, so its 100 units
are a fixed count, not a midpoint.

> [!NOTE]
> For example, the own occupancy class of a `RES1` record of 3 units is `RES3B`, and
> that of a `RES3A` record of one unit is `RES1`.

Each occupancy class has a tier (`occupancy_tier`), and so does each value of
`local_occupancy` (section [Footprints of known use]):

| Tier | Occupancy classes | Other values of `local_occupancy` |
|---|---|---|
| Housing | `RES1`, `RES2`, `RES3A` to `RES3F`, and a bare `RES3` where a caller gives one | `HOUSING` |
| Lodging | `RES4` to `RES6`, lodging and group quarters | None |
| Nonresidential | Every other occupancy class | `NONRESIDENTIAL` and any other text |

#### The records inside a footprint

A record that lies inside a footprint or on its boundary belongs to that footprint,
whatever the record's occupancy class. A record inside several footprints goes to the
smallest of them. Ties go to the footprint whose centroid is nearest the record, and
remaining ties go to the footprint with the lowest asset id.

#### The governing record and the occupancy class of a footprint

Of the records a footprint holds, one is its governing record, and the footprint
takes that record's story count, building type, year and other fields. Four rules
choose the governing record, each applied to the ties that the rule before it leaves:

1. Records rank by tier, housing before lodging before nonresidential.
2. Among housing records, a `RES2` record ranks last.
3. Among records of equal rank, the one that states the largest `GrossArea` governs,
   and a record that states none ranks last.
4. The lowest `fd_id` breaks the remaining ties.

> [!NOTE]
> For example, when a footprint holds a `RES1` record of 500 sq ft and a `RES2`
> record of 2,000 sq ft, the `RES1` record governs, and the footprint takes its story
> count and building type.

NSI gives the building type of manufactured housing the code `H`, and the footprint
receives it as `MH`, the name that `to_simcenter` gives that code.

The footprint's unit count is the sum of its housing records' unit counts. Its
`NumberOfUnitsStatus` is `counted` when every housing record states its units,
`midpoint_filled` when at least one does not, and `none` when the footprint holds no
housing record. A cut can replace `counted` or `midpoint_filled` with
`cut_to_capacity` (section [The capacity and the cut]), and a footprint of known use
can replace them with `outside_local_class` (section [Footprints of known use]). The
footprint's occupancy class follows from its governing record:

| Footprint | Its occupancy class |
|---|---|
| Its governing record is a `RES1` record or a record of `RES3A` to `RES3F` | The count band of the footprint's unit count |
| Its governing record is a `RES2` record | The count band of the footprint's unit count where that count is above one, and otherwise `RES2` |
| It holds no housing record | The occupancy class of its governing record |

> [!NOTE]
> For example, within one footprint:
>
> - Three `RES3A` records of 2 units each give `RES3C` with 6 units.
> - A `RES2` record beside a `RES1` record gives `RES3A` with 2 units.
> - Two `RES2` records of one unit each give `RES3A` with 2 units.
> - One `RES2` record of one unit gives `RES2`.
> - A `COM1` record beside a `RES1` record of one unit gives `RES1`.

The footprint keeps the governing record's occupancy class in NSI as
`NSIOccupancyClass`.

#### The walk

The records that lie outside every footprint then *walk*, one at a time. They walk in
the order of a uniform random number drawn for each record from its `fd_id` and the
join's `seed` (`walk_uniforms`), so the order does not depend on the order of the
records in the inventory. Each walking record tries the footprints within `cap_m`
meters, nearest first, and joins the first that accepts it. Footprints at the same
distance are tried in the order of their asset ids. The join measures distances to a
footprint's edge, in `projected_crs` or, when none is given, in a UTM zone estimated
from the footprints. A record that joins no footprint is left unlinked with a reason:

- `no_footprint_within_cap`, where no footprint lies within the cap.
- `refused`, where every footprint within the cap refuses it.

When `min_unit_area_sqft` is set, a third reason is possible, `no_room_within_cap`
(section [The capacity and the cut]).

Whether a footprint accepts a walking record depends on the records the footprint
holds and on the walking record's own occupancy class:

| Footprint | Walking record whose own occupancy class is `RES1` or `RES2`, a single-family house or a mobile home | Any other walking record |
|---|---|---|
| Holds no record | Accepts | Accepts |
| Holds records, and its occupancy class is `RES1` or `RES2` | Refuses | Refuses |
| Holds records, and its occupancy class is any other | Refuses | Accepts |

In this table, a footprint's occupancy class is the one its records give it at that
moment of the walk. Each time a walking record joins a footprint, the join updates
the footprint's governing record, unit count and occupancy class, and the next
walking record meets the updated values. Two options add to this rule:

- When `min_unit_area_sqft` is set, a walking record whose own occupancy class is
  `RES3A` to `RES3F` also needs room for its units (section [The capacity and the
  cut]).
- On a footprint of known use, the footprint's tier and its known occupancy class
  change the rule (section [Footprints of known use]).

> [!NOTE]
> For example:
>
> - A footprint holding one `RES1` record of one unit accepts no walking record.
> - A footprint holding a `RES3A` record, or two `RES2` records, accepts a walking
>   `RES3B` record and a walking `COM1` record, but not a walking `RES1` record.
> - A footprint holding only a `COM1` record accepts a walking `RES3A` record but not
>   a walking `RES1` record.

#### The capacity and the cut

When `min_unit_area_sqft` is set, the join computes each footprint's capacity, the
number of housing units its gross area allows (`unit_capacity` in
`brails/utils/unit_count_rules.py`):

```math
C = \lfloor A / a \rfloor, \qquad A = P \, s
```

Here $`A`$ is the gross area, $`a`$ is the value of `min_unit_area_sqft`, and the
brackets round down. $`P`$ is the plan area that `plan_areas` gives the footprint,
and $`s`$ is its story count. The story count is the one that `stories` gives the
footprint or, when `stories` gives none, the governing record's `NumberOfStories`. A
footprint without a plan area or a story count has no capacity.

When `floors` gives rows for a building, one row per floor count of its stacked
parts, the gross area is the sum, over the floors, of the plan area of the parts that
reach each floor (`gross_area`). Row $`k`$ of the $`K`$ rows, in ascending order of
floor count, gives a floor count $`n_k`$ and the plan area $`P_k`$ of the parts that
reach it. The story count caps the floor counts and replaces the floor count of the
last row, so that $`f_k=\min(n_k,s)`$ for $`k<K`$, $`f_K=s`$ and $`f_0=0`$:

```math
A = \sum_k P_k \, (f_k - f_{k-1})
```

A footprint with rows in `floors` still needs a value in `plan_areas`, which the join
checks but does not use.

> [!NOTE]
> For example, a building `b1` has two stacked parts: one of 1,000 sq ft in plan and
> 2 floors, and one of 400 sq ft and 5 floors. Both parts reach 2 floors and the
> smaller one reaches 5, so the caller gives `floors={'b1': [(2, 1400), (5, 400)]}`
> and `stories={'b1': 5}`. The building's gross area is
> $`1{,}400\times2+400\times3=4{,}000`$ sq ft, and at 300 sq ft per unit its capacity
> is 13 units.

A footprint's *room* is its capacity less the units it holds:

```math
R = C - H
```

Here $`H`$ is the units of the footprint's housing records. In $`H`$, on a
footprint that `local_units` names, the unit count given there replaces the units of
the records inside the footprint. A masked record holds no units (section
[Footprints of known use]). The join counts the records inside footprints before any
record walks. Then:

- A walking record whose own occupancy class is `RES3A` to `RES3F` joins only a
  footprint that accepts it by the rules of the walk and has room for all its units.
  The footprint's units then grow by the record's units.
- When `stories` gives the footprint no story count, the join computes the capacity
  for this test from the story count of the governing record that the footprint would
  have if the record joined. That governing record may be the walking record itself.
- When a footprint lacks room, the record tries the next footprint within the cap.
  When at least one footprint within the cap accepts the record but none of those has
  room, the record is left unlinked with the reason `no_room_within_cap`.
- A record's own occupancy class, not NSI's `OccupancyClass`, decides whether the
  record is tested, so a `RES2` record is not tested, whatever its units.
- A footprint without a capacity accepts walking records by the rules of the walk
  alone.
- On a footprint that `local_units` names, the join writes the units of its records
  as on any other footprint and cuts none.

> [!NOTE]
> For example:
>
> - A record whose `OccupancyClass` in NSI is `RES1` and whose `NumberOfUnits` is 3
>   is tested, since its own occupancy class is `RES3B`.
> - At 300 sq ft per unit, a footprint of 1,200 sq ft in plan at 2 stories that holds
>   a `RES3B` record of 4 units inside it has room for 4 more units, so a walking
>   `RES3C` record of 6 units tries the next footprint.

At the end of the walk, the join computes each footprint's capacity from the
governing record the footprint has at that point. When the footprint's housing units
$`N`$ exceed its capacity, the join cuts the units above the capacity, but never
below one unit, and the footprint's occupancy class becomes the count band of the
$`N'`$ units that remain (`fit_to_capacity`):

```math
N' = \max(C, 1) \quad \text{where} \quad N > \max(C, 1)
```

So a footprint cut to one unit becomes `RES1`. The records linked to the footprint,
whether inside it or walked to it, stay linked to it. The footprint's
`NumberOfUnitsStatus` becomes `cut_to_capacity`, whether or not every housing record
states its units. The result's `cut` table lists the footprint's occupancy class and
unit count before the cut beside those after it. The section [Footprints of known
use] states what the cut writes on a footprint of known use.

> [!NOTE]
> For example, at 300 sq ft per unit a footprint of 1,000 sq ft in plan at 2 stories
> allows 6 units, and two `RES3B` records of 4 units each inside it give `RES3C` with
> 6 units in place of 8. At one story the footprint allows 3 units, and the two
> records give `RES3B` with 3 units.

These footprints are never cut:

- A footprint of one unit, such as a lone mobile home.
- A footprint known as `RES2`.
- A footprint named in `local_units`.

#### Footprints of known use

`join` takes `local_occupancy`, a mapping from footprint id to the occupancy class of
a footprint whose use the caller knows. When the occupancy class is not known, the
mapping gives the occupancy group `HOUSING` or `NONRESIDENTIAL` instead. A footprint
that `local_occupancy` names is a footprint of *known use*. A footprint whose value
is `RES3B`, for example, is *known as* `RES3B`. The value gives the footprint its
tier, by the table in section [The occupancy class of a record]. The join reads the
values as given, with no change of case and no blanks stripped, so `res1` is not read
as `RES1` and gives the nonresidential tier.

Tiers and occupancy groups serve different purposes. A tier ranks the NSI records of
one footprint and decides which of them give values to a footprint of known use. An
occupancy group (`OCCUPANCY_GROUPS` in `brails/utils/unit_count_rules.py`) states the
use of a building whose occupancy class is not known.

A footprint of known use *admits* the records of its own tier, and only the admitted
records give it values. A record of another tier inside the footprint is *masked*. A
masked record:

- Stays linked to the footprint, is listed in the footprint's `NSIRecords` and in the
  result's `masked`, and is never moved to another footprint.
- Gives the footprint no occupancy class, unit count, story count, building type,
  year, gross area or replacement cost. Only a footprint whose records are all masked
  takes two fields from a masked record, as the section [Results] states.

> [!NOTE]
> For example, a `COM1` record inside a footprint known as `RES3B` adds nothing to
> the footprint's gross area or replacement cost, and the units of a `RES1` record
> inside a footprint known as `COM1` reach no footprint.

The walk changes on a footprint of known use:

- A walking record of another tier is refused and tries the next footprint.
- A footprint whose records are all masked accepts walking records as an empty
  footprint does. A record that walks to it is linked with the branch
  `walk_to_shared`, since the footprint already holds a record.
- When the value is a housing occupancy class, that value alone decides whether the
  footprint accepts more walking records once it holds an admitted record. From then
  on, a footprint known as `RES1` or `RES2` accepts no walking record, and a
  footprint known as any other housing occupancy class accepts every walking record
  of its tier, a `RES1` record included. Until the footprint holds an admitted
  record, it accepts walking records of its tier as an empty footprint does.
- A footprint known as `HOUSING` accepts walking records by the rules of the walk.

On a footprint of known use, the join writes:

- An occupancy class, the count band after a cut included, only when the value is
  `HOUSING` or `NONRESIDENTIAL`, and then whether or not the unit count is written.
  When the value is an occupancy class, the caller's occupancy class stands, and
  NSI's occupancy class goes only to `NSIOccupancyClass`.
- A unit count, when the value is a housing occupancy class or `HOUSING`, only if
  every admitted housing record states its units and their unit count, after any cut,
  lies in the unit range of the value (`unit_range`). When the footprint holds
  admitted housing records and either condition fails, its `NumberOfUnitsStatus` is
  `outside_local_class`, whether or not the units were cut.

The unit range of `RES1` and `RES2` is one unit, and that of each of `RES3A` to
`RES3F` is its count band. The unit range of a bare `RES3` is two units or more, and
that of `HOUSING` is one unit or more.

> [!NOTE]
> For example:
>
> - Two `RES1` records of one unit each give a footprint known as `RES3A` a unit
>   count of 2. On a footprint known as `RES1`, the same records give no unit count,
>   and the status is `outside_local_class`.
> - At 300 sq ft per unit and 2 stories, the two `RES3B` records of the cut example
>   above give a footprint known as `RES3C` the cut unit count of 6, which lies in
>   the unit range of `RES3C`, but no occupancy class. At one story, the cut unit
>   count of 3 lies outside that range, so the join writes no unit count, and the
>   status is `outside_local_class`.

A footprint that `local_occupancy` does not name is joined by the earlier steps
alone.

### Results

`join` returns an `NSIJoinResult`. Its `observed` inventory holds the values as NSI
states them, for each footprint that received a record. Its `derived` inventory holds
the values the join computes, for each footprint that has such a value. The table
names the inventory that holds each field:

| Field | In `observed` | In `derived` |
|---|---|---|
| The governing record's other fields, such as its story count and building type | All except the record's position, `NumberOfUnits` and `fd_id` | Never |
| `OccupancyClass` | Where the footprint takes the governing record's occupancy class | Where the count band sets it |
| `NumberOfUnits` | Where the status is `counted` | Where the status is `midpoint_filled` or `cut_to_capacity` |
| `GrossArea` and `ReplacementCost` | Where one record states them | Their sums, where several records state them |

Every footprint in `observed` also holds four fields:

| Field | Value |
|---|---|
| `NSIGoverningRecord` | The `fd_id` of its governing record |
| `NSIRecords` | The `fd_id` of every record linked to it, joined by semicolons |
| `NSIReach` | `inside` where a record that gives the footprint values lies inside it, and `walk` otherwise |
| `NumberOfUnitsStatus` | How the join read its unit count, as below |

A footprint whose records are all masked holds only these four fields and
`NSIOccupancyClass`. It takes `NSIOccupancyClass` and `NSIGoverningRecord` from a
masked record, and its `NSIReach` is `inside`.

| `NumberOfUnitsStatus` | Meaning | Section |
|---|---|---|
| `counted` | Every housing record states its units | [The governing record and the occupancy class of a footprint] |
| `midpoint_filled` | A housing record does not state its units | [The governing record and the occupancy class of a footprint] |
| `none` | No admitted record is a housing record | [The governing record and the occupancy class of a footprint] |
| `cut_to_capacity` | The units were cut to the capacity | [The capacity and the cut] |
| `outside_local_class` | No unit count is written on a footprint of known use | [Footprints of known use] |

The result also holds five tables. `links` lists each linked record with its
footprint, its branch, its distance and its place in the walk. The branch is
`inside`, `walk_to_empty`, or `walk_to_shared`, the last when the footprint already
held a record, a masked one included. `unlinked` lists every other record with its
unit count and its reason. `masked` lists the masked records, and `cut` lists the
footprints whose units the join cut.

| Reason in `unlinked` | Meaning | Section |
|---|---|---|
| `no_footprint_within_cap` | No footprint lies within the cap | [The walk] |
| `refused` | Every footprint within the cap refuses the record | [The walk] |
| `no_room_within_cap` | No footprint that accepts the record has room | [The capacity and the cut] |

`branch_counts` counts the records by branch and by walk group. A record's walk group
follows its own occupancy class: `single` for `RES1` or `RES2`, `multi_family` for
`RES3A` to `RES3F`, and `non_residential` for any other occupancy class. The rows of
`branch_counts` are the three branches, then the unlinked records by reason
(`unlinked_no_footprint_within_cap`, `unlinked_refused` and
`unlinked_no_room_within_cap`), and last the records outside every footprint that
share their coordinate with another record (`stacked_outside_footprints`).

### Scope

BRAILS is compatible with the records of the NSI 2026 Base only. The cap is the same
distance for every record, and a caller can set another with `cap_m`.

> [!NOTE]
> The default `cap_m` of 15 m was compared with caps of 30 and 60 m. The join was run
> at each cap on the NSI records and the Overture footprints (the 2026-10-21.1 build
> of the city inventories) of eleven San Francisco Bay Area cities, with no capacity
> and no footprints of known use, and its occupancy classes and unit counts were
> scored against the cities' assessor records. On the 619,245 scored buildings that
> all three caps reach, the occupancy class agrees with the assessor's on 91.56,
> 91.54 and 91.52 percent. On the 658,015 buildings whose unit count comes from the
> records' stated units at all three caps, the unit count agrees on 90.44, 90.43 and
> 90.42 percent. A wider cap leaves fewer of the 787,889 records inside the cities
> unlinked: 11,117 at 15 m, 8,599 at 30 m and 6,064 at 60 m. The three caps agree
> with the assessor's records almost equally.

## References

The assignment of NSI records to footprints by `NSIFootprintJoin` was inspired by the
point-to-footprint attribution of Lochhead, Zsarnóczay and Deierlein (2026), which
limits how far a record may move from its point and checks what a footprint can hold.
The method of the join differs from theirs.

M. Lochhead, Á. Zsarnóczay and G. G. Deierlein, "Exposure matters: A synthesis
framework for high-resolution building inventory development", *International Journal
of Disaster Risk Reduction* 139 (2026) 106148,
[https://doi.org/10.1016/j.ijdrr.2026.106148].

[The basic allocator]: #the-basic-allocator
[The NSI footprint join]: #the-nsi-footprint-join
[The occupancy class of a record]: #the-occupancy-class-of-a-record
[The records inside a footprint]: #the-records-inside-a-footprint
[The governing record and the occupancy class of a footprint]: #the-governing-record-and-the-occupancy-class-of-a-footprint
[The walk]: #the-walk
[The capacity and the cut]: #the-capacity-and-the-cut
[Footprints of known use]: #footprints-of-known-use
[Results]: #results
[Scope]: #scope
[https://doi.org/10.1016/j.ijdrr.2026.106148]: https://doi.org/10.1016/j.ijdrr.2026.106148
