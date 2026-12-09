# ACS unit budget

`ACSUnitBudget` gives footprints of unknown use the housing units that the census
counts in their block group. A caller passes two sets of footprints: the *reached*
footprints, whose observed records give an occupancy class and a unit count, and the
*targets*, which have neither. In each block group the budget subtracts the units of
the reached footprints from the census counts and places the units left on the
targets. It makes some targets mobile homes and others *dwellings*, buildings of one
or more housing units to which it gives a one-unit or multi-family occupancy class
and a unit count. Of the targets left, it drops the small ones and passes the others
on as nonresidential buildings. A caller can also pass *claims*, reached footprints
that are known to hold housing and whose unit count the budget sets, and name targets
to rank first or to keep nonresidential. The docstrings state what a caller passes
and receives. This page states what the budget reads, the method it runs, what it
returns and the record behind its defaults.

## Inputs

### Using the budget

Build the budget once from the census table and the mobile-home park points.
`allocate` then places the units of every block group in which the footprints passed
to it lie:

```python
from brails.inferers import ACSUnitBudget, UnitClaim

budget = ACSUnitBudget(b25024, mh_park_points, imputer=imputer, seed=7)
result = budget.allocate(
    targets,
    reached,
    n_worlds=10,
    relabel_sources={'h9': 'assessor'},
    claims={'b17': UnitClaim(('RES3C',), least=6)},
    priority=['b42', 'b43'],
    nonresidential=['b88'],
)
```

The table gives what each argument is and the section that explains it. The
constructor requires `b25024`, `mh_park_points` and `imputer`, and `allocate`
requires `targets` and `reached`. The other arguments are optional.

| Argument | What it is | Section |
|---|---|---|
| `b25024` | The census table B25024 at block group | [The census table and the occupancy classes] |
| `mh_park_points` | The locations of mobile-home parks | [Placing the mobile homes] |
| `imputer` | An `ObservedDonorImputer` that gives each target the probability that it holds housing | [Measuring the footprints] |
| `seed` | The seed of each world's random order | [Possible worlds] |
| `threshold_sqft`, `mh_park_radius_m`, `mh_min_area_sqft`, `mh_max_area_sqft`, `moe_factor`, `min_unit_area_sqft` | The six defaults to tune for the study area | [The defaults] |
| `drop_without_acs` | Whether, where the census gives no counts, small targets of low residential probability are dropped | [Block groups without census counts] |
| `per_bin` | Whether each bin's residual stands on its own | [Computing each bin's residual] |
| `warn_gaps` | Whether `allocate` warns of three kinds of gap | [The gaps] |
| `targets`, `reached` | The targets and the reached footprints | [The footprints] |
| `n_worlds` | The number of *possible worlds*, equally likely allocations, that the call returns | [Possible worlds] |
| `relabel_sources` | The reached `RELABEL_CLASS` (`RES1`) footprints that the budget may make mobile homes, each with the label of the source whose record gives the footprint its occupancy class, such as an assessor's roll | [Placing the mobile homes] |
| `claims` | The claims, each a `UnitClaim` | [Claims] |
| `priority`, `nonresidential` | The targets to rank first and the targets to keep nonresidential | [Targets a caller names] |
| `world` | A single world for the call to compute alone | [Possible worlds] |
| `gross_areas` | Gross areas that replace those the budget reads from the footprints' features | [Measuring the footprints] |

### The census table and the occupancy classes

The counts come from the American Community Survey table B25024, Units in Structure,
published by the U.S. Census Bureau as 5-year estimates down to the block group. Its
universe is housing units, occupied and vacant. Line 001 is the total, and lines 002
to 011 split it by the number of units in the building. The table below gives, for
each line, the bin the budget reads it into and the occupancy class of that bin:

| Line | Units in the building | Bin | Occupancy class |
|---|---|---|---|
| 001 | The total | Not read | Not read |
| 002 | One, detached | `'1'` | `RES1` |
| 003 | One, attached | `'1'` | `RES1` |
| 004 | 2 | `'2'` | `RES3A` |
| 005 | 3 or 4 | `'3-4'` | `RES3B` |
| 006 | 5 to 9 | `'5-9'` | `RES3C` |
| 007 | 10 to 19 | `'10-19'` | `RES3D` |
| 008 | 20 to 49 | `'20-49'` | `RES3E` |
| 009 | 50 or more | `'50+'` | `RES3F` |
| 010 | Mobile homes | `'mobile_home'` | `RES2` |
| 011 | Boats, RVs and vans | Not read | Not read |

`B25024_BINS` in `acs_unit_budget.py` sums lines 002 and 003 into the one-unit bin
and takes lines 004 to 009 one bin each. These seven bins are the *size bins*.
`MOBILE_HOME_BIN` is line 010. Lines 001 and 011 are not read. `BIN_CLASSES` gives
each size bin a Hazus occupancy class, and a mobile home becomes `MOBILE_HOME_CLASS`,
`RES2`. The column `bin` of the diagnostic and of the gaps labels each bin as the
column "Bin" of the table above does (`MOBILE_HOME_LABEL` for the mobile-home bin).
The diagnostic labels the sum of the size bins `TOTAL_LABEL` (`'total'`). Only the
diagnostic reads the lines' margins of error ([The diagnostic]).

The size bins match the occupancy classes exactly: the one-unit bin matches `RES1`,
and the other six coincide with the unit ranges of the Hazus multi-family occupancy
classes, which `COUNT_BANDS` takes from the Hazus Inventory Technical Manual. The
budget uses Hazus because the footprints' observed records and the inferers that read
the budget's output use it.

`UNIT_MIDPOINTS` gives the number of units the budget assumes for a building of each
occupancy class when it counts the buildings a bin needs. That number is the middle
of the occupancy class's range, or a fixed 100 units for the open 50-or-more
occupancy class, a value that the manual does not give and that has not been
calibrated yet.
`WHOLE_UNIT_MIDPOINTS` rounds these half up to whole units. `UNIT_COUNT_CLASSES`
lists the occupancy classes that carry a unit count: `RES1`, `RES2` and `RES3A` to
`RES3F`. These tables are in `brails/utils/unit_count_rules.py`, and the table below
gives their values.

| Occupancy class | Units in a building | `UNIT_MIDPOINTS` | `WHOLE_UNIT_MIDPOINTS` |
|---|---|---|---|
| `RES1` | 1 | 1 | 1 |
| `RES2` | 1 | 1 | 1 |
| `RES3A` | 2 | 2 | 2 |
| `RES3B` | 3 or 4 | 3.5 | 4 |
| `RES3C` | 5 to 9 | 7 | 7 |
| `RES3D` | 10 to 19 | 14.5 | 15 |
| `RES3E` | 20 to 49 | 34.5 | 35 |
| `RES3F` | 50 or more | 100 | 100 |

> [!NOTE]
> In an earlier build of the local inventories of eleven San Francisco Bay Area
> cities, not the local inventory files that the defaults below cite, the geometric
> mean of the unit counts allocated to each city's `RES3F` buildings lies between
> 64.9 units (Alameda) and 106.2 units (Fremont), and over the 2,716 `RES3F` records
> of NSI in nine Bay Area counties the arithmetic mean is 112.8 units and the
> geometric mean 94.1.

### The footprints

`targets` and `reached` are `AssetInventory` objects of one possible world each,
whose footprints give their block group in `BLOCKGROUP_GEOID`. The budget reads a
footprint's plan area and centroid from its coordinates, and it reads the features
in the table below:

| Feature | Read on | What the budget reads it for | Section |
|---|---|---|---|
| `BLOCKGROUP_GEOID` | Targets and reached footprints | The block group | [Measuring the footprints] |
| `GrossArea` | Targets and reached footprints | The gross area | [Measuring the footprints] |
| `NumberOfStories` | Targets and reached footprints | The gross area | [Measuring the footprints] |
| `OccupancyClass` | Reached footprints | Their units, the mobile homes already known, the footprints that may be relabeled, the residuals, the donors, and whether a claim's occupancy class is written | [Measuring the footprints], [Placing the mobile homes], [Computing each bin's residual], [Results] |
| `NumberOfUnits` | Reached footprints | Their units | [Measuring the footprints] |

The census counts cover the whole block group, but the budget sees only the
footprints passed to it. A caller should therefore pass every footprint of a block
group, since a study area that cuts a block group places all of that block group's
units on the footprints inside the study area.

## Method

The budget works in six steps, the last five one block group at a time:

1. [Measuring the footprints]: the budget measures each footprint's gross area and
   *capacity*, the number of housing units that area can hold. It computes the
   targets' residential probabilities and groups the footprints by block group.
2. [Placing the mobile homes]: near mobile-home park points, it makes mobile homes of
   targets and of reached footprints named in `relabel_sources`, as many as the
   census counts less the mobile homes already known.
3. [Computing each bin's residual]: it subtracts the units of the reached footprints
   from the census count of each size bin. What is left is the bin's *residual*.
4. [Reserving the dwellings]: it decides how many buildings each bin needs, assigns
   each bin its claims, and reserves as dwellings the targets most likely to hold
   housing.
5. [Giving the units in each world]: in each possible world, it gives each bin's
   units to its claims and dwellings.
6. [Dropping and passing on the targets left]: it drops the small targets that became
   neither a mobile home nor a dwelling, passes the others on as nonresidential, and
   compares the units placed with the census counts.

The five steps from [Placing the mobile homes] on run in each block group that has
census counts, and [Block groups without census counts] states what becomes of the
others. The sections [Claims] and [Targets a caller names] state the rules for
the footprints a caller names.

### Measuring the footprints

A footprint's gross area, in square feet, is the first of these that applies:

1. The gross area the caller gives for the footprint in `gross_areas`.
2. Its `GrossArea`, where that is positive.
3. Its plan area times its story count, `NumberOfStories`, where that is positive.
4. Its plan area alone.

The log's column `gross_area_source` names the one that applied: `caller`,
`gross_area`, `stories` or `plan_area`. `GrossArea` is in square feet. The NSI
footprint join writes that feature from NSI records, and any other source of gross
areas can supply it. A gross area given in `gross_areas` replaces the area the budget
reads from the footprint's features both for its capacity and for its weight in each
world's order ([Giving the units in each world]).

A footprint's capacity $`c`$ is its gross area $`g`$ divided by $`a`$, the value of
`min_unit_area_sqft`, rounded down:

```math
c = \lfloor g / a \rfloor
```

> [!NOTE]
> For example, a footprint of 2,000 sq ft of plan area with a story count of 3 and no
> `GrossArea` has a gross area of 6,000 sq ft and, at the default 300 sq ft per unit,
> a capacity of 20 units.

The budget also measures the great-circle distance in meters from the footprint's
centroid to the nearest mobile-home park point.

The imputer then gives a target a *residential probability*, the probability that the
target holds housing, from the reached footprints near it, its *donors*. A target
gets one where it has area, is not named in `nonresidential` and lies in a block
group with census counts. Under the constructor option `drop_without_acs`, a small
target ([Dropping and passing on the targets left]) in a block group without census
counts gets one as well. A claim whose footprint has an occupancy class outside
`UNIT_COUNT_CLASSES`, such as `RES3` with no subclass, is not a donor, since that
occupancy class would count it as holding no housing.

A reached footprint's units are its `NumberOfUnits` where that is positive, and
otherwise the midpoint of its `OccupancyClass` in `UNIT_MIDPOINTS`, as
`unit_contribution` of `brails/utils/unit_count_rules.py` counts them. An occupancy
class outside `UNIT_COUNT_CLASSES` counts no units.

### Placing the mobile homes

The number of mobile homes to place is the census count of mobile homes less the
units of the reached `MOBILE_HOME_CLASS` footprints and claims, rounded down, or zero
where that is negative. A footprint may become a mobile home only where it lies
within `mh_park_radius_m` of a mobile-home park point and its plan area is at least
`mh_min_area_sqft` and at most `mh_max_area_sqft`. Two kinds of footprint qualify:
the targets with a capacity of at least one unit that are not named in
`nonresidential`, and the reached `RES1` footprints that the caller names in
`relabel_sources` and that are not claims. The budget takes them nearest first, and
at equal distances in ascending order of id, compared as strings. A target it takes
becomes a `MOBILE_HOME_CLASS` footprint of one unit, `MOBILE_HOME_UNITS`.

A reached footprint it takes is *relabeled*. It becomes `MOBILE_HOME_CLASS` and keeps
the unit count of its source, so its capacity is not checked. Its `RES1` is
*withheld* from that source: a row of `result.withheld` names the footprint and the
source, and the caller removes the occupancy class from that source with
`apply_to_sources` of
`brails/utils/source_updates.py`. Where too few footprints qualify, the shortfall is
recorded under `GAP_MOBILE_HOME_SHORTFALL`. The mobile homes are left out of the
steps that follow.

> [!NOTE]
> For example, in a block group where the census counts 12 mobile homes and the
> reached `RES2` footprints hold 4 units, the budget makes 8 more mobile homes from
> the footprints nearest a park point. A footprint of 5,000 sq ft of plan area beside
> a park point is too large to be one.

### Computing each bin's residual

Each size bin's residual is its census count less the units of the reached footprints
of the bin's occupancy class in `BIN_CLASSES`, floored at zero. Its *whole residual*
is the residual rounded down. A claim counts no units here, since the budget sets its
units.

> [!NOTE]
> For example, where the census counts 40 units in the 5-to-9 bin and the reached
> `RES3C` footprints hold 12, the bin's residual is 28 units.

The block group's *deficit* is the sum of the size bins' census counts less the sum
of their reached units, floored at zero. Flooring at zero loses the excess of a bin
whose reached units exceed its census count, so the residuals can sum to more than
the deficit. Where they do, the bins share the deficit, rounded down, in proportion
to their whole residuals, and where the whole residuals sum to no more than the
deficit, each bin keeps its whole residual. Each bin's share of the deficit replaces
its residual, so no bin gains. The shares are rounded by *largest remainders*: each
bin takes its share rounded down, and the units left go to the bins with the largest
fractions, a tie going to the bin of fewer units per building. Under the constructor
option `per_bin`, the residuals stand.

> [!NOTE]
> For example, where the census counts 10 units in the one-unit bin and 10 in the
> 2-unit bin, and the reached `RES1` footprints hold 14 units, the residuals are 0
> and 10 units. The deficit is only 6 units, so the 2-unit bin's residual becomes 6.
> Under `per_bin` it stays 10.
>
> Where the one-unit bin and the 2-unit bin each have a whole residual of 5 units and
> the deficit is 7 units, as where the reached units of a third bin exceed its census
> count by 3, each bin's share is 3.5 units. Each takes 3, and the unit left goes to
> the one-unit bin, the bin of fewer units per building, so the residuals become 4
> and 3.

### Reserving the dwellings

The *candidates* are the targets with area and a capacity of at least one unit, other
than mobile homes and the targets named in `nonresidential`. They are ranked by these
keys, each deciding among the candidates that the keys before it leave equal:

1. Membership in `priority`, the targets named there ahead of all others.
2. Residential probability, highest first and unknown last.
3. Plan area, largest first.
4. Id, as a string.

A bin's *need*, in buildings, is its residual divided by the midpoint of its
occupancy class in `UNIT_MIDPOINTS`, not rounded. The budget rounds the sum of the
needs half up and limits it to the number of candidates plus the number of claims
other than `MOBILE_HOME_CLASS` claims. It shares the result among the bins in
proportion to their needs, by largest remainders as in [Computing each bin's
residual], into each bin's *share of buildings*. Buildings beyond that limit are
recorded under `GAP_CANDIDATE_SHORTFALL`.

The bins then take their turns, from the bin of the most units per building, 50 or
more, down to the one-unit bin. A bin's least and greatest unit counts are those of
its occupancy class ([The census table and the occupancy classes]). The least is at
least one, and the open 50-or-more occupancy class has no greatest. A bin is first
assigned its claims, as the section [Claims] states. It then reserves dwellings, one
for each building it places on a target. Their number is the smallest of three:

- its share of buildings less its claims;
- its whole residual, less its claims' least unit counts, divided by its least unit
  count and rounded down;
- the number of candidates left whose capacity is at least its least unit count.

Buildings the residual cannot fill are recorded under `GAP_BUILDINGS_WITHOUT_UNITS`,
and buildings for which no candidate left is large enough under
`GAP_CANDIDATE_SHORTFALL`. A bin left with a positive whole residual and neither a
claim nor a dwelling is recorded under `GAP_BIN_WITHOUT_BUILDING` with that residual.

A bin's *even share* is its whole residual, less its claims' least unit counts,
divided by the number of its dwellings, rounded up and limited to its greatest unit
count, or to its whole residual in the 50-or-more bin. The bin reserves, in rank
order, the candidates left whose capacity is at least the even share. Where too few
are that large, it next reserves those whose capacity is at least its least unit
count: the targets named in `priority` first, then by capacity, largest first, equal
capacities by rank.

> [!NOTE]
> For example, the residual of 28 units of the 5-to-9 bin above needs 4 buildings at
> the bin's midpoint of 7 units. Its even share is 7 units, so the bin reserves the 4
> highest-ranked candidates whose capacity is at least 7 units.

### Giving the units in each world

This step runs once in each possible world. It puts the dwellings and the claims in a
random order, drawing each next footprint from those not yet in the order with
probability proportional to its gross area.

The bins take their turns as in [Reserving the dwellings]. A bin first goes through
its claims in the world's order, keeping count of the units of its whole residual
that are left. Where the units left still cover a claim's least unit count, the claim
takes that count from them and is *within the census*. The bin then forms its
*parts*: one for each claim within the census, starting at the claim's least unit
count, and one for each dwelling the bin reserved, starting at the bin's least unit
count. The units of the whole residual not yet in a part are split evenly over the
parts. Where they do not divide evenly, the first parts take one unit more: those of
the claims in the world's order, then those of the dwellings in the order in which
the bin then takes the dwellings. Where the bin has claims but none within the census
and no dwelling, its whole residual is recorded under `GAP_BIN_WITHOUT_BUILDING`.
Each part is limited to the bin's greatest unit count (in the 50-or-more bin, its
whole residual), or to a claim's least unit count where that is larger. The units
this limit removes are recorded under `GAP_UNITS_CLIPPED`.

The bin's parts for dwellings then go to dwellings that no earlier bin has taken. The
bin takes first, in the world's order, the dwellings whose capacity is at least its
largest part for a dwelling. Where too few are that large, it takes the rest from
those whose capacity is at least its least unit count, largest capacity first and
equal capacities in the world's order. The reservation of [Reserving the dwellings]
leaves enough dwellings for every bin. Each part is then cut to its footprint's
*cap*. A dwelling's cap is the smaller of its capacity and the bin's greatest unit
count, and in the 50-or-more bin the smaller of its capacity and the bin's whole
residual. A claim's cap is the smaller of its capacity and the bin's greatest unit
count, and in the 50-or-more bin its capacity, but never below its least unit count.
The units cut move, in the same order, to the bin's claims and dwellings with room
left below their caps. Units that find no room are recorded under
`GAP_UNITS_OVER_CAPACITY`.

> [!NOTE]
> For example, the 28 units of the 5-to-9 bin above go to its 4 dwellings. Each takes
> the bin's least unit count of 5, and the 8 units left are split evenly, so each
> dwelling holds 7 units. If one of the dwellings had a capacity of 6 units, it would
> come after the three whose capacity is at least 7 and take 6. Its seventh unit
> would move to the first dwelling of the order with room, which would then hold 8.

### Dropping and passing on the targets left

A target that became neither a mobile home nor a dwelling is dropped when it is
*small* and otherwise passed on as nonresidential, with the value false in
`result.residential`. A target is small when its plan area is under `threshold_sqft`,
unless it lies within `mh_park_radius_m` of a mobile-home park point and its plan
area is at least `mh_min_area_sqft`. Within `mh_park_radius_m` of a mobile-home park
point, no target of at least `mh_min_area_sqft` is dropped.

> [!NOTE]
> For example, a target of 600 sq ft of plan area far from every park point that
> became no dwelling is dropped, and one of 3,000 sq ft is passed on.

In each world, the budget then compares the units placed with the census counts in
the diagnostic ([The diagnostic]).

### Block groups without census counts

A block group has no census counts where the table has no row for it, or a negative
or missing estimate on a line the budget reads. The footprints without a block group
form one such group. There the budget places no units on the targets, and each target
takes the first of these outcomes that applies:

1. A target named in `nonresidential` is passed on.
2. Under `drop_without_acs`, a small target whose residential probability is below
   `DROP_PROBABILITY` is dropped.
3. Any other target is logged with the outcome `OUTCOME_NO_ACS`, left out of
   `result.residential` and counted in a `GAP_NO_ACS` row.

A `MOBILE_HOME_CLASS` claim takes one unit. Any other claim takes its occupancy class
of fewest units and its units beyond the census ([Claims]), and the gaps give a
`GAP_UNITS_BEYOND_CENSUS` row for the claims of each bin.

### Claims

A claim, `UnitClaim(classes, least)`, names a reached footprint whose unit count, and
possibly occupancy class, the budget sets. `classes` lists the occupancy classes the
footprint may take: values of `BIN_CLASSES`, or `MOBILE_HOME_CLASS` alone. `least` is
the fewest units it may hold, an integer of at least 1, and 1 by default. A caller
passes as a claim a building it knows to be housing but whose unit count it does not
know, or knows only as a lower bound. A claim of `MOBILE_HOME_CLASS` alone is a
mobile home of one unit, so `allocate` refuses one whose `least` is above 1. A
claim's footprint is never dropped or relabeled.

> [!NOTE]
> For example, a building that an assessor's roll records as an apartment house with
> no unit count can be passed as
> `UnitClaim(('RES3A', 'RES3B', 'RES3C', 'RES3D', 'RES3E', 'RES3F'))`, and the budget
> chooses its occupancy class among them. A `RES3C` building recorded as holding at
> least 6 units is passed as `UnitClaim(('RES3C',), least=6)`.

A claim's least unit count in an occupancy class is the larger of `least` and the
least unit count of that occupancy class in `COUNT_BANDS`. A claim's *units beyond
the census* are the units it takes where the census leaves none for it: the midpoint
unit count of its occupancy class in `WHOLE_UNIT_MIDPOINTS`, cut to its capacity, but
never fewer than its least unit count.

> [!NOTE]
> For example, a `RES3C` claim with `least=3` takes at least 5 units. Beyond the
> census, a `RES3C` claim of capacity 20 takes 7 units, one of capacity 6 takes 6,
> and one of capacity 3 takes its least unit count of 5.

In [Reserving the dwellings], a bin is first assigned every claim whose only
occupancy class is the bin's, whatever its residual. Next come the claims of several
occupancy classes that include its own and whose capacity is at least the bin's least
unit count, largest capacity first and then by id as a string. The bin is assigned
them while the least unit counts of its claims sum to at most its whole residual. A
claim assigned this way takes the bin's occupancy class. Since the bins take their
turns from the most units per building down, a claim on a large footprint takes the
largest of its occupancy classes whose bin's residual covers its least unit count.

> [!NOTE]
> For example, the apartment house above, with a capacity of at least 12 units, in a
> block group where the census leaves 12 units in the 10-to-19 bin and none in the
> larger bins, takes `RES3D` and the 12 units.

A claim of several occupancy classes that is assigned to no bin takes its *fallback
class*, with its units beyond the census. Among the claim's occupancy classes whose
least unit count is within its capacity, the fallback class is the one whose bin's
census count, divided by the occupancy class's midpoint in `UNIT_MIDPOINTS`, gives
the most buildings. A tie goes to the occupancy class of fewer units. Where none is
within its capacity, it is the claim's occupancy class of fewest units.

> [!NOTE]
> For example, take a claim of the six multi-family occupancy classes, like that of
> the apartment house above, on a footprint whose capacity is 8 units, in a block
> group where the census counts 10 units in the 2-unit bin, 14 in the 3-or-4 bin and
> 21 in the 5-to-9 bin, and the reached footprints already hold all of them. No bin
> is assigned the claim, since no residual is left. Of its occupancy classes,
> `RES3A`, `RES3B` and `RES3C` have a least unit count within its capacity, and their
> bins give 10 / 2 = 5, 14 / 3.5 = 4 and 21 / 7 = 3 buildings. The fallback class is
> `RES3A`, and the claim takes 2 units beyond the census.

In [Giving the units in each world], a claim that is not within the census takes its
units beyond the census. The gaps record them under `GAP_UNITS_BEYOND_CENSUS`, with
the number of such claims.

> [!NOTE]
> For example, take two `RES3C` claims, each with a capacity of at least 9 units, in
> a bin whose residual is 9 units. One is within the census and takes its least unit
> count of 5 plus the 4 units left, 9 in all. The other takes 7 units beyond the
> census. Which of the two is within the census varies by world.

A claim takes its least unit count even where its capacity is below it. To have the
capacity bound a claim, give the claim a `least` within the capacity.

> [!NOTE]
> For example, a `RES3C` claim with `least=6` on a footprint whose capacity is 2
> units takes 6.

### Targets a caller names

A target named in `priority` ranks ahead of every other candidate, so a bin reserves
it first among the candidates whose capacity is large enough for the bin. A caller
names there the footprints it knows to be buildings of unknown use, to rank them
ahead of footprints it knows nothing about. Unlike a claim, a priority target is not
known to hold housing, so it takes no units beyond the census and is otherwise
treated like any other target.

A target named in `nonresidential` is never a mobile home or a dwelling and is never
dropped. A caller names there a building known to hold no housing, such as a school,
which the budget then passes on as nonresidential whatever its size. A target cannot
be named in both.

## Results

`allocate` returns a `UnitBudgetResult`, whose members the table lists:

| Member | What it gives | Section |
|---|---|---|
| `imputed` | In each world, the occupancy classes and unit counts the budget sets on dwellings, targets made mobile homes and claims, and the occupancy class alone of each reached footprint made a mobile home. A claim whose footprint already has the claim's single occupancy class is given its unit count only | [Possible worlds] |
| `withheld` | A row for each reached footprint made a mobile home, naming the footprint and the source from which the caller removes its occupancy class | [Placing the mobile homes] |
| `residential` | True for the dwellings, the targets made mobile homes and the claims, and false for the targets passed on as nonresidential | [Dropping and passing on the targets left], [Block groups without census counts] |
| `dropped`, `nonresidential` | The targets dropped and the targets passed on, each in ascending order of id as a string | [Dropping and passing on the targets left], [Block groups without census counts] |
| `log` | What the budget did with each target, each reached footprint made a mobile home and each claim | [The log] |
| `diagnostic` | The units placed, against the census counts | [The diagnostic] |
| `gaps` | What the budget could not place, and the block groups without census counts | [The gaps] |
| `seed` | The seed used, drawn from system entropy where `seed` was not given | [Possible worlds] |

### The log

The log's column `outcome` gives one of these:

| Outcome | The footprint | Section |
|---|---|---|
| `OUTCOME_MOBILE_HOME` (`'mobile_home'`) | A target made a mobile home | [Placing the mobile homes] |
| `OUTCOME_RELABELED` (`'relabeled'`) | A reached footprint made a mobile home | [Placing the mobile homes] |
| `OUTCOME_DWELLING` (`'dwelling'`) | A target made a dwelling | [Reserving the dwellings] |
| `OUTCOME_DROPPED` (`'dropped'`) | A target dropped | [Dropping and passing on the targets left], [Block groups without census counts] |
| `OUTCOME_NONRESIDENTIAL` (`'nonresidential'`) | A target passed on as nonresidential | [Dropping and passing on the targets left], [Block groups without census counts] |
| `OUTCOME_NO_ACS` (`'no_acs'`) | A target of a block group without census counts, neither passed on nor dropped | [Block groups without census counts] |
| `OUTCOME_CLAIM` (`'claim'`) | A claim | [Claims] |

Its other columns include each footprint's residential probability, its rank among
the candidates, its plan area, the source of its gross area (`gross_area_source`),
its capacity and its distance to the nearest mobile-home park point.

### The gaps

Each row of the gaps names a block group, a bin (none for a row of the whole block
group), a kind, a count and a number of units. Where a gap's count or units differ
between worlds, its row gives the largest over the worlds. The kinds are:

| Kind | `count` | `units` | Section |
|---|---|---|---|
| `GAP_NO_ACS` (`'no_acs'`) | The targets logged with `OUTCOME_NO_ACS` | Not counted | [Block groups without census counts] |
| `GAP_MOBILE_HOME_SHORTFALL` (`'mobile_home_shortfall'`) | The mobile homes not placed | The same number | [Placing the mobile homes] |
| `GAP_CANDIDATE_SHORTFALL` (`'candidate_shortfall'`) | The buildings beyond the number of candidates and of claims other than mobile homes, in a row of the whole block group, or the buildings of a bin for which no candidate left is large enough | Not counted | [Reserving the dwellings] |
| `GAP_BUILDINGS_WITHOUT_UNITS` (`'buildings_without_units'`) | The buildings the residual cannot fill | Not counted | [Reserving the dwellings] |
| `GAP_BIN_WITHOUT_BUILDING` (`'bin_without_building'`) | Zero | The whole residual | [Reserving the dwellings], [Giving the units in each world] |
| `GAP_UNITS_CLIPPED` (`'units_clipped'`) | Zero | The units of parts above their limit | [Giving the units in each world] |
| `GAP_UNITS_OVER_CAPACITY` (`'units_over_capacity'`) | Zero | The units above their footprints' caps that find no room | [Giving the units in each world] |
| `GAP_UNITS_BEYOND_CENSUS` (`'units_beyond_census'`) | The claims beyond the census | Their units beyond the census | [Claims], [Block groups without census counts] |

Unless the budget was built with `warn_gaps=False`, `allocate` warns once where
buildings found no footprint able to hold them, units found no dwelling with room, or
claims hold units beyond the census.

### The diagnostic

In each world, the diagnostic sums for each size bin, and for their total, the units
of the reached footprints (`reached_units`), of the dwellings (`generated_units`) and
of the claims within and beyond the census (`reserved_units`, `beyond_units`). It
gives a row for the mobile-home bin as well, whose `generated_units` count the mobile
homes placed, the relabeled reached footprints among them. Its column `outside` marks
a sum (`total_units`) that lies more than `moe_factor` times the margin from the
census count. The bounds are

```math
\mathrm{lower} = e - f\,m, \qquad \mathrm{upper} = e + f\,m
```

where $`e`$ is the census count, $`m`$ its margin of error and $`f`$ the value of
`moe_factor`.

The margins of error never affect the allocation. They set only these bounds. The
margin of the one-unit bin, which sums two lines, and of the total of the size bins
is the square root of the summed squared margins, the approximation the Census Bureau
gives in Understanding and Using American Community Survey Data: What All Data Users
Need to Know (2020), chapter 8, formula (1). A negative or missing margin, which the
Census API uses to code special cases, reads as zero.

Under the default sharing of the deficit, the total of the size bins falls below its
bounds only where the budget could not place units, apart from fractions of a unit.
It rises above them only where the reached units already exceed the census count or
claims take units beyond the census. A single bin can fall below its bounds where the
deficit is shared. Under `per_bin`, where each bin's residual stands alone, the total
can rise above its bounds without either cause.

### Possible worlds

`allocate` returns `n_worlds` possible worlds, one by default. A possible world is
one complete allocation, in which every dwelling and claim has one occupancy class
and one unit count. A caller who carries several worlds into later steps carries the
uncertainty of the allocation with them. In `result.imputed`, a feature that differs
between worlds has a list of one value per world.

Within one call, the following are the same in every world: which targets become
mobile homes and dwellings, which are dropped and which are passed on, how many
buildings each bin places, and the occupancy class of each claim. They are the same
because the steps from [Measuring the footprints] to [Reserving the dwellings], and
the dropping and passing on of [Dropping and passing on the targets left], read only
the census counts, the footprints' measures and the residential probabilities, none
of which depends on the world. In a block group without claims, the units each bin
places and its gaps are also the same in every world. In [Giving the units in each
world], a bin takes only dwellings whose capacity is at least its least unit count,
which exceeds the greatest unit count of every smaller bin. A dwelling that a larger
bin takes in some worlds and leaves in others can therefore hold any part of a
smaller bin. The dwellings too small for the smaller bin's largest part are out of
reach of every larger bin, so the smaller bin finds the same ones in every world. It
therefore places the same number of units in every world.

Only [Giving the units in each world] differs between worlds, through its random
order, and the diagnostic with it. In the example of [Giving the units in each
world], the dwelling that holds 8 units can differ from world to world. In a block
group with several bins, the order also decides which bin gives each dwelling its
units, so a dwelling can be `RES3C` with 7 units in one world and `RES1` with one
unit in another. Where a bin has claims, the order decides which of them are within
the census, and so how many units the claims take beyond the census. The order is
drawn from uniform random numbers keyed by each footprint's id, the seed and the
world, so the same inputs and seed give the same worlds, whatever the order of the
inventories.

With `world`, a call computes one world alone. Its result, apart from the gaps,
equals the result for that world in a call over several worlds, and its gaps are
those of that world alone. A caller whose gross areas differ by world can therefore
call the budget once per world, and the dwellings can then differ by world as well.

## Scope

### The defaults

None of the six defaults below was calibrated against census counts. Each is a
setting to tune for the study area.

`threshold_sqft`, 1,000 sq ft of plan area, guards against keeping garages, sheds and
other buildings without housing units. A target under that area is small unless the
exception near mobile-home park points applies, and the budget drops a small target
that became neither a mobile home nor a dwelling ([Dropping and passing on the
targets left]).

> [!NOTE]
> In an earlier build of the local inventories of eleven San Francisco Bay Area
> cities, not the local inventory files cited below, 34,729 footprints of 450 sq ft
> or more took no unit because their parcel's known unit count was smaller than its
> number of footprints, and NSI reaches none of them. Of these, 97.4 percent lie on
> single-family (`RES1`) parcels, and 90 percent are under 962 sq ft of plan area.
> The data do not tell garages apart from accessory dwelling units.

`mh_park_radius_m`, 300 m, is how far from a mobile-home park point a footprint may
become a mobile home.

`mh_min_area_sqft` and `mh_max_area_sqft`, 450 and 4,000 sq ft of plan area, bound
the footprints that may become mobile homes, with both bounds included. The minimum
is `DEFAULT_MIN_AREA_SQFT` of `brails/constants.py`, the smallest plan area the
footprint scrapers keep by default under the `'geohash'` id scheme. The maximum lies
above 3,069 sq ft, the 99th percentile of the plan areas of the 13,045 `RES2`
features of the local inventory files for eleven San Francisco Bay Area cities, so
that it keeps the largest mobile homes and leaves out buildings such as a park's
community building.

`moe_factor`, 2, sets the width of the diagnostic's bounds ([The diagnostic]). The
ACS states its margins at 90 percent confidence, so a margin is about 1.645 standard
errors, and the default bound of two margins about 3.3 standard errors. The column
`outside` then marks only gross disagreement with the census count, and a factor of 1
marks disagreement at the 90 percent level.

`min_unit_area_sqft`, 300 sq ft of gross area per unit, sets each footprint's
capacity and guards against placing more units in a building than its gross area can
hold. Gross area includes walls, corridors and shared space, so the value is meant to
rule out only implausible densities. It rests on the least size that the 2025
California Building Code sets statewide for a new dwelling unit: at least 190 sq ft
of habitable space, and for an efficiency dwelling unit a closet, kitchen fixtures
and a bathroom besides, about 230 to 260 sq ft of floor area inside the unit in all.
Estimates of the fraction of a residential building's floor area that lies inside its
units range from 70 to 88 percent, and at a typical 80 percent a unit of 240 sq ft
takes 300 sq ft of gross area. Smaller housing units exist: a city may allow
efficiency units of as little as 150 sq ft under California Health and Safety Code
section 17958.1, and the census counts as a housing unit a residential hotel room
that a permanent resident occupies. On such buildings the capacity is smaller than
the true unit count.

> [!NOTE]
> Bounds on the gross area per unit were compared on a prototype of the budget, not
> on `ACSUnitBudget` itself. In the local inventory files of eleven San Francisco Bay
> Area cities, 20 percent of the records of each city that state a multi-family
> occupancy class (`RES3A` to `RES3F`) and a unit count, 21,522 records in all, were
> read as bare `RES3` without a unit count (the first set), and the prototype drew
> their occupancy class and unit count (one seed, the mean of three worlds). In a
> second set, 20 percent of each city's single-family and multi-family records with a
> unit count were read as stating no use, and the 21,376 multi-family records among
> them were scored. Each set is the same for every bound. The table gives, for each
> set, the percentage of records whose drawn occupancy class equals the local one and
> the mean absolute error of the drawn unit count, and the census units placed in all
> eleven cities with the local inventory files as they are. At 200 to 300 the bound
> is the capacity, as `min_unit_area_sqft` sets it. At 350 to 600 it applies in the
> multi-family bins alone, with the capacity left at 300, a setting that
> `ACSUnitBudget` does not offer.
>
> | Gross area per unit | First set: exact class, error | Second set: exact class, error | Census units placed |
> |---|---|---|---|
> | 200 sq ft, the capacity | 38.6%, 4.48 units | 8.4%, 5.35 units | 71,216 |
> | 250 sq ft, the capacity | 39.5%, 4.30 units | 8.6%, 5.24 units | 68,403 |
> | 300 sq ft, the capacity (the default) | 40.1%, 4.15 units | 8.9%, 5.13 units | 66,082 |
> | 350 sq ft, the multi-family bins | 41.1%, 3.98 units | 9.0%, 5.04 units | 63,850 |
> | 400 sq ft, the multi-family bins | 42.0%, 3.86 units | 9.0%, 4.98 units | 61,983 |
> | 600 sq ft, the multi-family bins | 45.8%, 3.42 units | 10.2%, 4.70 units | 56,937 |
>
> Over the whole range, a larger gross area per unit drew the local occupancy class
> as often or more often and with a smaller error, and placed fewer of the census
> units. In the second set the bounds from 300 to 400 differ by 0.1 point.

A footprint with neither `GrossArea` nor a story count counts as one story
([Measuring the footprints]), a rule that errs toward too few units in a tall
building rather than too many in a low one.

### Another taxonomy

The occupancy classes are a choice, and the same procedure serves another taxonomy,
such as one used outside the United States. To use one, assign its values in the code
to `BIN_CLASSES`, `MOBILE_HOME_CLASS` and `RELABEL_CLASS`, to `RES3_CLASSES` and to
the tables `UNIT_COUNT_CLASSES`, `COUNT_BANDS` and `UNIT_MIDPOINTS`, all but the
first three in `brails/utils/unit_count_rules.py`. `unit_range` of that module must
also give the least and greatest unit counts of each new class of `BIN_CLASSES`
outside `RES3_CLASSES`, since the ranges of such classes are written in its code. The
reached footprints must use that taxonomy too, and the imputer must read the
occupancy classes in `UNIT_COUNT_CLASSES` as residential. The NSI footprint join also
reads these four, `RES3_CLASSES` directly and the other three through the module's
functions, so replacing them changes the join as well. A census table of another
country replaces `B25024_BINS` and `MOBILE_HOME_BIN` the same way. Either change is
made in the code, not through an argument.

## References

Placing housing units so that they agree with census counts was inspired by Lochhead,
Zsarnóczay and Deierlein (2026), who estimate the unit counts of multifamily
buildings by scaling their populations in the National Structure Inventory to the
housing units that the 2020 census counts in their census block. The budget of this
module differs from their estimate.

M. Lochhead, Á. Zsarnóczay and G. G. Deierlein, "Exposure matters: A synthesis
framework for high-resolution building inventory development", *International Journal
of Disaster Risk Reduction* 139 (2026) 106148,
[https://doi.org/10.1016/j.ijdrr.2026.106148].

[The census table and the occupancy classes]: #the-census-table-and-the-occupancy-classes
[The footprints]: #the-footprints
[Measuring the footprints]: #measuring-the-footprints
[Placing the mobile homes]: #placing-the-mobile-homes
[Computing each bin's residual]: #computing-each-bins-residual
[Reserving the dwellings]: #reserving-the-dwellings
[Giving the units in each world]: #giving-the-units-in-each-world
[Dropping and passing on the targets left]: #dropping-and-passing-on-the-targets-left
[Block groups without census counts]: #block-groups-without-census-counts
[Claims]: #claims
[Targets a caller names]: #targets-a-caller-names
[Results]: #results
[The log]: #the-log
[The gaps]: #the-gaps
[The diagnostic]: #the-diagnostic
[Possible worlds]: #possible-worlds
[The defaults]: #the-defaults
[https://doi.org/10.1016/j.ijdrr.2026.106148]: https://doi.org/10.1016/j.ijdrr.2026.106148
