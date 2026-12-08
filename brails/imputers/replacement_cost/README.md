# Replacement cost imputer

`ReplacementCostImputer` computes the replacement cost of buildings, the feature
`ReplacementCost`, from the buildings whose replacement cost is stated. It fills in a
missing value and recomputes a stated one, except a value from a local source, which
it keeps. Its constants are in `replacement_cost_imputer.py` beside this page. The
five defaults of its same-class neighbor draw are those of `ObservedDonorImputer`,
stated in [`brails/imputers/observed_donor_imputer/README.md`][observed-donor]. This
page states what the imputer reads, how it computes the gross area, the rate and the
value, where the defaults of its draw are stated, what its log records, and the scope
of the rates. The docstrings state the arguments in full, the return values and the
errors.

The imputer values a building as a rate per square foot times the building's gross
area. A building with an own rate takes that rate. A building without one takes the
rate of its donor, the building from which `ObservedDonorImputer` copied its missing
features. Failing that, it takes the rate of a nearby building of the same occupancy
class, drawn at random among the nearest by location, plan area, and story count (the
same-class neighbor draw). Section [Method] states the conditions of each step.

## Inputs

The imputer reads the features below from each building. The constructor names each
feature except the block group by a key whose default is the feature's name. The
table gives, for each feature, the section that describes what the imputer reads it
for:

| Feature | Key | What the imputer reads it for | Section |
|---|---|---|---|
| `ReplacementCost` | `value_key` | The stated value, which can give the building's own rate and is kept where it is local | [The value and the rate] |
| `GrossArea` | `gross_area_key` | The gross area the stated value is divided by | [The value and the rate] |
| `SourceString` | `source_string_key` | The source codes of the value and of the occupancy class | [The source codes] |
| `OccupancyClass` | `occupancy_key` | The occupancy class that the same-class neighbor draw matches | [The same-class neighbor draw] |
| `NumberOfStories` | `stories_key` | The story count of the gross area and of the draw's distance | [The gross area], [The same-class neighbor draw] |
| `BLOCKGROUP_GEOID` | No key | The block group of the draw's fallback | [The same-class neighbor draw] |

The footprint of each building gives its plan area and its location
([The gross area], [The same-class neighbor draw]). The methods and the constructor
also take the arguments below, besides the stages that `impute_stage` reads from
`freeze`, the inventory that `impute` values (`input_inventory`) and the keys of the
table above. The table gives the section that explains each:

| Argument | Of | Section |
|---|---|---|
| `stage`, `donor_stage`, `world`, `area_stage`, `areas` | `impute_stage` | [The stages] |
| `target_area_key` | `impute`, `impute_stage` | [The gross area] |
| `source_features` | Constructor | [The source codes] |
| `seed`, `k`, `cap_m`, `location_scale_m`, `area_weight`, `stories_weight` | Constructor | [The same-class neighbor draw] |

### The source codes

`AssetInventory.merge` records the source of each building's `ReplacementCost` in its
source string, the feature `SourceString`, as one of the codes of `SOURCE_CODES`, or
`SOURCE_CODE_NONE` where no source holds a value ([The source string] under
[Concepts] in `brails/compilers/README.md`). The source string holds one code for
each feature of `source_features`, in that order. This imputer reads the codes of the
value and of the occupancy class. `impute` writes into each source string the code
that `OUTCOME_VALUE_CODES` gives for the building's outcome, as [Results] states.
`impute_stage` writes no code, and its log gives the outcome.

The table gives, for each code, whether a value with that code can give its building
an own rate (`RATE_VALUE_CODES`), and whether a building whose occupancy class has
that code can be picked as a neighbor by the same-class neighbor draw
(`NEIGHBOR_CLASS_CODES`):

| Code | Label | Value: in `RATE_VALUE_CODES` | Occupancy class: in `NEIGHBOR_CLASS_CODES` |
|---|---|---|---|
| `L` | `local` | Yes | Yes |
| `F` | `footprint` | No | Yes |
| `N` | `nsi` | Yes | Yes |
| `R` | `derived` | Yes | Yes |
| `I` | `imputed` | No | No |
| `D` | `drawn` | No | No |
| `-` (`SOURCE_CODE_NONE`) | No label | No | No |

### The stages

`impute_stage` reads inventories that earlier steps froze with `StageFreeze`, each
frozen once under its name, and changes none of them:

- `stage`, the buildings' stage, holds the buildings.
- `donor_stage`, the donor stage, is the inventory that `imputation_donors_from_log`
  builds from the log of `ObservedDonorImputer.impute_stage`. It names, for each
  building and world, the donor whose copied values the building kept.
- `area_stage` is the stage from which the imputer reads `target_area_key`, for
  buildings frozen before their areas were computed. `areas` is an inventory read in
  its place, for areas that are not frozen. Without either, the imputer reads
  `target_area_key` from the buildings' stage.

In each world, the imputer reads that world's realization of each inventory, or, of
an inventory that holds a single world, that world. Given `world`, it values that
world alone. `impute`, which reads no donor stage, values one inventory the same way
with no donor named. The section [Concepts] of `brails/compilers/README.md` describes
possible worlds, frozen stages and donors under [Possible worlds],
[Stages and freezing] and [Donors].

### Replacement costs and gross areas from NSI

`ReplacementCost` often comes from the National Structure Inventory (NSI) through
`NSIFootprintJoin`, which also gives `GrossArea`. The join returns two inventories,
one with the value where exactly one of the NSI records it keeps on a footprint
states a value, and one with the sum where several do. `AssetInventory.merge` codes
them `N` and `R` when it merges them under the labels `nsi` and `derived`.
[`brails/scrapers/nsi_parser/README.md`][nsi] defines the NSI fields that the two
features are read from, in ["The fields and the features they become"][nsi-fields].
It states in [its section on NSI's footprint][nsi-footprint] how the `GrossArea` that
NSI states compares with the area of NSI's own footprint times NSI's story count. A
local inventory, such as the user's own, can supply either feature from any other
source.

## Method

The imputer values each world on its own. It first reads the own rate of every
building of the stage, as [The value and the rate] defines it, so every rate comes
from the values as frozen and none from a value the imputer writes. It then values
each building in ascending order of its id as a string, an order the result does not
depend on:

1. A building whose `ReplacementCost` is coded `L` keeps that value unchanged, logged
   as `OUTCOME_LOCAL_VALUE`, whether or not the value gives a rate.
2. Every other building needs a gross area, as [The gross area] states. A building
   without one gets no value (`OUTCOME_NO_AREA`).
3. The building takes the first rate that exists of the three that
   [The value and the rate] lists. Its value is that rate times its gross area, and a
   building without a rate gets no value.

Section [Results] gives the log of each building and the source code of each outcome.

> [!NOTE]
> For example, five buildings of one block group stand in a row 30 m apart, each on a
> footprint of 100 m², a plan area of 1,076.39 sq ft:
>
> - `a`, of `COM1` at 3 stories, states a `ReplacementCost` of 400,000 coded `N` and
>   a `GrossArea` of 1,500 sq ft. It takes its own rate, 266.67 per square foot, and
>   its value is 861,112.83.
> - `b`, of `COM1` at 2 stories, has no value, and the donor stage names `a` as its
>   donor. It takes the rate of `a`, and its value is 574,075.22.
> - `c`, of `COM1` with no story count, has no value and no donor. The same-class
>   neighbor draw gives it the rate of `a`, the only building of `COM1` with an own
>   rate (`OUTCOME_FEWER_THAN_K`), and its value is 287,037.61.
> - `d`, of `COM1`, states a `ReplacementCost` of 250,000 coded `L` and no
>   `GrossArea`. It keeps that value, which gives no rate.
> - `e` has no occupancy class and no value, so it gets none (`OUTCOME_NO_CLASS`).

### The gross area

By default, a building's gross area in a world is computed from its footprint:

```math
A = P \, n
```

Here $`A`$ is the gross area, $`P`$ is the plan area of the footprint in square feet,
and $`n`$ is the building's `NumberOfStories` in that world. The equation holds where
that story count is a finite number above zero, and the gross area is then logged as
`AREA_FROM_STORIES`. Otherwise the gross area is the plan area as one story,
$`A = P`$, logged as `AREA_FROM_PLAN_AREA`. A footprint that encloses no area gives
no gross area. `ACSUnitBudget`, which deals housing units to footprints, computes the
same gross area for a footprint without a `GrossArea`. The two labels are the
budget's too and are defined in `brails/constants.py`. The budget uses a
stated `GrossArea` where there is one, unless its caller gives the footprint's gross
area in `gross_areas`.

> [!NOTE]
> For example, a footprint of 100 m² has a plan area of 1,076.39 sq ft. At 3 stories
> its gross area is 3,229.17 sq ft (`AREA_FROM_STORIES`), and without a story count
> it is 1,076.39 sq ft (`AREA_FROM_PLAN_AREA`).

Given `target_area_key`, the imputer multiplies the rate by the gross area that
feature holds, read as [The stages] states, and logs that gross area as
`AREA_FROM_FEATURE`. The imputer then does not read the footprint for the area. A
building without a finite number above zero in that feature gets no value, unless it
keeps a local value. The same-class neighbor draw still locates a building by its
footprint, so a building that would take a neighbor's rate and whose footprint
encloses no area gets no value either.

### The value and the rate

A building has an own rate where the code of its `ReplacementCost` is among
`RATE_VALUE_CODES` ([The source codes]) and its `ReplacementCost` and `GrossArea` are
finite numbers above zero. The rate is the value divided by `GrossArea`. A value with
any other code, or without a `GrossArea`, gives no rate. Each building that needs a
rate takes the first of these three that exists:

1. The building's own rate, logged as `OUTCOME_OWN_RATE`.
2. The own rate of the donor that the donor stage names for the building in the
   world, the donor whose copied values the building kept, logged as
   `OUTCOME_IMPUTATION_DONOR`. The donor's occupancy class is not compared with the
   building's.
3. A rate from the same-class neighbor draw, which [The same-class neighbor draw]
   describes. A building without an occupancy class does not take the draw and gets
   no value (`OUTCOME_NO_CLASS`).

The value is the rate times the gross area that [The gross area] gives:

```math
V = r \, A, \qquad r = V_0 / G
```

Here $`V`$ is the value, $`r`$ is the rate, $`V_0`$ is the `ReplacementCost` of the
building whose own rate is taken, and $`G`$ is that building's `GrossArea`. A
computed value is a float, not rounded, in the units of the `ReplacementCost` its
rate came from. No area computed from the footprint enters a rate, so a rate does not
change with a world's story count. A rate multiplies `GrossArea` only where the
caller names `GrossArea` as `target_area_key`. Where that feature is read from the
buildings' stage, it gives each building with an own rate its stated value again,
since the rate is that value over the same `GrossArea`. The imputer does not adjust a
rate.

`impute` gives each value it computes from a building's own rate the code `R`, which
is also the code of a derived value. In an inventory that `impute` has valued, those
values therefore give rates again. Valuing that inventory a second time changes those
rates, and the values computed from them, wherever the gross area a value was
computed from differs from the building's `GrossArea`.

> [!NOTE]
> For example, building `a` of the example in [Method] states 400,000 over a
> `GrossArea` of 1,500 sq ft, a rate of 266.67 per square foot, and `impute` gives it
> 861,112.83, coded `R`. Valued again, the building has a rate of 574.08 per square
> foot, its 861,112.83 over the same `GrossArea`, and its value becomes 1,853,788.28.

A value that NSI states is divided by `GrossArea` to give the rate. By default the
rate multiplies the gross area computed from the footprint, so the value computed for
the same building is NSI's value divided by the ratio of `GrossArea` to that gross
area, $`V = V_0 / (G / A)`$. The imputer applies no scale factor.

> [!NOTE]
> The NSI page gives that ratio for NSI's own footprints, in [its section on NSI's
> footprint][nsi-footprint]. Among the 137,869 San Francisco records of the NSI 2026
> Base that are alone on their NSI footprint, the median record has a ratio of 1.0,
> and a quarter of the records have a ratio of 0.706 or less. For a building with one
> NSI record whose footprint and story count in the inventory agree with NSI's, the
> value is therefore NSI's for the median record, and about 1.42 times NSI's value or
> more for that quarter of the records. For a building on a footprint that holds
> several NSI records, the rate is the join's summed value over its summed
> `GrossArea`, so the value is the join's sum where that summed `GrossArea` equals
> the gross area. Where the building's footprint and story count in the inventory
> agree with NSI's and the join keeps that footprint's records, the two areas agree:
> the NSI page, in the same section, finds the summed `GrossArea` of a San Francisco
> footprint's records equal to its area times its stories to within 0.002 percent.

### The same-class neighbor draw

The draw serves every building without a local value that has an occupancy class and
a gross area but no own rate and no donor with one. For each occupancy class, it
builds one pool over the world's buildings of that occupancy class that have an own
rate, a local value's rate included, and whose occupancy class carries a code of
`NEIGHBOR_CLASS_CODES` ([The source codes]). A candidate whose occupancy class was
itself imputed or drawn is therefore left out of the draw.

The draw is that of `ObservedDonorImputer`, run with that imputer's distance, pick
and block-group fallback, which
[`brails/imputers/observed_donor_imputer/README.md`][observed-donor] describes. It
reads the `NumberOfStories` of the world. Its outcome is that of
`ObservedDonorImputer`: `OUTCOME_DONOR` or `OUTCOME_FEWER_THAN_K` within the cap,
`OUTCOME_BLOCK_GROUP` from the block group, `OUTCOME_NO_DONOR` without either, and
`OUTCOME_NO_AREA` for a building it cannot locate, as [The gross area] states. Each
pick's random number is keyed with the imputer's `seed`, as the section
[Possible worlds] under [Concepts] of `brails/compilers/README.md` describes. The
number is also keyed with a purpose label that keeps it apart from every other draw,
`same_class_neighbor:observed_donor` or
`same_class_neighbor:observed_donor_fallback`, which `NEIGHBOR_PURPOSE_PREFIX` forms.

The draw's five defaults are those of `ObservedDonorImputer`, which its README states
under ["Defaults"][observed-defaults]. `k`, `cap_m` and `location_scale_m` are not
calibrated yet for the value, and the second note below measures the two weights,
`area_weight` and `stories_weight`. A caller can pass all five to the constructor,
and a run that also imputes occupancy class and story count should pass the values
it gives `ObservedDonorImputer`.

The rate of an NSI record is the value that
[`brails/scrapers/nsi_parser/README.md`][nsi] calls NSI's full replacement value,
over its `GrossArea`. In the NSI 2026 Base records of one county, NSI's rate varies
with location only for single-family homes, through the adjustment NSI makes for the
income of the Census tract. Outside `RES1`, the rate of those records
falls slightly and consistently as `GrossArea` grows. The draw therefore weighs plan
area and story count beside the location, as `ObservedDonorImputer` does.

> [!NOTE]
> Measured on the records of the NSI 2026 Base for the nine San Francisco Bay Area
> counties:
>
> - Across the 210 San Francisco tracts that hold a `RES1-1SNB` record, the tract
>   medians of the rate for that subtype run from 220 dollars per square foot at the
>   tenth percentile to 428 at the ninetieth.
> - In each of the nine counties, records outside `RES1` with the same NSI occupancy
>   type (NSI's occupancy code, which adds a subtype for single-family homes) and the
>   same `GrossArea` carry the same rate, and 357,024 of the 687,615 records outside
>   `RES1` share both with another record of their county.
> - Over the 46,183 pairs of occupancy type and `GrossArea` found outside `RES1` in
>   more than one county, the rate differs between counties by at most 9.8 percent.
> - Over all San Francisco records of `COM1`, `COM4`, `RES3A`, `RES3C`, `RES3F`, and
>   `IND2`, doubling `GrossArea` lowers the rate by 2.4 to 3.9 percent within each
>   occupancy class, and the correlation of the logarithms of rate and `GrossArea`
>   lies between -0.98 and -0.81.
> - Over the 48,275 `RES1-1SNB` records of San Francisco, the correlation is -0.06,
>   since the tract income adjustment spreads the rate. With the tract means removed,
>   the rate falls by about 7 percent per doubling of `GrossArea`, and the
>   correlation is -0.73.

> [!NOTE]
> To measure how far the plan-area and story terms narrow the spread of rates among
> neighbors, a separate script, not the imputer's draw, ranked the San Francisco
> records of the NSI 2026 Base that are alone on their NSI footprint by those two
> terms alone, computed from NSI's own footprint area and story count. The ranking
> had no location term, no cap, no block-group fallback and no random pick. It
> scored the 10 nearest, where the draw picks one among the `k` nearest, 20 by
> default. It covered the 12 occupancy classes outside `RES1` that have 300 or more
> such records (43,339 records), at an area weight of 2 and a story weight of 1. In
> each of the `RES3` and `RES4` occupancy classes, 49 to 84 percent of these records
> share their exact footprint area with more than ten others, so ties in the distance
> were broken at random. For up to 1,000 records per occupancy class, each record's
> error is the mean relative difference between its rate and the rates of its 10
> nearest other records of the occupancy class, the mean of $`|r_c / r_t - 1|`$ with
> $`r_t`$ its rate and $`r_c`$ a neighbor's. With the plan-area term alone, the
> median of that error over the records of an occupancy class is at most 5 percent.
> It is 4.2 to 4.5 percent in `RES3B` over two samples of records and two ways of
> breaking ties, and at most 2.2 percent outside the `RES3` occupancy classes. With
> both terms, on the same records, the median is at most 0.3 percent. That result is
> the same at the imputer's default weights of 1 and 1, so the measurement does not
> distinguish those defaults from weights of 2 and 1.

## Results

`impute_stage` returns a `ReplacementCostResult`, which holds the values, the log and
the seed of the same-class neighbor draw. The values cover every building with a
value in some world, own-rate and local values included, with `None` in a world
without one. `impute` returns a copy of the inventory in which each building's value
is replaced by the imputer's, with `None` in a world without one, or removed where
the building gets none in any world. It writes the value's code into each source
string, `SOURCE_CODE_NONE` where there is no value, and leaves a building without a
source string without one.

The log holds one row per building and world, with these columns:

| Column | Content |
|---|---|
| `asset_id`, `world` | The building and the world of the row |
| `outcome` | How the building was valued, or why it got no value, as the table below gives |
| `donor_id` | The donor or neighbor whose rate the building took, and missing otherwise |
| `distance_m` | The great-circle distance in meters to the neighbor that the same-class neighbor draw picked, and NaN otherwise |
| `rate` | The rate the value came from, and on the row of a kept local value the building's own rate, where it has one |
| `footprint_gross_area_sqft` | The gross area the rate multiplies, whether computed from the footprint or read from `target_area_key`, logged also where the building then gets no rate, and NaN on the row of a kept local value and where the building has no gross area or the draw cannot locate it |
| `area_source` | Where that gross area came from, `stories` (`AREA_FROM_STORIES`), `plan_area` (`AREA_FROM_PLAN_AREA`) or `feature` (`AREA_FROM_FEATURE`), and missing where the gross area is NaN |

`OUTCOME_VALUE_CODES` gives, for the row's outcome, the source code of the value, and
none for an outcome it does not list. The table gives each outcome, its string in
the log, the code that `impute` writes for the value, and the section that sets the
outcome:

| Outcome | In the log | Code `impute` writes | Section |
|---|---|---|---|
| `OUTCOME_LOCAL_VALUE` | `local_value` | `L` | [Method] |
| `OUTCOME_OWN_RATE` | `own_rate` | `R` | [The value and the rate] |
| `OUTCOME_IMPUTATION_DONOR` | `imputation_donor` | `I` | [The value and the rate] |
| `OUTCOME_DONOR` | `donor` | `I` | [The same-class neighbor draw] |
| `OUTCOME_FEWER_THAN_K` | `fewer_than_k` | `I` | [The same-class neighbor draw] |
| `OUTCOME_BLOCK_GROUP` | `block_group` | `I` | [The same-class neighbor draw] |
| `OUTCOME_NO_DONOR` | `no_donor` | `-`, no value | [The same-class neighbor draw] |
| `OUTCOME_NO_AREA` | `no_area` | `-`, no value | [The gross area] |
| `OUTCOME_NO_CLASS` | `no_class` | `-`, no value | [The value and the rate] |

> [!NOTE]
> For example, on the five buildings of the example in [Method], `impute`, which
> reads no donor stage, writes the code `R` for the value of `a`, `L` for that of
> `d`, and `-` for `e`. It writes `I` for the values of `b` and `c`, which both take
> the rate of `a` from the same-class neighbor draw.

## Scope

A building that `ObservedDonorImputer` filled and that has no own rate takes the rate
of the donor it copied from where that donor has an own rate, so the value then comes
from the building that supplied its other missing features. That donor lies within
the cap of `ObservedDonorImputer` or in the building's block group. The donor's
occupancy class can differ from the building's where that imputer relaxed its
occupancy class filter because fewer than `k` donors matched, or where the building's
occupancy class came from another source. The donor's rate is used all the same.

The occupancy class filter of the same-class neighbor draw puts NSI's single-family
subtypes in one pool, since the occupancy class that `NSIFootprintJoin` gives a
footprint carries no subtype ([`brails/scrapers/nsi_parser/README.md`][nsi],
["The fields and the features they become"][nsi-fields]).

> [!NOTE]
> In the records of the NSI 2026 Base for San Francisco, the median rate is 316
> dollars per square foot for `RES1-1SNB` (48,275 records) and 381 for `RES1-1SWB`
> (15,289 records).

[Method]: #method
[Results]: #results
[The source codes]: #the-source-codes
[The stages]: #the-stages
[The gross area]: #the-gross-area
[The value and the rate]: #the-value-and-the-rate
[The same-class neighbor draw]: #the-same-class-neighbor-draw
[observed-donor]: ../observed_donor_imputer/README.md
[observed-defaults]: ../observed_donor_imputer/README.md#defaults
[Concepts]: ../../compilers/README.md#concepts
[Possible worlds]: ../../compilers/README.md#possible-worlds
[Stages and freezing]: ../../compilers/README.md#stages-and-freezing
[Donors]: ../../compilers/README.md#donors
[The source string]: ../../compilers/README.md#the-source-string
[nsi]: ../../scrapers/nsi_parser/README.md
[nsi-fields]: ../../scrapers/nsi_parser/README.md#the-fields-and-the-features-they-become
[nsi-footprint]: ../../scrapers/nsi_parser/README.md#sqft-and-the-footprint
