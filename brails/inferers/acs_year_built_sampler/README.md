# ACS year-built sampler

`ACSYearBuiltSampler` draws a construction year for each residential asset from two
tables of the American Community Survey (ACS): the housing units by year built in the
asset's block group, and the housing units by year built and by the number of units
in the building in the asset's tract. A residential asset is one whose occupancy
class is among those [Scope] lists. The variable lists and the packaged defaults are
constants in `acs_year_built_sampler.py` beside this page. The class docstring states
what a caller passes and receives. This page states which table cells the sampler
reads, how it combines them, what its fit reports, and the scope of the defaults.

## Inputs

The sampler is constructed with three census tables and then fitted on an inventory
with `fit`. The table names the section of this page that explains each argument of
the constructor:

| Argument | What the page explains | Section |
|---|---|---|
| `b25034_block_groups`, `b25034_tracts` | The cells read, and when a block group takes its tract's shares | [The tables], [The bin shares] |
| `b25127_tracts` | The cells read, and the pooled rows of each county | [The tables], [The size-class rows] |
| `smoothing` | The pseudo-units of the pooled rows added to a tract's B25127 counts, and its default | [The size-class rows] |
| `seed`, `world` | Their part in the key of the draw, and the one world a sampler draws for | [The draw], [Scope] |
| `occupancy_key`, `units_key`, `block_group_key` | The features read, and the assets that enter the fit | [The assets] |
| `year_built_key` | Where the drawn year is written | [Results] |

### The tables

The sampler reads the ACS 2024 five-year estimates of the U.S. Census Bureau, which
pool the surveys of 2020 to 2024. The caller passes three tables as data frames:
B25034 per block group, B25034 per tract and B25127 per tract. Each is indexed by
GEOID string with the ACS variable ids as columns, the form the Census API returns.
The package contains the variable ids, not the data.

Table B25034, Year Structure Built, counts housing units, occupied and vacant, in ten
bins: 1939 or earlier, the eight decades from 1940 to 1949 through 2010 to 2019, and
2020 or later. `B25034_BINS` lists the bins with their variables, `B25034_011E` for
the oldest to `B25034_002E` for the newest. The total, `B25034_001E`, is not read.

Table B25127, Tenure by Year Structure Built by Units in Structure, counts occupied
housing units only. It splits them by tenure, by six coarser year bins
(`COARSE_YEARS`, in the table below) and by six classes of units in structure
(`SIZE_CLASSES`, in the table of [The assets]). The Census Bureau publishes it down
to the tract, not the block group. `B25127_CELLS` names its 36 cells of year bin by
size class, each the sum of an owner-occupied variable (lines 004 to 044) and a
renter-occupied one (lines 047 to 087). The totals and subtotals are not read.

Each coarse bin of B25127 spans one or two bins of B25034, as the table gives:

| Coarse bin of B25127 (`COARSE_YEARS`) | Bins of B25034 it spans |
|---|---|
| 1939 or earlier | 1939 or earlier |
| 1940 to 1959 | 1940 to 1949, 1950 to 1959 |
| 1960 to 1979 | 1960 to 1969, 1970 to 1979 |
| 1980 to 1999 | 1980 to 1989, 1990 to 1999 |
| 2000 to 2019 | 2000 to 2009, 2010 to 2019 |
| 2020 or later | 2020 or later |

A negative estimate is the code the Census API gives in place of an estimate it does
not publish. The sampler reads it as zero in every table, and `fit_report` counts
such values per block group ([Results]). `ACSTableScraper` gives these codes as NaN,
which the sampler refuses when it is constructed, so the rule applies only to a table
that keeps the codes.

### The assets

`fit`, `check` and `draw` read three features of each asset: its occupancy class, its
unit count and its block group, by default `OccupancyClass`, `NumberOfUnits` and
`BLOCKGROUP_GEOID` (`BLOCK_GROUP_KEY`). An asset enters the fit when all three are
usable and its occupancy class is one the sampler covers ([Scope]). A usable
occupancy class is a string, a usable unit count reads as a finite number of at least
1 and is not a boolean, and a usable block group is a GEOID string of 12 digits.
`fit` passes over any other asset, and it raises where one of the three features has
one value per possible world.

An asset's size class comes from `size_class`. An asset of RES2 is a mobile home, in
the class `'Manufactured home'`, whatever its unit count. An asset of any other
occupancy class is placed by its unit count against `SIZE_CLASS_BOUNDS`, (1, 4, 19,
49), each bound the largest unit count of its class. The table gives the class of
each unit count:

| B25127 label | Name in `SIZE_CLASSES` | Unit count of an asset other than RES2 |
|---|---|---|
| "1, detached or attached" | `'1 unit'` | 1 |
| "2 to 4" | `'2 to 4'` | Above 1, up to 4 |
| "5 to 19" | `'5 to 19'` | Above 4, up to 19 |
| "20 to 49" | `'20 to 49'` | Above 19, up to 49 |
| "50 or more" | `'50 or more'` | Above 49 |
| "Mobile home, boat, RV, van, etc." | `'Manufactured home'` | None: the class of every RES2 asset |

## Method

The sampler fits, for each block group, one distribution of construction years per
size class, and draws each asset's year from the distribution of its block group and
size class. B25127 leaves out vacant units, and B25034 includes them. The sampler
therefore takes from B25127 only how the years of each size class spread over the
tract's six coarse bins, and B25034 sets how the block group's units fall over the
ten bins of year built. The fit splits each coarse bin by the B25034 shares and then
adjusts the size-class distributions, weighted by the block group's units of each
size class, toward those shares. The section [Concepts] of
`brails/compilers/README.md` describes the world a fit reads, and its subsection
[Possible worlds] describes the keyed random numbers of a draw.

`fit` reads one world's inventory and sums, for each block group among the
inventory's residential assets, the units of the assets in each size class. It then
fits each block group separately in four steps, and `draw` runs a fifth:

1. [The bin shares]: the block group's shares of the ten bins of B25034.
2. [The size-class rows]: for each size class, a distribution over the six coarse
   bins from the tract's B25127 counts.
3. [The split of the coarse bins]: each coarse bin's probability divided among the
   bins of B25034 it spans.
4. [The raking]: the size-class rows adjusted until the block group's expected units
   per bin meet its shares.
5. [The draw]: each asset's year, from the row of its block group and size class.

### The bin shares

The block group's B25034 counts, divided by their total, give its shares of the ten
bins. A block group missing from the block-group table, or whose counts there sum to
zero, takes its tract's shares from the tract table. Where the tract is missing from
the tract table or its counts there sum to zero too, the block group is not fitted,
and `check` refuses its assets.

### The size-class rows

The tract's B25127 counts give, for each size class, a distribution over the six
coarse bins. Each size-class row is smoothed toward the same row pooled over every
tract of the county in the B25127 table: `smoothing` pseudo-units of the pooled
distribution are added to the tract's counts before the row is normalized. For size
class $`c`$ and coarse bin $`j`$, the row's probability is

```math
p_{c,j} = (n_{c,j} + s \, q_{c,j}) / (N_c + s)
```

Here $`n_{c,j}`$ is the tract's count of units of size class $`c`$ in coarse bin
$`j`$, both tenures summed, $`N_c`$ is its sum over the six coarse bins, $`s`$ is
`smoothing`, and $`q_{c,j}`$ is the county's pooled row: the counts of every tract of
the county in the table, summed and normalized over the six bins, and uniform where
the county has no unit of the size class.

- A tract missing from B25127 takes the county's pooled rows alone.
- A county with no tract in the table leaves the block group unfitted, and `check`
  refuses its assets.
- At a `smoothing` of 0 nothing is added, and a size-class row with no counts in the
  tract becomes uniform over the six bins.

`DEFAULT_SMOOTHING` is 20 pseudo-units, a value not calibrated yet. It keeps a
tract's empty B25127 cells from ruling out a combination of size class and coarse
bin. Without smoothing, a tract with buildings of 50 or more units but none built
from 2000 to 2019 would forbid such a building in every block group of the tract, and
the raking could have no solution. To use another value, pass it as `smoothing`.

> [!NOTE]
> For example, the only two tracts of a county in the B25127 table count their units
> of the size class `'50 or more'`, by coarse bin from the oldest, as 0, 30, 50, 20,
> 0 and 0, and as 10, 0, 10, 30, 40 and 10. The county's pooled row is 0.05, 0.15,
> 0.30, 0.25, 0.20 and 0.05. With 20 pseudo-units, the first tract's counts become 1,
> 33, 56, 25, 4 and 1, out of 120, so its row gives the bin 2000 to 2019 a
> probability of $`4/120`$, about 0.033, where its own counts give none. With a
> `smoothing` of 0, its row is 0, 0.30, 0.50, 0.20, 0 and 0.

> [!NOTE]
> SimCenter's evaluation code for the method, not `ACSYearBuiltSampler`, scored
> values of 5, 20 and 50 pseudo-units on two building tables. Each joins a city's
> assessor roll, which records construction years, to the buildings of the city's own
> footprint layer. The scored buildings are those whose recorded occupancy class is
> RES1, RES2 or RES3A to RES3F and whose footprint is at least 450 square feet:
> 142,542 in San Francisco and 26,264 in Hayward, the same buildings at every value.
> A building's size class and unit count come from the National Structure Inventory
> (NSI): the size class from its NSI occupancy class, and the unit count from NSI,
> clamped for RES1 and RES3A to RES3F into the unit range of that class, or, where
> NSI gives none, a fixed count for that class: the midpoint of its unit range for
> RES1 and RES3A to RES3E, 1 for RES2 and 100 for RES3F. The measure is the sum, over
> the ten bins of B25034, of the absolute difference between the expected number of
> buildings in the bin (the sum of the buildings' probabilities for the bin) and the
> number whose recorded year falls in the bin:
>
> | Pseudo-units | Hayward, 26,264 buildings, pool of Alameda County | San Francisco, 142,542 buildings, pool of three counties |
> |---|---|---|
> | 5 | 6,869 | 31,149 |
> | 20 | 7,124 | 31,669 |
> | 50 | 7,313 | 32,480 |
>
> In Hayward the pooled rows were formed over Alameda County, the pool this class
> forms when the B25127 table contains every tract of the county. In San Francisco
> they were formed over San Francisco, San Mateo and Marin counties together, a pool
> this class does not form, so the San Francisco column does not measure this class's
> smoothing. In Hayward the measure grows by about 6 percent from 5 to 50
> pseudo-units, and 5 scores lowest. The evaluation gives no uncertainty for the
> measure. The comparison does not support the default of 20 and does not establish
> another value.

### The split of the coarse bins

Each coarse bin's probability is then split among the bins of B25034 it spans, in
proportion to the block group's shares. For size class $`c`$ and a bin $`b`$ of
B25034 in coarse bin $`j`$, the split gives

```math
r_{c,b} = p_{c,j} \, a_b / A_j
```

Here $`a_b`$ is the block group's share of bin $`b`$ ([The bin shares]), and $`A_j`$
is the sum of the shares of the bins of B25034 that $`j`$ spans. A bin of B25034 with
a zero share gets no probability, and a size-class row left with no probability takes
the block group's shares.

> [!NOTE]
> For example, a block group's B25034 shares are 0.06 for 1940 to 1949, 0.09 for 1950
> to 1959 and 0 for 2020 or later. The split divides a size-class row's 0.30 for the
> coarse bin 1940 to 1959 into 0.12 for 1940 to 1949 and 0.18 for 1950 to 1959. The
> row's probability for 2020 or later is dropped, since the block group has no units
> in that bin.

### The raking

The last step of the fit rakes the size-class rows by iterative proportional fitting.
Each row is weighted by the units of its size class in the block group, and the rows
are adjusted until the expected units per bin of B25034, summed over the size
classes, equal the bin's share times the block group's units:

```math
\sum_c u_c \, \pi_{c,b} = a_b \, U \quad \text{for every bin } b
```

Here $`u_c`$ is the block group's units of size class $`c`$, $`U`$ is their sum over
the size classes, $`\pi_{c,b}`$ is the raked row's probability for bin $`b`$. Each
raked row sums to one. All six rows are fitted, including those of size classes with
no asset in the block group, which carry no weight in the raking.

The raking stops when the largest bin residual,
$`\max_b |\sum_c u_c \, \pi_{c,b} - a_b \, U| / U`$, falls below `RAKE_TOLERANCE`,
1e-12, or when the passes reach `RAKE_ITERATIONS`, 10,000. Both are settings of the
numerical method, not calibrated against data. `fit_report` records the passes, the
final residual and whether the raking converged ([Results]). A block group whose
raking does not converge keeps its last rows.

> [!NOTE]
> For example, in a block group whose assets are all of one size class, the row of
> that size class alone carries the weight, so the raking makes it equal to the block
> group's shares.

### The draw

`draw` gives each asset a year from the fitted row of its block group and size class.
The row's probability for a bin is spread evenly over the bin's years, and one
uniform random number per asset picks the year from the result. The number is keyed
by the asset's id, the sampler's `seed` and `world`, the `iteration` that `draw` is
given and the purpose label `ACS_YEAR_PURPOSE`. A call on an inventory of one asset
reads that asset's row from the fit, so the asset gets the year it would get in a
draw on the fitted inventory.

The years of the two open bins come from two constants. `OLDEST_YEAR`, 1890, is the
first year of the oldest bin, 1939 or earlier, which the table leaves without one. It
is not a published bound. It sets the years drawn in that bin, and the Hazus
earthquake inferers of BRAILS return the same result for any of them. All 50 years
from 1890 to 1939 fall in the earliest era of every design-level table, since no
table's second era begins before 1940. They also fall in the earliest era of the
structure type tables, which ends before 1950. `NEWEST_YEAR` is 2024, the last survey
year of the estimates. It closes the newest bin, 2020 or later, at five years.

## Results

`fit` returns the sampler, fitted. Its property `vectors` gives the fitted rows, one
per block group and size class, with the ten bins of B25034 as columns and each row
summing to one. `draw` returns the drawn years as integers indexed by asset id, and
`infer` returns a copy of the inventory with each year written under
`year_built_key`. The written year replaces a year the asset already has.

`fit_report` has one row for each block group among the assets of the fit, with these
columns:

| Column | What it gives | Section |
|---|---|---|
| `shares_origin` | `'block_group'` where the block group's own B25034 counts gave the shares, `'tract'` where its tract's did, missing where neither did | [The bin shares] |
| `conditional_origin` | `'tract'` where the tract's B25127 rows were smoothed toward the pooled rows, `'county_pool'` where the pooled rows stood alone, missing where the block group was not fitted | [The size-class rows] |
| `fitted_assets` | The block group's assets in the fit | [The assets] |
| `fitted_units` | Their units, summed | [The assets] |
| `negative_values` | The negative estimates read as zero in the rows of the block group and of its tract that the fit read, not in the county's pooled rows | [The tables] |
| `iterations` | The raking passes, 0 where the block group was not fitted | [The raking] |
| `residual` | The final residual as a share of the block group's units, missing where the block group was not fitted | [The raking] |
| `converged` | Whether the residual fell below `RAKE_TOLERANCE`, false where the block group was not fitted | [The raking] |

`check` gives each asset a `diagnosis`, a `detail` that says why it fails, and a
`resolvable_by` that names the failing feature where only one feature fails, except
for an unsupported asset. An asset that passes has the diagnosis `'OK'`, and `draw`
and `infer` refuse an inventory in which an asset does not pass. The table gives the
other diagnoses in order of precedence, so an asset that meets two rows takes the
first:

| `diagnosis` | The asset | Section |
|---|---|---|
| `'unsupported'` | One of its three features has one value per possible world | [Scope] |
| `'invalid'` | One of its three features is absent or unusable | [The assets] |
| `'infeasible'` | Its occupancy class is not covered, or its block group has no fitted distribution | [Scope], [The bin shares], [The size-class rows] |

## Scope

The sampler covers `UNIT_COUNT_CLASSES` of `brails/utils/unit_count_rules.py`: RES1,
RES2 and RES3A to RES3F, the Hazus single-family, mobile home and multi-family
occupancy classes. An asset of any other occupancy class, such as RES4 to RES6 or a
bare RES3, is not covered, and `check` refuses it.

A sampler draws for the one world it is constructed with, and its fit reads that
world's inventory, so each world of a study takes its own sampler, with the seed of
the run. The constructor refuses a world other than the default without a seed, and
that seed must be the run's.

A draw depends on more than its asset. Through the raking, it depends on the size
classes and units of the other residential assets of its block group in the fitted
inventory, and, through the pooled rows, on every tract of its county in the B25127
table. A block group with no asset in the fit has no fitted distribution, so `check`
refuses an asset there. Fit the sampler on the inventory of the whole study area, and
pass B25127 rows for every tract of each county the study area touches.

[Scope]: #scope
[The tables]: #the-tables
[The assets]: #the-assets
[The bin shares]: #the-bin-shares
[The size-class rows]: #the-size-class-rows
[The split of the coarse bins]: #the-split-of-the-coarse-bins
[The raking]: #the-raking
[The draw]: #the-draw
[Results]: #results
[Concepts]: ../../compilers/README.md#concepts
[Possible worlds]: ../../compilers/README.md#possible-worlds
