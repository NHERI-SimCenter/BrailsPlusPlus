# Residential neighbor year sampler

`ResidentialNeighborYearSampler` copies to a building the construction year of a
nearby residential building that has one in the same possible world. A building is
*residential* here when its occupancy class is one of the residential occupancy
classes, those of `UNIT_COUNT_CLASSES`: RES1, RES2 and RES3A to RES3F, but not RES4
to RES6. The sampler runs the donor search of `ObservedDonorImputer`, in
`brails/imputers/observed_donor_imputer/observed_donor_imputer.py`, on the
residential buildings of a frozen stage, and takes its defaults from that module. The
class is in `residential_neighbor_year_sampler.py` beside this page. The docstrings
state what a caller passes and receives. This page states which buildings the sampler
reads, how it draws a donor and why the search is configured as it is, where its
defaults come from, what it returns, and where it applies.

## Inputs

The sampler reads as its donors the residential buildings of one world of a frozen
stage that have a year, as [The donors] defines them, and it reads an inventory of
the buildings it draws for ([The buildings drawn for]). The section [Concepts] of
`brails/compilers/README.md` describes the terms possible world, frozen stage and
donor under [Possible worlds], [Stages and freezing] and [Donors]. `seed`, `world`,
`k`, `cap_m`, `occupancy_key` and `year_built_key` are arguments of the class. The
table lists the features and arguments the sampler reads, and the section that states
each rule.

| Feature or argument | What the sampler reads it for | Section |
|---|---|---|
| `occupancy_key` | Which buildings of the stage are donors, and which buildings of the inventory it draws for | [The donors], [The buildings drawn for], [Scope] |
| `year_built_key` | The donors' years, and the name under which the copied year is written | [The donors], [Results] |
| `BLOCK_GROUP_KEY` | The block group of each donor and of each building drawn for | [The block-group fallback] |
| Coordinates | The centroids between which distances are measured, and whether a building has an area | [The index], [The nearest donors] |
| `k`, `cap_m` | The number of nearest donors drawn among, and the distance within which they are sought | [The nearest donors], [The defaults] |
| `seed`, `world` | The seed and the world on which the uniform of a draw depends, and the world of the stage that `select_donors` reads | [The donors], [The draw], [Scope] |

### The donors

`select_donors` reads one world of a frozen stage: the world the sampler is
constructed with where the stage has several worlds, and the stage as it is where it
has one. It refuses a stage of several worlds that does not have the sampler's world.
In the world it reads, the *donors* are the buildings whose `occupancy_key` is in
`UNIT_COUNT_CLASSES`, in `brails/utils/unit_count_rules.py`, and whose
`year_built_key` is a whole number, whatever its source: an integer other than a
boolean, or a float with an integral value. `select_donors` refuses the stage where,
in the world it reads, an asset's `occupancy_key` or `year_built_key` still has one
value per world, as in a stage of one world that stores a list.

> [!NOTE]
> For example, a RES1 building whose `year_built_key` is 1950 or 1950.0 is a donor,
> and one whose `year_built_key` is 1950.5, `'1950'` or `True` is not. A RES4
> building is not a donor, whatever its year.

### The buildings drawn for

`check`, `draw`, `draw_details` and `infer` take an inventory of one world. [Scope]
states which of its buildings the sampler draws for. The sampler reads each
building's coordinates, its block group under `BLOCK_GROUP_KEY` ([The block-group
fallback]), and its `occupancy_key`, which must be a string. A building whose
`occupancy_key` or `BLOCK_GROUP_KEY` has one value per possible world is refused,
since the sampler takes one world at a time. `check` gives each refusal a diagnosis,
and `draw`, `draw_details` and `infer` refuse an inventory in which a building does
not pass `check` ([Results]).

## Method

The sampler gives each building outside the residential occupancy classes the
construction year of a residential building near it. `draw` calls `draw_details`, and
`infer` calls `check` and then `draw`. `draw_details` runs in four steps:

1. [The index]: the call indexes the donors and the sites of the inventory's
   buildings.
2. The call diagnoses each building as `check` does, and refuses the inventory where
   a building does not pass ([Results]).
3. Each building draws one donor by the `draw` of `ObservedDonorImputer`: among [The
   nearest donors] where a donor lies within `cap_m`, and in [The block-group
   fallback] where none does.
4. [The draw]: the building takes the year of the donor it draws.

### The index

Each call of `check`, `draw` or `draw_details` indexes the donors and the sites of
the inventory's buildings. The index leaves out every building whose coordinates
enclose no area. Such a donor is never drawn, and `donors` does not list it. `check`
refuses such a building of the inventory ([Results]).

### The nearest donors

Each building draws one donor among the `k` nearest within `cap_m`, or among all the
donors within `cap_m` where fewer than `k` lie within it. Donors at equal distance
are ranked in ascending order of their id as a string. A donor's weight falls with
its distance from the building, and its chance is its weight divided by the sum of
the weights:

```math
w_i = 1 / \max(d_i, d_{\min}), \qquad p_i = w_i / \sum_j w_j
```

Here $`d_i`$ is the distance from the building to donor $`i`$, $`w_i`$ is the weight
of donor $`i`$, $`p_i`$ is its chance, and the sum runs over the donors drawn among.
$`d_{\min}`$ is `MIN_WEIGHT_DISTANCE` of the donor search, `1e-9` m in this sampler,
so a donor whose centroid is the building's takes nearly all the weight. The distance
is location alone: the great-circle distance in meters between centroids.

The imputer's own distance also compares log plan area and story count, terms that
rank a building against others of its kind. Every donor here is of another kind, a
residential building for a building outside the residential occupancy classes, so
those terms would rank the donors by how much they resemble the building in size, not
by where they stand.

> [!NOTE]
> For example, a building has three donors within `cap_m`, at 100, 200 and 400 m.
> Fewer than `k`, 20 by default, lie within `cap_m`, so the building draws among all
> three. All three lie farther than $`d_{\min}`$, so their weights stand in the ratio
> 4 : 2 : 1, and the three are drawn with chances of 4/7, 2/7 and 1/7, about 0.57,
> 0.29 and 0.14. With the default `k`, a building with 25 donors within `cap_m` draws
> among its 20 nearest.

### The block-group fallback

A building with no donor within `cap_m` draws one donor of its block group, read from
`BLOCK_GROUP_KEY`, with equal weights. The fallback keeps the copied year of such a
building inside its block group. The donor drawn always lies beyond `cap_m`, since
the fallback runs only where no donor lies within it. A building or a donor has no
block group where its `BLOCK_GROUP_KEY` is absent, is not a string, or is an empty
string or the marker `'NA'`, the two strings BRAILS reads as a missing value.

`check` refuses a building that has no donor within `cap_m` and none in its block
group, and says why. The building's diagnosis is `'no_donor'` where the building has
a block group without a donor, and `'invalid'` where it has no block group, unless a
failure of another kind comes first in the order that [Results] gives.

> [!NOTE]
> For example, a building whose nearest donor lies about 10 km away, in a block group
> with three donors, draws each of the three with a chance of 1/3. In `draw_details`,
> its `outcome` is `'block_group'`.

### The draw

The building takes the year of the donor it draws. Both the draw among the nearest
donors and the block-group draw are made by the `draw` of `ObservedDonorImputer`, run
with the building's status given as residential. That `draw` matches the donors whose
status equals the one given for the building. The sampler configures the status as
whether `occupancy_key` is in `UNIT_COUNT_CLASSES`, so the `draw` matches the
residential donors. If the status were read from the building's own occupancy class,
which lies outside the residential occupancy classes, the `draw` would match none.

The uniform of a draw is keyed by the building's id among other keys, as the
subsection [Possible worlds] of `brails/compilers/README.md` describes, so a
building's draw depends on no other building's. The purpose label of a draw is
`NEIGHBOR_YEAR_PURPOSE_PREFIX` and a colon followed by `PURPOSE_DONOR`, or by
`PURPOSE_FALLBACK` for a block-group draw, both of the observed-donor imputer. The
prefix keeps the sampler's labels apart from those of the imputer's own draws, and
since the label is a key of the uniform, the prefix keeps the sampler's uniforms
apart from the imputer's too.

> [!NOTE]
> For example, `NEIGHBOR_YEAR_PURPOSE_PREFIX` is `'year_built_neighbor'`, so a draw
> among the nearest donors has the purpose label
> `'year_built_neighbor:observed_donor'`, and a block-group draw the label
> `'year_built_neighbor:observed_donor_fallback'`.

### The defaults

The rules of [The nearest donors] and [The block-group fallback] read `k` and
`cap_m`. `k` defaults to the observed-donor imputer's `DEFAULT_DONOR_K`, 20 donors,
which is not calibrated yet for the imputer or for copying years. `cap_m` defaults to
`DEFAULT_DONOR_CAP_M`, 2,000 m, the imputer's own bound, which is not calibrated yet
either. Both defaults are the imputer's, so a sampler and an imputer left at their
defaults, or given the same two values, draw from neighborhoods of one size. A caller
passes other values as `k` and `cap_m`.

## Results

`draw` returns the copied years as integers indexed by asset id, in a series named
`year_built_key`. `infer` returns a copy of the inventory with each copied year
written under `year_built_key`, in place of any year the building already has. The
property `donors` lists the donors of the index, one row per donor in ascending order
of the id as a string, with the centroid's `lon` and `lat`, the block group and the
year.

`draw_details` returns one row for each building, with these columns:

| Column | What it gives | Section |
|---|---|---|
| `donor_id` | The id of the donor drawn | [The nearest donors], [The block-group fallback] |
| `outcome` | `'donor'` where `k` or more donors lie within `cap_m`, `'fewer_than_k'` where at least one but fewer than `k` do, and `'block_group'` for a block-group draw | [The nearest donors], [The block-group fallback] |
| `n_candidates` | The number of donors within `cap_m`, counted in full also where more than `k` lie there and the draw is among the `k` nearest, or the number of donors in the block group for a block-group draw | [The nearest donors], [The block-group fallback] |
| `distance_m` | The great-circle distance in meters from the building to the donor drawn | [The nearest donors], [The block-group fallback] |
| `year_built_key` | The copied year, as an integer | [The draw] |

`check` gives each building a `diagnosis`, a `detail` that says why the building
fails, and a `resolvable_by` that names the failing feature where that feature is the
only failure. `resolvable_by` is empty where several features fail, where the
coordinates fail, or where the diagnosis is `'unsupported'`. A building that passes
has the diagnosis `'OK'`, and `draw`, `draw_details` and `infer` refuse an inventory
in which a building does not pass. The table gives the other diagnoses in order of
precedence, so a building that meets two rows takes the first:

| `diagnosis` | The building | Section |
|---|---|---|
| `'unsupported'` | Its `occupancy_key` or `BLOCK_GROUP_KEY` has one value per possible world | [The buildings drawn for] |
| `'invalid'` | Its `occupancy_key` is absent or not a string, its coordinates enclose no area, or it has no donor within `cap_m` and no block group | [The buildings drawn for], [The index], [The block-group fallback] |
| `'infeasible'` | Its occupancy class is one of the residential occupancy classes | [Scope] |
| `'no_donor'` | It has no donor within `cap_m`, and its block group has none | [The block-group fallback] |

> [!NOTE]
> For example, a RES1 building with no donor within `cap_m` and no block group meets
> two rows. Its diagnosis is `'invalid'`, the first of the two, and its
> `resolvable_by` is empty. A COM1 building with no donor within `cap_m`, whose block
> group has no donor, has the diagnosis `'no_donor'`, and its `resolvable_by` names
> `BLOCK_GROUP_KEY`.

## Scope

Where the donors' years were drawn, by `ACSYearBuiltSampler` or another sampler, a
copied year rests on a draw.

The sampler draws for buildings outside `UNIT_COUNT_CLASSES`, the occupancy classes
`ACSYearBuiltSampler` covers, and so also for RES4 to RES6. It refuses a building
inside those classes ([Results]).

NSI's tract median year, `YearBuiltTractMedian`, is not the year of a building and is
never read as one.

Each world of a study takes its own sampler, with the seed of the run. Without a
seed, the constructor refuses any world other than the default.

[The donors]: #the-donors
[The buildings drawn for]: #the-buildings-drawn-for
[The index]: #the-index
[The nearest donors]: #the-nearest-donors
[The block-group fallback]: #the-block-group-fallback
[The draw]: #the-draw
[The defaults]: #the-defaults
[Results]: #results
[Scope]: #scope
[Concepts]: ../../compilers/README.md#concepts
[Possible worlds]: ../../compilers/README.md#possible-worlds
[Stages and freezing]: ../../compilers/README.md#stages-and-freezing
[Donors]: ../../compilers/README.md#donors
