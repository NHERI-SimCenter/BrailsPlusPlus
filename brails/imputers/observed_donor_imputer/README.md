# Observed-donor imputer

`ObservedDonorImputer` fills the features a building lacks by copying them from one
nearby building that has them, its donor. By default it fills the occupancy class,
the unit count, and the story count (`OCCUPANCY_UNITS_AND_STORIES`). The class and
its defaults are in `observed_donor_imputer.py` beside this page. `DonorPool` and
`TREE_RADIUS_MARGIN` are in `donor_pool.py`. The distance, the pick, and
`MIN_WEIGHT_DISTANCE` are in `donor_search.py`, and the outcomes, rounds, and log
columns are in `donor_records.py`. The docstrings state what a caller passes and
receives. This page gives the imputer's inputs, its method in the order the code runs
it, the origin of its defaults, its results, and its scope. The section [Concepts] of
`brails/compilers/README.md` introduces possible worlds, frozen stages, and donors.

## Inputs

The imputer is for an inventory in which some buildings have observed values and
others have none, such as footprints to which no NSI point is joined. A *target* is a
building that lacks a feature the imputer fills, and the *donors* are the buildings
with observed values.

The imputer has these entry points:

| Entry point | What it does | Section |
|---|---|---|
| `impute_stage` | Runs the imputer over a set of targets, with the observed donors given as an inventory or read from a freeze | [Method], [Results] |
| `impute` | The short form on one inventory, whose buildings are both the targets and the donors | [Results] |
| `pool` and `draw` | `pool` indexes observed donors, and `draw` makes the pick for one building in one world | [The pick], [Validation and the repair draw] |
| `nearest_admitted` | The nearest donor within the cap that a caller's `admit` accepts | [Validation and the repair draw] |
| `status_probability` | The chance that the status round gives a building of a pool the status | [The status] |
| `imputation_donors_from_log` | Which donor each target kept, read from the log of a stage run | [The log and the donors kept] |

Other components use `draw`: the pair re-draw (described in
`brails/compilers/hazus_earthquake/README.md`), the residential neighbor year
sampler, and the same-class neighbor draw of the replacement cost imputer, which
draws a nearby building of the same occupancy class.

A run is given a number of worlds and draws for its targets in each of them. The
observed donors have one world, and the targets have one or that number. `impute`
takes an inventory of one world, `pool` takes observed donors of one world, and
`draw` makes the pick in one world.

The imputer reads the features and arguments in the table. Every argument in the
table is an argument of the class, except `status`, `validate`, `freeze`,
`donor_stage`, and `batch_prefix`, which are arguments of `impute_stage`.

| Feature or argument | What the imputer reads it for | Section |
|---|---|---|
| `features` | The features filled, by default `OCCUPANCY_UNITS_AND_STORIES` | [The pick], [Scope] |
| `soft_filters` | The features on which a candidate is matched to the target, by default the occupancy class | [The distance and the nearest donors] |
| `required` | The features a donor must have to be drawn, by default `REQUIRED_DONOR_FEATURES` | [The donor pool] |
| `status_key`, `status_values`, `status` | Whether a building has the status, by default whether it is residential, and a target's status given by the caller | [The status] |
| Coordinates | The centroid and the plan area of each building | [The donor pool] |
| `stories_key` | The story count the distance compares | [The distance and the nearest donors] |
| `BLOCK_GROUP_KEY` | The block group of each building | [The status], [The block-group fallback] |
| `k`, `cap_m`, `location_scale_m`, `area_weight`, `stories_weight` | The number of nearest donors picked among, the cap, and the terms of the distance | [The distance and the nearest donors], [The pick], [Defaults] |
| `seed` | One of the keys of every uniform | [The pick] |
| `validated`, `validate`, `max_attempts` | Which copies are checked, the check, and the attempts of a repair | [Validation and the repair draw] |
| `freeze`, `donor_stage`, `n_batches`, `batch_prefix` | The observed donors read from a freeze, and the batches | [Batches] |

## Method

For each target and each possible world, the imputer finds the donors near the target
that resemble it, picks one of them at random, and copies every missing feature from
that one donor, so the copied values come from one building. A target with no donor
nearby takes one from its census block group.

A stage run takes the targets, the donors, and the number of worlds, and it builds a
pool of the donors ([The donor pool]), one for each batch where the run has batches.
It then runs three steps for each target and world, batch by batch and in ascending
order of the target's id as a string:

1. [The status]: the run settles the target's status, by default whether it is
   residential.
2. [The distance and the nearest donors]: the run ranks the donors within the cap by
   a distance.
3. [The pick]: the run picks one of the nearest `k` and copies the missing features.
   Where no donor within the cap can be picked, it picks a donor of the target's
   block group instead ([The block-group fallback]).

Every pick is logged ([The log and the donors kept]). Two options change this run.
With `validate`, a copy is checked and, if rejected, re-drawn from up to
`max_attempts` other donors ([Validation and the repair draw]). With batches, the
targets run in groups, and each group can draw from the groups before it
([Batches]).

The last subsection, [Defaults], is not a step. It states the default values and
where they come from.

### The donor pool

`DonorPool` contains every donor whose footprint encloses an area, in ascending order
of its id as a string, with the features the imputer reads: those it fills, the soft
filters, the `required` features, and the story count. A donor's *site* is the
centroid of its footprint, the natural logarithm of its plan area in square meters,
its story count under `stories_key`, and its block group under `BLOCK_GROUP_KEY`. The
pool also records the site of each target it is given. A building whose footprint
encloses no area has no site. It is never a donor, and as a target it is logged
`OUTCOME_NO_AREA`.

A donor is *eligible* when it has every feature of `required`
(`REQUIRED_DONOR_FEATURES` by default: the occupancy class and the story count) and a
value of `status_key`. A donor that is not eligible stays in the pool but is never
drawn. A target is never its own donor.

### The status

A building has the *status* when its value of `status_key` is among `status_values`:
by default, when its occupancy class is one of `UNIT_COUNT_CLASSES` in
`brails/utils/unit_count_rules.py` (RES1, RES2, and RES3A to RES3F). A donor must
have the target's status, and this filter is never relaxed. A caller can give a
target's status in `status`, which takes precedence over the target's own value.

A target whose status is neither given nor known, because it lacks `status_key` or
that feature is to be filled, first takes the status of a donor in the *status
round*. The status round picks the donor as [The pick] does, among the `k` nearest
eligible donors within the cap, whatever their status. Where none lies within the
cap, it draws one of the eligible donors of the target's block group with equal
weights, again whatever their status. It applies no soft filter and draws under the
purpose labels of the status round (`PURPOSE_RESIDENTIAL` by default). The status
round is logged as round `ROUND_STATUS` and copies nothing. The pick of the donor
that follows is logged as round `ROUND_DONOR`. Where the status round finds no donor,
the target receives nothing, and both rounds are logged `OUTCOME_NO_DONOR`.

> [!NOTE]
> For example, a target has a story count and neither an occupancy class nor a unit
> count, and its only donors within the cap are three RES1 buildings and three COM1
> buildings. Its status round can pick a COM1 donor. The target then lacks the
> status, so its pick draws only among the three COM1 donors and copies the occupancy
> class of the one it picks, which need not be the donor of the status round. The
> COM1 donors have no unit count, so the target's unit count stays missing.

For a building of the pool, `status_probability` gives the chance that the status
round gives it the status. Among the `k` nearest eligible donors within the cap, the
chance is the share of the inverse-distance weight carried by donors with the status.
Where none lies within the cap, it is the share of the eligible donors in the
building's block group that have the status. It is computed in world 0 at iteration
0, and it is NaN for a building without area or without any donor the status round
could pick. With batches, the status round of a later batch reads more donors than
the observed ones, so the chance it gives can differ from this probability.

> [!NOTE]
> For example, with a `k` of 3, a target's eligible donors within the cap are a RES1
> building and a COM1 building, both at a donor distance of 1, and a RES3A building
> at a donor distance of 2. Their weights are 1, 1, and 0.5, and `status_probability`
> gives the target 1.5 / 2.5 = 0.6.

### The distance and the nearest donors

The *candidates* of a target are the eligible donors that have its status and lie
within `cap_m` meters, measured along the great circle between centroids. Each is
ranked by the donor distance:

```math
d^2 = (g / s)^2 + w_A (\ln A_t - \ln A_d)^2 + w_n (n_t - n_d)^2
```

Here $`d`$ is the donor distance, $`g`$ is the great-circle distance in meters, and
$`s`$ is `location_scale_m`. $`A_t`$ and $`A_d`$ are the plan areas of the target and
the donor, and $`n_t`$ and $`n_d`$ their story counts in the world of the draw.
$`w_A`$ is `area_weight`, and $`w_n`$ is `stories_weight`. Equal distances are
ordered by donor id as a string.

A building's story count is its value of `stories_key`. Where the building has one
value for every world, the distance uses that value in every world. Where it has a
list of one value per world, the distance uses the value of the world of the draw. In
a stage run, the story count of a donor that is a target of an earlier batch is read
the same way ([Batches]). A story count that is not a finite number, such as `'10'`
stored as a string, is read as none, so the story term is zero in that building's
distances in that world. The story term is zero where either side has no story count,
and `stories_key=None` drops it.

> [!NOTE]
> For example, at the defaults, a donor 150 m from the target with the same plan area
> and story count lies at a donor distance of 1.5. A donor 50 m away with twice the
> plan area and one more story lies at a donor distance of about 1.32, since
> $`d^2 = 0.5^2 + (\ln 2)^2 + 1 \approx 1.73`$. It therefore ranks nearer than the
> first donor.

A candidate must also match the target on each soft filter that the target has a
value of and that is not to be filled, by default the occupancy class. A *level* is
the set of candidates that match the soft filters still applied: the first level
applies all of them, and the loosest level applies none. Where fewer than `k`
candidates match, the filters are relaxed one at a time from the last. The pick is
made at the earliest level that has `k` candidates. It is logged `OUTCOME_DONOR` at
the first level and `OUTCOME_RELAXED` at a later one. Where no level has `k`, the
pick is made among the candidates of the loosest level and is logged
`OUTCOME_FEWER_THAN_K`.

> [!NOTE]
> For example, with a `k` of 20, a RES1 target that lacks its unit count has 12 RES1
> and 30 RES3A candidates. The first level has 12, fewer than `k`, so the occupancy
> class is relaxed, and the pick, logged `OUTCOME_RELAXED`, is made among the 20
> nearest of all 42. With 5 RES1 and 10 RES3A candidates, no level has 20, so the
> pick, logged `OUTCOME_FEWER_THAN_K`, is made among all 15 at the loosest level.

### The pick

One of the first `k` candidates of the level, nearest first, is picked, each with a
chance proportional to its weight. A candidate's weight is one over its donor
distance, and `MIN_WEIGHT_DISTANCE` keeps the weight finite:

```math
w_i = 1 / \max(d_i, d_{\min}), \qquad p_i = w_i / \sum_j w_j
```

Here $`d_i`$ is the donor distance of candidate $`i`$, $`d_{\min}`$ is
`MIN_WEIGHT_DISTANCE`, $`w_i`$ is the weight of candidate $`i`$, $`p_i`$ is its
chance, and the sum runs over the candidates picked among. The pick uses one uniform
random number keyed by the target's id, the seed, the world, a purpose label
(`PURPOSE_DONOR`), and the iteration, through `keyed_uniforms` in
`brails/utils/deterministic_sampling.py`. Every feature the target is missing is
copied from the donor picked. A feature the donor does not have stays missing.

> [!NOTE]
> For example, three candidates at donor distances 0.5, 1, and 2 have weights 2, 1,
> and 0.5, so they are picked with chances of 4/7, 2/7, and 1/7, about 0.57, 0.29,
> and 0.14.

### The block-group fallback

A target with no candidate within the cap draws one of the eligible donors in its own
block group that have its status, with equal weights and under `PURPOSE_FALLBACK`.
The block group is read from `BLOCK_GROUP_KEY`. The soft filters are relaxed from the
last until the block group has a match. The donor can lie beyond the cap, in a rural
block group that covers a large area. The draw is logged `OUTCOME_BLOCK_GROUP`. A
target without a block group, or whose block group has no eligible donor with its
status, is logged `OUTCOME_NO_DONOR` and receives nothing. A value of
`BLOCK_GROUP_KEY` that is not a string, such as a list of one value per world or a
GEOID stored as a number, is read as none in every world.

> [!NOTE]
> For example, a target whose block group has three eligible donors, all about 10 km
> away, draws each of them with a chance of 1/3. Its outcome is
> `OUTCOME_BLOCK_GROUP`, and its distance in meters lies beyond the cap. With the
> same GEOID stored as a number, the target has no block group, and its outcome is
> `OUTCOME_NO_DONOR`.

### Validation and the repair draw

With `validate`, a target is checked after the copy when the run has copied to it a
feature of `validated`, by default one of `VALIDATED_FEATURES` (the occupancy class
and the story count) that the imputer fills. A rejected target takes one repair draw,
which runs at iteration 1 and is logged as round `ROUND_REPAIR`. The repair re-draws
the copied features only, excludes the rejected donor, keeps the status of the first
draw, and tries at most `max_attempts` donors, each judged by `validate`. Once no
untried donor within the cap is left, it can fall back to the block group. A target
still rejected keeps its first values, and the repair is logged `OUTCOME_EXHAUSTED`.

> [!NOTE]
> For example, a target lacks its unit count and its story count, and `validate`
> rejects more than 3 stories. Its first draw copies a unit count and 5 stories from
> a donor `d0`, which `validate` rejects. The repair excludes `d0`, re-draws both
> features, and copies them from another donor, `d1`, with 2 stories, which
> `validate` accepts. Where `validate` rejects every donor the repair tries, the
> repair is logged `OUTCOME_EXHAUSTED`, and the target keeps the values of `d0`.

`draw` offers the same judged draw to other callers through `admit`. A rejected donor
counts as tried. When the attempts are spent or no untried candidate is left, the
draw by default (`scan_nearest=True`) scans the eligible donors within the cap that
have the target's status, nearest first, and takes the first one admitted. The draw
it returns then has the outcome `OUTCOME_NEAREST_ADMITTED`. A draw that finds no
admitted donor has the outcome `OUTCOME_EXHAUSTED` and copies nothing. The repair of
a stage run makes no such scan. `nearest_admitted` runs the scan on its own. It
raises a `ValueError` where the target's status is neither given nor known. Where it
finds no admitted donor, the draw it returns has the outcome `OUTCOME_NONE_ADMITTED`.

### Batches

Without batches, the copies of a run never serve as donors, so every value is copied
from an observed donor. With `n_batches` above 1, each target is placed in a batch by
its uniform under `PURPOSE_BATCH` in world 0, so its batch is the same in every
world. This setting needs a `StageFreeze` that contains the observed donors. Batch
`j` draws from a pool of its own, built from the observed donors and from the batches
1 to `j - 1`. A target of an earlier batch that received a value in at least one
world donates its own features in each world, with the values copied to it in that
world in their place. Where such a target is also an observed donor, the donor record
built this way replaces its observed record. Each batch is validated, then frozen as
`f'{batch_prefix}_batch{j}'`.

### Defaults

`DEFAULT_DONOR_K`, 20 donors, and `DEFAULT_DONOR_CAP_M`, 2,000 meters, are not
calibrated yet. The cap is one value for every target and is never widened, so beyond
it a target reaches only its block group ([The block-group fallback]).
`DEFAULT_LOCATION_SCALE_M`, 100 meters counted as one unit of distance, and
`DEFAULT_AREA_WEIGHT` and `DEFAULT_STORIES_WEIGHT`, both 1, are not calibrated yet
either. At these values, one plan area twice another adds as much to the squared
distance as 69 meters of separation, and one story of difference as much as 100
meters.

> [!NOTE]
> A SimCenter masking test compared settings of the imputer on one building per
> Overture footprint in San Francisco and Richmond, California, each with an NSI
> occupancy class and story count: 137,170 buildings in San Francisco and 28,279 in
> Richmond. The test withheld the occupancy class, unit count, and story count of
> about 20% of the buildings and imputed these values again from the other buildings.
> It scored the imputed values against NSI by the Brier score of the occupancy class
> and the continuous ranked probability score of the story count and of
> $`\ln(1 + u)`$, with $`u`$ the unit count and a missing unit count scored as 0
> units. Lower is better for each of the three scores. In that test the distance
> compared footprint heights in place of story counts, so `DEFAULT_STORIES_WEIGHT`
> was not tested. With buildings masked independently at random, and at a location
> scale of 100 m and an area weight of 1, a `k` of 20 in place of 5 lowered the three
> scores by 4.1% on average in San Francisco, with each score lower, and by 0.5% on
> average in Richmond, where the score of $`\ln(1 + u)`$ rose by 0.7%. It also
> lowered the share of the masked non-residential buildings that receive their exact
> NSI occupancy class, by 6.5 percentage points in San Francisco and 9.1 in Richmond;
> the share of the masked one-story buildings that receive their exact story count,
> by 2.8 and 1.3; and the share of the masked two-story buildings that do, by 2.8 and
> 4.3. The figures of both cities for a `k` of 20 rest on one random seed. The test
> passed a setting only if it lowered the three scores on average in both cities and
> lost at most one percentage point of any of these three shares in either, so a `k`
> of 20 did not pass against a `k` of 5.

> [!NOTE]
> The same test, with a `k` of 5, masked whole block groups instead: 141 in San
> Francisco and 15 in Richmond, chosen in a single draw. At caps of 0.5, 1, 2, and 5
> km, 9.7%, 5.4%, 0.2%, and 0% of Richmond's targets, counted once per world,
> received no values, and 1.0%, 0.1%, 0%, and 0% of San Francisco's. These shares
> overstate the loss, since a fully masked block group leaves its targets no donor in
> their block group. Widening the cap from 2 to 5 km changed the average reduction of
> the three scores by less than one percentage point. With a `k` of 20, a location
> scale of 500 m, and an area weight of 2, the same widening changed that average by
> 1.9 percentage points in Richmond, with a Brier score of the occupancy class 2.9%
> lower at 5 km.

The residential neighbor year sampler takes `DEFAULT_DONOR_K` and
`DEFAULT_DONOR_CAP_M` and ranks by location alone, and the same-class neighbor draw
of the replacement cost imputer takes all five of these defaults, unless a caller
passes others.

`max_attempts` defaults to 5, a value not calibrated yet. `TREE_RADIUS_MARGIN`, a
relative 1e-6 by which the search for candidates exceeds the cap before distances are
compared with it, and `MIN_WEIGHT_DISTANCE`, 1e-9, are settings of the numerical
method.

## Results

`impute_stage` returns a `DonorImputationResult`:

| Member | What it contains | Section |
|---|---|---|
| `imputed` | The copied values, as an inventory of `n_worlds` worlds with one asset per target that received a value, in ascending order of the id as a string. A feature equal in every world is stored as one value, and otherwise as a list with `None` where no value was copied. With a freeze, the union of the frozen batches | [The pick], [Batches] |
| `log` | One row per target, world and round run | [The log and the donors kept] |
| `pool` | The pool the draws read, and with a freeze the pool of the last batch | [The donor pool] |
| `seed` | The seed of the draws | [The pick] |
| `batches` | The names of the frozen batches, in order, empty without a freeze | [Batches] |

`impute` returns a copy of its inventory that declares `n_worlds` worlds, with the
copied values filled in.

### The log and the donors kept

The log has one row per target, world, and round run, with the columns of
`LOG_COLUMNS`: among them the donor, the values copied, the filter level, the number
of candidates, the donor distance and the distance in meters, the attempts, the
outcome, and the round. A target missing nothing in a world has no row for that
world. The table names each round and points to its rule:

| Round | The draw | Section |
|---|---|---|
| `ROUND_STATUS` | The status round, which copies nothing | [The status] |
| `ROUND_DONOR` | The pick of the donor | [The pick] |
| `ROUND_REPAIR` | The repair draw | [Validation and the repair draw] |

The table gives every outcome that a row of the log can have:

| Outcome | The draw | Section |
|---|---|---|
| `OUTCOME_DONOR` | A pick at the first level | [The distance and the nearest donors] |
| `OUTCOME_RELAXED` | A pick at a later level that has `k` candidates | [The distance and the nearest donors] |
| `OUTCOME_FEWER_THAN_K` | A pick at the loosest level, where no level has `k` candidates | [The distance and the nearest donors] |
| `OUTCOME_BLOCK_GROUP` | A pick of the block-group fallback | [The block-group fallback] |
| `OUTCOME_NO_DONOR` | No candidate within the cap, and no block group or no eligible donor with the target's status in it | [The status], [The block-group fallback] |
| `OUTCOME_NO_AREA` | A target whose footprint encloses no area | [The donor pool] |
| `OUTCOME_EXHAUSTED` | A repair that found no donor `validate` accepts | [Validation and the repair draw] |

For each target and world, `imputation_donors_from_log` reads the log and gives the
donor of the last round that copied values, under `IMPUTATION_DONOR_KEY`, or none
where the target kept no donor's values. The replacement cost imputer reads that
output to give a target the rate of its donor.

> [!NOTE]
> For example, in the repair of [Validation and the repair draw],
> `imputation_donors_from_log` names `d1` where `validate` accepts it, and `d0` where
> the repair is logged `OUTCOME_EXHAUSTED`.

## Scope

The imputer reads the block group from `BLOCK_GROUP_KEY` and does not assign it. A
target without one has no fallback beyond the cap.

The status, the soft filters, and the defaults suit residential occupancy classes,
unit counts, and story counts, the features the imputer fills by default. A caller
fills other features by passing `features`, `soft_filters`, `required`, `status_key`,
and `status_values`.

[Concepts]: ../../compilers/README.md#concepts
[Method]: #method
[Results]: #results
[Scope]: #scope
[The donor pool]: #the-donor-pool
[The status]: #the-status
[The distance and the nearest donors]: #the-distance-and-the-nearest-donors
[The pick]: #the-pick
[The block-group fallback]: #the-block-group-fallback
[Validation and the repair draw]: #validation-and-the-repair-draw
[Batches]: #batches
[Defaults]: #defaults
[The log and the donors kept]: #the-log-and-the-donors-kept
