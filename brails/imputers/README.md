# Imputers

The modules of `brails.imputers` fill values that an inventory lacks with values
that other buildings hold. This page lists the imputers that the classes of
`brails.compilers` use, defines the terms their pages use, and describes the
interface through which they are called. The other imputer in this folder,
`KnnImputer`, has an interface of its own, which this page does not describe.

## The modules

Each class in the table links to the page that describes it in full.

| Class | Folder | What it writes | Methods |
|---|---|---|---|
| [`ObservedDonorImputer`] | `observed_donor_imputer/` | A target's missing features, by default its occupancy class, unit count and story count, copied from one nearby observed donor per world | `impute_stage` and `impute` ([The interface]) |
| [`ReplacementCostImputer`] | `replacement_cost/` | A replacement cost, `ReplacementCost` by default: kept where the source string marks it as local, and otherwise computed for each building that has a rate and a gross area | `impute_stage` and `impute` ([The interface]) |
| [`ResidentialNeighborYearSampler`] | `residential_neighbor_year_sampler/` | The construction year of a building outside the residential occupancy classes, copied from a nearby residential building | `select_donors` for its donors, then `check`, `draw` and `infer`, the methods of an inferer ([inferer interface]) |

`ReplacementCostImputer` keeps a replacement cost that the building's source string
marks as local. It values every other building that has a rate $`r`$ per square foot
and a gross area $`A`$ as $`V = r \, A`$, where $`V`$ is the building's replacement
cost, and a building without a rate or without a gross area gets no replacement
cost. The gross area is computed from the building's footprint unless the caller
names a feature that holds it. The rate is the first of three rates that exists: the
building's own, that of its donor, and that of a nearby building of the same
occupancy class, drawn by the same-class neighbor draw that the module's page
describes.

`ResidentialNeighborYearSampler` runs the donor search of `ObservedDonorImputer` but
has the interface of an inferer, which the section "The interface" of
[`brails/inferers/README.md`] describes. The residential occupancy classes of this
sampler are those of `UNIT_COUNT_CLASSES`: RES1, RES2 and RES3A to RES3F, without
RES4 to RES6. Its donors are buildings of these classes, and a building of these
classes gets no year from it.

## Terms

Possible worlds, frozen stages and source strings are introduced in the section
"Concepts" of [`brails/compilers/README.md`], and targets, donors and observed donors
are defined under "Donors" in that section. The pages of the imputers also use these
terms:

- A *purpose label* names the kind of random choice a uniform random number serves,
  so that two choices about one building in one world use different numbers.
- The *block group* of a building is the census block group it lies in, read from
  `BLOCK_GROUP_KEY`. A target without a donor nearby looks for one in its block
  group.

## The interface

`ObservedDonorImputer` and `ReplacementCostImputer` derive from `Imputation`, in
`imputation.py`, which requires `impute` alone. Both have `impute_stage` and
`impute`:

- `impute_stage` runs the imputer as one stage of a longer computation. It returns a
  result that carries a log, the seed used and the filled values as an inventory.
- `impute` takes an inventory and returns a new one with the imputer's values
  written: the missing values filled and, for `ReplacementCostImputer`, every stated
  replacement cost recomputed except a local one. The inventory passed in is not
  modified. `impute` runs the procedure of `impute_stage` on one inventory. The page
  of each imputer says what `impute` takes as donors.

`impute_stage` can read its inputs from a `StageFreeze` by stage name, so it reads
them as the earlier stages froze them. It changes no frozen stage.
`ObservedDonorImputer` reads its observed donors there or takes them as an
inventory. `ReplacementCostImputer` always reads its inputs there: the buildings,
the donor stage that `imputation_donors_from_log` builds and, where the caller names
one, the stage that holds the buildings' gross areas. Given a freeze,
`ObservedDonorImputer` also freezes each batch of its targets as a new stage.

Arguments that an imputer cannot use raise an error that names the problem.

### The log

The log has a row for each building and world the imputer handled. The log of
`ObservedDonorImputer` has a row for each round that the imputer ran on such a
building and world. The column `outcome` holds one of the imputer's `OUTCOME_`
constants and says where the building's value came from, or why it has none. A
building the imputer cannot fill is logged, not skipped in silence.

> [!NOTE]
> For example, an inventory holds three buildings. `b1` is a `RES1` building of one
> unit and two stories, `b2` a `RES1` building of one unit and three stories, and
> `b3` holds no occupancy class, unit count or story count. The imputer
> `ObservedDonorImputer(k=2, seed=7)` picks each donor among the two nearest. Its
> `impute` returns a copy in which `b3` holds an occupancy class of `RES1`, a unit
> count of 1 and a story count of 2, the values of `b1`. In the inventory passed in,
> `b3` still holds none of them. Its `impute_stage`, given the same inventory as
> targets and as donors, logs two rows for `b3` in world 0, both with the outcome
> `'donor'` (`OUTCOME_DONOR`). Round 1 runs for a target whose occupancy class is
> unknown, unless the caller states whether the target is residential. In this
> example, round 1 takes from the donor `b2` whether `b3` is residential. Round 2
> copies the three features from the donor `b1`. `b1` and `b2` hold all three
> features and are not logged. The page of `ObservedDonorImputer` describes the
> rounds.

### Draws

A stage run serves several possible worlds and draws for each world with that
world's index, as the section "Possible worlds" under "Concepts" of
[`brails/compilers/README.md`] describes. An imputer constructed without a seed draws
one and records it as `seed`.

[`ObservedDonorImputer`]: observed_donor_imputer/README.md
[`ReplacementCostImputer`]: replacement_cost/README.md
[`ResidentialNeighborYearSampler`]: residential_neighbor_year_sampler/README.md
[The interface]: #the-interface
[inferer interface]: ../inferers/README.md#the-interface
[`brails/inferers/README.md`]: ../inferers/README.md#the-interface
[`brails/compilers/README.md`]: ../compilers/README.md
