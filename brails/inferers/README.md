# Inferers

The modules of `brails.inferers` add features to the assets of an inventory, derived
from the features they already hold or drawn from published tables. This page lists
the inferers that the classes of `brails.compilers` use, defines the terms their
pages use, and describes the interface through which they are called. Other
inferers in this folder, such as `HazusInfererWind` and `HazusInfererFlood`, have
interfaces of their own, which this page does not describe. The list also includes
one imputer, `ResidentialNeighborYearSampler`, which has the interface of these
inferers.

## The modules

Each class in the table links to its page. For the three Hazus inferers, that page
is the one of `hazus_inferer_earthquake/`, which describes the tables from which
they draw or assign their values. The page of every other class describes it in
full.

| Class | Folder | What it writes | Methods |
|---|---|---|---|
| [`ACSUnitBudget`] | `acs_unit_budget/` | Unit counts and occupancy classes: it places the housing units a census table counts in a block group, less those of the footprints that already hold an occupancy class and a unit count, on the other footprints, of which it makes some mobile homes and others dwellings with an occupancy class | `allocate`, which takes the footprints of whole block groups. It has no `check`, `draw` or `infer` |
| [`ACSYearBuiltSampler`] | `acs_year_built_sampler/` | A construction year for each residential asset, drawn from two American Community Survey tables | `fit` on the inventory, then `check`, `draw` and `infer` ([The interface]) |
| [`StoriesFromHeightInferer`] | `stories_from_height_inferer/` | A story count, converted from a footprint height with the meters per story of the height's source | `check`, `draw` and `infer` ([The interface]) |
| [`HazusEQStructureTypeInferer`] | `hazus_inferer_earthquake/` | A Hazus structure type, drawn from tables of the Hazus Inventory Technical Manual | `check`, `draw` and `infer` ([The interface]) |
| [`HazusEQDesignLevelInferer`] | `hazus_inferer_earthquake/` | A design level, assigned from tables of the Hazus Inventory Technical Manual | `check`, `draw` and `infer` ([The interface]) |
| [`HazusEQHeightClassInferer`] | `hazus_inferer_earthquake/` | A height class, assigned from tables of the Hazus Inventory Technical Manual | `check`, `draw` and `infer` ([The interface]) |
| [`ResidentialNeighborYearSampler`] | `brails/imputers/residential_neighbor_year_sampler/` | The construction year of a building outside the residential occupancy classes, copied from a nearby residential building | `select_donors` for its donors, then `check`, `draw` and `infer` ([The interface]) |

The residential occupancy classes of `ACSYearBuiltSampler` are those of
`UNIT_COUNT_CLASSES`: RES1, RES2 and RES3A to RES3F, without RES4 to RES6.
`ResidentialNeighborYearSampler` takes its donors from the same classes and copies
years only to buildings outside them, the buildings that `ACSYearBuiltSampler` does
not serve.

## Terms

Possible worlds and the keyed random numbers are introduced in the section
"Concepts" of [`brails/compilers/README.md`]. The pages of the inferers also use
these terms:

- A *driver* is a feature an inferer reads to produce its value.
- A *verdict* is the content of the `diagnosis` column of a diagnosis frame
  ([The diagnosis frame]), which the pages of the inferers call the asset's
  diagnosis.
- A *purpose label* names the kind of random choice a uniform random number serves,
  so that two choices about one asset in one world use different numbers.
- To *relax* a feature is to give up its value so that the inferer can produce one,
  as `resolvable_by` lists.

## The interface

Each of these inferers but `ACSUnitBudget` has the three methods below. Their base
class, `InferenceEngine` in `inference_engine.py`, requires `infer` alone. A caller
can run the first two one after the other or let the third run both:

- `check` diagnoses every asset of an inventory and changes nothing. It returns a
  diagnosis frame, one row per asset id with the columns of `DIAGNOSIS_COLUMNS`.
- `draw` computes or draws the feature for every asset, assuming that all of them
  passed `check`, and returns the values indexed by asset id without writing them.
  An asset that does not pass raises `ValueError`, since such an asset means that
  `check` was skipped. An inferer's constructor raises `ValueError` for a
  configuration it cannot use, and `HazusEQDesignLevelInferer` raises
  `NotImplementedError` for the method `'6.1'`. `check` and `draw` raise
  `RuntimeError` if `ACSYearBuiltSampler` has not been fitted or `select_donors` of
  `ResidentialNeighborYearSampler` has not been called.
- `infer` runs both and returns a copy of the inventory with the values written. If
  any asset fails `check`, `infer` raises `ValueError` that counts the failing
  assets and names up to 10 of them with the `detail` of each.

`infer` writes the feature whether or not the asset already holds one. The caller
decides whether to keep an observed value.

An inferer never skips an asset in silence. A caller who wants to write values only
to the assets that can take one calls `check`, keeps those diagnosed `OK`, and calls
`draw` or `infer` on them. An inferer that computes its value without drawing, such
as `HazusEQHeightClassInferer`, keeps the same three methods, so a caller screens
and applies every inferer the same way.

> [!NOTE]
> For example, a `StoriesFromHeightInferer` is given one scale, 3.0 m per story, for
> the footprint provider `city`. Of three assets, `a` comes from `city` with a height
> of 9.0 m, `b` comes from `city` without a height, and `c` comes from the provider
> `county` with a height of 6.0 m. `check` diagnoses `a` as `OK`, `b` as `invalid`
> ("no usable height") and `c` as `infeasible` ("no scale for the footprint_provider
> 'county'"), verdicts that [The diagnosis frame] defines. `resolvable_by` names no
> feature for any of the three. For `c`, a scale for `county` in the constructor's
> `scales` would give a story count. `infer` on the three raises `ValueError` naming
> `b` and `c`. A caller screens the assets on a copy, so that the inventory keeps `b`
> and `c`:
>
> ```python
> from copy import deepcopy
>
> from brails.inferers.inference_diagnosis import DIAGNOSIS_OK
>
> verdicts = inferer.check(inventory)
> screened = deepcopy(inventory)
> for asset_id in verdicts.index[verdicts['diagnosis'] != DIAGNOSIS_OK]:
>     screened.remove_asset(asset_id)
> result = inferer.infer(screened)
> ```
>
> `infer` then writes 3 to `a` under `StoriesFromHeight`, the inferer's default
> feature for the story count.

### The diagnosis frame

A diagnosis frame has the three columns of `DIAGNOSIS_COLUMNS`. `diagnosis` holds
one of the five verdicts below, and `detail` says in words what happened.
`resolvable_by` names the features that would each, alone, let the inferer produce
a value. For an unsupported asset it names none. For an invalid asset it names at
most one driver, the one that fails, and only where no other driver fails. The assets
for which it names a feature differ by inferer, and `resolvable_by` may be empty for
any verdict. For example, `StoriesFromHeightInferer` and `HazusEQHeightClassInferer`
name no feature for any asset, `HazusEQStructureTypeInferer` names none for an
invalid asset, and `ACSYearBuiltSampler` and `ResidentialNeighborYearSampler` name
none for an asset on which more than one check fails.

`inference_diagnosis.py` defines the verdicts shared by the inferers of every hazard,
the columns, and two helpers: `diagnosis_frame`, which builds a frame from per-asset
verdicts, and `preview_failures`, which formats the failing assets for an error
message. The table gives each verdict, what it means, and what the caller does about
it:

| Constant | Verdict | Meaning | What the caller does |
|---|---|---|---|
| `DIAGNOSIS_OK` | `'OK'` | The inferer can process the asset | Keeps the asset for `draw` or `infer` |
| `DIAGNOSIS_INVALID` | `'invalid'` | A driver is absent or holds a value the inferer cannot use | Obtains the data, corrects it or imputes a replacement |
| `DIAGNOSIS_UNSUPPORTED` | `'unsupported'` | A driver holds a real value in a shape the inferer does not handle | Excludes the asset, since imputing over it would replace data the inventory holds |
| `DIAGNOSIS_INFEASIBLE` | `'infeasible'` | Every driver is usable and the inferer still has nothing to produce | Relaxes one of the features in `resolvable_by`, where it names any |
| `DIAGNOSIS_NO_DONOR` | `'no_donor'` | Every driver is usable and no asset could serve as the donor of the value | Widens the search for donors or relaxes one of the features in `resolvable_by`, where it names any |

No class of `brails.inferers` returns `DIAGNOSIS_NO_DONOR`. It is returned by
`ResidentialNeighborYearSampler`, the imputer listed here because it has the
interface of these inferers.

### Draws

An inferer that draws keys its random numbers as the section "Possible worlds" under
"Concepts" of [`brails/compilers/README.md`] describes. `draw` takes the caller's
attempt number as `iteration`, and distinct iterations draw independently for the
same asset. An inferer that draws for one world takes that world when it is
constructed.

[`ACSUnitBudget`]: acs_unit_budget/README.md
[`ACSYearBuiltSampler`]: acs_year_built_sampler/README.md
[`StoriesFromHeightInferer`]: stories_from_height_inferer/README.md
[`HazusEQStructureTypeInferer`]: hazus_inferer_earthquake/README.md
[`HazusEQDesignLevelInferer`]: hazus_inferer_earthquake/README.md
[`HazusEQHeightClassInferer`]: hazus_inferer_earthquake/README.md
[`ResidentialNeighborYearSampler`]: ../imputers/residential_neighbor_year_sampler/README.md
[The interface]: #the-interface
[The diagnosis frame]: #the-diagnosis-frame
[`brails/compilers/README.md`]: ../compilers/README.md
