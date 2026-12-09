# Inventory compilers

A compiler of `brails.compilers` builds an inventory out of the data its method
needs, such as building footprints, the National Structure Inventory, and census
tables. It runs a sequence of steps, and each step adds values to the inventory. This
page states what every compiler uses: the concepts the compilers share with the
imputers and inferers they call, the composition of a source from the steps' outputs,
the assembly of an inventory over several possible worlds, and the report a compiler
keeps of its run. The Hazus earthquake inventory compiler and the steps it
runs are described in [`brails/compilers/hazus_earthquake/README.md`]. The
docstrings state what a caller passes and receives.

## The code

The table names the main classes and functions this page describes, the file that
holds each one, and the page or section where it is described. A path that does not
start with `brails/` is relative to the folder of this page.

| Code | File | What it does | Described in |
|---|---|---|---|
| `HazusEQInventoryCompiler` | `hazus_earthquake/hazus_eq_inventory_compiler.py` | Builds a Hazus earthquake inventory in a sequence of steps | [`brails/compilers/hazus_earthquake/README.md`] |
| `compose_source_parts` | `source_composition.py` | Puts one source of one world together from its parts and from the records that act on it | [Composition] |
| `CompilationReport` | `compilation_report.py` | Records each change a step made to a feature and each building a step excluded from a world, and summarizes the run | [The compilation report] |
| `AssetInventory.merge` | `brails/types/asset_inventory.py` | Merges per-source inventories of one inventory's assets and records the source of each value in a source string | [The source string] |
| `AssetInventory.add_world` | `brails/types/asset_inventory.py` | Adds a realization, an inventory of one world, as the next world of an inventory | [Assembly] |
| `AssetInventory.get_world_realization` | `brails/types/asset_inventory.py` | Returns the inventory of one world alone | [Possible worlds] |
| `StageFreeze` | `brails/utils/stage_freeze.py` | Holds the frozen stages under their names and records the order in which they were frozen | [Stages and freezing] |
| `collapse_realizations` | `brails/utils/world_values.py` | Stores a feature's per-world values as one value where every world holds the same value other than `None`, and as the list otherwise | [Possible worlds] |
| `keyed_uniforms` | `brails/utils/deterministic_sampling.py` | Gives the random numbers of a draw, keyed by the asset, the seed, the world, a purpose label and an iteration | [Possible worlds] |

## Concepts

Four ideas recur on this page and on the pages of the imputers and inferers. An
inventory can hold several possible worlds, one realization of its uncertain features
in each. Each step's output, and what the compiler builds between steps, is frozen as
a stage, which later steps read by name. A merge of the inventories of several
sources records the source of each value in a source string. An imputer can fill a
missing value from another building, its donor. Each of the four subsections below
explains one of these ideas.

### Possible worlds

Some features of a building are not observed and are drawn at random instead, such as
a construction year sampled around a tract median. An inventory can hold several
possible worlds, each one realization of the features whose values are uncertain.
`AssetInventory` records their number as `n_pw`, which is 1 for an inventory of one
world. A feature holds either one value, shared by every world, or a list of exactly
`n_pw` values, one per world in world order, and `validate_possible_worlds` checks
that rule. A vector feature is one that an inventory declares in its
`vector_features`, by default those of `DEFAULT_VECTOR_FEATURES` such as
`HousingUnits`. Its value in one world may itself be a list, so it holds one value
per world only as a list of lists. `collapse_realizations` in
`brails/utils/world_values.py` stores a feature's per-world values by the same rule:
one value when every world holds the same value other than `None`, and the list
otherwise.

Worlds are numbered from 0, and this number is the world index.
`get_world_realization` returns the realization of one world: the inventory of that
world alone, with every feature reduced to its value in that world.

> [!NOTE]
> For example, an inventory of three worlds holds a building `b1` whose
> `OccupancyClass` is `'RES1'` and whose `YearBuilt` is `[1950, 1962, 1950]`. The
> occupancy class is shared by every world, and the construction year is one value
> per world. `get_world_realization(1)` returns an inventory of one world in which
> `b1` holds `'RES1'` and 1962. `collapse_realizations` stores the values
> `['RES1', 'RES1', 'RES1']` as `'RES1'`, and the values `[1950, 1962, 1950]` as that
> list.

A component that draws values separately in each world is told which world it draws
for. Its random numbers come from `keyed_uniforms` in
`brails/utils/deterministic_sampling.py`, which keys each draw by the asset, the
seed, the world, a purpose label, and an iteration. A world's draws can therefore be
repeated, and they do not depend on the order of the assets. Some components compute
every world of an inventory. Others work on only the one world they are given, and
each world then takes its own instance of the component. Such instances produce the
worlds of one run only when they share the run's seed, so `require_run_seed` refuses
a sampler for a world other than 0 that is given no seed.

### Stages and freezing

A compiler builds its inventory in steps, and the terms below name what the steps
hand to one another and the sources to which they add values. Every stage a compiler
freezes is a part, a record, a view, or a computed stage.

- A *stage* is an inventory frozen under a name, such as `s2.2_nsi_join`, by one step
  or by the compiler between steps. Once frozen, a stage does not change, and every
  later step that needs it reads it by that name.
- A *source* is a provider of values, named by a label such as `local`, `nsi`,
  `imputed`, or `drawn`. The labels and their one-letter codes are those of
  `SOURCE_CODES` (see [The source string]). A building's values in one world are the
  merge of the values of its sources in that world.
- A *part* is a stage that holds the values one step adds to one source. A source can
  have several parts: the `imputed` source of the Hazus earthquake compiler, for
  example, gathers the values of several steps.
- A *record* is a stage that acts on the sources instead of adding values to them. A
  record of withheld values names, for each asset and feature, the source from which
  the value is withheld, so that later merges leave that value out. A record of
  dropped footprints holds the footprints that a step removed from every source and
  every world.
- A *view* is a stage that holds the merged inventory of every world, the merge of
  every part and record frozen so far. A step that needs the inventory as it stands
  reads a view. The last view of a compiler is its compiled inventory, into which the
  last steps write their values before it is frozen.
- A *computed stage* is a stage that holds values a step computed outside the
  sources, so that no merge takes them. A later step may read it directly, as the
  replacement cost step of the Hazus earthquake compiler reads the stage that names
  each building's donor. Otherwise no step reads it, and it holds a step's values for
  reference only. A step that needs such values in a merged inventory writes them
  there itself.

`StageFreeze`, in `brails/utils/stage_freeze.py`, holds the frozen stages under their
names and records the order in which they were frozen. This page calls a
`StageFreeze` a freeze. A stage is frozen once, and freezing it records a digest, a
hash of its content. The freeze holds the stage itself, not a copy. A step must
therefore not change a frozen stage, and a step that needs to change one copies it
first. `manifest` recomputes every digest and raises `RuntimeError` if a stage no
longer matches the digest recorded when it was frozen. A manifest returned without
that error therefore also shows that no step changed a stage after it was frozen.
Frozen stages are held in memory only.

> [!NOTE]
> For example, a step freezes an inventory under the name `s1`. In that inventory
> `b1` holds a `YearBuilt` of 1950, and `manifest` lists `s1`. A later step sets that
> `YearBuilt` to 1962 in the stage that `read('s1')` returns, without copying the
> stage first. The next call of `manifest` raises `RuntimeError`, which names `s1`,
> the digest its content now has, and the digest recorded when it was frozen.

The imputers whose `impute_stage` reads frozen stages take the freeze and the names
of the stages they read. `ObservedDonorImputer.impute_stage` takes its observed
donors (see [Donors]) as an inventory or, given a freeze, as a frozen stage. In the
second form it fills its targets in batches and freezes each batch, and each batch
draws its donors from the observed donors and from the batches frozen before it.
`ReplacementCostImputer.impute_stage` computes the replacement costs of the buildings
of one frozen stage with the donors held in another, and it changes neither stage.

### The source string

`AssetInventory.merge` combines inventories of the same assets, one per source, each
under a label such as `'local'` or `'nsi'`. It is called on one of them, whose assets
and coordinates the result keeps and which `name` labels. The others may hold a
subset of its assets. The sources are taken in a stated order of precedence, and each
feature of each asset takes its value from the first source that holds one. The merge
then records where each value came from in the feature `SOURCE_STRING_KEY`,
`SourceString`. The string holds one character for each feature of `source_features`,
by default `HAZUS_EQ_SOURCE_FEATURES`: `OccupancyClass`, `NumberOfUnits`,
`NumberOfStories`, `YearBuilt`, `DesignLevel`, `StructureType`, `HeightClass`, and
`ReplacementCost`, in that order. Given `source_features=None`, a merge writes no
source string. Each character is the code that `SOURCE_CODES` gives the label of the
value's source, as the table below lists. Where no source holds a value, the
character is `SOURCE_CODE_NONE`, `-`.

| Label of the source | Code |
|---|---|
| `local` | `L` |
| `footprint` | `F` |
| `nsi` | `N` |
| `derived` | `R` |
| `imputed` | `I` |
| `drawn` | `D` |

A merge records which source holds a value, never the value, and writes one string
per asset. A later step reads a value's code to decide what it may change, as the
pair re-draw of the Hazus earthquake compiler does. A merge refuses a source that
already carries a source string, so the string describes one merge.

> [!NOTE]
> For example, the footprint of `b1` holds no feature, the local inventory holds the
> occupancy class `RES1` for `b1`, and the NSI inventory holds the occupancy class
> `RES3A`, a unit count of 4, and a story count of 2. The merge is called on the
> footprints, which `name` labels `footprint`. With `local` first, `nsi` second, and
> `footprint` last,
>
> ```python
> merged = footprints.merge(
>     {'local': local, 'nsi': nsi}, ['local', 'nsi', 'footprint'], name='footprint'
> )
> ```
>
> gives `b1` the occupancy class `RES1`, the unit count 4, the story count 2, and the
> source string `LNN-----`. The occupancy class comes from the local inventory,
> the next two features come from NSI, and no source holds the other five. A merge
> that takes `merged` as one of its sources raises `ValueError`, since `merged`
> already carries a source string.

The Hazus earthquake compiler merges the sources of each world separately and adds
each world's merged inventory to one inventory with `AssetInventory.add_world`. Its
views and its output are inventories built that way. A building whose sources differ
between worlds then holds a list of strings, one per world.
`ReplacementCostImputer.impute` writes the code of the value it gives in each world,
so a building that receives a replacement cost in one world and not in another also
holds a list. `read_source_string` in `brails/types/asset_inventory.py` reads the
string of one world and refuses such a list, so a step reads a building's codes from
the realization of one world. `SOURCE_CODES`, `SOURCE_CODE_NONE`, and
`HAZUS_EQ_SOURCE_FEATURES` are defined in `brails/types/asset_inventory.py`, and
`SOURCE_STRING_KEY` in `brails/constants.py`.

### Donors

A donor is a building whose values, or a quantity computed from them, fill the
missing values of another, the target. `ObservedDonorImputer`, in
`brails/imputers/observed_donor_imputer/`, copies from observed donors, buildings
whose values were observed. For each target and world, it ranks the donors near the
target that match it and picks one. From that one donor it copies each feature the
target lacks among those it fills. By default it fills the occupancy class, the unit
count, and the story count. Its README,
[`brails/imputers/observed_donor_imputer/README.md`], states the ranking, the pick,
and the fallbacks in its sections [The distance and the nearest donors], [The pick],
and [The block-group fallback]. `impute_stage` takes the observed donors as an
inventory, or reads them from a freeze as the stage its `donor_stage` argument names.

The imputer's log holds one row for each draw, with the target, the world, the round,
the donor's id, and the values copied. The round is one of three:

- `ROUND_STATUS`, for a first draw that gives a target of unknown residential status
  its status;
- `ROUND_DONOR`, for the draw of the values;
- `ROUND_REPAIR`, for the repair draw of a target whose copy was rejected.

`imputation_donors_from_log` reads that log and builds an inventory with one asset
per target. Its feature `IMPUTATION_DONOR_KEY`, `ImputationDonor`, holds, per world,
the id of the donor whose values the target kept, and `None` in a world where the
target kept none. This inventory is the donor stage that
`ReplacementCostImputer.impute_stage` reads as its `donor_stage`, under the name the
caller gives it (`impute` uses `DONOR_STAGE`). A target can thus take the rate per
square foot of its donor. The two `donor_stage` arguments name different stages: the
observed donors for the observed-donor imputer, and the donors taken from the
observed-donor imputer's log for the replacement cost imputer.

## Composition and assembly

A compiler's steps freeze their values in parts, and a later step needs the inventory
those parts make up in one world, or over every world. Two functions build it.
`compose_source_parts`, in `source_composition.py` beside this page, puts one source
of one world together from its parts and from the records that act on it. The
compiler then merges the sources of the world with `AssetInventory.merge` (see
[The source string]). `AssetInventory.add_world`, in
`brails/types/asset_inventory.py`, adds the merged world to an inventory that holds
the worlds computed so far. This section states how the two functions work.

### Composition

`compose_source_parts` builds the inventory of one source in one world, for example
everything the `imputed` source holds in world 3. Its arguments say which source and
world, and which frozen stages to read:

- `freeze` is the `StageFreeze` that holds the stages. Every stage is read from it by
  name, so the function sees each stage as it was frozen.
- `parts` names the stages that hold the source's values, each once, such as the
  parts of the `imputed` source.
- `world` is the number of the world to compose. A stage that holds several worlds is
  read through its realization of that world. A stage of one world is read as it is,
  since its values hold in every world. A part or a record of withheld values that
  holds several worlds but not that world is refused. The record of dropped
  footprints is read whole, whatever worlds it holds.
- `label` is the label of the source being composed, such as `'imputed'`. The
  function uses it only to find, in the records of withheld values, the values
  withheld from this source.
- `withheld` names the records of withheld values. Each holds, for an asset and a
  feature, the label of the source a value is withheld from. Where a record holds
  this source's label for a feature of an asset in the world, the result has no value
  of that feature for that asset, whichever part gave it. A record that names another
  source leaves the value alone. Without `withheld`, nothing is withheld.
- `dropped` names the record of dropped footprints. An asset it holds, in any world,
  is left out of the result altogether. Without `dropped`, no asset is left out.

In `compose_source_parts`, as in `AssetInventory.merge`, a value counts as missing
where it is `None`, NaN or another value `pandas.isna` reports as missing, the empty
string, or the missing marker `MISSING_VALUE_MARKER`. Anything else counts as a
value. The function builds the result in this order:

1. It checks its arguments and reads every stage.
2. It takes the parts in the order given. Every asset that any part holds, apart from
   the assets of the record of dropped footprints, is in the result, at the
   coordinates of the first part that holds it. Each of its features takes the value
   of the one part that holds a value for it. Where no part holds a value for a
   feature, the feature keeps the missing value of the first part that has the
   feature, much as `merge` keeps a source's marker.
3. If two parts both hold a value for one feature of one asset in the world, it
   raises `ValueError` once every part has been read. The message counts every value
   that a part holds where an earlier part already holds one, and names up to
   `MAX_REPORTED_WORLD_PROBLEMS` (defined in `brails/types/asset_inventory.py`) of
   them by asset, feature and part. Two such values are an error, since each value of
   a source comes from one step.
4. Last, it removes the values that the records of withheld values name for this
   source.

> [!NOTE]
> For example, a freeze holds two parts of the `imputed` source and two records of
> withheld values. The part `p1` holds a `YearBuilt` of 1950 for `b1`. The part `p2`
> holds a `DesignLevel` of `Pre-Code` for `b1` and a `YearBuilt` of 1980 for `b2`.
> The record `w` holds `imputed` for the `YearBuilt` of `b2`, and the record
> `w_other` holds `nsi` for the `YearBuilt` of `b1`. The call
>
> ```python
> compose_source_parts(
>     freeze, ['p1', 'p2'], world=0, label='imputed', withheld=['w', 'w_other']
> )
> ```
>
> returns `b1` with its `YearBuilt` and its `DesignLevel`, and `b2` with no feature.
> The record `w` withholds the construction year of `b2` from this source, and
> `w_other` names another source, so it leaves the construction year of `b1` alone.
> Given a part `p3` that also holds a `YearBuilt` for `b1`, the call with the parts
> `['p1', 'p3']` raises `ValueError`.

The result shares what it can with the frozen stages. Where no later part and no
record of withheld values changes an asset's features, and the first part that holds
the asset holds one world or holds no list for it, the result holds that part's own
asset, not a copy. Elsewhere it holds a copy of the asset with a feature dictionary
of its own, and the copy still shares the values and the coordinates with the stages.
The result must therefore not be changed. A change to a shared asset would change a
frozen stage, and the next call of `manifest` would raise `RuntimeError`.

### Assembly

`AssetInventory.add_world` builds an inventory over several worlds, one world at a
time. It is called on the inventory being built and given a realization, an inventory
of one world, which becomes the next world. A feature on which every world agrees
keeps one value, and a feature whose worlds differ holds a list of values, one per
world.

Called on an inventory without assets, `add_world` takes the realization as world 0.
It copies each `Asset` of the realization, in ascending order of the asset id as a
string. Each copy has a feature dictionary of its own, but the values in it are not
copied.

Each later realization is the next world, and `n_pw` counts the worlds added. A later
realization must hold the same asset ids at the same coordinates as world 0. Its
vector features are checked as stated below, and then each feature of each asset is
compared with the inventory's. A feature stays one value while every world so far
agrees. When a world first differs, the feature becomes a list, with the earlier
value repeated for the earlier worlds, and each later world appends its value to the
list. A feature that a realization lacks counts as `None` in that world, and the
missing marker `MISSING_VALUE_MARKER` is a value like any other. A realization that
`add_world` refuses leaves the inventory unchanged. Realizations without assets leave
the inventory without assets and at one world. The inventory shares coordinates and
feature values with the realizations, so a caller must not change a realization after
adding it.

Values are compared with `==`. Two float NaN are equal, two arrays are equal where
`numpy.array_equal` finds them so, and values that `==` cannot compare are not equal.
In a vector feature a list is one value, compared whole. A realization may hold a
list only as the value of a vector feature, because the inventory holds one value per
world as a list. For world 0 the vector features are those the realization declares,
and for a later world those that the inventory or the realization declares.
`add_world` refuses a realization that holds a list in any other feature, or a list
of lists in a vector feature. A vector feature such as `HousingUnits` holds one value
per world only as a list of lists, and `add_world` recognizes a list of lists by its
first item. Where a vector feature's value in world 0 is not a list, for example
`None`, a later world cannot give it a different value, and `add_world` raises
`ValueError`. This rule holds whether the inventory or the realization declares the
feature a vector. `add_world` differs here from `collapse_realizations` in
`brails/utils/world_values.py`, which keeps a list where every world holds `None` and
compares values with `==` alone.

> [!NOTE]
> For example, three realizations hold `b1` with the occupancy class `RES1`, a
> `DesignLevel` of `None`, and the construction years 1950, 1962, and 1950 in that
> order. `add_world`, called on an inventory without assets with each realization in
> turn, builds an inventory whose `n_pw` is 3 and in which `b1` holds `'RES1'`,
> `None`, and `[1950, 1962, 1950]`. The construction year became a list at world 1,
> with 1950 repeated for world 0. `collapse_realizations` would store the design
> level of the three worlds as the list `[None, None, None]`.

## The compilation report

A compiler records what it did in a `CompilationReport`, in `compilation_report.py`
beside this page. The report holds a row for each change a step made to a feature and
a row for each building a step excluded from a world. A value or a missing building
of the compiled inventory can thus be traced to the step responsible. A step excludes
a building from a world when it cannot complete the building there or finds the
building inconsistent. Each compiler shows an exclusion in its compiled inventory in
its own way: the Hazus earthquake compiler keeps the building and sets its `Excluded`
true in that world. This section states what the rows hold, the categories exclusions
are filed under, and what the summary counts.

### Rows

Every row carries the asset id, the world number, and a report stage: the name of the
step, or of the operation of a step, that wrote it. A report stage is a name that
labels rows, not a frozen stage. The report stages are the names the compiler gives
the report, `REPORT_STAGES` in the Hazus earthquake compiler, and the report keeps
them in its `stages` attribute. Many of them are also the names of frozen stages,
such as `s3.3_unit_budget`. A step of several operations has one report stage for
each operation, such as `s5.1_design_level` and `s5.1_structure_type`, and no stage
is frozen under those names.

An action row records what one step did to one feature of one asset: the report
stage, the action, the feature, the values before and after, the source the action
concerns, and the reason in words. The action is one of `ACTIONS`:

- `withheld`, a value kept out of a draw or removed from its source, such as an NSI
  story count that the footprint height replaces;
- `restored`, a withheld value put back after a failed attempt;
- `redrawn`, a value that a new draw replaced, such as a member of an implausible
  pair of occupancy class and story count;
- `derived`, a value computed from other features of the asset, such as a design
  level that the W1 carve-out of the Hazus earthquake compiler changed.

The values are recorded as text, and `None` as no value. The source is a label of
`SOURCE_CODES`, as in the source string. The report holds the action rows as its
`records`. These rows are not records in the sense of [Stages and freezing].

An exclusion row records that a step excluded an asset from one world: the report
stage, the category, the diagnosis, a detail in words, and `resolvable_by`, the
features whose change alone would let the step admit the asset. The diagnosis says
what happened, in one of three ways:

- Where an inferer, a sampler, or the composed screen refused the asset, the
  diagnosis is the verdict that component's check returned, one of those of
  `brails/inferers/inference_diagnosis.py`.
- Where a component refused it without a verdict, the compiler names the verdict
  that describes the refusal: the Hazus earthquake compiler gives `invalid` to a
  building its schema check refuses, and to the replacement cost imputer's outcomes
  it gives `no_donor` or `invalid`.
- Where no component refused the asset, the compiler gives the verdict or label that
  describes what happened: the Hazus earthquake compiler gives `infeasible` to a
  building whose local building type contradicts its structure type, with
  `BuildingType` in `resolvable_by`, since without the local building type the step
  writes that of the structure type.

An asset excluded from several worlds has one row in each.

A report accepts the report stages and categories its compiler gives it when the
report is created, and refuses a row that names any other. The Hazus earthquake
compiler gives `REPORT_STAGES` and `EXCLUSION_CATEGORIES` of
`brails/compilers/hazus_earthquake/hazus_eq_inventory_compiler.py`. `summary`,
`save`, and `exclusion_groups` take a selection of worlds and read the rows of those
worlds only. Without a selection, `summary` and `save` read every row, and
`exclusion_groups` reads worlds 0 to `count - 1`, for the count given to
`set_world_count`.

### Exclusion categories

A category says why a step excluded a building, in terms that do not depend on the
step. Each category below has a general definition, followed by examples from the
Hazus earthquake compiler.

- **`missing_input`.** A value the step reads is absent or is one the step cannot
  use, and no earlier step supplied a usable one. Examples: a residential building
  without a usable unit count, or one in a block group the census tables of the year
  sampler do not cover; a building whose construction year is copied from residential
  neighbors and that has no occupancy class; a construction year that is not a
  number; a local structure type that is not a Hazus structure type, on a building
  without a height class; and a local building type that names no Hazus general
  building type.

- **`unsupported`.** A value the step reads is present in a form the step does not
  handle. Example: a feature held as a list of values, one per world, read by an
  inferer that draws in one world. The Hazus earthquake compiler gives its inferers
  the values of one world, so it files no building in this category.

- **`no_plausible_value`.** The step's model has no value for the building's
  combination of inputs, whatever else the building holds. Examples: a building for
  which the replacement cost imputer finds no donor, and a building whose
  construction year is copied from residential neighbors and that has no residential
  neighbor with a year. Both carry the diagnosis `no_donor`. A building whose
  occupancy class, story band and, in the West Coast tables, era select no
  distribution in the printed structure type tables would be filed here too. The
  Hazus earthquake compiler files no building here for that reason: it draws from the
  completed structure type tables, which hold a distribution for every such
  combination wherever it accepts a study area. The top-level section [Scope] of
  `brails/compilers/hazus_earthquake/README.md` states which tables it draws from and
  which areas it accepts.

- **`conflict`.** The model has values for the building's combination of inputs, and
  other values the building holds rule out all of them. A building is also filed here
  when its first refusal found its values infeasible, the compiler set one of its
  values aside to admit it, and the building was refused again. Examples: a local
  building type S on a single-family house outside the West Coast, where neither the
  structure type tables nor a fallback gives a single-family house a steel type (the
  top-level section [Scope] of `brails/compilers/hazus_earthquake/README.md` states
  what such a building draws on the West Coast), and a local building type that is
  not that of the building's structure type, such as W beside C1.

- **`undetermined`.** The step refused the building, and the reason fits none of the
  other categories. Example: in the composed screen of the Hazus earthquake compiler,
  the design level inferer refuses a building as infeasible, meaning that no design
  level fits its other values. The Hazus earthquake compiler files the same refusal
  as `missing_input` where its design level operation, which runs outside the screen,
  receives it. The design level inferer in BRAILS never refuses a building this way,
  so with BRAILS's own inferers this category stays empty.

- **`fails_schema`.** The compiled building fails the check against the schema of the
  output. Example: a building that the input schema `DLML_DATASET` of the damage and
  loss model library refuses, such as an unreinforced masonry building with a design
  level the schema does not accept for that structure type.

- **`dropped`.** A step's rule removes the footprint from every world. The Hazus
  earthquake compiler files no exclusion under it. Every report accepts this
  category, `DROPPED_CATEGORY`, besides those of its compiler. The report counts
  these footprints in a group of their own, apart from both the buildings excluded in
  every world and those excluded in some.

### The summary

`summary` returns a dictionary, which `save` writes as JSON beside the rows. Its keys
are these:

- `seed` and `settings`, as the report was given them.

- `worlds`: `computed`, the count given to `set_world_count` or `None`, and
  `written`, the selected worlds in ascending order, so that position `i` of a file
  holding them is world `written[i]`. Without a selection, `written` lists every
  computed world, and it is `None` when the count is not known.

- `manifest_stages`: the stages of the run's manifest, in its order.

- `timings`: one entry of `stage`, `world`, and `seconds` for each timed portion of
  the run and each world, in the order first recorded.

- `actions`: the action rows counted `by_action` and `by_feature`.

- `exclusions`: the exclusion rows counted `by_category`, `by_diagnosis` and
  `by_world` (by world, then by category), and their `total`.

- `assets_excluded`: the number of distinct excluded assets as `total`, and the
  number in each group of `exclusion_groups` as `dropped`, `every`, and `some`. The
  last two are `None` when the worlds are not known.

- `notices`: the notices the compiler recorded about the run, such as a count of
  missing default values.

- `coverage`: the fraction of assets that state each input, as the compiler recorded
  it with `set_coverage`. The Hazus earthquake compiler records none, so its
  `coverage` is empty.

- `schema_check`: the result of the schema check of the compiled buildings, as the
  compiler recorded it.

- `story_counts`, after `set_story_counts`, which the Hazus earthquake compiler calls
  in every compilation: the story counts the compilation changed where it read them.
  `changed_at_entry` holds, by source, the number of story counts rounded down to a
  whole number (`floored`) and the number of values treated as missing because they
  were below one, infinite, or not a number (`missing`), over the footprints of the
  area compiled and the NSI records read for it. The counts of the footprints include
  the floor counts of the parts of merged footprints. These are the numbers of the
  compilation's warning. `nsi_res1_above_limit` holds, as `limit`, the largest NSI
  story count that a single-family building (`RES1`) keeps, and two counts over the
  assets the summary reads: `buildings`, the `RES1` buildings whose NSI story count
  was above the limit and not used, and `from_height`, those that took the story
  count of their footprint height. The others took a story count as a building
  without one does. A building whose NSI story count its local height replaced is not
  counted, whatever that story count was.

- `local`, only after `set_local`, with which a caller hands the report what became
  of the records of a local inventory. It counts the records of the assets the
  summary reads, and holds:

  - `sources` and `footprints`: the records of each source kept in the area compiled
    and read outside it, and the footprints kept, removed for the local polygons in
    each way, and returned from cut outlines, as the caller gave them
  - `records`: the records counted
  - `rekeyed`: the records that took a new id
  - `claims`: the records that the unit budget holds as a claim in a world read
  - `masked_nsi`: the records whose footprint had an NSI point masked
  - `states_no_use`: the records that state no use
  - `match`: the records by how they found their footprint
  - `excluded`: the records excluded in every world and in some, by stage and
    category
  - `by_group`: for the records without an occupancy class, by their occupancy group
    (`OccupancyGroup`, the use a record states without an occupancy class: `HOUSING`,
    `RES4`, `RES5`, `RES6`, or `NONRESIDENTIAL`), how many end each world with a
    housing, lodging (`RES4` to `RES6`) or nonresidential occupancy class, or with
    none, counting a record whether or not its building is excluded in that world
    (`excluded` counts those records)
  - `units`: per world, the housing units of the records' buildings not excluded in
    that world, and, apart, the rooms and beds of lodging, which are not housing
    units
  - `nsi`: the NSI points of the whole area linked to a footprint of the same tier
    (housing, lodging, or nonresidential) or to one without a local use, those of
    them on a local footprint, the points masked by a local footprint of another
    tier, and the unlinked points, each with their housing units
  - `heights`: the local heights given, those that gave a story count, those whose
    story count became the building's, and those whose story count replaced NSI's
  - `values`: per feature (occupancy class, unit count, story count, building type,
    and the other output features), the local values given, kept, dropped, set aside
    and withheld, and how many equal NSI's value of the same building or differ from
    it

- `unit_maximum`, only after `set_unit_maximum`, which a compiler calls to hand the
  report the cut unit counts and occupancy classes, and the units without room. It
  holds the least gross area of a housing unit, as `min_unit_area_sqft` in square
  feet, and:

  - `nsi_cut`: per world, the buildings whose NSI unit count was cut to what their
    gross area holds (`buildings`), the housing units removed (`units_removed`), and
    how many of those buildings became `RES1` (`res1`)
  - `local_cut`: per world, under `NumberOfUnits`, the local records whose unit count
    was cut (`records`) and the housing units removed (`units_removed`), and under
    `OccupancyClass`, the local records whose occupancy class was lowered (`records`)
    and the housing units their buildings hold (`units_held`)
  - `no_room`: the NSI points a caller reports as left unlinked for lack of room, and
    their housing units (`points`, `units`)
  - `over_capacity`: per world, the housing units that no building of their block
    group had room for (`units`), the block groups that hold any (`block_groups`),
    and the units of each such block group (`by_block_group`)

  The cuts count the assets the summary reads, and a cut given without a world counts
  in every world read. The points and the block groups count the whole area compiled.
  Where a count is not zero, `notices` gains one notice of the counts of the whole
  area compiled. The notice gives as a range a count that differs between the worlds
  read, and it names the world where one world is read.

> [!NOTE]
> For example, a report told by `set_world_count` that the run computed two worlds
> holds three exclusion rows under `conflict`: `b1` in worlds 0 and 1, and `b2` in
> world 0. Its summary counts the rows `by_world` as two in world 0 and one in world
> 1, and its `assets_excluded` holds a `total` of 2, `every` 1 (`b1`), `some` 1
> (`b2`), and `dropped` 0.

Counts are keyed in sorted order. Where JSON cannot hold a setting or a schema check
result, or a value nested in one, `save` writes the `str` text of what JSON cannot
hold. JSON writes the world keys of `by_world` as text.

After `set_boundary`, which names the assets inside a boundary, `summary`, `save`,
and `exclusion_groups` read the rows of those assets only, unless given
`keep_outside=True`. The summary then holds `boundary`: the number of assets compiled
as `footprints`, and those `inside` and `outside` the boundary. A schema check that
is given to `set_schema_check` with its refusals counts the refusals of the same
assets, and without `keep_outside` a notice says which counts are of the assets
inside. The properties `records` and `exclusions` hold every row, and the settings
and timings are those of the whole run either way.

[`brails/compilers/hazus_earthquake/README.md`]: hazus_earthquake/README.md
[Scope]: hazus_earthquake/README.md#scope
[`brails/imputers/observed_donor_imputer/README.md`]: ../imputers/observed_donor_imputer/README.md
[The distance and the nearest donors]: ../imputers/observed_donor_imputer/README.md#the-distance-and-the-nearest-donors
[The pick]: ../imputers/observed_donor_imputer/README.md#the-pick
[The block-group fallback]: ../imputers/observed_donor_imputer/README.md#the-block-group-fallback
[Possible worlds]: #possible-worlds
[Stages and freezing]: #stages-and-freezing
[The source string]: #the-source-string
[Donors]: #donors
[Composition]: #composition
[Assembly]: #assembly
[The compilation report]: #the-compilation-report
