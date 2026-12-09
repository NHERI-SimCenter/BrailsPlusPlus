# Hazus earthquake inventory tables

`HazusEQStructureTypeInferer`, `HazusEQDesignLevelInferer` and
`HazusEQHeightClassInferer` give each asset of an inventory a Hazus structure type,
design level and height class from tables of the FEMA Hazus manuals. Each manual
table in `hazus_rulesets.py` has a getter that transcribes it, and the getter's
docstring names that table. The docstrings state what a caller passes and receives.
This page states which editions of the manual the tables come from, what the
completion of the tables in `hazus_table_completion.py` rests on, and the within-type
splits taken from the 7.0 edition. It also states how the structure type inferer
draws from the tables, the structure types BRAILS draws for building types that the
`RES1` row gives no weight and for wood at mid-rise, what it means that an asset has
no structure type, and the scope of the rule on unreinforced structure types. The
table below names what each class assigns and the tables it reads:

| Class | What it assigns | The tables it reads | Section |
|---|---|---|---|
| `HazusEQStructureTypeInferer` | A structure type, drawn from the cell of the tables that the asset's features select | The Appendix A structure type tables and the within-type splits, in `hazus_rulesets.py`, and with `complete_tables` the completed tables of `hazus_table_completion.py` | Every section of this page |
| `HazusEQDesignLevelInferer` | A design level, from the construction year, the state and the seismic zone | The design level tables of the Hazus Inventory Technical Manual 6.1 (Table C-10 for California, Table 5-12 for the other states), in `hazus_eq_design_level_inferer.py` | [Scope] |
| `HazusEQHeightClassInferer` | A height class, from the structure type and the story count | Table 5-1 of the Hazus Earthquake Model Technical Manual 6.1, by `get_hazus_height_classes_by_type` in `hazus_rulesets.py` | [Wood at mid-rise] |

## Inputs

The structure type inferer selects a cell of the tables from the features of each
asset, and the arguments a caller passes govern the draw. For each argument and
feature that bears on the cell or the draw, the table below names the section of this
page that explains it. The features appear under their default names:

| Argument or feature | What the page explains | Section |
|---|---|---|
| `state` | The region group whose tables apply, the state's own `RES1` row, and the states the inferer refuses | [The cells of the tables] |
| `OccupancyClass`, `NumberOfStories`, `YearBuilt` | The cell of the tables that an asset selects | [The cells of the tables] |
| `BuildingType`, `use_building_type` | Which structure types the draw keeps, and where a within-type split or a fallback applies | [The draw], [Building types without weight on RES1], [Wood at mid-rise] |
| `DesignLevel`, `unreinforced_design_levels` | Whether `URM`, `C3` and `S5` stay in the draw | [The draw], [Scope] |
| `complete_tables` | Whether an asset in a cell without a printed row draws from the completed tables | [The completed tables] |
| `trusted_building_type_assets` | Which assets may draw from a fallback | [Building types without weight on RES1], [Wood at mid-rise] |

### The cells of the tables

The structure type tables come in three region groups: West Coast, Mid-West and East
Coast. Table A-22 of the 7.0 edition assigns each state to a region group
(`get_hazus_state_region_mapping`), and the inferer's `state` selects the group.
Within a region group, the tables give the share of each structure type, in percent
of the floor area, in a *cell*: an occupancy class, a story band and, on the West
Coast only, an era. The inferer takes these shares as the probabilities for one
building and draws from them. The distribution the tables print for a cell is its
*row*, and the structure types a row can give weight are the *type list* of its story
band. The `RES1` tables have no story band and print one row per state, by era on the
West Coast. American Samoa, Guam and the Northern Mariana Islands have a West Coast
`RES1` row after 1970 only, and the inferer refuses a state without a `RES1` row in
every era of its tables: the inferer's constructor raises `ValueError`. The inferer
reads the occupancy classes `RES3A` to `RES3F` from the `RES3` rows.

The table below gives the story bands and their type lists:

| Story band | Story count | Type list |
|---|---|---|
| low-rise (`low_rise`) | 1 to 3 | `W1`, `W2`, `S1`, `S2`, `S3`, `S4`, `S5`, `C1`, `C2`, `C3`, `PC1`, `PC2`, `RM1`, `RM2`, `URM`, `MH` |
| mid-rise (`mid_rise`) | 4 to 7 | `S1`, `S2`, `S4`, `S5`, `C1`, `C2`, `C3`, `PC2`, `RM1`, `RM2`, `URM` |
| high-rise (`high_rise`) | 8 or more | `S1`, `S2`, `S4`, `S5`, `C1`, `C2`, `C3`, `PC2`, `RM2` |
| None, for `RES1` | Not read | `W1`, `S3`, `S5`, `C2`, `RM1`, `URM` on the West Coast; `W1`, `C2`, `URM` in the Mid-West and East Coast |

This page uses the manual's labels for the West Coast eras: before 1950 (`pre_1950`,
the years up to 1949), 1950 to 1970 (`1950_to_1970`, the years 1950 to 1969) and
after 1970 (`post_1970`, the years 1970 to 2029). A year from 2030 on, or below 1,
selects no era, and `check` gives the asset the diagnosis `'invalid'` ([Results]).

The *building type* of an asset is its general building type, under `BuildingType`,
in the codes NSI uses, with `MH` for NSI's `H`. Each building type covers the
structure types that `get_hazus_general_type_membership` lists:

| Building type | Structure types |
|---|---|
| `W` (wood) | `W1`, `W2` |
| `S` (steel) | `S1`, `S2`, `S3`, `S4`, `S5` |
| `C` (concrete) | `C1`, `C2`, `C3`, `PC1`, `PC2` |
| `M` (masonry) | `RM1`, `RM2`, `URM` |
| `MH` (manufactured housing) | `MH` |

> [!NOTE]
> For example, an asset in California with the occupancy class `COM1`, five stories
> and the construction year 1960 selects the West Coast cell of `COM1`, mid-rise,
> `1950_to_1970`. Its row gives `C2` 31, `S2` 25 and `RM1` 22, and the rest to `S1`,
> `S4`, `C1` and `RM2`. A `RES1` asset in California selects California's row of the
> West Coast `RES1` table of its era, which in every era gives `W1` 99 and `RM1` 1.

### The transcribed tables

The Appendix A structure type weights, which `get_hazus_occ_type_mapping` returns,
come from the 6.0 edition of the manual:
<https://www.fema.gov/sites/default/files/documents/fema_hazus-6-inventory-technical-manual.pdf>.
The 6.1 edition (August 2024) replaced these weight tables with distributions within
each building type, so the weights in `hazus_rulesets.py` appear in print only in
6.0. The 7.0 edition (June 2025) prints the same 20 structure type tables as 6.1 (A-2
to A-21 in 7.0), equal in all 4,010 cells, and BRAILS cites 7.0 for them. The
replacement cost, garage and income tables (`get_hazus_base_replacement_cost`,
`get_hazus_region_to_garage` and `get_hazus_income_to_const_class`) follow the 6.1
edition and cite its numbering.

`get_hazus_unreinforced_design_levels` transcribes the design levels that admit URM,
C3 and S5 from a footnote under the Appendix A structure type tables of the 7.0
edition. The 6.1 edition carries the same footnote, and the 6.0 edition carries none.
[The draw] states the rule the footnote sets.

### Within-type splits

The 7.0 edition prints each row within each building type. Where a printed row of the
6.0 weights gives a building type no weight, 7.0 can therefore still print how that
building type divides among its structure types: a *within-type split*.
`get_hazus_within_type_splits` holds these splits, read from the tables of 7.0 for
each region group. It holds a split only for a building type that the 6.0 row of the
cell gives no weight, except on `RES1`, whose rows differ by state: there a split
serves the states whose row gives the building type none. The splits change no 6.0
weight. No cell of the completed tables has a split, since no edition prints a row
for it. [The draw] states when the inferer draws from a split.

`get_hazus_within_type_splits` holds 36 such splits for the West Coast, in 31 cells
of occupancy class, story band and era. The table below divides them by kind:

| Splits | Count | What the split gives |
|---|---|---|
| Masonry at high-rise | 15 | `RM2`, the table's only masonry column, at 100 |
| Concrete on `RES1`, whose tables have no story band, one per era | 3 | `C2` at 100: Tables A-18 and A-19 print `C2`, their only concrete column, at 100 within C in every state, and the era before 1950 takes the same split (below) |
| Other splits, on one column | 15 | 100 on one of several columns of the building type, among them `W2` for wood on `IND3`, `IND4` and `IND5` at low-rise |
| Other splits, over several columns | 3 | The building type divided over several columns: steel on `RES6` at low-rise after 1970, and steel and masonry on `IND4` at mid-rise for 1950 to 1970 |

A masonry asset at high-rise in the 15 cells of the first row therefore always draws
`RM2`. A concrete `RES1` draws `C2` from this split where its state's row gives
concrete no weight.

Two tables of the 7.0 edition are misprinted. Table A-3, captioned low-rise,
1950-1970, reprints Table A-2, the low-rise table before 1950. Table A-17, captioned
`RES1` before 1950 on the West Coast, prints the East Coast high-rise table. The 6.0
edition prints both tables as captioned, and the weights follow it.

A low-rise split of 1950 to 1970 is therefore taken only where Tables A-2 and A-4,
before 1950 and after 1970, print the same split. The rule takes the split in the
three wood cells of that era and leaves out one, steel on `GOV2`, which Table A-2
prints as `S4` 100 and Table A-4 as `S1` 9, `S2` 21 and `S4` 70. For `RES1` before
1950, BRAILS takes the split of concrete that Tables A-18 and A-19 print for the
later eras: `C2` is the only concrete structure type on the `RES1` type list in every
era, so a split within C can only be `C2` 100.

For `RES1` on the West Coast, BRAILS holds the split of concrete alone. The other
building types without weight on `RES1` draw only as [Building types without weight
on RES1] states, so a masonry `RES1` in Alaska, whose row gives masonry no weight,
has no structure type. The 7.0 edition prints the Mid-West and East Coast tables in
the same form, and by the rule of the first paragraph of this section BRAILS takes 21
splits from the Mid-West tables and 2 from the East Coast tables. Two of the Mid-West
splits and one of the East Coast splits are for `RES1`: concrete as `C2` 100 in both
regions, and in the Mid-West also masonry as `URM` 100, which serves Texas, whose
`RES1` row gives `URM` no weight.

## Method

The structure type inferer takes five steps for each asset, in this order:

1. It selects the row of the asset's cell ([The cells of the tables]), or under
   `complete_tables` the filled row of a cell that the tables print no row for ([The
   completed tables]).
2. Where that row, before any structure type is removed, gives the asset's building
   type no weight, it takes the within-type split of the cell instead ([The draw]).
3. It keeps the structure types of the asset's building type and removes `URM`, `C3`
   and `S5` where the design level does not admit them, from the row or the split
   alike ([The draw]).
4. Where no structure type carries weight yet, an asset on the West Coast named in
   `trusted_building_type_assets` takes a fallback, without the structure types that
   step 3 removes, under the conditions that [Building types without weight on RES1]
   and [Wood at mid-rise] state.
5. It renormalizes the weights left and draws one structure type, and an asset left
   with no weight has no structure type ([Results]).

### The draw

An asset with a building type draws only the structure types of that building type.
Where the row gives the building type weight, the draw renormalizes the row within
the building type. An asset without a building type draws from the whole row. An
asset has no building type for the draw where it has no value under `BuildingType`,
and no asset has one where `use_building_type` is `False`.

The footnote of [The transcribed tables] bars URM, C3 and S5 above Pre-Code in the
West Coast region group and above Low-Code in the other two. At a design level that
does not admit them, the inferer removes the three structure types from the draw,
whether it draws from a printed row, a filled row, a within-type split or a fallback,
and renormalizes the rest. A caller sets the design levels that admit them with
`unreinforced_design_levels`, as [Scope] states.

Where the row, before any structure type is removed, gives the asset's building type
no weight, the inferer draws from the within-type split that
`get_hazus_within_type_splits` holds for the cell ([Within-type splits]), whether or
not the asset is named in `trusted_building_type_assets`. Where the 6.0 row puts a
building type's weight on `URM`, `C3` or `S5` alone, no split is taken, even where
7.0 prints weight on another structure type of that building type. A design level
that bars them then leaves the asset with no structure type.

> [!NOTE]
> For example, the West Coast row of `RES3` at high-rise before 1950 gives `S1` 39,
> `C2` 24, `C3` 23 and `C1` 8, and the rest to `S2`, `S4` and `PC2`, with no weight
> on `RM2`. An asset of ten stories built in 1945 in California, at seismic zone 4,
> has the design level Moderate-Code (Table C-10). Without a building type it draws
> from that row without `C3`, so `S1` has the probability 39/77, about 50.6 percent.
> With the building type `M`, the asset draws `RM2` from the within-type split,
> because the row gives masonry no weight. The West Coast mid-rise row of `RES5`
> before 1950 puts all its masonry weight, 18, on `URM`, so a masonry `RES5` of five
> stories in that cell draws `URM` at Pre-Code and has no structure type at
> Moderate-Code.
>
> In Illinois, a Mid-West state, the `RES3` low-rise row gives steel no weight, and
> the within-type split of steel is `S1` 7, `S2` 13, `S3` 37, `S4` 20 and `S5` 23. A
> steel `RES3` asset of two stories draws from that split at Pre-Code and Low-Code,
> whether or not it is named in `trusted_building_type_assets`. At Moderate-Code the
> split loses `S5`, and `S3` has the probability 37/77, about 48.1 percent.

### The completed tables

The West Coast mid-rise and high-rise tables of the 6.0 edition, Appendix A (Tables
A-5 to A-10, pp. A-5 to A-8), print no distribution for some cells of occupancy
class, story band and era: 71 in the transcription that `get_hazus_occ_type_mapping`
returns. A search of the 6.0, 6.1 and 7.0 editions found no published row for any of
them. The 6.0 edition omits some of these rows and prints others with a label and no
values, and 6.1 and 7.0 omit every one. `hazus_table_completion.py` fills each cell
from printed rows of the transcription. The completion is BRAILS's own, and no
edition of the manual prints it.

A cell takes the first of two sources that keeps at least `HALF_MASS` of its weight
on the type list of the cell's story band once URM, C3 and S5 are set aside on the
West Coast:

1. The row of the same occupancy class and story band in a neighboring era: the later
   era where its row is printed, and otherwise the earlier.
2. The row of the same occupancy class and era one story band down.

For a source row with the weight $`r_t`$ on structure type $`t`$, a cell whose story
band has the type list $`L`$, and the set $`A`$ of the structure types set aside, the
share of the weight the source keeps is

```math
m = \bigl(\sum_{t \in L \setminus A} r_t\bigr) / \sum_t r_t
```

and the source passes where $`m`$ is at least `HALF_MASS`, which is 0.5 and not
calibrated yet. The West Coast sets the three structure types aside in that test
because it admits them at Pre-Code alone. The test uses the region's design levels
from the footnote, whatever `unreinforced_design_levels` gives. The filled row still
carries the source's weight on them, renormalized with the rest. The structure type
inferer removes them at draw time where the design level bars them ([The draw]), as
it does for a printed row.

A cell that neither source fills combines the printed rows of its story band and era
within each building type. The rows combined are those of every occupancy class but
`RES1` whose cell of that story band and era is printed, without the cells of
`IMPLAUSIBLE_PAIRS`. For a building type whose structure types on the type list form
the set $`G`$, the combined row gives a structure type $`t`$ of $`G`$ the weight

```math
w_t = 100 \, S_G \, c_t
```

Here $`S_G`$ is the building type's mean share over the set $`R`$ of the rows
combined, and $`c_t`$ is the structure type's mean share within the building type
over the set $`R_G`$ of the rows of $`R`$ that give the building type weight, with
$`r_u`$ the weight of a row $`r`$ on structure type $`u`$:

```math
S_G = (1 / |R|) \sum_{r \in R} \bigl(\sum_{u \in G} r_u / \sum_u r_u\bigr)
```

```math
c_t = (1 / |R_G|) \sum_{r \in R_G} \bigl(r_t / \sum_{u \in G} r_u\bigr)
```

This last route takes that form because the 7.0 edition prints its Appendix A
distributions within each building type ([Within-type splits]), so that an asset
whose building type is known draws that building type's structure types in the shares
the printed rows give them.

Cells of the pairs in `IMPLAUSIBLE_PAIRS` never serve as sources, but they are filled
too, so that an asset with such a pair still draws a structure type. The completed
tables fill the cells of those pairs that the Hazus manual leaves without a
distribution, which in the West Coast tables is every cell of every pair except the
pre-1950 cell of `AGR1` in the mid-rise band. `get_fill_routes` states the rule in
full.

> [!NOTE]
> For example, the West Coast tables print no `COM1` row at high-rise in any era, so
> no neighboring era serves. For 1950 to 1970, the mid-rise row of `COM1` keeps 78
> percent of its weight: `RM1`, which the high-rise type list lacks, carries 22, and
> `URM`, `C3` and `S5` carry none. The cell takes that row without `RM1`,
> renormalized, which gives `C2` 39.7, `S2` 32.1, `S1` 9.0, `RM2` 9.0, `S4` 6.4 and
> `C1` 3.8. Before 1950, the mid-rise row keeps 39 percent, since `C3` carries 34,
> `URM` 16 and `RM1` 11. The cell then combines the eight printed high-rise rows of
> that era, which give `S1` 37.0, `C2` 27.2 and `C3` 16.3, and the rest to `S4`,
> `S2`, `C1` and `PC2`. An asset in that cell above Pre-Code draws without `C3`.

The Mid-West and East Coast tables of the 6.0 edition (Tables A-11 to A-16) have no
era. In each of the two regions they print no distribution for 26 cells of occupancy
class and story band, among them the `COM9` mid-rise cell, which 6.0 prints in both
regions as a label without values. The same rule fills them, with each table taken as
one era, so a cell there has no neighboring era to draw on. These two regions admit
URM, C3 and S5 at Low-Code too, so their fill sets none of the three aside. The
tables of both regions print the `AGR1` mid-rise and high-rise rows, which are pairs
in `IMPLAUSIBLE_PAIRS`. The inferer draws from them as printed, and no fill takes
them as a source.

### Building types without weight on RES1

The West Coast `RES1` rows give the steel structure types on the `RES1` type list,
`S3` and `S5`, no weight, and the rows of California and of most other states of the
region give the concrete one, `C2`, none either. Where a West Coast row gives `C2`
none, an asset of building type C (concrete) draws `C2` from the within-type split of
its era, whatever the source of its building type ([Within-type splits]).

The tables and the within-type splits give no structure type to an asset of the
occupancy class `RES1` whose building type is S (steel). A caller names in
`trusted_building_type_assets` the assets whose building type it trusts. For those
assets, `STRUCTURE_TYPE_FALLBACKS` gives `S3` and `S5`, the steel structure types on
the West Coast `RES1` type list, with equal weight, since the manual gives no weight
to choose between them. This fallback is specific to BRAILS, and no edition of the
manual prints it. It applies on the West Coast only. An asset whose building type the
caller does not trust, such as one imputed or read from a source the caller has not
checked, is left out of `trusted_building_type_assets`, so that it does not draw a
steel `RES1` where the tables give none.

The rule on unreinforced structure types applies to the fallback as it does to a
printed row: at a design level that does not admit `S5` (Pre-Code alone admits it on
the West Coast, unless `unreinforced_design_levels` gives another set), an asset of
building type S draws `S3` alone.

In the Mid-West and East Coast:

- The `RES1` type lists hold no steel structure type, so a `RES1` of building type S
  has no structure type.
- A concrete `RES1` whose row gives `C2` no weight draws `C2` from the split of its
  region.
- A masonry `RES1` draws `URM` at Pre-Code and Low-Code, from its row or, in Texas,
  from the split, and above Low-Code it has no structure type, unless
  `unreinforced_design_levels` admits `URM` there.

Every other asset has no structure type where neither its cell nor a within-type
split gives its building type weight, and so does a steel `RES1` not named in
`trusted_building_type_assets`. The one exception, on the West Coast only, is a wood
asset at mid-rise named in `trusted_building_type_assets` ([Wood at mid-rise]).

> [!NOTE]
> For example, a steel `RES1` in California named in `trusted_building_type_assets`
> draws `S3` or `S5` with probability one half each at Pre-Code, and `S3` at
> High-Code. Left out of `trusted_building_type_assets`, it has no structure type. A
> concrete `RES1` in California draws `C2` at every design level, whether or not it
> is named there. A masonry `RES1` in Texas draws `URM` at Low-Code and has no
> structure type at Moderate-Code.

### Wood at mid-rise

The mid-rise and high-rise type lists hold no wood structure type, so the tables give
no structure type to an asset of building type W with four stories or more, other
than a `RES1`. On the West Coast, a mid-rise asset named in
`trusted_building_type_assets` draws instead from the low-rise cell of the same
occupancy class and era (`FALLBACK_STORY_BANDS` maps the story band). It takes the
wood structure types of that cell with their weights, or with the within-type split
of that cell where the weights give wood none. The asset keeps its story count. `W1`
and `W2` belong to the low-rise type list and carry no height class. Like the
fallback for `RES1`, this fallback is specific to BRAILS, and no edition of the
manual prints it. A wood asset so named whose mid-rise cell has no printed row draws
only under `complete_tables`. In the Mid-West and East Coast, no fallback applies, so
a wood asset at mid-rise there has no structure type.

The low-rise rows decide which wood structure type is drawn, and in the West Coast
tables they give these:

| Structure type drawn | Occupancy classes |
|---|---|
| `W1` | `RES3` to `RES6`, `REL1`, `EDU1`, `EDU2` and `GOV2` |
| `W2` | `COM1` to `COM9`, `GOV1` and `IND1` to `IND6` |

The West Coast tables print no mid-rise row for `EDU1` in any era, for `GOV2` before
1950, for `IND1` before 1950 and after 1970, for `IND2` after 1970, and for `IND6`
from 1950 on, so in those cells the structure type that the table above gives is
drawn only under `complete_tables`.

No fallback is taken for an occupancy class and story band in `IMPLAUSIBLE_PAIRS`,
which holds `RES2` and `AGR1` above low-rise and eight occupancy classes at
high-rise, so an `AGR1` of wood at mid-rise has no structure type. A wood `RES2` in
any region and a wood `COM10` on the West Coast have no structure type at any story
count: their low-rise rows give wood no weight in every region, and 7.0 prints zero
on both wood columns of the `RES2` rows and of the West Coast `COM10` rows, so no
split exists either. In the Mid-West and East Coast, 7.0 prints `W2` 100 within wood
for `COM10` at low-rise, so a wood `COM10` there draws `W2` at low-rise. Wood at
high-rise takes no fallback.

> [!NOTE]
> For example, a wood `COM1` in California with five stories, built in 1990, with the
> design level High-Code and named in `trusted_building_type_assets`, draws `W2`, and
> with nine stories it has no structure type. Both hold with or without
> `complete_tables`. The same asset left out of `trusted_building_type_assets`, or in
> Illinois, has no structure type at five stories. The West Coast tables print no
> `EDU1` row at mid-rise before 1950, so a wood `EDU1` with five stories built in
> 1940 and named there draws `W1` under `complete_tables` and has no structure type
> without it.

## Results

An asset that has no structure type is one for which `check` gives the diagnosis
`'infeasible'`. Its `detail` names the features that selected the cell, and its
`resolvable_by` names the features that would each, changed alone, give it a
structure type, in a fixed order that carries no preference. `YearBuilt` is named
where another era would give one at the asset's design level, or where the earliest
era would at Pre-Code, the design level an early enough year reaches. A caller who
changes the year therefore sets the design level again from the new year. `draw` and
`infer` refuse an inventory with such an asset, as they refuse one with an asset of
any diagnosis but `'OK'`. The same diagnosis covers an asset in a cell the tables
print no row for, without `complete_tables`, and an asset whose row the building type
and the design level leave without weight. `cell_is_unpublished` tells the two apart.
Under `complete_tables`, `cell_is_unpublished` still reports a filled cell as without
a printed row, and `cell_fill` gives the route that filled the cell, so an infeasible
asset in a filled cell has no structure type because of its own features.

An asset whose features cannot select a cell gets the diagnosis `'invalid'`: a
missing occupancy class, design level or story count, or on the West Coast a missing
year; an occupancy class without a row in the region's tables; a design level that is
not a Hazus design level; a year that is not a whole number or selects no era; a
story count that is not a whole number of one or more; or a building type that the
table of building types in [The cells of the tables] does not list. A `RES1` needs no
story count. An asset with one value per possible world in one of these features gets
`'unsupported'`.

> [!NOTE]
> For example, the wood `COM1` of nine stories in the note of [Wood at mid-rise],
> under `complete_tables`, gets the diagnosis `'infeasible'`, the detail "the West
> Coast tables give no structure type for OccupancyClass COM1, NumberOfStories in the
> high_rise band, YearBuilt in the post_1970 era, BuildingType W, DesignLevel
> High-Code", and `resolvable_by` `OccupancyClass`, `NumberOfStories` and
> `BuildingType`. Its cell has no printed row, so `cell_is_unpublished` gives `True`,
> and `cell_fill` gives the route `ROUTE_BAND_BELOW` from the `COM1` mid-rise row of
> its era. Without `complete_tables`, `resolvable_by` names `OccupancyClass` and
> `NumberOfStories` only, since without a building type the empty row still gives
> nothing, and `cell_fill` gives `None`.

## Scope

The footnote's condition, which [The draw] states, is the region group. A region
group selects a table set and spans a wide range of seismicity: the West Coast group
runs from UBC zone 4 on the California coast to zones 0 and 1 across the interior.

The footnote is the tighter of the two rules that bear on these structure types. The
Hazus Earthquake Model Technical Manual 6.1, Table 5-7 (p. 5-27), parameterizes them
under Pre-Code and Low-Code only, nationwide, and the fragility library ships that
bound. On the West Coast, the two rules differ at Low-Code alone, and the stock that
difference governs is nearly empty. In the West Coast tables, with the `RES1` rows of
every state counted, the three structure types carry 28.18% of the printed weight of
the `pre_1950` era, 1.90% of the `1950_to_1970` era and 0.08% of the `post_1970` era,
while Table C-10 gives no Low-Code year and every Low-Code year in Table 5-12 falls
in 1976 or later. To apply the nationwide bound on the West Coast, pass
`unreinforced_design_levels=('Pre-Code', 'Low-Code')` to
`HazusEQStructureTypeInferer`.

[The cells of the tables]: #the-cells-of-the-tables
[The transcribed tables]: #the-transcribed-tables
[Within-type splits]: #within-type-splits
[The draw]: #the-draw
[The completed tables]: #the-completed-tables
[Building types without weight on RES1]: #building-types-without-weight-on-res1
[Wood at mid-rise]: #wood-at-mid-rise
[Results]: #results
[Scope]: #scope
