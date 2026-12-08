# Hazus earthquake inventory tables

`HazusEQStructureTypeInferer`, `HazusEQDesignLevelInferer` and
`HazusEQHeightClassInferer` draw from tables of the FEMA Hazus Inventory Technical
Manual, transcribed in `hazus_rulesets.py`, each by a getter whose docstring names
the manual table it transcribes. This page states which editions of the manual the
tables come from, what the completion of the tables in
`hazus_table_completion.py` rests on, the within-type splits taken from the 7.0
edition, the scope of the rule on unreinforced structure types, and the structure
types BRAILS draws for building types that the `RES1` row gives no weight and for
wood at mid-rise.

## The transcribed tables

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

The design levels that admit URM, C3 and S5 (`get_hazus_unreinforced_design_levels`)
transcribe a footnote under the Appendix A structure type tables of the 7.0 edition.
The 6.1 edition carries the same footnote, and the 6.0 edition carries none.

## The completed tables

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
West Coast: the row of the same occupancy class and story band in a neighboring era,
then the row of the same occupancy class and era one story band down. The West Coast
sets the three types aside in that test because it admits them at Pre-Code alone.
The filled row still carries the
source's weight on them, renormalized with the rest, and the structure type inferer
removes them at draw time where the design level bars them, as it does for a printed
row.

A cell that neither source fills combines the printed rows of its story band and era
within each building type. This last route takes that form because the 7.0 edition
prints its Appendix A distributions within each building type (the section
"Within-type splits"), so that an asset whose building type is known draws that
building type's structure types in the shares the printed rows give them. Cells of
the pairs in `IMPLAUSIBLE_PAIRS` are filled too, so that an asset with such a pair
still draws a type, and never serve as sources. The completed tables fill the cells
of those pairs that the Hazus manual leaves without a distribution, which in the West
Coast tables is every cell of every pair except the pre-1950 cell of `AGR1` in the
mid-rise band. `get_fill_routes` states the rule in full.

The Mid-West and East Coast tables of the 6.0 edition (Tables A-11 to A-16) have no
era. In each of the two regions they print no distribution for 26 cells of occupancy
class and story band, among them the `COM9` mid-rise cell, which 6.0 prints in both
regions as a label without values. The same rule fills them, with each table taken
as one era, so a cell there has no neighboring era to draw on. These two regions
admit URM, C3 and S5 at Low-Code too, so their fill sets none of the three aside.
Both print the `AGR1` mid-rise and high-rise rows, which are pairs in
`IMPLAUSIBLE_PAIRS`; the inferer draws from them as printed, and no fill takes them
as a source.

## Within-type splits

Where a printed row of the 6.0 weights gives a building type no weight,
7.0 can still print how that building type divides among its structure types, because
it prints each row within each building type: a within-type split.
`get_hazus_within_type_splits` holds these splits, read from the tables of 7.0 for
each region group. The structure type inferer draws from a within-type split for an
asset whose building type is known, whether or not the asset is named in
`trusted_building_type_assets`. The splits change no 6.0 weight. Where the row gives
the building type weight, the draw renormalizes the row within the building type, and
an asset without a building type draws from the whole row. Where the 6.0 row puts a
building type's weight on `URM`, `C3` or `S5` alone, no split is taken, even where
7.0 prints weight on another structure type of that building type, and a design level
that bars them leaves the asset without a structure type. No cell of the completed
tables has a split, since no edition prints a row for it.

`get_hazus_within_type_splits` holds 36 such splits for the West Coast, in 31 cells
of occupancy class, story band and era. In 15 of them the building type is masonry at
high-rise, where `RM2` is the table's only masonry column and is printed 100, so a
masonry building at high-rise in these cells always draws `RM2`. In 3, one per era,
the building type is concrete on `RES1`, whose tables have no story band. Tables A-18
and A-19 print `C2`, their only concrete column, at 100 within the building type C in
every state, and the era before 1950 takes the same split (below). A concrete `RES1`
draws `C2` from this split where its state's row gives concrete no weight. In another
15, 7.0 prints 100 on one of several columns of the building type, among them `W2`
for wood on `IND3`, `IND4` and `IND5` at low-rise. The other 3 divide the building
type over several columns: steel on `RES6` at low-rise after 1970, and steel and
masonry on `IND4` at mid-rise for 1950 to 1970.

Two tables of the 7.0 edition are misprinted. Table A-3, captioned low-rise,
1950-1970, reprints Table A-2, the low-rise table before 1950. Table A-17, captioned
`RES1` before 1950 on the West Coast, prints the East Coast high-rise table. The 6.0
edition prints both tables as captioned, and the weights follow it. A low-rise split
of 1950 to 1970 is therefore taken only where Tables A-2 and A-4, before 1950 and
after 1970, print the same split. That holds for the three wood cells of that era and
leaves out one: steel on `GOV2`, which Table A-2 prints as `S4` 100 and Table A-4 as
`S1` 9, `S2` 21 and `S4` 70. For `RES1` before 1950, BRAILS takes the split of
concrete that Tables A-18 and A-19 print for the later eras: `C2` is the only
concrete structure type on the `RES1` type list in every era, so a split within C can
only be `C2` 100.

For `RES1` on the West Coast, BRAILS holds the split of concrete alone, and the
other building types without weight on `RES1` draw only as the section "Building
types without weight on RES1" states, so a masonry `RES1` in Alaska, whose row gives
masonry no weight, has no structure type. From the Mid-West and East Coast tables,
which 7.0 prints in the same form, BRAILS takes 21 and 2 splits by the rule above.
Two of the Mid-West ones and one of the East Coast ones are for `RES1`: concrete as
`C2` 100 in both regions, and in the Mid-West also masonry as `URM` 100, which serves
Texas, whose `RES1` row gives `URM` no weight.

## Scope

The footnote bars URM, C3 and S5 above Pre-Code in the West Coast region group and
above Low-Code in the other two. Its condition is the region group, which selects a
table set and spans a wide range of seismicity: the West Coast group runs from UBC
zone 4 on the California coast to zones 0 and 1 across the interior. The stock it
governs is nearly empty. In the West Coast tables, the three types carry 28.18% of
the printed weight of the `pre_1950` era, 1.90% of the `1950_to_1970` era and 0.08%
of the `post_1970` era, while every Low-Code year in the generic design level table
falls after 1976.

The footnote is the tighter of the two rules that bear on these types. The Hazus
Earthquake Model Technical Manual 6.1, Table 5-7 (p. 5-27), parameterizes them under
Pre-Code and Low-Code only, nationwide, and the fragility library ships that bound. A
caller who would apply it on the West Coast passes
`unreinforced_design_levels=('Pre-Code', 'Low-Code')` to
`HazusEQStructureTypeInferer`.

## Building types without weight on RES1

The West Coast `RES1` rows give the steel structure types on the `RES1` type list,
`S3` and `S5`, no weight, and the rows of California and of most other states of the
region give the concrete one, `C2`, none either. Where a West Coast row gives `C2`
none, an asset of building type C (concrete) draws `C2` from the within-type split of
its era, whatever the source of its building type (the section "Within-type splits").
An asset of the occupancy class `RES1` whose observed general building type is S
(steel) has no structure type to draw. A caller names in
`trusted_building_type_assets` the assets whose building type it trusts, and for them
`STRUCTURE_TYPE_FALLBACKS` gives `S3` and `S5`, the steel structure types that the
West Coast `RES1` type list carries, with equal weight, since the manual gives no
weight to choose between them. This fallback is specific to BRAILS, and no edition of
the manual prints it. It applies on the West Coast only.
An asset whose building type the caller does not trust, such as
one imputed or read from a source it has not checked, is left out of
`trusted_building_type_assets`, so that it does not draw a steel `RES1` where the
tables give none.

The rule on unreinforced types applies as it does to a printed row: at a design level
that does not admit `S5` (Pre-Code alone admits it on the West Coast, unless
`unreinforced_design_levels` gives another set), an asset of building type S draws
`S3` alone. The `RES1` type lists of the Mid-West and East Coast tables hold no steel
structure type, so an asset of building type S there stays infeasible. A concrete
`RES1` there whose row gives `C2` no weight draws `C2` from the split of its region.
A masonry `RES1` there draws `URM` at Pre-Code and Low-Code, from its row or, in
Texas, from the split, and above Low-Code it has no structure type.
An asset not named in `trusted_building_type_assets`,
and every other pair of occupancy class and building type to which neither the cell
nor a within-type split gives weight, stays infeasible. The one exception, on the
West Coast only, is a wood asset at mid-rise named in `trusted_building_type_assets`
(the section "Wood at mid-rise").

## Wood at mid-rise

The mid-rise and high-rise type lists hold no wood structure type, so an asset of
building type W with four stories or more, other than a `RES1`, has no structure type
to draw. On the West Coast, an asset named in `trusted_building_type_assets` at
mid-rise draws instead
from the low-rise cell of the same occupancy class and era (`FALLBACK_STORY_BANDS`
maps the story band). It takes the wood structure types of that cell with their
weights, or with the within-type split of that cell where the weights give wood none.
The asset keeps its story count. `W1` and `W2` belong to the low-rise type list and
carry no height class. The low-rise rows decide, and in the West
Coast tables this gives `W1` for `RES3` to `RES6`, `REL1`, `EDU1`, `EDU2` and `GOV2`,
and `W2` for `COM1` to `COM9`, `GOV1` and `IND1` to `IND6`. Like the fallback for
`RES1`, this fallback is specific to BRAILS, and no edition of the manual prints it.
Where the tables print no row for the mid-rise cell, the asset draws only under
`complete_tables`.
In the Mid-West and East Coast no fallback applies, so such an asset there has no
structure type.

No fallback is taken for an occupancy class and story band in `IMPLAUSIBLE_PAIRS`,
which holds `RES2` and `AGR1` above low-rise and eight occupancy classes at
high-rise, so an `AGR1` of wood at mid-rise stays infeasible. A wood `RES2`, and a
wood `COM10` on the West Coast, stays infeasible at every story count: their low-rise
rows give wood no weight in every region, and 7.0 prints zero on both wood columns
of those rows, so no split exists either.
In the Mid-West and East Coast, 7.0 prints `W2` 100 within wood for `COM10` at
low-rise, so a wood `COM10` there draws `W2` at low-rise.
Wood at high-rise takes no fallback.
