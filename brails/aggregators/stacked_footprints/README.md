# Stacked-footprint merge

`StackedFootprintMerge` merges the Overture outlines of one building, such as a
podium and the towers drawn on it, into one asset. Its thresholds are constants in
`stacked_footprints.py` beside this page. The docstrings state what a caller passes
and receives. This page states what the merge reads, the method it runs, where its
thresholds come from, what it returns, and what it leaves unmerged.

## Inputs

The merge reads the stacking signal ([Method]) from Overture's `height` and `class`,
so it reads the signal on Overture footprints only. To the merge, an Overture
footprint is an asset whose `footprint_provider` is `overture` and that has an
`overture_id`. The merge refuses any other asset that `pass_through` does not name.
An asset named in `pass_through` is not read for the signal: it joins no pair, and
its coordinates and features are returned unchanged. The docstring of `merge` lists
the other refusals.

The rules of the merge read the features and arguments in the table. `length_unit` is
an argument of the class, and `pass_through` and `keep_keys` are arguments of
`merge`.

| Feature or argument | What the merge reads it for | Section |
|---|---|---|
| `overture_id` | Ties of area, the order of the members, and the tiebreak of the asset ids | [Pairs], [Copies], [Nests], [The merged asset], [Asset ids] |
| `height` | The stacking signal, the head of a set of copies, and the merged asset's height | [The stacking signal], [Copies], [The merged asset] |
| `class` | The stacking signal | [The stacking signal] |
| `num_floors` | The merged asset's floor count | [The merged asset] |
| `sources` | The merged asset's sources | [The merged asset] |
| `length_unit` | The unit of the inventory's heights, feet by default, to which `PART_TALLER_M` is converted | [The stacking signal] |
| `pass_through` | The keys of assets that join no pair, such as footprints of another provider | This section, [Asset ids] |
| `keep_keys` | Whether the footprints that are not merged keep their input keys | [Asset ids] |

## Method

The merge finds the footprints that are copies of one another, of which it keeps one,
and the footprints nested inside a larger one. A nested footprint merges into the
outermost footprint around it where Overture's heights, or a `class` marking either
of the two a roof, show the two to be parts of one building. This evidence is the
*stacking signal*. The merge joins footprints in two kinds of group: a set of copies,
and a nest from which at least one footprint merges. The *head* of a group is the
copy that the set keeps, or the top of the nest.

`merge` runs in six steps, in this order:

1. [Pairs]: the merge finds the pairs of footprints that are copies or nested.
2. [Copies]: each connected set of copies keeps one footprint.
3. [Nests]: each nested footprint finds the top of its nest.
4. [The stacking signal]: a nested footprint that shows the signal merges into the
   top of its nest.
5. [The merged asset]: the top of a nest and the footprints that merge into it become
   one asset.
6. [Asset ids]: the merge keys the footprints that remain, or with `keep_keys` the
   merged assets alone.

The last subsection, [The thresholds], is not a step. It states the values of the
three thresholds and where they come from.

### Pairs

The merge compares two footprints by two ratios of their areas:

```math
\mathrm{IoU} = |A \cap B| / |A \cup B|, \qquad s = |A \cap B| / \min(|A|, |B|)
```

Here $`|A|`$ and $`|B|`$ are the areas of the two footprints, $`\mathrm{IoU}`$ is
their intersection over union, and $`s`$ is the share of the smaller footprint inside
the larger. The areas are those of the exterior rings that a BRAILS asset stores,
computed as planar areas in EPSG:4326. The table decides what two footprints are:

| Intersection over union | Share of the smaller footprint inside the larger | The two footprints are |
|---|---|---|
| At least `COPY_IOU` | Any | Copies |
| Below `COPY_IOU` | At least `NEST_MIN` | Nested |
| Below `COPY_IOU` | Below `NEST_MIN` | Not a pair |

The larger footprint of a nested pair is its *container*, a tie of area going to the
lower `overture_id`. The section [The thresholds] gives the values of `COPY_IOU` and
`NEST_MIN`.

### Copies

Each connected set of copies keeps one footprint, its head: one with a `height`
before one without, then the larger, then the lower `overture_id`. The other copies
are dropped.

> [!NOTE]
> For example, a footprint of 19 by 19 m with a height lies inside one of 20 by 20 m
> without a height. Their intersection over union is $`361/400 = 0.9025`$, so they
> are copies. The smaller footprint is kept, because it has a height. The two
> are copies and not nested, although the smaller lies wholly inside the larger.

### Nests

Among the footprints that remain, each nested footprint goes to its largest
container, a tie going to the lower `overture_id`, and from there up to the top of
the nest, the container that lies in no other.

### The stacking signal

A footprint merges into the top of its nest when any of these is true:

- Both have a `height`, and the footprint is taller than the top by more than
  $`\Delta`$, the value of `PART_TALLER_M` converted from meters to the merge's
  length unit (`length_unit`): $`h > h_t + \Delta`$, where $`h`$ is the footprint's
  `height` and $`h_t`$ the top's.
- The footprint has a `height`, and the top has none.
- Either of the two has the `class` `ROOF_CLASS` (`'roof'`).

A footprint that meets none of these stays an asset of its own. The section [The
thresholds] gives the value of `PART_TALLER_M`.

> [!NOTE]
> For example, with heights in meters (`length_unit='m'`), three parts lie wholly
> inside a podium of 12 m:
>
> - A tower of 45 m merges into the podium.
> - A penthouse of 14 m, only 2 m taller than the podium, stays an asset of its own.
> - A part of 5 m whose `class` is `'roof'` merges into the podium.
>
> With heights in feet, the default, $`\Delta`$ is about 9.84 ft, so on a podium of
> 40 ft a part of 50 ft merges and a part of 49 ft does not.

> [!NOTE]
> For example, a tower of 10 by 10 m stands on a block of 30 by 30 m, which stands on
> a plinth of 60 by 60 m, the three centered on one point. The tower lies inside both
> the block and the plinth, so its largest container is the plinth, which is the top
> of the nest. With heights in meters of 40 m for the tower, 8 m for the block, and
> 6 m for the plinth, the tower merges into the plinth. The block, 2 m taller than
> the plinth, stays an asset of its own, inside the merged asset.

### The merged asset

The top of a nest, its head, and the footprints merging into it, its *members*,
become one asset:

| Feature of the merged asset | Value |
|---|---|
| Coordinates | The exterior rings of the union of the parts' polygons |
| `height` | The largest `height` over the parts, taken from the first of the tallest parts: the head before its members, and the members in ascending order of `overture_id`. Absent where no part has one |
| `num_floors` | The largest `num_floors` over the parts. Absent where no part has one |
| `PART_IDS_FEATURE` (`'overture_part_ids'`) | The members' `overture_id` values, sorted and joined by `PART_IDS_SEPARATOR` (`';'`) |
| `sources` | The entries of the part whose height was taken, then the head's, then the other members' in ascending order of `overture_id`, less the entries of the other parts whose property is the height |
| Every other feature | The head's |

`StoriesFromHeightInferer`, where its scale for Overture depends on the source of the
height, takes that source from the first entry of `sources` whose property is the
height, wherever that entry stands. The merge removes the other parts' entries whose
property is the height, so that the inferer reads the height's source from the
entries of the part whose height was taken, wherever those name one. Where they name
none, the inferer takes the first entry without a property. Since `sources` puts
that part's entries first, that entry is that part's own where it has such an entry.
Where no part has a height,
`sources` keeps no entry whose property is the height.

> [!NOTE]
> For example, a podium of 12 m has a `num_floors` of 3, and a tower of 40 m has no
> `num_floors`. Their merged asset has a `height` of 40 m and a `num_floors` of 3.
> Each of the two features is the largest over the parts that have it, so the two
> can come from different parts.

### Asset ids

Without `keep_keys`, `assign_asset_ids` keys every footprint that remains, with the
`overture_id` as tiebreak. Two assets named in `pass_through` that share an outline
and have no `overture_id` therefore take their ids in input order.

With `keep_keys`, every footprint that remains and is not a merged asset keeps its
key, and `assign_asset_ids` keys the merged assets alone. A merged asset whose id is
already the key of a kept footprint takes instead the id that `assign_free_ranked_id`
of `brails/utils/asset_id.py` gives it. That id is `<geohash>-<area>-<k>`, with the
merged asset's own geohash, its plan area rounded to whole square meters, and the
lowest `k` from 1 whose id is neither a kept key nor an id already given to a merged
asset. The merged asset's entry in the id log records the change.

> [!NOTE]
> For example, a merged asset of 412 square meters whose id `9q8yyk8yuv` is a kept
> key takes `9q8yyk8yuv-412-1`, or `9q8yyk8yuv-412-2` where `9q8yyk8yuv-412-1` is a
> kept key too.

### The thresholds

`NEST_MIN` (0.9), `COPY_IOU` (0.75), and `PART_TALLER_M` (3.0 m) are the boundaries
by which SimCenter's building inventories of 11 San Francisco Bay Area cities, built
from assessor parcels, local footprints, and Overture footprints, classify
overlapping footprints. In those inventories, two footprints whose intersection over
union reaches `COPY_IOU` are two drawings of one building, and a footprint at least
`NEST_MIN` inside a larger one is nested in it. A nested pair is taken as parts of
one building when the two footprints share a parcel or, for two Overture footprints,
when they show an Overture stacking signal: the smaller is taller than the larger by
more than `PART_TALLER_M` (or the larger has no height), or either has the class
roof. `StackedFootprintMerge` reads no parcels and keeps the signal alone, but it
compares a nested footprint with the top of its nest ([The stacking signal]), not
with the larger footprint of its pair.

> [!NOTE]
> Of the 793,016 footprints of the city inventories built from local footprints,
> 1,282 pairs overlap by more than a tenth of the smaller footprint. Their
> intersection over union has two modes: 858 pairs lie below 0.1 and 126 between 0.80
> and 0.95, while the bins from 0.50 to 0.75 contain 28 pairs in all. `COPY_IOU` lies
> at the upper end of that gap. Lowering it to 0.50 adds 9 pairs whose share is below
> `NEST_MIN`, and raising it to 0.85 removes 5 such pairs. The share of the smaller
> footprint inside the larger has no such gap, with 159 pairs between 0.75 and 0.90,
> 258 between 0.90 and 0.95, and 753 at 0.95 or more, so no gap sets `NEST_MIN`.
> With `COPY_IOU` at 0.75, the pairs that are copies or nested number 1,170 at a
> `NEST_MIN` of 0.75, 1,151 at 0.80, 1,016 at 0.90, and 803 at 0.95.

None of the three values has been calibrated yet: none is fitted to buildings known
to be stacked or taken from a published source. The note above places `COPY_IOU` in
the distribution of the city inventories' overlaps, and no derivation of
`PART_TALLER_M` is on record.

> [!NOTE]
> The merge was run on the 157,778 Overture buildings of San Francisco at or above
> 450 sq ft of plan area in release 2026-10-21.0. It joins 54 members into 10 heads
> ([The merged asset]), so 0.034% of the buildings leave the inventory. With one
> constant changed at a time, the counts are:
>
> | Constant | Value | Members | Heads |
> |---|---|---|---|
> | `NEST_MIN` | 0.85 | 54 | 10 |
> | `NEST_MIN` | 0.95 | 50 | 10 |
> | `PART_TALLER_M` | 2.0 m | 54 | 10 |
> | `PART_TALLER_M` | 5.0 m | 53 | 9 |
>
> No two of the same buildings are copies at a `COPY_IOU` of 0.7, 0.75, or 0.8. The
> merge therefore moves few footprints, and its counts change little near the
> packaged values.

## Results

`merge` returns a `StackedMergeResult` of three members:

| Member | What it contains | Section |
|---|---|---|
| `inventory` | The footprints that remain: each merged asset in place of its head and members, and every other footprint except the dropped copies, under the asset ids that [Asset ids] states | [The merged asset], [Asset ids] |
| `parts` | A row for each footprint of each merged asset and of each set of copies, the head included. A kept copy that is also part of a merged asset has one row for its set of copies and one for the merged asset. A row gives, among other columns, the footprint's key in the input inventory, its plan area and its own `height` | [Scope] |
| `id_log` | The collision log of `assign_asset_ids`, and an entry for each merged asset that takes the id of `assign_free_ranked_id` | [Asset ids] |

## Scope

A nested pair without the signal stays two assets ([The stacking signal]).

> [!NOTE]
> Of the San Francisco buildings measured in [The thresholds], 69 lie at least
> `NEST_MIN` inside a larger one, and 15 of them stay assets of their own. The city
> inventories, which compare parcels, merge some of these.

Since footprints are compared by their exterior rings, a footprint in the courtyard
of another lies inside it.

> [!NOTE]
> Of the 10 heads in San Francisco ([The thresholds]), one has its member in its
> courtyard.

A merged asset takes the tallest part's height over the whole union. It also takes
the source of that height that the entries of the part whose height was taken name,
where those entries name one ([The merged asset]). The story count and height class
inferred from the height then apply to all of the merged asset. A gross area taken as
plan area times
story count overstates the gross area of a podium with a tower on part of it. A
caller can read each part's outline and height through the keys that `parts` gives
([Results]). With these, a caller can, for example, count each story of the building
once in the gross area of a merged asset, in place of its plan area times the story
count inferred from the tallest part's height.

[Method]: #method
[Pairs]: #pairs
[Copies]: #copies
[Nests]: #nests
[The stacking signal]: #the-stacking-signal
[The merged asset]: #the-merged-asset
[Asset ids]: #asset-ids
[The thresholds]: #the-thresholds
[Results]: #results
[Scope]: #scope
