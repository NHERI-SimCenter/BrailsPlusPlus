# Stories from footprint height

`StoriesFromHeightInferer` converts a footprint height to a story count with the
meters per story of the height's source. The packaged scales are in
`height_scales.json` beside the inferer. The docstrings state what a caller passes
and receives. This page states what the inferer reads, how the packaged scales were
obtained, the rule that turns a height into a count, what the inferer's diagnoses
mean, and where the scales apply.

## Inputs

The inferer reads each footprint's height, its provider and, for an Overture
footprint, its `sources`. It reads the scales from a file in the form that [The scale
file] describes. The table names the section of this page that explains each argument
and feature:

| Argument or feature | What the page explains | Section |
|---|---|---|
| `height_key` | The height the count is taken from | [The story count] |
| `length_unit` | The unit of the heights the inferer reads, which may differ from the unit of the scales | [The story count], [Scope] |
| `footprint_provider` | Which entry of the scales applies | [The scale file], [The story count] |
| `sources` | The source of an Overture height, which selects its scale | [The source of a height] |
| `scales` | A caller's own scales in place of the packaged file | [The scale file], [Scope] |
| `stories_key` | Where the count is written | [Results] |

### The scale file

`height_scales.json` holds two keys. `length_unit` is the unit of its scales, meters
for the packaged file. `providers` gives an entry per footprint provider, with either
`scale` and `max_stories` or, for `overture` alone, `scale` and `max_stories` per
source of the height under `sources`. A `max_stories` of `null` sets no trusted
maximum. A caller's `scales`, a path or a mapping, takes the same form, with `None`
in a mapping where the file has `null`. The rule that applies a scale is in [The
story count].

> [!NOTE]
> For example, a caller with a scale of its own for footprints of the provider `osm`,
> whose heights are in feet under `buildingheight`, constructs the inferer as
> follows:
>
> ```python
> StoriesFromHeightInferer(
>     height_key='buildingheight',
>     length_unit='ft',
>     scales={'length_unit': 'm',
>             'providers': {'osm': {'scale': 3.5, 'max_stories': None}}},
> )
> ```
>
> A height of 23 ft then gives two stories. The value 3.5 m is the example's, not a
> calibration.

### The packaged scales

The packaged file holds the provider `overture`, with an entry for each of three
sources, and the provider entry `sbfo_1.1_roof_mean`. The table gives their values:

| Provider | Source of the height | `scale` | `max_stories` | Section |
|---|---|---|---|---|
| `overture` | `Microsoft ML Buildings` | 3.93 m | 2 | [The Overture scales] |
| `overture` | `OpenStreetMap` | 4.01 m | `null` | [The Overture scales] |
| `overture` | `USGS Lidar` | 4.25 m | `null` | [The Overture scales] |
| `sbfo_1.1_roof_mean` | One scale for all its heights | 3.65 m | 2 | [The SBFO scale] |

#### The Overture scales

The Overture scales were fitted on buildings of eight cities of the San Francisco Bay
Area: Alameda, Berkeley, Fremont, Hayward, Oakland, San Francisco, San Jose and
Sunnyvale. The footprints and heights are those of the Overture Maps buildings theme,
release `2026-10-21.0`. The reference story counts come from county and city assessor
parcel records, attached to the Overture footprints on each parcel.

The fit used only buildings on exactly one parcel that are the only main
(non-accessory) footprint on it, share the footprint with no other parcel, have
assessor records that give no conflicting story counts, and have 1 to 70 stories. Of
the 467,081 buildings selected, 419,862 have a height and a whole story count, and
the fit used those.

For each source of a height ([The source of a height]), pooled over the eight cities,
the scale is the value on a grid from 2.00 to 6.00 m in steps of 0.01 m that
maximizes exact agreement of the rule with the assessor count. The rule is the
equation of [The story count] without a trusted maximum. The fits used 131,116
buildings whose height comes from Microsoft ML Buildings, 260,410 from OpenStreetMap
and 28,336 from USGS Lidar.

> [!NOTE]
> Every figure of this note is scored on the buildings of the fit, the 419,862 or a
> subset of them. At the packaged scales, the count agrees exactly with the
> assessor's for 72.7% of the 131,116 buildings with a Microsoft height, 83.4% of the
> 260,410 with an OpenStreetMap height, 90.0% of the 28,336 with a USGS Lidar height,
> and 80.5% of all 419,862.
>
> Two fits are flat. USGS Lidar agreement stays between 89.6% and 90.0% for every
> scale from 4.01 to 4.33 m, and Microsoft agreement between 72.2% and 72.7% from
> 3.70 to 4.00 m.
>
> The OpenStreetMap scale sits at a step: 99.98% of the San Francisco OpenStreetMap
> heights are whole meters, and 36,725 of them are exactly 6 m, which gives one story
> at a scale of 4.01 m and two at 4.00 m. Of those 36,725 buildings, 31,754 have one
> story. On all 260,410 OpenStreetMap buildings, agreement is 72.1% at 4.00 m and
> 83.4% at 4.01 m.
>
> Without San Francisco, the OpenStreetMap fit is 3.73 m, at which the agreement on
> all 260,410 OpenStreetMap buildings is 73.3%. On the two parts of that set, the two
> scales rank in opposite order. On the 172,535 OpenStreetMap buildings outside San
> Francisco, agreement is 89.4% at 3.73 m and 87.3% at 4.01 m. On the 87,875 San
> Francisco buildings with an OpenStreetMap height, it is 41.8% at 3.73 m and 75.8%
> at 4.01 m, and at 3.73 m all 31,754 one-story buildings of 6 m count as two
> stories.

Microsoft heights are trusted up to two stories, and the Microsoft entry has a
`max_stories` of 2. The OpenStreetMap and USGS Lidar entries have no trusted maximum.
None of the three choices is calibrated yet against another maximum.

> [!NOTE]
> Of the 3,536 buildings with a Microsoft height and three or more assessor stories,
> 17.2% are predicted at three or more stories from that height. At the packaged
> scales and without a trusted maximum, the count agrees exactly with the assessor's
> on 6.4% of the buildings of three or more assessor stories with a Microsoft height,
> 50.5% of those with an OpenStreetMap height and 57.8% of those with a USGS Lidar
> height. Each rate is on that source's own buildings, which lie in different cities,
> so the three rates do not compare the sources.

#### The SBFO scale

The provider entry `sbfo_1.1_roof_mean` holds the scale of the mean roof height
`ROOF_MEAN` of the Statewide Building Footprints for Oregon (SBFO), version 1.1, a
lidar-based height. An asset takes this scale where its `footprint_provider` is
`sbfo_1.1_roof_mean`, although SBFO supplies the height and not the footprint. The
scale, 3.65 m per story, was fitted on 10,090 buildings of Clatsop County, Oregon,
whose story count comes from the county assessor's statistical class and from the
building records of the Oregon Department of Geology and Mineral Industries (DOGAMI).
The class and the DOGAMI records are not independent of each other, and the layer
does not state how its roof heights were derived.

> [!NOTE]
> Every figure of this note is scored on the 10,090 reference buildings, of which
> 6,814 have one story, 3,255 have two and 21 have three or more. The fit searched
> scales from 2.00 to 7.00 m in steps of 0.01 m. The balanced agreement, the mean of
> the shares counted correctly at one and at two stories, is best at 3.63 m (75.4
> percent). It stays within half a percentage point of that best from 3.56 to 3.77 m,
> the plateau of the scales that best separate one-story from two-story buildings.
> The packaged scale, 3.65 m, lies on that plateau. It counts 80.6 percent of the
> one-story and 70.0 percent of the two-story reference buildings correctly, 77.1
> percent of all.
>
> The weighted agreement is the agreement weighted by the reference groups of the
> 10,480 features of the Clatsop inventory that would take a count from this height.
> It is best at 3.69 m (65.7 percent), with a plateau from 3.58 to 3.83 m, on which
> 3.65 m lies too. The unweighted agreement over all the reference buildings is best
> at 3.99 m (78.4 percent), a scale that counts 58.9 percent of the two-story
> buildings correctly. On the same buildings, 4.25 m, the packaged scale of USGS
> Lidar heights, counts 91.6 percent of the one-story and 47.0 percent of the
> two-story buildings correctly.
>
> The scale is chosen on the balanced and the weighted agreement because the features
> of the Clatsop inventory that take their story count from this height are mostly
> houses whose assessor class suggests two stories more often than one, while the
> one-story houses that make up most of the reference buildings rarely take their
> count from the height.

Of the 206 reference buildings that 3.65 m counts at three stories, 11 have three and
55 have one, and of the 24 it counts at four or more, 3 are right. The entry
therefore gives no story count above two: a height of 9.125 m or more gives no story
count, and the caller takes the story count from other data.

## Method

### The source of a height

Where a provider's entry gives a scale per source of the height, as only the
`overture` entry may, the inferer reads the source from the footprint's `sources`.
The source is the dataset of the item of `sources` that names the height property,
`/properties/height`, and when no item does, the dataset of the first item without a
property, the source of the footprint itself. A footprint whose `sources` gives
neither has no height source and no count, and so does a footprint whose height item
has no dataset. `sources` may be the string the Overture footprint scraper writes or
a list of items, the form an Overture file holds. A list counts as one value per
possible world unless the inventory declares `sources` a vector feature. Where a
provider's entry gives one scale, `sources` is not read.

> [!NOTE]
> For example, a footprint whose `sources` has an item without a property from
> `OpenStreetMap` and an item for `/properties/height` from `Microsoft ML Buildings`
> takes the Microsoft scale. Without the height item, it takes the OpenStreetMap
> scale.

### The story count

For a height $`h`$ and the scale $`s`$ that applies to it, in one length unit, the
count $`n`$ is

```math
n = \max(1, \lfloor h / s + 0.5 \rfloor)
```

that is, the ratio rounded half up and at least one. The rounding is not calibrated
yet. The inferer reads the height under `height_key` in `length_unit` and converts
both the height and the scale to meters before the division. A scale whose entry sets
`max_stories` gives no count above that number. A height that is missing, a boolean,
not a number, not finite or not positive gives no count. A footprint whose provider
is missing or not a string gives no count, and neither does a provider or source that
the scales do not list. The docstring of `StoriesFromHeightInferer` states the same
rule.

> [!NOTE]
> For example, with heights in meters (`length_unit='m'`), a height of 6 m whose
> source is Microsoft ML Buildings gives two stories, since 6 / 3.93 is about 1.53. A
> height of 10 m from the same source gives none: 10 / 3.93 is about 2.54, which
> rounds to three, above the trusted maximum of two. An SBFO height gives one story
> below 5.475 m, two from 5.475 m to below 9.125 m, and none from 9.125 m. With
> heights in feet, the inferer's default unit, an Overture height of 20 ft from
> OpenStreetMap gives two stories, and one of 19 ft gives one.

> [!NOTE]
> A rule with a base height $`b`$,
> $`n = \max(1, \operatorname{round}((h - b) / s))`$, was fitted for exact agreement
> on the same 419,862 Bay Area buildings as the Overture scales. Its optimum is flat
> in $`b`$, and the overall agreement of each of the three sources moves by at most
> 0.1 point. The packaged rule has no base height.

## Results

`check` gives each asset a `diagnosis`, a `detail` and a `resolvable_by`. The
`detail` is empty for an asset with the diagnosis `'OK'` and otherwise says why the
asset fails, and `resolvable_by` is always empty. An asset whose height gives a count
has the diagnosis `'OK'`. The inferer tests the conditions in the order of the table,
and the first condition that holds sets the diagnosis:

| Condition | `diagnosis` | Section |
|---|---|---|
| The height has one value per possible world | `'unsupported'` | This table |
| The height is missing, a boolean, not a number, not finite or not positive | `'invalid'` | [The story count] |
| `footprint_provider` has one value per possible world | `'unsupported'` | This table |
| `footprint_provider` is missing or not a string | `'invalid'` | [The story count] |
| The scales have no entry for the provider | `'infeasible'` | [The story count] |
| For a provider with a scale per source: `sources` has one value per possible world | `'unsupported'` | [The source of a height] |
| For a provider with a scale per source: `sources` name no height source | `'invalid'` | [The source of a height] |
| For a provider with a scale per source: the scales have no entry for the source | `'infeasible'` | [The story count] |
| The count exceeds the trusted maximum of its scale | `'infeasible'` | [The story count] |

`draw` returns a frame with one row per asset and a single column of object dtype,
`stories_key`, which holds the count. `draw` refuses an inventory in which an asset
does not pass `check`. `infer` refuses such an inventory too, and otherwise returns a
copy of the inventory with each count written under `stories_key`,
`StoriesFromHeight` by default, replacing any value there. The inferer never reads
what an asset has under `stories_key`. Nothing is drawn at random. `stories_of` gives
the count of one asset's features in one world, or `None` wherever `check` would not
give `'OK'`, except that, for a provider with a scale per source, it reads a list
under `sources` as that world's items.

## Scope

The Overture scales are a Bay Area calibration, which the packaged default applies
unchanged to Overture buildings elsewhere. The SBFO scale is a Clatsop County
calibration, which the packaged default applies unchanged to SBFO heights elsewhere
in Oregon. A caller with a calibration of its own passes it as `scales`. Passing
`scales` replaces the packaged file, and footprints of two providers whose heights
differ in key or unit take two inferers.

The scales are keyed by `footprint_provider`, which every footprint scraper writes.
The Microsoft and OpenStreetMap footprint scrapers write `microsoft` and `osm` there,
and heights in feet under `buildingheight` by default. The packaged scales hold no
entry for those providers, so their footprints give no count until a caller passes
`scales` with entries under `microsoft` and `osm`, each with a `scale` and
`max_stories` of its own, and sets `height_key` and `length_unit` to match those
footprints.

The inferer takes one world at a time. The table of [Results] gives the conditions
under which it refuses an asset for that reason.

[The scale file]: #the-scale-file
[The Overture scales]: #the-overture-scales
[The SBFO scale]: #the-sbfo-scale
[The source of a height]: #the-source-of-a-height
[The story count]: #the-story-count
[Results]: #results
[Scope]: #scope
