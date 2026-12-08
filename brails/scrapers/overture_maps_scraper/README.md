# Overture Maps scraper

`OvertureMapsFootprintScraper` reads the buildings of a region from Overture Maps and
returns them as an asset inventory. It derives from `OvertureMapsScraper`, which
finds the available releases and reads an Overture type from the S3 bucket or from
local files. The two classes live in `overture_maps_footprint_scraper.py` and
`overture_maps_scraper.py` beside this page. This page states what the scraper reads,
how it chooses a release and selects the rows of a region, what each asset holds,
and what `download` writes. The docstrings state the arguments, the return values,
and the errors. The class docstring and the docstrings of `get_footprints` and
`download` give usage examples.

## Inputs

`get_footprints` and `download` take the region as a `RegionBoundary`, and
`download` also takes the path of the file it writes. The options of the scraper are
keys of `input_dict`, all optional. The table names each option that this page
describes and the section that describes it:

| Option | What it gives the scraper | Section |
|---|---|---|
| `'overtureRelease'` | The release to read | [Releases], [Local files and their release] |
| `'local_path'` | GeoParquet files read in place of the bucket | [Local files and their release], [Releases], [The file download writes] |
| `'length'` | The length unit of the heights, whose square is the unit of `'min_area'` | [The features of an asset]; the docstring of `FootprintScraper` for `'min_area'` |

The docstring of `FootprintScraper` describes the options `'id_scheme'` and
`'min_area'`, which set how the assets are keyed and the smallest plan area kept.
The scraper checks both `'length'` and `'weight'`, a weight unit, when it is
constructed, and an unsupported unit raises `ValueError`. No feature that the
scraper writes uses `'weight'`.

### The Overture bucket

Overture publishes its data as releases in a public S3 bucket, which the scraper
reads anonymously. The folder `S3_BASE_PATH`, `overturemaps-us-west-2/release`, holds
one subfolder per release. Within a release, the rows of each Overture type lie in
the folder of its theme. `TYPE_THEME_MAP` gives the theme of each type and is one map
for every release. Buildings are the `building` type of the `buildings` theme, so the
scraper reads the folder `<release>/theme=buildings/type=building/` under
`S3_BASE_PATH`.

### Local files and their release

`'local_path'` names GeoParquet files of Overture `building` rows, read in place of
the bucket. The files can be written by `download` or come from elsewhere if they
meet the conditions below and those of [Scope] on building parts. Each must hold
Overture's `bbox` column, which the read filters on as it does in the bucket, and
the `id` and `geometry` columns. `get_footprints` also needs the columns `sources`
and `names`. A building that several of the files hold is read once.

The release comes from `'overtureRelease'` or from the files:

- Without `'overtureRelease'`, every file must record a release, as the files
  `download` writes do. A file that records none raises `ValueError`, even when
  another file records one.
- With `'overtureRelease'`, a file need not record a release.
- Every release given, by `'overtureRelease'` or by a file that records one, must be
  the same release, or the scraper raises `ValueError`.

The release is taken as given or recorded and is not compared with the rows.

> [!NOTE]
> For example, take a file that records the release `2025-10-22.0` and a file that
> records none. Given both files, a scraper without `'overtureRelease'` raises
> `ValueError` for the second file. With `'overtureRelease'` set to `2025-10-22.0`,
> the scraper reads both files as that release, and with `2025-11-19.0` it raises
> `ValueError`, since the first file records another release.

## Method

### Releases

A scraper reads one release, `overture_release`. Overture publishes the names of its
releases at `OVERTURE_RELEASES_URL` as a SpatioTemporal Asset Catalog (STAC), the
*published list*. The published list and the bucket need not agree, so a release is
checked against the bucket. `fetch_release_names` reads the release names from the
titles of the published list's child links and returns them latest first. The
release that the published list's `latest` key names comes first, where a child link
names it, and the others follow, sorted in reverse order.

Without `'local_path'`, `resolve_release` resolves the release. It reads
`'overtureRelease'` and the *bucket's listing*, the releases that
`fetch_available_releases` finds in the bucket. It also reads the published list
where no release is given and the bucket's listing fails or names no release. The
table gives what the scraper reads or raises in each case.
Section [Local files and their release] gives the release of a scraper with
`'local_path'`.

| `'overtureRelease'` | The bucket's listing | What the scraper reads or raises |
|---|---|---|
| Given | Names the given release | The given release |
| Given | Names releases, but not the given one | No release: `ValueError`, whose message names the releases of the listing |
| Not given | Names at least one release | The first release of the listing, after a printed notice that names it |
| Given | Fails, or names no release | The given release, unchecked, after a printed warning |
| Not given | Fails, or names no release | After a printed warning, the first release of the published list, which a second printed line names. `OSError` where the published list cannot be fetched, and `ValueError` where it names no release or is not JSON |

`fetch_available_releases` sorts the release names in reverse order, so date-named
releases come newest first. It keeps the first listing that succeeds, an empty one
included. Later calls in the same Python session return the kept listing without
listing the bucket again, unless they pass `refresh=True`.
`resolve_release` does not pass it, so later scrapers resolve their release from the
kept listing.

> [!NOTE]
> For example, where the bucket holds `2025-10-22.0` and `2025-11-19.0`, a scraper
> without `'overtureRelease'` reads `2025-11-19.0` and prints a notice. A scraper
> given `2025-10-22.0` reads that release, and one given `2025-09-24.0` raises
> `ValueError`. Where the bucket's listing fails, a scraper given `2025-09-24.0`
> reads it unchecked.

Where the bucket's listing names releases, the scraper raises for a release the
bucket does not hold and does not replace it with a newer one, because a named
release records which data an inventory was built from. Reading another release would
make that record false. A release the bucket no longer holds can still be read from a
local file, such as one `download` wrote while the bucket held it.

### The rows of a region

The region's boundary decides which rows are read, in two steps. The read keeps the
rows whose `bbox` column, the bounding box Overture stores with each row, overlaps
the bounding box of the boundary. Of those, the scraper keeps the rows whose geometry
intersects the boundary itself. A building that crosses the boundary is therefore
kept whole.

> [!NOTE]
> For example, for a triangular region, a building that lies inside the bounding box
> of the triangle but outside the triangle is read in the first step and left out in
> the second. A building that crosses an edge of the triangle is kept with its whole
> outline.

## Results

`get_footprints` adds the assets of the region to the scraper's inventory,
`self.inventory`, and returns that inventory. `download` writes the rows of the
region to a file, returns the number of rows written, and leaves `self.inventory`
unchanged.

### The features of an asset

Each building kept becomes an asset of `type` `'building'`, whose coordinates are its
geometry as BRAILS coordinate lists. Its features are the columns of its row, with
these changes:

- `id` is kept as `overture_id`, and `footprint_provider` is `'overture'`.
- `geometry` and `bbox` are not features, and `names` is dropped.
- `sources` becomes one string. The non-empty fields of each source are written as
  `key: value` pairs joined by a comma and a space, and the sources are joined by
  `SOURCES_SEPARATOR`. A row whose sources hold no non-empty field has no `sources`
  feature.
- The scraper converts `height`, `min_height`, and `roof_height`, which
  `DIMENSIONAL_ATTR` lists as meters, to its length unit (`'length'` in
  `input_dict`, feet by default) and rounds them to two decimals. A value that
  cannot be converted stays in meters, and the scraper prints a warning.
- A value that is `None` or NaN is left out.

> [!NOTE]
> For example, take a row with two sources: one with a `dataset` of `OpenStreetMap`,
> an empty `property` and no `record_id`, and one with a `property` of
> `/properties/height` and a `dataset` of `USGS Lidar`. Its `sources` feature is the
> string `dataset: OpenStreetMap; property: /properties/height, dataset: USGS Lidar`.
> A `height` of 10 m becomes 32.81 under the default unit, feet.

### The file download writes

`download` writes the rows that `get_footprints` reads for a region to a GeoParquet
file, before any feature is changed. The rows keep every column of the release with
its Arrow type, `names` and `bbox` included. Two string columns are added, `theme`
with the value `'buildings'` and `type` with the value `'building'`. The bucket holds
these columns as partition values. The file is compressed with zstd, in row groups of
100,000 rows.

The schema metadata keeps the metadata of the rows read and sets two entries, which
replace any entry of the same key in that metadata:

- `geo`, the GeoParquet 1.1.0 metadata. `geometry` is the primary column, encoded as
  WKB, with the geometry types present and, for a file that holds rows, their
  bounding box. The `bbox` column is declared as the covering of `geometry`. No
  coordinate reference system is stated, and GeoParquet reads its absence as
  OGC:CRS84, longitude and latitude.
- `brails`, the key `BRAILS_METADATA_KEY` names, a JSON object with
  `overture_release`, the release read, and `source`, the S3 path read or the list of
  the local file names read.

> [!NOTE]
> For example, a file written from the bucket's release `2025-10-22.0` holds under
> `brails` this object:
>
> ```json
> {
>   "overture_release": "2025-10-22.0",
>   "source": "s3://overturemaps-us-west-2/release/2025-10-22.0/theme=buildings/type=building/"
> }
> ```

A scraper given the file as `'local_path'` takes the release from the file and does
not contact the bucket. With the same options and region, its `get_footprints` gives
the same inventory as the scraper that wrote the file. A region inside the one
downloaded can be read from the file as well. A region that extends beyond it gives
only the buildings the file holds.

## Scope

The scraper reads Overture's `building` type and refuses `building_part` rows. For a
caller this means:

- Each asset is one `building` row.
- The height of an asset is that of its `building` row. The heights of
  `building_part` rows are not read.
- The scraper takes a `building_id` column as the mark of `building_part` rows. No
  asset carries it, and a local file holding it raises when the scraper is
  constructed.
- Rows of a local file whose `type` is not `'building'` raise when they are read.

Where several `building` rows outline one building, the scraper returns each row as
an asset. `StackedFootprintMerge` keeps one footprint of each set of copies and
merges a footprint nested in a larger one where its stacking condition holds. Its
README, [`brails/aggregators/stacked_footprints/README.md`], states the condition.

[Releases]: #releases
[Local files and their release]: #local-files-and-their-release
[The features of an asset]: #the-features-of-an-asset
[The file download writes]: #the-file-download-writes
[Scope]: #scope
[`brails/aggregators/stacked_footprints/README.md`]: ../../aggregators/stacked_footprints/README.md
