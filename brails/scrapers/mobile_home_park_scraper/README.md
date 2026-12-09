# Mobile-home park scraper

`MobileHomeParkScraper` reads the mobile-home park points of the Homeland
Infrastructure Foundation-Level Data (HIFLD) that lie inside a region and returns
them as an asset inventory. It is defined in `mobile_home_park_scraper.py`, beside
this page. This page states where the points come from, which write of the archive
the scraper reads, what the scraper returns, and its limits. The docstrings state
the arguments, the return values and the errors.

## Inputs

HIFLD holds a layer of the mobile-home parks of the United States, one point per
park. SeerAI keeps an archive of HIFLD layers on Source Cooperative, and the scraper
reads the park layer from that archive anonymously over HTTPS, from the folder
`PARK_PREFIX` of the bucket `PARK_BUCKET_URL`. `get_assets` takes the region whose
parks it returns, with the region's boundary in `EPSG:4326`.

## Method

The archive holds the layer as one Parquet file of points in longitude and latitude,
written in parts. Each complete write leaves a marker named `_committed_<id>` in the
folder, and the marker lists the parts that the write added. The folder of a finished
file holds a `_SUCCESS` marker. The scraper requests the folder's listing, takes the
newest `_committed_` marker by its time of modification and reads the parts that
marker lists. The scraper's attributes `marker` and `written` record that marker's
name and its time of modification, so that a result can be traced to the write it
came from.

> [!NOTE]
> For example, suppose the folder holds `_SUCCESS` and two markers: an older one that
> lists the parts `part-0` and `part-1`, and a newer one that lists `part-2`. The
> scraper reads `part-2` alone, and `marker` names the newer marker. The result is
> the whole layer only if the newer write rewrote the whole file. [Scope] states
> that assumption. Had that write only added `part-2`, the parks of `part-0` and
> `part-1` would be missing from the result.

When the listing is truncated, or shows no complete write, the scraper raises
`RuntimeError`. Its message asks the user to try again later, since the archive may
be in the middle of a write. A listing shows no complete write when it holds no
`_SUCCESS` marker or no `_committed_` marker, or when its newest `_committed_` marker
lists no part.

The scraper reads the points of a part as longitude and latitude when the part states
no CRS, or states `EPSG:4326` (`GEOGRAPHIC_CRS`) or `OGC:CRS84`. For a part that
states any other CRS, the scraper raises `ValueError`.

## Results

`get_assets` returns one point asset per park strictly inside the region. A point on
the boundary counts as outside. Each asset is keyed by the park's `MHPID`
(`PARK_ID_COLUMN`) as an integer and carries the HIFLD columns as features, under
their HIFLD names. If a park inside the region has an `MHPID` that is not a whole
number, or that another park inside the region shares, the scraper raises
`ValueError`.

The scraper reads only the region it is given. When `HazusEQInventoryCompiler` is
not given the park points, the compiler reads the points within `mh_park_radius_m`
of the footprints' bounding box. `mh_park_radius_m` is an option of the
[unit budget], and the compiler takes the value from its budget options.

## Scope

- Every call downloads the whole layer for the United States and filters it in
  memory. Nothing is written to disk, and the layer is not kept between calls.
- Only the parts that the newest marker lists are read, so the read assumes that the
  last write rewrote the whole file.
- The points are as current as the archive's copy of HIFLD, which the scraper does
  not check against any other source.

## References

The use of mobile-home parks to find mobile homes was inspired by Lochhead,
Zsarnóczay and Deierlein (2026), who found that the National Structure Inventory and
Hazus 6.1 undercount the mobile homes of three census blocks of Hayward, California,
and assigned footprints to mobile homes with outlines of the HIFLD parks that they
drew by hand. The scraper reads the points of the parks and draws no outline.

M. Lochhead, Á. Zsarnóczay and G. G. Deierlein, "Exposure matters: A synthesis
framework for high-resolution building inventory development", *International Journal
of Disaster Risk Reduction* 139 (2026) 106148,
[https://doi.org/10.1016/j.ijdrr.2026.106148].

[Scope]: #scope
[unit budget]: ../../inferers/acs_unit_budget/README.md
[https://doi.org/10.1016/j.ijdrr.2026.106148]: https://doi.org/10.1016/j.ijdrr.2026.106148
