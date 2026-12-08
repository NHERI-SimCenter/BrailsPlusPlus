# U.S. Census scrapers

The modules in this folder read data from the U.S. Census Bureau. The table names the
module that reads each kind of data. This page covers only the American Community
Survey (ACS) table scraper.

| Module | What it reads |
|---|---|
| `acs_table_scraper.py` | Tables of the ACS |
| `tiger_files.py` and `tiger_line_scraper.py` | The TIGER/Line files and the block groups in them |
| `census_tract_scraper.py` | Census tracts and block groups |
| `census_zcta_scraper.py` | ZIP Code Tabulation Areas |

## ACS table scraper

`ACSTableScraper` reads tables of the ACS from the Census Data API. This section
states what the scraper reads, where it finds the Census API key, what it does when a
request fails, what it returns, and its limits. The docstrings state the arguments,
the return values and the errors.

### Inputs

`get_table` reads one of the ACS five-year detailed tables, such as `B25024`, for
every block group or every tract of the counties it is given. The argument `vintage`
names the release by its last year and defaults to `DEFAULT_ACS_VINTAGE`, which is
2024. The 2024 release pools the surveys of 2020 to 2024. The argument `level` is
`LEVEL_BLOCK_GROUP` (`'block_group'`) or `LEVEL_TRACT` (`'tract'`). Both constants
are defined in `census_tract_scraper.py`, and
`CensusTractScraper.get_census_geographies` takes the same values in `levels`.

#### The Census API key

Every request carries a Census API key. The Census Bureau issues one free of charge
at <https://api.census.gov/data/key_signup.html>, and a key works only after it is
activated from the email the Bureau sends.

The scraper takes the key once, when it is created, from its `api_key` argument or
else from the first of these stores that holds one:

1. the environment variable `CENSUS_API_KEY`;
2. in Google Colab, the notebook secret `CENSUS_API_KEY`;
3. the file `~/.brails/census_api_key`.

To store the key in that file, run `save_census_api_key()` from
`brails/utils/census_api_key.py`. It asks for the key at a prompt that does not show
what is typed, and on POSIX systems it makes the file readable only by its owner.
`key_source` records where the key came from: the argument or one of the stores. The
messages about the key name that source. `check_key` sends one small request and
raises `RuntimeError` if the API refuses the key.

The key appears in no exception the scraper raises, in none of the frames such an
exception carries, and in no request line the HTTP library logs. Where the key would
otherwise appear, the text shows `'<redacted>'`, the constant `REDACTED` of
`brails.constants`. The `HTTPError` the scraper raises carries the status in its
message and no response, since the response's URL holds the key.

### Method

`get_table` sends one request per county. A request that fails with a connection
error, or with HTTP 429, 500, 502, 503 or 504 (`RETRIED_STATUSES`), is tried again up
to `retries` times, through `create_retrying_session`. The scraper raises the
following errors when a request fails, after the retries where they apply:

- A refused key: the API answers with an HTML page instead of a table. The scraper
  raises `RuntimeError`, whose message names where the key came from and reminds the
  user that a new key must be activated.
- An answer of HTTP 4xx or 5xx, after the retries for a retried status:
  `requests.exceptions.HTTPError`, whose message quotes the start of the API's
  answer. For HTTP 404 the message asks the user to check the vintage.
- A county the API holds no geography for (HTTP 204): `ValueError`.
- A connection that keeps failing, or an answer cut short:
  `requests.exceptions.ConnectionError`.
- Any other answer that is not the table asked for, such as one without the expected
  columns or with rows of another county, and an error that is not retried, such as
  too many redirects: `RuntimeError`.

### Results

`get_table` returns a data frame with one row per block group or tract and one column
of floats per estimate and per margin of error. The columns carry the Census Bureau's
variable names, such as `B25024_002E` and `B25024_002M`. The annotation columns,
whose names end in `EA` and `MA`, are dropped. The index, named `'GEOID'`
(`GEOID_INDEX`), holds the GEOIDs as strings of 12 digits for block groups and 11 for
tracts. Rows are in ascending order of GEOID, and columns in ascending order of name.
A null value is NaN in the result, and so is a value below `CODED_VALUE_LIMIT`, which
marks one of the Census Bureau's coded values, such as -666666666.

> [!NOTE]
> For example, suppose the API's answer for table `B25024` and the block groups of
> county `06075` lists block group `2` of tract `010100` before block group `1`. The
> result holds their rows in the order `060750101001`, `060750101002`. A margin of
> -666666666 under `B25024_002M` becomes NaN. Every column of the answer other than
> the estimates and margins is dropped: `B25024_002EA`, `B25024_002MA` and the other
> annotation columns, `GEO_ID`, `NAME`, and the geography columns `state`,
> `county`, `tract` and `block group`.

### Scope

- Only the five-year detailed tables are read, one whole table at a time. A single
  variable cannot be requested.
- The geographies are block groups and tracts, selected by county. From the 2022
  release on, the ACS publishes Connecticut by its planning regions (09110 to 09190),
  so the API holds no geography for the county codes 09001 to 09015 in those
  releases.
- Nothing is cached: each call sends its requests again.
