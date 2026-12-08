Points to polygons
==================

The classes in this folder place point assets, such as address points or NSI records,
on polygon assets, such as building footprints, and give each polygon the values of
its points. ``BasicPointsToPolygonsAllocator`` pairs each polygon with at most one
point and copies that point's features onto it. ``NSIFootprintJoin`` places each NSI
record on at most one footprint, and a footprint can hold several records. The join
derives each footprint's occupancy class and unit count from its records, and it
links every record to a footprint or returns it as unlinked. The docstrings state
what each class takes and returns, and this page states how each one decides.

The basic allocator
-------------------

``BasicPointsToPolygonsAllocator`` takes a polygon inventory and a point inventory,
and its ``allocate`` writes the features of each matched point onto its polygon, in
place. A polygon receives at most one point, and a point goes to at most one polygon.
An asset is left out, with a printed warning, where its geometry is neither a polygon
nor a multipolygon in the polygon inventory, or neither a point nor a multipoint in
the point inventory.

The match runs in two passes. In the first, a polygon takes a point that lies inside
it, its boundary excluded. A point inside several polygons goes to the smallest, and
a polygon holding several points takes the one nearest its centroid. The polygon and
point ids break the remaining ties. So a footprint drawn around three attached
houses, with one address point each, receives only the most central point. The second
pass runs only where ``buffer_dist`` is above zero. Each polygon left without a point
is grown by ``buffer_dist`` meters, and the unused points that lie inside a grown
polygon are paired with it in order of their distance to the polygon's own outline,
shortest first. A polygon that took a point in the first pass takes none in the
second, so a larger ``buffer_dist`` can place a point passed over in the first pass
only on a neighboring polygon that has no point of its own.

With ``use_convex_hull`` true, both passes use each polygon's convex hull in place of
its outline. Areas and distances are measured in a UTM zone estimated from the
polygons. A matched point's features, except its ``id``, are written to its polygon,
and a feature the polygon already holds is replaced only where ``overwrite`` is true.
A point without a polygon is not carried into the polygon inventory.

The NSI footprint join
----------------------

``NSIFootprintJoin.join`` places NSI records on building footprints and gives each
footprint that receives a record the values of its records: an occupancy class, a
unit count, a story count, a building type, a gross area, a replacement cost and
NSI's other fields. Every record is either linked to a footprint or returned as
unlinked with a reason, so none is dropped silently. The join reads only the
footprints' geometry and, where the caller gives them, ``local_occupancy`` and the
inputs of a capacity (section "The capacity and the cut"). It refuses records held
per possible world, so its result is the same in every possible world. It reads the
records under the SimCenter names, as ``to_simcenter`` of
``brails/scrapers/nsi_parser/nsi_conventions.py`` gives them. The join runs in the
steps below.

The occupancy class of a record
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A record's occupancy class is its ``OccupancyClass`` up to any hyphen, blanks
stripped and in upper case, and a bare ``RES3`` is read as ``RES3A``. A housing
record, one of ``RES1``, ``RES2`` and ``RES3A`` to ``RES3F``, has the unit count its
``NumberOfUnits`` states. Where ``NumberOfUnits`` is missing or not above zero, its
unit count is the midpoint of its occupancy class's unit range (``UNIT_MIDPOINTS`` in
``brails/utils/unit_count_rules.py``): one unit for ``RES1`` and ``RES2``, and 3.5
for ``RES3B``. A ``RES1`` record, or a record of ``RES3A`` to ``RES3F``, then takes
the count band of its units (``point_class``), the occupancy class whose Hazus unit
range holds that count: ``RES1`` for one unit, ``RES3A`` for 2, ``RES3B`` for 3 and
4, ``RES3C`` for 5 to 9, ``RES3D`` for 10 to 19, ``RES3E`` for 20 to 49 and ``RES3F``
for 50 or more. So a ``RES1`` record of 3 units becomes ``RES3B``, and a ``RES3A``
record of one unit, ``RES1``. A ``RES2`` record, a mobile home, stays ``RES2``.

Each occupancy class has a tier (``occupancy_tier``): housing for ``RES1``, ``RES2``
and ``RES3A`` to ``RES3F``, and for a bare ``RES3`` where a caller gives one (section
"Footprints of known use"), lodging for ``RES4`` to ``RES6`` (lodging and group
quarters), and nonresidential for every other occupancy class.

The records inside a footprint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A record that lies inside a footprint or on its boundary belongs to that footprint,
whatever the record's occupancy class. A record inside several footprints goes to the
smallest. Ties go to the footprint whose centroid is nearest, and then to the one
with the lowest asset id.

The governing record and the occupancy class of a footprint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One of the records a footprint holds is its governing record, and the footprint takes
that record's story count, building type, year and other fields. Records rank by
tier, housing before lodging before nonresidential. Among housing records, a ``RES2``
record ranks last. Among records of equal rank, the one that states the largest
``GrossArea`` governs, a record that states none ranks last, and the lowest ``fd_id``
breaks the remaining ties. So where a footprint holds a ``RES1`` record of 500 sq ft
and a ``RES2`` record of 2,000 sq ft, the ``RES1`` record governs, and the footprint
takes its story count and building type.

The footprint's unit count is the sum of its housing records' unit counts. Where the
governing record is a ``RES1`` record or a record of ``RES3A`` to ``RES3F``, the
footprint's occupancy class is the count band of that sum. Where the governing record
is a ``RES2`` record, the footprint takes the count band of the sum where its unit
count is above one, and otherwise the occupancy class ``RES2``. Either way, its
building type is the governing record's, ``MH`` for NSI's code ``H`` of manufactured
housing. A footprint without a housing record takes the occupancy class of its
governing record. For example, within one footprint:

- Three ``RES3A`` records of 2 units each give ``RES3C`` with 6 units.
- A ``RES2`` record beside a ``RES1`` record gives ``RES3A`` with 2 units.
- Two ``RES2`` records of one unit each give ``RES3A`` with 2 units.
- One ``RES2`` record of one unit gives ``RES2``.
- A ``COM1`` record beside a ``RES1`` record of one unit gives ``RES1``.

NSI's occupancy class of the governing record is kept as ``NSIOccupancyClass``.

The walk
~~~~~~~~

The records that lie outside every footprint then walk, one at a time. Their order is
that of a uniform random number drawn for each record from its ``fd_id`` and the
join's ``seed`` (``walk_uniforms``), so it does not depend on the order of the
inventory. Each record tries the footprints within ``cap_m`` meters, nearest first,
and joins the first that accepts it. Distances are measured to a footprint's edge, in
``projected_crs`` or, where none is given, in a UTM zone estimated from the
footprints. A record that every footprint within the cap refuses is left unlinked
with the reason ``refused``, and a record with no footprint within the cap, with the
reason ``no_footprint_within_cap``. A record's *own occupancy class* is the count
band of its units for a ``RES1`` record or a record of ``RES3A`` to ``RES3F``, and
otherwise its occupancy class. With ``min_unit_area_sqft`` set, a walking record
whose own occupancy class is ``RES3A`` to ``RES3F`` also needs room for its units
(section "The capacity and the cut").

A footprint that holds no record accepts any walking record. A footprint that holds
records refuses a walking record whose own occupancy class is ``RES1`` or ``RES2``, a
single-family house or a mobile home. While the footprint's own occupancy class is
``RES1`` or ``RES2``, it refuses every walking record. So a footprint holding one
``RES1`` record accepts no walking record. A footprint holding a ``RES3A`` record, or
two ``RES2`` records, accepts a walking ``RES3B`` record and a walking ``COM1``
record, but not a walking ``RES1`` record. A footprint holding only a ``COM1`` record
accepts a walking ``RES3A`` record but not a walking ``RES1`` record. Each time a
walking record joins a footprint, the footprint's governing record, unit count and
occupancy class are updated, and the next walking record meets them as they now
stand.

The capacity and the cut
~~~~~~~~~~~~~~~~~~~~~~~~

With ``min_unit_area_sqft`` set, the join computes each footprint's capacity, the
housing units its gross area holds: the gross area divided by ``min_unit_area_sqft``
and rounded down (``unit_capacity`` in ``brails/utils/unit_count_rules.py``). The
gross area is the plan area that ``plan_areas`` gives the footprint times its story
count, the one ``stories`` gives it or, without one, the governing record's
``NumberOfStories``. Where ``floors`` gives a building's rows, one per floor count of
its stacked parts, the gross area counts each floor once over the parts that reach
it (``gross_area``). A footprint without a plan area or a story count has no
capacity. The join refuses a value of ``stories`` that is not a whole number of one
or more, and any record whose ``NumberOfStories`` is neither missing nor such a
number, whether or not the record sets a capacity. It also refuses a footprint's rows
in ``floors`` that are not pairs of numbers, whose floor counts are not whole numbers
of one or more in ascending order, or whose plan areas are not above zero.

A footprint's room is its capacity less the units it holds: the count that
``local_units`` gives it, in place of the units of the records inside it, or else the
units of its housing records. A masked record holds none (section "Footprints of
known use"). The records inside footprints are counted before any record walks. A
walking record whose own occupancy class is ``RES3A`` to ``RES3F`` joins only a
footprint that accepts it by the rules of the walk and whose room holds all its
units, and the footprint's units then grow by them. Where ``stories`` gives the
footprint none, the room is read on the story count of the governing record that the
footprint would have with the record joined, which may be the record itself. Where a
footprint lacks room, the record tries the next within the cap, and where none that
accepts it has room, it is left unlinked with the reason ``no_room_within_cap``. A
record's own occupancy class, not NSI's ``OccupancyClass``, decides the test: a
record whose ``OccupancyClass`` in NSI is ``RES1`` and whose ``NumberOfUnits`` is 3
is tested, since its own occupancy class is ``RES3B``, and a ``RES2`` record is not,
whatever its units. A footprint without a capacity takes walking records by the rules
of the walk alone. For example, at 300 sq ft per unit, a footprint of 1,200 sq ft in
plan at 2 stories that holds a ``RES3B`` record of 4 units inside has room for 4, so
a walking ``RES3C`` record of 6 units passes it for the next footprint. On a
footprint that ``local_units`` names, the join writes the units of its records as on
any other and cuts none. The cut below reads the capacity on the governing record
that a footprint holds at the end of the walk.

Where a footprint's housing units exceed its capacity, the units above it are cut,
never below one unit, and the occupancy class becomes the count band of the units
that remain (``fit_to_capacity``), so a building cut to one unit becomes ``RES1``.
The records inside the footprint stay linked to it. For example, at 300 sq ft per
unit a footprint of 1,000 sq ft at 2 stories holds 6 units, and two ``RES3B``
records of 4 units inside it give ``RES3C`` with 6 units in place of 8. At one story
it holds 3, and they give ``RES3B`` with 3 units. The unit count status is then
``cut_to_capacity``, and the result's ``cut`` lists the occupancy class and unit
count before the cut beside those after it. On a footprint of a known housing
occupancy class or of ``HOUSING`` (section "Footprints of known use"), the cut unit
count is written only where every admitted housing record states its units and the
cut count lies in the unit range, and otherwise the status is
``outside_local_class``. The occupancy class that follows the cut is written either
way on a footprint of ``HOUSING`` or of no known use, and on one of a known occupancy
class never. A footprint of one unit, such as a lone mobile home, is never cut, nor
is a footprint known as ``RES2`` or one named in ``local_units``.

Footprints of known use
~~~~~~~~~~~~~~~~~~~~~~~

``join`` takes ``local_occupancy``, a mapping from footprint id to the occupancy
class of a footprint whose use the caller knows or, where the occupancy class is not
known, to the occupancy group ``HOUSING`` or ``NONRESIDENTIAL``. The value gives the
footprint a tier: housing for a housing occupancy class or ``HOUSING``, lodging for
``RES4`` to ``RES6``, and nonresidential for any other occupancy class,
``NONRESIDENTIAL`` or any other text. Tiers and occupancy groups serve different
ends. A tier ranks the NSI records of one footprint and decides which of them give
values to a footprint of known use. An occupancy group (``OCCUPANCY_GROUPS`` in
``brails/utils/unit_count_rules.py``) states the use of a building whose occupancy
class is not known.

A footprint the mapping names *admits* the records of its own tier, and only they
give it values. A record of another tier inside it is *masked*. It stays linked to
the footprint, is listed in the footprint's ``NSIRecords`` and in the result's
``masked``, and is never moved to another footprint. It gives the footprint no
occupancy class, unit count, story count, building type, year, gross area or
replacement cost. So a ``COM1`` record inside a footprint known as ``RES3B`` adds
nothing to its gross area or replacement cost, and the units of a ``RES1`` record
inside a footprint known as ``COM1`` reach no footprint. Only a footprint whose
records are all masked takes two fields from a masked record, as the section "What
the join returns" states. A walking record of another tier is refused and walks on. A
footprint whose records are all masked accepts walking records as an empty one does.
Where the value is a housing occupancy class, that value alone decides whether the
footprint, once it holds an admitted record, accepts more: one known as ``RES1`` or
``RES2`` accepts no walking record, and one known as any other housing occupancy
class accepts every walking record of its tier, a ``RES1`` record included. A
footprint known as ``HOUSING`` accepts walking records by the rules of the walk.

On a footprint the mapping names, the join writes an occupancy class only where the
value is ``HOUSING`` or ``NONRESIDENTIAL``. Where it is an occupancy class, the
caller's occupancy class stands, and NSI's occupancy class goes to
``NSIOccupancyClass`` only. Where the value is a housing occupancy class or
``HOUSING``, the join writes the unit count only where every admitted housing record
states its units and their sum lies in the unit range of the value (``unit_range``).
So two ``RES1`` records of one unit each give a footprint known as ``RES3A`` 2 units,
and a footprint known as ``RES1`` no unit count, with the status
``outside_local_class`` in its ``NumberOfUnitsStatus`` (section "What the join
returns"). A footprint the mapping does not name is joined by the earlier steps
alone.

What the join returns
~~~~~~~~~~~~~~~~~~~~~

``join`` returns an ``NSIJoinResult``. Its ``observed`` inventory holds, for each
footprint that received a record, the values as NSI states them: the governing
record's fields, without its position, ``NumberOfUnits`` and ``fd_id``;
``OccupancyClass`` where the footprint takes the governing record's occupancy class;
``NumberOfUnits`` where every housing record states its units and the join did not
cut them; and ``GrossArea`` and ``ReplacementCost`` where one record states them. Its
``derived`` inventory holds the values the join computes: an occupancy class set by
the count band, a unit count that gives a record without a positive
``NumberOfUnits`` the midpoint of its unit range, a unit count cut to the capacity,
and the sums of ``GrossArea`` and ``ReplacementCost`` where several records state
them.

Every footprint in ``observed`` also holds four fields. ``NSIGoverningRecord`` is the
``fd_id`` of its governing record. ``NSIRecords`` lists the ``fd_id`` of every record
linked to it, joined by semicolons. ``NSIReach`` is ``inside`` where a record that
gives the footprint values lies inside it, and ``walk`` otherwise.
``NumberOfUnitsStatus`` is ``counted``, ``midpoint_filled``, ``cut_to_capacity``,
``none`` where no admitted record is a housing record, or ``outside_local_class``. A
footprint whose records are all masked holds these four and ``NSIOccupancyClass``
only, and takes ``NSIOccupancyClass`` and ``NSIGoverningRecord`` from a masked
record. Its ``NSIReach`` is ``inside``.

``links`` lists each linked record with its footprint, its branch (``inside``,
``walk_to_empty``, or ``walk_to_shared`` where the footprint already held a record),
its distance and its place in the walk. ``unlinked`` lists every other record with
its unit count and its reason, ``masked`` the masked records, and ``cut`` the
footprints whose units the join cut. ``branch_counts`` counts the records by branch
and by walk group: ``single`` for a record whose own occupancy class is ``RES1`` or
``RES2``, ``multi_family`` for ``RES3A`` to ``RES3F``, and ``non_residential`` for
any other occupancy class. Its rows are the three branches, then the unlinked records
by reason (``unlinked_no_footprint_within_cap``, ``unlinked_refused`` and
``unlinked_no_room_within_cap``), and last the records outside every footprint that
share their coordinate with another record.
