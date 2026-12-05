ACS unit budget
===============

``ACSUnitBudget`` gives footprints of unknown use the housing units that the census
counts in their block group. A caller passes two sets of footprints: the *reached*
footprints, whose observed records give an occupancy class and a unit count, and the
*targets*, which have neither. In each block group the budget subtracts the units of
the reached footprints from the census counts and places the units left on the
targets. It makes some targets mobile homes and others *dwellings*, buildings of one
or more housing units to which it gives a one-unit or multi-family occupancy class
and a unit count. Of the targets left, it drops the small ones and passes the others
on as nonresidential buildings. A caller can also pass *claims*, reached footprints
known to hold housing whose unit count the budget sets, and name targets to rank
first or to keep nonresidential. The docstrings state what a caller passes and
receives.

Using the budget
----------------

Build the budget once from the census table and the mobile-home park points.
``allocate`` then places the units of every block group its footprints lie in:

.. code-block:: python

   from brails.inferers import ACSUnitBudget, UnitClaim

   budget = ACSUnitBudget(b25024, mh_park_points, imputer=imputer, seed=7)
   result = budget.allocate(
       targets,
       reached,
       n_worlds=10,
       relabel_sources={'h9': 'assessor'},
       claims={'b17': UnitClaim(('RES3C',), least=6)},
       priority=['b42', 'b43'],
       nonresidential=['b88'],
   )

``b25024`` is the census table B25024 at block group, ``mh_park_points`` the
locations of mobile-home parks, and ``imputer`` an ``ObservedDonorImputer`` that
gives each target the probability that it holds housing (step 1). ``targets`` and
``reached`` are ``AssetInventory`` objects whose footprints give their block group in
``BLOCKGROUP_GEOID``. The other arguments are optional. ``n_worlds`` is the number of
*possible worlds*, equally likely allocations, that the call returns (section
"Possible worlds"). ``relabel_sources`` names the reached ``RELABEL_CLASS``
(``RES1``) footprints that the budget may make mobile homes, each with the label of
the source whose record gives the footprint its occupancy class, such as an
assessor's roll (step 2). The sections "Claims" and "Targets a caller names" explain
``claims``, ``priority`` and ``nonresidential``, and the sections "Possible worlds"
and "Scope" explain ``world`` and ``gross_areas``.

In each world, ``result.imputed`` gives the occupancy classes and unit counts the
budget sets on dwellings, mobile homes and claims. ``result.dropped`` and
``result.nonresidential`` list the targets dropped and passed on. ``result.log``,
``result.diagnostic`` and ``result.gaps`` record what the budget did and what it
could not place.

The census counts cover the whole block group, but the budget sees only the
footprints passed to it. A caller therefore passes every footprint of a block group,
since a study area that cuts a block group places all of that block group's units in
the part inside.

The census table and the occupancy classes
------------------------------------------

The counts come from the American Community Survey table B25024, Units in Structure,
published by the U.S. Census Bureau as 5-year estimates down to the block group. Its
universe is housing units, occupied and vacant. Line 001 is the total, and lines 002
to 011 split it by the number of units in the building: one unit detached (002) and
attached (003), 2 units (004), 3 or 4 (005), 5 to 9 (006), 10 to 19 (007), 20 to 49
(008), 50 or more (009), mobile homes (010), and boats, RVs and vans (011).
``B25024_BINS`` in ``acs_unit_budget.py`` sums lines 002 and 003 into the one-unit
bin and takes lines 004 to 009 one bin each, the *size bins*. ``MOBILE_HOME_BIN`` is
line 010. Lines 001 and 011 are not read.

``BIN_CLASSES`` gives each size bin a Hazus occupancy class: RES1 for one unit and
RES3A to RES3F for 2, 3 or 4, 5 to 9, 10 to 19, 20 to 49 and 50 or more units. A
mobile home becomes ``MOBILE_HOME_CLASS``, RES2. The match is exact because the size
bins coincide with the unit ranges of the Hazus multi-family occupancy classes, which
``COUNT_BANDS`` gives from the Hazus Inventory Technical Manual. The budget uses
Hazus because the footprints' observed records and the inferers that read the
budget's output use it. ``UNIT_MIDPOINTS`` gives the number of units the budget
assumes for a building of each occupancy class when it counts the buildings a bin
needs. It is the middle of the occupancy class's range, or a fixed 100 units for the
open 50-or-more occupancy class, a value the manual does not give and that was not
tuned. ``WHOLE_UNIT_MIDPOINTS`` rounds these to whole units. ``UNIT_COUNT_CLASSES``
lists the occupancy classes that carry a unit count: RES1, RES2 and RES3A to RES3F.
These tables are in ``brails/utils/unit_count_rules.py``.

The occupancy classes are a choice, and the same procedure serves another taxonomy,
such as one used outside the United States. To use one, the code gives its values to
``BIN_CLASSES``, ``MOBILE_HOME_CLASS`` and ``RELABEL_CLASS`` and to the tables
``UNIT_COUNT_CLASSES``, ``COUNT_BANDS`` and ``UNIT_MIDPOINTS``. The reached
footprints must use that taxonomy too, and the imputer must read the occupancy
classes in ``UNIT_COUNT_CLASSES`` as residential. The NSI footprint join reads the
same three tables, so replacing them changes the join too. A census table of another
country replaces ``B25024_BINS`` and ``MOBILE_HOME_BIN`` the same way. Either change
is made in the code, not through an argument.

The margins of error never affect the allocation. They set only the bounds within
which the diagnostic of step 6 finds the units placed in agreement with the census
count. The margin of the one-unit bin, which sums two lines, and of the total of the
size bins is the square root of the summed squared margins, the approximation the
Census Bureau gives in Understanding and Using American Community Survey Data: What
All Data Users Need to Know (2020), chapter 8, formula (1). A negative or missing
margin, which the Census API uses to code special cases, reads as zero.

How the budget works
--------------------

The budget works in six steps, the last five one block group at a time:

1. It measures each footprint's gross area and *capacity*, the number of housing
   units that area can hold. It computes the targets' residential probabilities and
   groups the footprints by block group.
2. Near mobile-home park points, it makes mobile homes of targets and of reached
   footprints named in ``relabel_sources``, as many as the census counts less the
   mobile homes already known.
3. It subtracts the units of the reached footprints from the census count of each
   size bin. What is left is the bin's *residual*.
4. It decides how many buildings each bin needs, assigns each bin its claims, and
   reserves as dwellings the targets most likely to hold housing.
5. In each possible world, it gives each bin's units to its claims and dwellings.
6. It drops the small targets that became neither a mobile home nor a dwelling,
   passes the others on as nonresidential, and compares the units placed with the
   census counts.

Steps 2 to 6 run in each block group that has census counts. The section "Block
groups without census counts" states what becomes of the others.

Step 1: measuring the footprints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A footprint's gross area is its ``GrossArea`` in square feet where that is positive,
otherwise its plan area times its story count, ``NumberOfStories``, where that is
positive, and otherwise its plan area alone. Where the caller gives a footprint's
gross area in ``gross_areas``, the budget takes that area instead. A footprint's
capacity is its gross area divided by ``min_unit_area_sqft``, rounded down. The
budget also measures the great-circle distance in meters from the footprint's
centroid to the nearest mobile-home park point.

For example, a footprint of 2,000 sq ft of plan area with a story count of 3 and no
``GrossArea`` has a gross area of 6,000 sq ft and, at the default 300 sq ft per unit,
a capacity of 20 units.

The imputer then gives targets a *residential probability*, the probability that a
target holds housing, from the reached footprints near it, its *donors*. A target
gets one where it has area, is not named in ``nonresidential`` and lies in a block
group with census counts. Under the constructor option ``drop_without_acs``, a small
target (step 6) in a block group without census counts gets one as well. A claim
whose footprint has an occupancy class outside ``UNIT_COUNT_CLASSES``, such as
``RES3`` with no subclass, is not a donor, since that occupancy class would count it
as holding no housing.

A reached footprint's units are its ``NumberOfUnits`` where that is positive, and
otherwise the midpoint of its ``OccupancyClass`` in ``UNIT_MIDPOINTS``, as
``unit_contribution`` of ``brails/utils/unit_count_rules.py`` counts them. An
occupancy class outside ``UNIT_COUNT_CLASSES`` counts no units.

Step 2: placing the mobile homes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The number of mobile homes to place is the census count of mobile homes less the
units of the reached ``MOBILE_HOME_CLASS`` footprints and claims, rounded down, or
zero where that is negative. A footprint may become a mobile home only where it lies
within ``mh_park_radius_m`` of a mobile-home park point and its plan area is at least
``mh_min_area_sqft`` and at most ``mh_max_area_sqft``. Two kinds of footprint
qualify: the targets with a capacity of at least one unit that are not named in
``nonresidential``, and the reached ``RES1`` footprints that the caller names in
``relabel_sources`` and that are not claims. The budget takes them nearest first, and
at equal distances in ascending order of id, compared as strings. A target it takes
becomes a ``MOBILE_HOME_CLASS`` footprint of one unit, ``MOBILE_HOME_UNITS``.

A reached footprint it takes is *relabeled*. It becomes ``MOBILE_HOME_CLASS`` and
keeps the unit count of its source, so its capacity is not checked. Its ``RES1`` is
*withheld* from that source: a row of ``result.withheld`` names the footprint and the
source, and the caller removes the occupancy class there with ``apply_to_sources`` of
``brails/utils/source_updates.py``. Where too few footprints qualify, the shortfall
is recorded under ``GAP_MOBILE_HOME_SHORTFALL``. The mobile homes take no part in the
steps that follow.

For example, in a block group where the census counts 12 mobile homes and the reached
``RES2`` footprints hold 4 units, the budget makes 8 more mobile homes from the
footprints nearest a park point. A footprint of 5,000 sq ft of plan area beside a
park point is too large to be one.

Step 3: computing each bin's residual
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each size bin's residual is its census count less the units of the reached footprints
of the bin's occupancy class in ``BIN_CLASSES``, floored at zero. Its *whole
residual* is the residual rounded down. A claim counts no units here, since the
budget sets its units.

For example, where the census counts 40 units in the 5-to-9 bin and the reached
``RES3C`` footprints hold 12, the bin's residual is 28 units.

The block group's *deficit* is the sum of the size bins' census counts less the sum
of their reached units, floored at zero. Flooring at zero loses the excess of a bin
whose reached units exceed its census count, so the residuals can sum to more than
the deficit. Where they do, the bins share the deficit, rounded down, in proportion
to their whole residuals, and where the whole residuals sum to less than that, each
bin keeps its whole residual. Each bin's share replaces its residual, so no bin
gains. The shares are rounded by *largest remainders*: each bin takes the whole part
of its share, and the units left go to the bins with the largest fractions, a tie
going to the bin of fewer units per building. Under the constructor option
``per_bin``, the residuals stand.

For example, where the census counts 10 units in the one-unit bin and 10 in the
2-unit bin, and the reached ``RES1`` footprints hold 14 units, the residuals are 0
and 10 units. The deficit is only 6 units, so the 2-unit bin's residual becomes 6.
Under ``per_bin`` it stays 10.

Step 4: reserving the dwellings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The *candidates* are the targets with area and a capacity of at least one unit, other
than mobile homes and the targets named in ``nonresidential``. The targets named in
``priority`` rank ahead of all others. Within each of these two groups, the
candidates are ranked by residential probability, highest first and unknown last,
then by plan area, largest first, then by id as a string.

A bin's *need*, in buildings, is its residual divided by the midpoint of its
occupancy class in ``UNIT_MIDPOINTS``, not rounded. The budget rounds the sum of the
needs half up and caps it at the number of candidates plus the number of claims other
than ``MOBILE_HOME_CLASS`` claims. It shares the result among the bins in proportion
to their needs, by largest remainders as in step 3, into each bin's *share of
buildings*. Buildings beyond the cap are recorded under ``GAP_CANDIDATE_SHORTFALL``.

The bins then take their turns, from the bin of the most units per building, 50 or
more, down to the one-unit bin. A bin's least and greatest unit counts are those of
its occupancy class. The least is at least one, and the open 50-or-more occupancy
class has no greatest. A bin is first assigned its claims, as the section "Claims"
states. It then reserves dwellings, one for each building it places on a target.
Their number is the smallest of three: its share of buildings less its claims; its
whole residual, less its claims' least unit counts, divided by its least unit count
and rounded down; and the number of candidates left whose capacity is at least its
least unit count. Buildings the residual cannot fill are recorded under
``GAP_BUILDINGS_WITHOUT_UNITS``, and buildings for which no candidate left is large
enough under ``GAP_CANDIDATE_SHORTFALL``. A bin left with a positive whole residual
and neither a claim nor a dwelling is recorded under ``GAP_BIN_WITHOUT_BUILDING``
with that residual.

A bin's *even share* is its whole residual, less its claims' least unit counts,
divided by the number of its dwellings, rounded up and capped at its greatest unit
count, or at its whole residual in the 50-or-more bin. The bin reserves, in rank
order, the candidates left whose capacity is at least the even share. Where too few
are that large, it next reserves those whose capacity is at least its least unit
count: the targets named in ``priority`` first, then by capacity, largest first,
equal capacities by rank.

For example, the residual of 28 units of the 5-to-9 bin above needs 4 buildings at
the bin's midpoint of 7 units. Its even share is 7 units, so the bin reserves the 4
highest-ranked candidates whose capacity is at least 7 units.

Step 5: giving the units in each world
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This step runs once in each possible world. It puts the dwellings and the claims in a
random order, drawing each next footprint from those not yet in the order with
probability proportional to its gross area.

The bins take their turns as in step 4. A bin first goes through its claims in the
world's order, keeping count of the units of its whole residual that are left. A
claim whose least unit count the units left still cover takes that count from them
and is *within the census*. The bin then forms its *parts*: one for each claim within
the census, starting at the claim's least unit count, and one for each dwelling the
bin reserved, starting at the bin's least unit count. The units of the whole residual
not yet in a part are split evenly over the parts. Where they do not divide evenly,
the first parts take one unit more, claims before dwellings. Where the bin has claims
but none within the census and no dwelling, its whole residual is recorded under
``GAP_BIN_WITHOUT_BUILDING``. Each part is capped at the bin's greatest unit count
(in the 50-or-more bin, its whole residual), or at a claim's least unit count where
that is larger. The units the cap removes are recorded under ``GAP_UNITS_CLIPPED``.

The bin's parts for dwellings then go to dwellings that no earlier bin has taken. The
bin takes first, in the world's order, the dwellings whose capacity is at least its
largest part for a dwelling. Where too few are that large, it takes the rest from
those whose capacity is at least its least unit count, largest capacity first and
equal capacities in the world's order. The reservation of step 4 leaves enough
dwellings for every bin. Each part is then cut to its footprint's cap. A dwelling's
cap is the smaller of its capacity and the bin's greatest unit count. A claim's cap
is the same, but never below its least unit count. The units cut move, in the same
order, to the bin's claims and dwellings with room left below their caps. Units that
find no room are recorded under ``GAP_UNITS_OVER_CAPACITY``.

For example, the 28 units of the 5-to-9 bin above go to its 4 dwellings. Each takes
the bin's least unit count of 5, and the 8 units left are split evenly, so each
dwelling holds 7 units. If one of the dwellings had a capacity of 6 units, it would
come after the three whose capacity is at least 7 and take 6. Its seventh unit would
move to the first dwelling of the order with room, which would then hold 8.

Step 6: dropping and passing on the targets left
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A target that became neither a mobile home nor a dwelling is dropped when it is
*small* and otherwise passed on as nonresidential, with the value false in
``result.residential``. A target is small when its plan area is under
``threshold_sqft``, unless it lies within ``mh_park_radius_m`` of a mobile-home park
point and its plan area is at least ``mh_min_area_sqft``. Near a park, no target of
at least ``mh_min_area_sqft`` is dropped.

For example, a target of 600 sq ft of plan area far from every park point that became
no dwelling is dropped, and one of 3,000 sq ft is passed on.

In each world, the diagnostic then sums for each size bin, and for their total, the
units of the reached footprints, of the dwellings and of the claims within and beyond
the census. Its column ``outside`` marks a sum that lies more than ``moe_factor``
times the margin from the census count.

Block groups without census counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A block group has no census counts where the table has no row for it, or a negative
or missing estimate on a line the budget reads. The footprints without a block group
form one such group. There the budget places no units on the targets. A target named
in ``nonresidential`` is passed on, and under ``drop_without_acs`` the small targets
whose residential probability is below ``DROP_PROBABILITY`` are dropped. The others
are logged with the outcome ``OUTCOME_NO_ACS``, left out of ``result.residential``
and counted in a ``GAP_NO_ACS`` row. A ``MOBILE_HOME_CLASS`` claim takes one unit.
Any other claim takes its occupancy class of fewest units and its units beyond the
census (section "Claims"), and the gaps give a ``GAP_UNITS_BEYOND_CENSUS`` row for
the claims of each bin.

Claims
------

A claim, ``UnitClaim(classes, least)``, names a reached footprint whose unit count,
and possibly occupancy class, the budget sets. ``classes`` lists the occupancy
classes the footprint may take: values of ``BIN_CLASSES``, or ``MOBILE_HOME_CLASS``
alone. ``least`` is the fewest units it may hold, an integer of at least 1, and 1 by
default. A caller passes as a claim a building it knows to be housing but whose unit
count it does not know, or knows only as a lower bound. For example, a building that
an assessor's roll records as an apartment house with no unit count can be passed as
``UnitClaim(('RES3A', 'RES3B', 'RES3C', 'RES3D', 'RES3E', 'RES3F'))``, and the budget
chooses its occupancy class among them. A ``RES3C`` building recorded as holding at
least 6 units is passed as ``UnitClaim(('RES3C',), least=6)``. A claim of
``MOBILE_HOME_CLASS`` alone is a mobile home of one unit, so ``allocate`` refuses one
whose ``least`` is above 1. A claim's footprint is never dropped or relabeled.

A claim's least unit count in an occupancy class is the larger of ``least`` and the
least unit count of that occupancy class in ``COUNT_BANDS``. A ``RES3C`` claim with
``least=3`` takes at least 5 units. A claim's *units beyond the census* are the units
it takes where the census leaves none for it: the midpoint unit count of its
occupancy class in ``WHOLE_UNIT_MIDPOINTS``, cut to its capacity, but never fewer
than its least unit count. Beyond the census, a ``RES3C`` claim of capacity 20 takes
7 units, one of capacity 6 takes 6, and one of capacity 3 takes its least unit count
of 5.

In step 4, a bin is first assigned every claim whose only occupancy class is the
bin's, whatever its residual. Next come the claims of several occupancy classes that
include its own and whose capacity is at least the bin's least unit count, largest
capacity first and then by id as a string. The bin is assigned them while the least
unit counts of its claims sum to at most its whole residual. A claim assigned this
way takes the bin's occupancy class. Since the bins take their turns from the most
units per building down, a claim on a large footprint takes the largest of its
occupancy classes whose bin's residual covers its least unit count. For example, the
apartment house above, with a capacity of at least 12 units, in a block group where
the census leaves 12 units in the 10-to-19 bin and none in the larger bins, takes
``RES3D`` and the 12 units.

A claim of several occupancy classes that is assigned to no bin takes its *fallback
class*, with its units beyond the census. Among the claim's occupancy classes whose
least unit count is within its capacity, the fallback class is the one whose bin's
census count, divided by the occupancy class's midpoint in ``UNIT_MIDPOINTS``, gives
the most buildings. A tie goes to the occupancy class of fewer units. Where none is
within its capacity, it is the claim's occupancy class of fewest units.

In step 5, a claim that is not within the census takes its units beyond the census.
The gaps record them under ``GAP_UNITS_BEYOND_CENSUS``, with the number of such
claims. For example, take two ``RES3C`` claims, each with a capacity of at least 9
units, in a bin whose residual is 9 units. One is within the census and takes its
least unit count of 5 plus the 4 units left, 9 in all. The other takes 7 units beyond
the census. Which of the two is within the census varies by world.

A claim takes its least unit count even where its capacity is below it: a ``RES3C``
claim with ``least=6`` on a footprint whose capacity is 2 units takes 6. A caller who
wants the capacity to bound a claim gives it a ``least`` within the capacity.

Targets a caller names
----------------------

A target named in ``priority`` ranks ahead of every other candidate, so a bin
reserves it first among the candidates whose capacity is large enough for the bin. A
caller names there the footprints it knows to be buildings of unknown use, to rank
them ahead of footprints it knows nothing about. Unlike a claim, a priority target is
not known to hold housing, so it takes no units beyond the census and is otherwise
treated as any other target.

A target named in ``nonresidential`` is never a mobile home or a dwelling and is
never dropped. A caller names there a building known to hold no housing, such as a
school, which the budget then passes on as nonresidential whatever its size. A target
cannot be named in both.

Possible worlds
---------------

``allocate`` returns ``n_worlds`` possible worlds, one by default. A possible world
is one complete allocation, in which every dwelling and claim has one occupancy class
and one unit count. A caller who carries several worlds into later steps carries the
uncertainty of the allocation with them. In ``result.imputed``, a feature that
differs between worlds has a list of one value per world.

Within one call, the following are the same in every world: which targets become
mobile homes and dwellings, which are dropped and which are passed on, how many
buildings each bin places, and the occupancy class of each claim. They are the same
because steps 1 to 4, and the dropping and passing on of step 6, read only the census
counts, the footprints' measures and the residential probabilities, none of which
depends on the world. In a block group without claims, the units each bin places and
its gaps are also the same in every world. In step 5, a bin takes only dwellings
whose capacity is at least its least unit count, which exceeds the greatest unit
count of every smaller bin. A dwelling that a larger bin takes in some worlds and
leaves in others can therefore hold any part of a smaller bin. The dwellings too
small for the smaller bin's largest part are out of reach of every larger bin, so the
smaller bin finds the same ones in every world. It therefore places the same number
of units in every world.

Only step 5 differs between worlds, through its random order, and the diagnostic with
it. In the example of step 5, the dwelling that holds 8 units can differ from world
to world. In a block group with several bins, the order also decides which bin gives
each dwelling its units, so a dwelling can be ``RES3C`` with 7 units in one world and
``RES1`` with one unit in another. Where a bin has claims, the order decides which of
them are within the census, and so how many units the claims take beyond the census.
Where a gap's count or units differ between worlds, its row gives the largest over
the worlds. The order is drawn from uniform random numbers keyed by each footprint's
id, the seed and the world, so the same inputs and seed give the same worlds,
whatever the order of the inventories.

With ``world``, a call computes one world alone. Every part of its result but the
gaps is that of the world in a call over several worlds, and the gaps are that
world's alone. A caller whose gross areas differ by world can therefore call the
budget once per world, and the dwellings can then differ by world as well.

Scope
-----

None of the six defaults below was calibrated against census counts. Each is a
setting to tune for the study area.

``threshold_sqft``, 1,000 sq ft of plan area, guards against keeping garages, sheds
and other buildings without housing units, which the budget drops below that area
(step 6).

``mh_park_radius_m``, 300 m, is how far from a mobile-home park point a footprint may
become a mobile home.

``mh_min_area_sqft`` and ``mh_max_area_sqft``, 450 and 4,000 sq ft of plan area,
bound the footprints that may become mobile homes, with both bounds included. The
minimum is ``DEFAULT_MIN_AREA_SQFT`` of ``brails/constants.py``, the smallest plan
area the footprint scrapers keep by default under the ``'geohash'`` id scheme. The
maximum lies above 3,069 sq ft, the 99th percentile of the plan areas of the 13,045
``RES2`` features of the local inventory files for eleven San Francisco Bay Area
cities, so that it keeps the largest mobile homes and leaves out buildings such as a
park's community building.

``moe_factor``, 2, sets the width of the diagnostic's bounds. The ACS states its
margins at 90 percent confidence, so a margin is about 1.645 standard errors, and the
default bound of two margins about 3.3 standard errors. The column ``outside`` then
marks only gross disagreement with the census count, and a factor of 1 marks
disagreement at the 90 percent level. Under the default sharing of the deficit, the
total of the size bins falls below its bounds only where the budget could not place
units, apart from fractions of a unit. It rises above them only where the reached
units already exceed the census count or claims take units beyond the census. A
single bin can fall below its bounds where the deficit is shared. Under ``per_bin``,
where each bin's residual stands alone, the total can rise above its bounds without
either cause.

``min_unit_area_sqft``, 300 sq ft of gross area per unit, sets each footprint's
capacity and guards against placing more units in a building than its gross area can
hold. Gross area includes walls, corridors and shared space, so the value is meant to
rule out only implausible densities. The budget reads a footprint's gross area from
its ``GrossArea`` feature, in square feet. The NSI footprint join writes that feature
from NSI records, and any other source of gross areas can supply it. ``gross_areas``
lets a caller give the gross area of footprints, which then replaces the area the
budget reads from their features, both for their capacity and for their weight in
each world's order (step 5), and the log names its source ``caller``. A footprint
with neither ``GrossArea`` nor a story count counts as one story, which errs toward
too few units in a tall building rather than too many in a low one. The log's
``gross_area_source`` column shows which footprints this applied to.