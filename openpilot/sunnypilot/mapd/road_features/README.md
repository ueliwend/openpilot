# Road-feature list (Inster free-road gate): traffic lights, stop / give-way signs, crossings, level crossings

`road_features.bin`: the traffic signals, stop and give-way signs, pedestrian crossings and level crossings of Switzerland and Austria
on drivable roads, one entry per feature and travel direction through it, with up to 200 m of approach line (the road traced back
against the travel direction) as the road's own vertices. Per entry: kind, applies to this direction (yes / no / unknown), road
class. Format `inster-road-features/1` (zlib; layout in inster-dev `tools/road_features/build_list.py`). **Nothing reads it yet:**
Longitudinal Control wires it into the free-road pick-up gate (hold back the lift when a listed feature is ahead; no braking from
the list). Reference matcher, interface proposal and tests: inster-dev `tools/road_features/lookup.py`, `selftest.py`,
results/2026-12-22_osm_lights_giveway_list/HANDOVER.md.

Built by inster-dev `tools/road_features/build_list.py` from data release `osm-roads-ch-at-2026-12-20` (OSM data of 20 Dec 2026;
roads.dat SHA-256 1a2de69927c82a7a19b1c0e06d702fd725bb4d37224922352c95ed7e7547461d); 528 241 entries (302 594 feature nodes),
5 276 313 vertices; 18 830 796 bytes, 29 MB uncompressed; file SHA-256
0e4ec68f2ef4c089cea13c9aa0d47cda63fbcdc250cb6cba0ffb4adeadba9d14 (same bytes with 1 or 8 workers). Data release with the same file:
`road-features-ch-at-2026-12-20` (inster-dev). The roundabout and exit lists are on the same map (refreshed in the same commit).

Map data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
