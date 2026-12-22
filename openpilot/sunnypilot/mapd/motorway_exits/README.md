# Motorway exit list (Inster "Av plus")

`motorway_exits.bin`: the motorway exits of Switzerland and Austria (a oneway motorway_link leaving a motorway that continues) with
800 m of approach line each, sampled every 20 m (distance to the exit node, driving direction, side the exit leaves to). Read by
`../motorway_exits.py` in mapd_manager (liveMapDataSP.motorwayExitAhead*); selfdrived plays the road-edge lane-change alert without
its sound when an exit is within 600 m ahead on the signalled side.

Built by inster-dev `tools/motorway_exits/build_list.py` (via `tools/map_lists/refresh.sh`) from data release
`osm-roads-ch-at-2026-12-20` (roads.dat SHA-256 1a2de69927c82a7a19b1c0e06d702fd725bb4d37224922352c95ed7e7547461d); 1967 exits
(1905 right, 62 left), 79813 samples; file SHA-256 c1f58f8904b8af5c3ff744dff62dc0afced34d8512488338d3de61c2ebb59ea4 (the same
input gives the same bytes). Data release with the same file: `motorway-exits-ch-at-2026-12-20` (inster-dev). Design and checks:
inster-dev results/2026-12-18_exit_lane_change_av_plus; refresh: results/2026-12-22_map_lists_refresh.

Map data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
