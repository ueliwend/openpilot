# Motorway exit list (Inster "Av plus")

`motorway_exits.bin`: the motorway exits of Switzerland and Austria (a oneway motorway_link leaving a motorway that continues) with
800 m of approach line each, sampled every 20 m (distance to the exit node, driving direction, side the exit leaves to). Read by
`../motorway_exits.py` in mapd_manager (liveMapDataSP.motorwayExitAhead*); selfdrived plays the road-edge lane-change alert without
its sound when an exit is within 600 m ahead on the signalled side.

Built by inster-dev `tools/motorway_exits/build_list.py` from data release `osm-roads-ch-at-2026-11-11` (roads.dat SHA-256
d663a7045d7d8f427e026633c13c0a82fa0f5bb6e54d5f8ac6a6400fba038f13); 1966 exits (1904 right, 62 left), 79772 samples; file SHA-256
82b7e717eb5afb71a5fb13324f08e9d9cf5bba406081e7e9b83433f380117161 (same bytes with 1 or 8 workers). Data release with the same file:
`motorway-exits-ch-at-2026-11-11` (inster-dev). Design and checks: inster-dev results/2026-12-18_exit_lane_change_av_plus.

Map data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
