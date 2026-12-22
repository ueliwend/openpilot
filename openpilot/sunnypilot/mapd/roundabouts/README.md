# Roundabout list (Inster roundabout slowdown)

`roundabouts.bin` is read by `sunnypilot/selfdrive/controls/lib/roundabout.py` (setting Settings → Cruise → Roundabout Slowdown).
Without the file the slowdown is unavailable (logged as `unavailable`); nothing else changes.

- Content: every roundabout ring of the region (Switzerland, Austria) with the approach roads into it (up to 800 m, no motorway
  approaches), and per segment a flag for a parallel road (21 m) or motorway / trunk (40 m) beside it, checked every 10 m.
  Format `inster-roundabouts/2`: zlib of `IRB2`, a JSON header (source map release and the SHA-256 of its roads.dat, rings,
  per line ring / class / number of points) and the points as int32 lat / lon (1e-6 degrees) and uint8 flags.
- Built offline by inster-dev `tools/roundabouts/build_list.py` (via `tools/map_lists/refresh.sh`) from the data release
  `osm-roads-ch-at-2026-12-20` (roads.dat SHA-256 1a2de69927c82a7a19b1c0e06d702fd725bb4d37224922352c95ed7e7547461d); the same
  input gives the same bytes. 6833 rings, 22837 approach lines; file SHA-256
  4f85f89214d0bfa63e712c3342218a6022d0ee372e441e3f58d5756eb004f589. Data release with the same file:
  `roundabouts-ch-at-2026-12-20` (inster-dev). Refresh and checks: inster-dev results/2026-12-22_map_lists_refresh.
  Rebuild it when the map release changes (new or rebuilt roundabouts are missing until then).
- Licence: derived from OpenStreetMap data. Map data (c) OpenStreetMap contributors, available under the Open Database License
  1.0 (https://opendatacommons.org/licenses/odbl/1-0/); this file is a derivative database under the same licence.
