# Roundabout list (Inster roundabout slowdown)

`roundabouts.bin` is read by `sunnypilot/selfdrive/controls/lib/roundabout.py` (setting Settings → Cruise → Roundabout Slowdown).
Without the file the slowdown is unavailable (logged as `unavailable`); nothing else changes.

- Content: every roundabout ring of the region (Switzerland, Austria) with the approach roads into it (up to 800 m, no motorway
  approaches), and per segment a flag for a parallel road (21 m) or motorway / trunk (40 m) beside it, checked every 10 m.
  Format `inster-roundabouts/2`: zlib of `IRB2`, a JSON header (source map release and the SHA-256 of its roads.dat, rings,
  per line ring / class / number of points) and the points as int32 lat / lon (1e-6 degrees) and uint8 flags.
- Built offline by inster-dev `tools/roundabouts/build_list.py` from the data release `osm-roads-ch-at-2026-11-11`; the same
  input gives the same bytes. Rebuild it when the map release changes (new or rebuilt roundabouts are missing until then).
- Licence: derived from OpenStreetMap data. Map data (c) OpenStreetMap contributors, available under the Open Database License
  1.0 (https://opendatacommons.org/licenses/odbl/1-0/); this file is a derivative database under the same licence.
