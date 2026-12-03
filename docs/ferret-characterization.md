# Ferret characterization

Goal: replace guessed ferret numbers in the chase policy and its adversary
tests with measured ones. A session drives the toy with a scripted stimulus,
records full-rate Ace frames beside the live tracker, and an offline pass
turns the frames into a `ferret_profile.json`.

```bash
pip install -e ".[pylon,zaber,analysis]"

# on the rig (fails loudly if the Ace or X-MCC is missing — no silent sim fallback)
PYTHONPATH=src python -m characterize.run --protocol sprint_lure --max-speed 800 --note "ferret A, lights on"

# afterwards, any number of sessions pooled
PYTHONPATH=src python -m characterize.analyze captures/characterize/*/2026* --out ferret_profile.json

# dry run with a synthetic ferret, no hardware
PYTHONPATH=src python -m characterize.run --sim --protocol reversals --duration 60 --autostart
```

Contact and sprint-trigger distances default to the measured ferret in
`config/ferret_profile.json` (worst case; `--age-pnd 40` picks that age band).

Keys while running: **s** start/resume · **e** or **space** pause (toy stops)
· **c** mark a catch (paw or teeth on the toy) · **m** mark a note · **q** quit.

## Protocols and what each measures

| protocol | toy does | measures |
|---|---|---|
| `gantry_step` | velocity steps on X then Y, no ferret needed | the toy's real accel, top speed and command lag |
| `static_bait` | parks at random spots for `park_s` (25 s) | approach speed, lunge onset distance, reach at contact |
| `sprint_lure` | waits until the ferret is within `--trigger-mm` (default: the profile's lunge distance), then bolts away at 50/75/100 % of `--max-speed` | ferret acceleration and top speed from near rest, reaction to a bolt |
| `reversals` | shuttles along the long axis; every 1.5–4 s, if the ferret is within 900 mm, reverses or jinks sideways for 0.35 s | **reaction latency**, turn rate, sideways accel |
| `laps` | ellipse at a shuffled speed ladder (200…1400 mm/s, capped), 30 s per stage | pursuit lead (pure pursuit vs interception), interest vs toy speed |
| `random_walk` | smooth random velocity (OU), soft walls | unbiased locomotion statistics |
| `keepaway` | the current soft keep-away policy | baseline catches/min and engagement to beat |

Comma lists run back to back: `--protocol reversals,laps --segment-s 180`.
Knobs: `--set park_s=40 --set jink_s=0.25 --set shuttle_speed=600` (see
`protocols.py`). Every stimulus is timestamped in `events.csv`.

## Session plan (suggested)

1. **Toy first, no animal.** `--protocol gantry_step --max-speed 1400 --autostart --duration 60`.
   This gives the X-MCC's real accel/lag for the harness (the 2500 mm/s² in
   `sim.json` is a setting, not a measurement).
2. **Launch, then wait ~40 s before pressing s.** The live detector learns
   the parked toy into its background during warmup, which leaves a ghost
   "ferret" at the toy's home position for ~25–30 s (see Known limits).
3. **Short blocks, 5–10 min each, stop when the ferret loses interest.** Start
   with `--max-speed 600`, raise once the animal is comfortable.
4. **Per day:** `static_bait` 5 min → `sprint_lure` 10 min → `reversals` 10 min
   → `laps` 10 min → `keepaway` 5 min.
5. **Repeat on 3+ days.** Targets for stable numbers: ≥ 30 engaged maneuvers
   (latency), ≥ 30 sprints (acceleration), ≥ 20 contacts (reach).
6. Press **c** on every real catch; the tracker counts contacts too, and the
   two should agree.

Disk: 2×2-binned 200 fps video is ~115 MB/s (~7 GB/min). `--video bin4` cuts
that by 4, `--video-minutes` caps it per session, and frames are only written
while the trial is running. The run prints the estimate and free space at
start.

## Session folder

```
captures/characterize/<protocol>/<YYYYmmdd-HHMMSS>/
  meta.json      params, seed, gsd, camera serial, git commit, frame counts
  telemetry.csv  every loop pass: live ferret (FOV mm/px), toy encoder, command, segment
  events.csv     stimuli (sprint_start, maneuver, speed_stage, bait, step) and keys
  frames.u8      raw Mono8 frames, fixed stride (shape in meta.json)
  frames.csv     camera hardware timestamp + host time per frame
  tracks.csv     written by analyze: full-rate centroid, body length/width, both body ends, merged flag
```

## Profile → software

`ferret_profile.json["for_software"]`:

| key | used for |
|---|---|
| `ferret_max_speed_mm_s`, `ferret_max_accel_mm_s2`, `ferret_max_decel_mm_s2`, `ferret_max_lateral_accel_mm_s2` | adversary ferret limits; whether the toy can out-turn it |
| `ferret_reaction_latency_s` (event-average), `..._fast_s` (p10) | how long a feint buys; how far ahead the policy must commit |
| `ferret_pursuit_lead_s` | which adversary to test against (≈0 = pure pursuit); measured relative to where the toy is now, so it already includes the ferret's perception delay |
| `ferret_lunge_distance_mm` | gap the keep-away must hold before the final burst |
| `capture_radius_centroid_mm`, `capture_radius_nose_mm` | catch radius in tests (centroid = what tracking sees) |
| `engagement_bout_s`, `engagement_rest_s` | targets for the play layer |
| `ferret_mean_accel_0_to_1000_mm_s2` | first-derivative cross-check on acceleration |

Full distributions, per-event latencies, the lead curve and engagement per
segment (e.g. `laps_v600`) are under `summary`. `profile.md` is a readable
digest.

## How accurate is it

Checked in `test/characterize` against a synthetic ferret with planted values:

| quantity | recovered |
|---|---|
| top speed | within 5 % (tracks) / 8 % (rendered video at 4 mm/px) |
| acceleration p99 | within 25 % with 1 mm jitter, 80 ms window (rendered video: 6095 vs 6000) |
| reaction latency (0.08–0.2 s) | ± 40 ms, pooled over ≥ 20 events |
| pursuit lead | ± 0.06 s |
| body length | 380 mm ellipse → 380 mm |

Method notes: Savitzky–Golay derivatives on camera hardware timestamps,
split at dropouts. Acceleration skips frames where the body touches or merges
with the toy (the centroid jumps there) and, separately, fast stretch/curl
frames. Latency is the knee of a flat → ramp → flat fit to the ferret's
velocity along the toy's change of direction; a threshold on smoothed
acceleration would fire ~half a window early.

## Known limits

- **Live ghost of the toy.** `AnimalDetector` warms up with the toy parked, so
  the toy's home spot reads as a blob after the toy leaves, until the slow
  background update (lr 0.002) forgets it. It affects the live hunt too.
  Offline tracking is immune (median background with the animal masked out).
- A ferret that stays still for a whole 30 s background chunk fades into the
  background offline.
- The gantry bridge can occlude the ferret from the overhead camera; those
  frames read as dropouts, not motion.
- Toy encoder reads are cached for 20 ms (`poll_min_ms`), so measured gantry
  lag is ±20 ms.
- Offline retracking runs at roughly 4 ms per binned frame (~1 h of video per
  hour at 200 fps).

## Lab recordings (no live animal needed)

`tools/ferret_lab_batch.py` tracks ferret + toy in the lab's 5-camera mocap
sessions (2 overhead cameras fused, 90 fps, 1 m arena; synchronized or raw
videos), and `tools/build_ferret_profile.py` turns its `all_sessions.csv` into
`config/ferret_profile.json`. Load it with:

```python
from characterize.profile import load_profile
kit = load_profile(age_pnd=40)          # median active-play kit of that age
worst = load_profile(worst_case=True)   # 90th pct of active sessions ≥P36
```

Current data (`config/lab_all_sessions.csv`): 101 sessions, 82 usable, 25 with
active toy play, 13 animals, P30–P51 — kits only, no adults. Reaction latency,
pursuit lead and turning were not measurable from these sessions.
