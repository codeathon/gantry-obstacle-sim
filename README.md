# gantry-obstacle-sim

Timed hunt simulation of the [pylon-track](https://github.com/codeathon/pylon-track) hunt, with the 1D ODrive chain replaced by a **Zaber XY** carriage.

Simulation code lives in `src/simulation/` so this repo can also hold the real gantry stack later. Imported from [prairie-live#13](https://github.com/codeathon/prairie-live/pull/13).

The ferret is the **live Ace blob** when `PREY_ACE=1` finds a camera, otherwise **your mouse pointer** (delayed grab model). The prey toy is the gantry, commanded through the same `move_absolute` / `move_velocity` / `stop` shapes as [Zaber Motion Library](https://software.zaber.com/motion-library/api/py). The camera path uses pylon-track’s Basler ace 2 numbers (not the ferret_behavior 7-cam mocap stack).

## What is timed

| Stage | Source | Default |
|---|---|---|
| Sensor | a2A1920-160umPRO, Mono8 1920×1200, 1.2 m, 4 mm, GSD 1.035 mm/px | FOV 1987 × 1242 mm |
| Exposure | `config/camera_config.json` (pylon-track) | 3000 µs |
| Frame rate | pylon-track | 200 fps |
| Camera readout + USB | measured, `config/loop_latency.json` | 5.8 ms (7.8 ms exposure-start → host at 2 ms exposure) |
| Tracking | MOG2 + associator budget | 1.2 ms |
| Chase loop | `ChaseController` | 50 Hz (20 ms) |
| Zaber RTT | measured (FTDI, `latency_timer` = 1) | 11.0 ms |
| Command → carriage moving | measured (encoder) | 21.2 ms |
| Carriage → toy visibly moving | measured (marker on the toy) | ~10 ms |
| Soft keep-away | preferred / min gap (from `config/ferret_profile.json`) / max engage speed | ~435 / ~156 mm / ≤480 mm/s |
| Wall margin | edge dodge band | 280 mm |

The grey ghost on the arena is the ferret pose the chase loop has actually received (live Ace centroid, or mid-exposure sample + USB + track when the pointer stands in). Prey XY is the **encoder** (Zaber `get_position`), as on a gantry.

Chase policy is a **soft keep-away**: hold about one measured lunge distance (~435 mm, worst-case kit in `config/ferret_profile.json`) from the ferret, nudge slightly when pressed, reel back in when too far (so the hunt stays alive), and steer inward near edges/corners. Continuous `move_velocity` only — no discrete flees.

## Run

```bash
pip install -e ".[dev]"
PYTHONPATH=src python -m simulation.web
```

Open http://127.0.0.1:8765 — **S** start trial, **E** end, **R** reset.

```bash
PYTHONPATH=src pytest
```

## Measured loop latency

`tools/loop_latency_test.py` times the real loop on the rig — camera frame → OpenCV finds the toy → Zaber command → toy moves — and `tools/import_loop_latency.py` writes the medians to `config/loop_latency.json`, which `load_sim_config()` uses for camera transfer, Zaber RTT and motion onset (a key in `sim.json` overrides). Re-run both after changing the toy, its tape, the camera or the USB adapter:

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer   # FTDI default 16 ms doubles the RTT
python tools/loop_latency_test.py --port /dev/ttyUSB0 --serial <cam> --marker --settle-s 1.0 --trace-s 0.5 --out run1
python tools/import_loop_latency.py run1.json
```

`--marker` needs a patch on the toy that is brighter or darker than every floor pixel (white card, retroreflective tape, matte black). It is measured each run and the test stops if it is too close to the floor; on the striped arena floor, plain background difference snaps the toy position by one stripe. The toy's measured size and how far it trails the encoder widen the disc the ferret detector ignores (never below 150 mm). Only Y has been measured so far.

## Real Zaber X-MCC

The web hunt drives the **ferret** from a live Ace blob when `PREY_ACE=1` opens a camera (`LatestImageOnly` → centroid → `pos_mm = pos_px × GSD`). If the Ace is missing, it falls back to the mouse pointer (delayed grab model). The **toy** is commanded through `ZaberGantry` (`move_velocity` / `home` / encoder `get_xy`).

| How to enable | What happens |
|---|---|
| `PREY_ZABER=1` or `ZABER_PORT=/dev/ttyUSB0` or `config/sim.json` `zaber.use_hardware` | Open USB CDC, `detect_devices`, optional lockstep X |
| Missing `zaber-motion` wheel or unplugged X-MCC | Fall back to `SimulatedGantry` (web hunt still runs) |
| `PREY_ZABER_REQUIRE=1` | Raise instead of falling back |

```bash
pip install -e ".[zaber]"
PREY_ZABER=1 PYTHONPATH=src python -m simulation.web
```

Optional JSON keys under `zaber`: `port`, `device_index`, `x_axis` (1), `y_axis` (2), `lockstep_group` (0 = no lockstep), `poll_min_ms` (encoder cache so the 1 ms sim loop does not hammer serial).

## Basler Ace 2 (pylon-track)

GenICam AOI, exposure, gain, and fps are copied from [pylon-track `camera_config.json`](https://github.com/codeathon/pylon-track/blob/main/src/camera/camera_config.json) into `config/camera_config.json`. Hunt sim FOV is that AOI × GSD (`ferret_tracker.h`: 1.035 mm/px at 1.2 m, 4 mm). C++ `CameraSettings` struct defaults (1920×960 crop, 5000 µs) stay as dataclass defaults; `AceCamera()` and `load_sim_config()` load the JSON.

Override the JSON with `PYLON_CAMERA_CONFIG` / `PREY_CAMERA_CONFIG`.

**Live hunt** (mouse or ferret in the Ace FOV) is the pylon-track loop: `LatestImageOnly` grab → blob centroid in pixels (toy discarded using the Zaber encoder) → `pos_mm = pos_px × GSD` → 50 Hz keep-away → `move_velocity` on the gantry.

```bash
pip install -e ".[pylon,zaber]"
PREY_ACE=1 PREY_ZABER=1 PYTHONPATH=src python -m simulation.web
```

Same stack without the HUD: `python -m experiment.run --live`.

Missing Ace/X-MCC falls back to the pointer delay model and `SimulatedGantry` so the loop still runs. `PREY_ACE_REQUIRE=1` / `PREY_ZABER_REQUIRE=1` fail instead. Optional `PYLON_SERIAL` selects the camera.

## Ferret characterization

Scripted toy stimuli + full-rate video capture + offline analysis that measure the ferret's top speed, acceleration, reaction latency, pursuit lead, lunge distance and reach, and write them to `ferret_profile.json` for the chase policy and its tests.

```bash
pip install -e ".[pylon,zaber,analysis]"
PREY_ACE=1 PREY_ZABER=1 PYTHONPATH=src python -m characterize.run --protocol sprint_lure --max-speed 800
PYTHONPATH=src python -m characterize.analyze captures/characterize/*/2026* --out ferret_profile.json
PYTHONPATH=src python -m characterize.run --sim --protocol reversals --duration 60 --autostart   # no hardware
```

Protocols: `gantry_step`, `static_bait`, `sprint_lure`, `reversals`, `laps`, `random_walk`, `keepaway`. Session plan, file layout, accuracy and limits: [docs/ferret-characterization.md](docs/ferret-characterization.md).

## Sphero chase test (prey toy vs a stand-in ferret)

A Sphero (the rig's is a **Mini, `SM-6399`**) plays the ferret on the floor; the live stack (overhead Ace → `AnimalDetector` → `EngagePolicy` → `ChaseController` → Zaber) chases with the toy. The ball runs a script of ferret modes — `still, stalk, approach, sprint` (close in, then lunge from the profile's lunge distance), `orbit, zigzag, retreat, rest, bouts` (kit bouts/rests) — at the speeds and accelerations in `config/ferret_profile.json` (default: P30–51 worst case; `--age-pnd 40` for a band), capped to what the ball can do. Every cap is printed and logged.

```bash
pip install -e ".[pylon,zaber,sphero]"            # spherov2 + bleak (BlueZ over D-Bus)
# Ubuntu BLE: adapter on, user allowed to use it (log out/in after usermod)
sudo usermod -aG bluetooth $USER; bluetoothctl power on
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer

python3 tools/sphero_chase_test.py --list                                   # BLE scan
python3 tools/sphero_chase_test.py --dry-run                                # anywhere, no hardware (~1 min)
python3 tools/sphero_chase_test.py --sphero-name SM-6399 --calibrate        # first run: full speed calibration
python3 tools/sphero_chase_test.py --sphero-name SM-6399                    # later runs (aim re-measured every run)
python3 tools/sphero_chase_test.py --sphero-name SM-6399 --script sprint:20,bouts:30 --repeat 2
```

Each run: the camera learns the empty arena (**it asks you to lift the ball off the floor, then to place it** — the detector's first frame becomes its background), a square of short rolls measures the ball's aim (and with `--calibrate` its mm/s per speed unit, top speed and acceleration on this floor → `config/sphero_calibration.json`), a tracking check, then the script. Ctrl-C, losing the ball for 8 s, or < 15 % battery stops ball and gantry; what was recorded is still scored.

The ball is steered by the test's own tracker (`src/prey_eval/ball_tracker.py`), not by the chase stack's ferret track, so the stack's tracking failures show up in the metrics instead of in the stimulus. The tracking check reports whether `AnimalDetector` saw the ball, followed a ghost, or snapped by a stripe; it warns and marks the run (`check_ok=0`); `--strict-check` stops instead.

Known stack limits this test exposes (production defaults unchanged): the detector drops a lone blob as "the toy" once the parked toy has faded into its background, and it ignores a 150 mm disc round the toy, which hides a 42 mm Mini at catch range. To measure the policy with those two switched off for the test only: `--lone-blob-is-ferret --stack-exclude-mm 70`.

Results: `results/sphero_chase/<run_id>/` (`recording.csv` per frame/decision/command, `events.csv`, `metrics.json`, `meta.json`) and one row per run appended to `results/prey_performance.csv` (dry runs: `results/dry-run/`). Metrics: policy states visited / entries / time share / dwell / transitions; response per lunge and approach onset (ball seen moving → policy reacts → encoder shows the toy moving, p50/p90); gap vs the policy's safe gap, planned wins vs unplanned catches, commanded vs encoder toy velocity, error of the policy's ferret look-ahead; how often the stack saw the ball (and how often inside the toy's ignore disc); and per mode the ferret's speed vs commanded vs achieved.

### Prey mode: the real ferret chases the Sphero (`--prey SECONDS`)

The ball is the toy; the gantry stays off (**take the gantry toy out of the arena**). `EngagePolicy` drives the ball with the Sphero preset in `src/chase/sphero_prey.py` (the ball's lag, calibrated speed and acceleration; the same hard safety rules as the gantry). Ball and ferret are both tracked by `SceneTracker` (`src/prey_eval/ball_tracker.py`) against the empty arena; the ball vanishing into the ferret's blob counts as a catch and the ball holds still until it is let go.

```bash
python3 tools/sphero_chase_test.py --dry-run --prey 60                               # simulated ferret + ball
python3 tools/sphero_chase_test.py --sphero-name SM-6399 --prey 120 --age-pnd 43      # on the rig
python3 tools/sphero_chase_test.py --sphero-name SM-6399 --prey 120 --prey-set tease_band_mm=250
python3 tools/sphero_prey_eval.py [--sweep]                                           # policy vs modelled ferrets
```

It asks you to: empty the arena (no ferret, gantry toy out) and lift the ball → place the ball → put the ferret in. The ball then flashes blue three times (sync cue for other cameras; `sync_flash` in events.csv), stays white throughout the trial (a red in-contact light was dropped on 10 Dec 2026: the mono camera lost the darker red ball), and turns green when the trial ends.

Contact (`src/prey_eval/contact.py`): one episode from first contact until the ferret has stepped back for 1.5 s; a **catch** if the ball was rolling when reached, a **touch** if it was still; ball movement the ball did not drive while the ferret is on it counts as **pushes** (bouts, time, distance). By default a contact is only counted: the ball does not stop or wait, it carries on with what it was doing (`--prey-set caught_hold_s=3` brings back a 3 s hold after each contact). `--contact-pause` instead keeps the motors off while the ferret is in contact, until it has stepped back for 1.5 s. When the ball is hidden against the ferret it pushes itself away in short bursts (350 mm/s, 0.4 s on, 0.2 s off, turning 50° each time) instead of sitting dead; `--held-stop` switches the motors off there instead. Live chase decision (`chase.engage.ferret_chasing`: ferret > 150 mm/s with > 100 mm/s of it toward the ball): `chasing` column in recording.csv, chase_start / chase_end events, "CHASING" in orange on the video label, and `live_chase` (seconds, bouts) in summary.json.

Ball behaviour, default `--prey-style lure_chase` (10 Dec 2026): the ferret is watched all the time. Coming toward the ball (> 80 mm/s, > 60 mm/s of it toward the ball) → chase: straight away at full speed for 0.6 s, then circling at 260 mm at ≥ 450 mm/s, for as long as it keeps coming plus 1 s; beyond 380 mm the ball slows to the ferret's own speed and curves back, so it is not outrun (in the second phone video chasing fell from 66% of frames at 300–400 mm to 22% beyond 400). Anything else → lure: circling that ramps over 6 s from 250 mm / 120 mm/s to 130 mm / 450 mm/s, restarting from gentle each time. No planned wins unless `--wins` (`--no-wins` turns them off in the other styles). Head tracking and the front lure (10 Dec 2026): the tracker finds the ferret's nose and tail tip each frame (the thicker end of its outline is the head; held to the last frame's head and to the end it runs toward). The lure then works in front of the nose: the ball sweeps ±40° across the nose at the lure's ramping distance and speed; a ball more than 100° off the nose line first goes round the near side of the body to the front, never across the back. Why: in the 10:23 phone video the ferret chased in the next half-second 81% of the time after a moving ball ahead of its nose and 25% after one behind it. On the video: a magenta line from body centre to nose. recording.csv: `nose_x`, `nose_y`, `ball_angle_deg` (0 = straight ahead, 180 = behind). `--prey-set front_lure=0` goes back to circling. Settings: `front_sweep_deg`, `front_sweep_s`, `front_side_deg`, `lure_ramp_s`, `lure_far_mm`, `lure_near_mm`, `lure_slow_mm_s`, `lure_fast_mm_s`, `chase_break_s`, `chase_floor_mm_s`, `chase_hold_s`, `chase_max_gap_mm`.

Orbit style (`--prey-style orbit`): copied from a 9 Dec 2026 video of the Sphero driven from the phone app, which the ferret chased far more than the earlier play modes. Near the ferret the ball circles it at ~260 mm (centroids), at the ferret's speed + 150 mm/s (200–560 mm/s), keeps one direction 1.5–4 s and turns back before a wall; it runs when the ferret closes at > 300 mm/s and rolls in at 250 mm/s when the ferret is far. For the Sphero the hard rules are loosened (9 Dec 2026, the ball is harmless): it may close on the ferret at 2 mm/s per mm of gap beyond 120 mm, passing the ferret's path inside 120 mm is cut only to 200 mm/s (0.3 s look-ahead), it never stops to give way, and its turning is not limited beyond the ball's own. Only "no driving into a wall" is kept as it was. The gantry keeps its original rules. Provoke (on by default in orbit style): when the ferret has not chased for 1.5 s the ball comes in at 275 mm/s to ~130 mm from its nose (from a random side), wiggles there 0.3–1 s, then darts away at 450–620 mm/s for 1–2 s, circles 0.5–1.5 s and provokes again; a chase, or a fast charge, ends it at once. Why: in the phone-driven video chases began after the ball came close (~110 mm) and then left fast. `--prey-set provoke=0` turns it off. Escalation (on by default, 10 Dec 2026): a ferret showing no interest for 1.5 s first gets a gentle lure — the ball creeps in at 120 mm/s to 250 mm and circles slowly — for 5–8 s; still no interest → the provoke cycle, repeated until it comes. Interest = the ferret moving > 80 mm/s with > 60 mm/s toward the ball; it ends the lure at once, and the ball bursts to ≥ 450 mm/s for 1 s, then circles as usual. `--prey-set escalate=0` goes straight to provoke; `gentle_s=3,5`, `gentle_mm_s=150`, `gentle_near_mm=300`, `boost_mm_s=600` tune it. `--prey-style classic` gives the 8 Dec modes; `--prey-set orbit_radius_mm=300`, `orbit_max_mm_s=450` or `orbit_slow_band_mm=40` (slow near the ferret) tune it.

Loop timing (11 Dec 2026): recording.csv has the camera's own frame number (`cam_block`, USB3 BlockID), the frames pylon skipped while the PC was busy (`cam_skipped`), the camera clock (`cam_ts_s`) and when the PC got the frame (`grab_s`, same clock as `t_s`); `ble_sends.csv` has every Bluetooth command (posted, send start, send done, heading, speed). summary.json `loop_timing`: frames lost before the PC vs skipped by it, how late frames reach the PC, and the BLE send rate, wait for the slot and send time; the trial printout shows them. Measured from the 10 Dec recordings before this logging: the ball starts to respond 0.1–0.2 s after the frame a command was decided on and best matches it 0.3–0.5 s after.

`--prey-still`: control trial, the ball is never driven (no calibration); ferret, contacts and pushes are still scored. Leave the ball out for a ferret-only baseline. `--save-video`: `video.mp4` in the run folder, tracking drawn on, each frame stamped with `t_s` (as in recording.csv); needs ffmpeg. Results: `results/sphero_prey/<run_id>/` (`recording.csv`, `events.csv`, `summary.json`, `video.mp4`): time at contact / play / near / far, contacts (catches, touches, **bumps** = ball rolling into the ferret at contact, must be 0, held time, pushes), ferret chases, ball behaviour modes. A ferret that keeps chasing catches a ball this slow every few seconds whatever the policy does (simulation); the preset makes those catches happen on a still or slow ball.
