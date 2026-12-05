# Black Lion: how the bot works

Python 3, standard library only, no build step: `python3 -u bot.py`. Everything the bot needs
is in this folder (under 0.3 MB). It makes no network calls.

## Files

| File | What it does |
|---|---|
| `bot.py` | Message loop. Reads `init` and `tick`, answers one line per tick (full-precision numbers), writes `@` drawings and logs to stderr. Every tick runs inside try/except and a 12 ms watchdog (SIGALRM). On an error the fallback driver answers; on a timeout the last command is resent. |
| `physics.py` | Exact port of the engine (`engine/src/physics.ts`, `track.ts`): car step, walls, kerbs, surfaces, overboost, collisions, track projection with the same grid and tie rules. Constants come from `init.constants`. |
| `trackmodel.py` | Centerline arc length, tangents, curvature, checkpoints. |
| `raceline.py` | Racing line as a lateral offset `e[i]` per centerline point. Minimum-curvature start (projected Gauss–Seidel, coarse to fine), then random cosine bumps. Kerbs are used only where both neighbouring segments have them, with a 1.2 m margin to the grass. |
| `lapmodel.py` | Incremental lap-time model of the line (corner limits, braking envelope, forward pass, time per segment). After a bump only the part that really changes is recomputed, with an undo log. A try costs about 0.14 ms instead of 2.5 ms, so the line gets thousands of tries in the 1 s init and more during the race. |
| `speedprofile.py` | Braking envelope used for driving: friction circle with downforce, yaw/turning loss, drag, roll, tyre grip. Can be built in chunks (a generator). |
| `controller.py` | Line tracker. Space-domain 2nd-order lateral law; the heading for the next tick is clamped to the no-slide band and to 0.35 rad from the line. Throttle is inverted exactly from the engine equations, and grip is kept in reserve for braking when above target speed. |
| `estimator.py` | Hidden grip (mu) per surface, read back exactly from the physics: yaw-clamp inversion and friction-circle saturation. A tiny steering probe and a full-brake tick are used once on a surface whose grip is still unknown. |
| `boostplan.py` | Where to spend boost (see below). |
| `baseline.py` | Conservative Phase-2 driver. It is the fallback if the main driver fails to start, and holds car-following and the recovery planner. |
| `driver.py` | The main driver; it ties everything together. |

## One tick (`Driver.drive`)

1. Grip estimate update; position on the centerline and on the line; checkpoint bookkeeping.
2. Target speed from the envelope, limited by car-following (we can always stop behind a car in our lane), on grass and when there is no progress.
3. **Racecraft.** Rivals within 140 m ahead or 12 m behind are predicted along the track (same lateral place, current speed and acceleration). Every third tick, lateral offsets from the line are tried in rollouts: 0, the current one, ±3.5 m, ±6 m. The pick is the one that gets furthest without coming near a rival (a margin that grows with time) or leaving the track. The line (0) is preferred, and the offset changes at a limited rate. At the start the car stays in its grid lane and joins the line when the rollouts say it is clear.
4. **Supervisor.** The controller is simulated 50 ticks ahead with the exact physics at speed scales 1.0 to 0.78. The fastest scale is used that stays on the asphalt (kerb only where the line uses it), off the walls, near the target path and clear of cars ahead.
5. Controller → throttle and steer. Grip probes if needed. Boost decision.
6. **Recovery** (grass, wrong way, stuck, against a wall): maneuver rollouts (fixed command, then the controller), scored on progress, being on track and damage. The chosen maneuver is kept for its duration. Missed checkpoint: drive back to it.
7. **Spare time:** line refinement steps (only well ahead of the car, ≥ 400 m), background envelope rebuilds, boost-plan rebuilds.

## Time budget

- **Init:** min-curvature until 0.5 s, refinement until 1.0 s after the Driver starts. Typically 1.05–1.3 s from process start; the limit is 3 s.
- **Per tick:**
  - all planning shares one deadline of 6.5 ms after the tick starts;
  - supervisor rollouts are cut off at 12 ms (then the slowest, safest speed scale is used);
  - the offset choice and the supervisor never run in the same tick;
  - refinement runs only before 6 ms.
- **Watchdog:** at 12 ms the tick is answered with the previous command. `Driver.repair()` then undoes any half-done line change and rebuilds the lap model.
- **Measured** (one core free): average 1.6–1.9 ms, worst 4–9 ms; 8 copies in one race: worst under 9 ms.
- **Debug:** ticks over 8 ms are logged to stderr as `[slow]`, with the time spent in each part.

## Boost

**Hybrid:** energy is the limit (the battery is never full: about 5 s of boost in a 150 s race). For each line point:

> value = (extra acceleration the friction circle still allows after the engine) × ∑ds/v² up to the next braking point or the rev limit

That is the time a second of boost saves there. Boost is used where the value is above a threshold. The threshold is set so the best points of a lap add up to this per-lap budget:

> (energy now + regen expected for the rest of the race) / (remaining laps × drain)

Regen per lap is measured during the race. On the last lap the threshold comes from the exact points left before the line, so the battery is empty at the finish.

**Overboost** (supported, not chosen): it starts at the beginning of an acceleration of 1.6 s or more, or whenever it is ready near the end.

## Tyres

The envelope uses the tyre grip 300 m ahead (wear and cliff), rebuilt in the background every time it changes by 0.001. The supervisor uses the exact grip.

## Rain

`rain` (0..1) comes in every tick; grip is `mu0 * (1 - rain * L)` with a hidden loss `L` per surface
(`f = 0.3` times that with wet tyres).

- The estimator keeps every grip sample with the rain of its tick. A dry sample gives `mu0`; after that
  any wet sample gives `L` exactly. Without a dry sample, two samples at clearly different rain give
  both. Until `L` is known, the end of its range that gives less grip is used.
- When the rain level differs from every sample so far, the one-tick brake probe runs again.
- The speed plan uses the rain expected 80 ticks ahead while it is growing (rounded up to 0.05); the
  grip used in the current tick is the exact one.
- A missing or odd `rain` field counts as 0.
- Medium beat wet tyres by about 1% on average over 280 local races with the arena's weather mix
  (wet tyres win about 4% in races wet from the start and lose about 5% in dry ones).
- Wing and gearing were checked again in the rain: every choice from wing 6 to 9 is within 0.1%.

## Car setup (`car.json`)

Hybrid 740 kJ, wing 7, gearing 4.2, medium tyres, standard body.

Search: offline simulator with the exact physics, 20 tracks × 2 and 3 laps, fixed line-refinement tries; checked on another 20 tracks.

- Wing 7 and gearing 4.2 are about 0.6% faster than the default.
- Bigger batteries and overboost are slower.
- Soft tyres are 1.3% faster over 2 laps but 1.7% slower over 3 (the cliff). Medium is the safe choice for both qualifying and the final (and beat wet tyres in the rain tests, see Rain).
- The light body saves only 0.04%, but takes contact damage from 2 m/s. Standard is kept for the final.

## Results (local, this repo's `tools/`)

- **Qualifying format (2 laps, with rain):** 200/200 tracks finished, no damage, walls or grass. Score against the starter: 172 (the starter is 1.7× slower). The previous version without rain handling took damage and went on the grass in the same races.
- **3 laps with rain:** 80/80 clean.
- **3 laps:** 40/40 clean.
- **Unknown JSON fields injected:** 40/40.
- **Chaos test** (the car is forced into spins, walls and U-turns every 30–60 s): 60/60 finished; the longest recovery was 282 ticks (DNF is 600).
- **8 cars, collisions on:**
  - 0 DNF in every field;
  - against 7 starters or 7 Phase-2 bots: wins every race from every grid slot;
  - against 7 copies of the same pace: same points as a copy would get, with less damage.

## Engine notes (reported, not exploited)

- On the last partial tick of hybrid boost, the boost is applied in full.
- Kerb on a gravel segment grips like asphalt × 0.85 (better than the gravel). Documented behaviour; the line uses kerbs only within a margin.

## Testing tools (outside this folder, in `tools/`)

`harness.py` (solo/multi, cache, reports), `sim.py` (offline race), `test_physics.py` and `test_estimator.py` (vectors), `setup_search.py`, `param_sweep.py`, and the `chaos/` wrapper.
