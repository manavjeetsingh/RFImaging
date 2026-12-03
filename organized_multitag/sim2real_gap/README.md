# Why the wall-distance models work in sim and fail on real room sweeps (2026-12-02)

Real data: `roomsweeps_data` (17 exps), `--data-version improvedv3` (v2 + 2.65 ns delay removed, β / 0.481).
Sim: `roomsweeps_simulated_data` (roomsweepTagDatagen, same 17 layouts + 68 extended), `improvedv2`, exciter 0.
Protocol unless stated: links 50–200 cm, wall ≤ 100 cm (w100) or ≤ 200 cm (w200), SVR, leave-one-experiment-out with
the held-out label pairs dropped from training (LOO-dedup), exactly as `roomsweeps_wall_distance_alllinks.py`.

## Short answer

**The real data has plenty of information. It is the wrong information.** Three things happen together:

1. **The real benchmark doesn't test wall sensing.** In 15 of the 17 real experiments the block of tags occupies rows
   0–4 and only slides along the Row-1 wall. So a link's target is fixed by where the link sits inside the block. A
   model that knows only the within-block geometry (the rows spanned and the link shape) scores 0.7 cm in sim and
   2.9 cm on real. Every tag also always sits in the same block slot, so tag identity stands in for the target.
   A model that sees **only the two tag IDs** (no RF at all) scores 9.1 cm, R² 0.50. Every real RF model scores worse.
2. **The sim is clean and the real data is not, in a way that matters.** Real measurements are very repeatable
   (θ̂ run-to-run sd 0.57°, α̂ 1%). So it isn't noise. But each real link carries a strong, repeatable signature that
   the sim does not produce:
   - its frequency ripple is 2–3× larger than the sim's;
   - its phase slope wanders 5× more for the same link shape;
   - its correlation with the sim's ripple for the *same* link is ≈ 0.03 (0.04 for α̂). No mirror or shift of the sim
     grid fixes that. The sim's ripple, which carries its wall echo, is essentially **absent** in real: if
     real = sim + independent nuisance, the correlation would be ≈ 0.43.
   Adding the real links' measured deviations to the sim, shuffled within each link shape so they carry no target
   information, turns the sim's 4.7 cm into 11.5 cm: the real level.
3. **What the sim lacks, in order of evidence:**
   - **Per-tag gains:** 1.6 dB sd; Tag2 −5.3 dB, Tag18 −1.5 dB. A per-tag model explains 54% of the real−sim α̂
     level gap on held-out experiments. The sim's tags are identical.
   - **A shape/orientation-dependent response common to all tags:** 7–10° of phase ripple for 1-tile links against
     2° in sim, and different for row- and column-direction links. This points to the tag antenna pattern and
     coupling between tags 46 cm apart. The sim uses ideal antennas and has no neighbouring tags or stands.
   - **Link-specific multipath:** about 70% of the slope deviation repeats for the same label pair, but none of it is
     additive per tag or per floor location. Repeat correlation drops as more neighbouring tag positions change
     (0.76 → 0.59), so the other tags and stands are a likely source.
   - **Room geometry:** the sim room is 11.0 m along direction 0. The scan puts the Edge02 wall 64 cm beyond
     column 0; the sim puts it 3.1 m beyond. Rows match (6.5–6.6 m). This only affects links near Edge02.
   - The room near the grid is nearly empty in the scan (`scan_map.py`), so furniture is not the explanation.

### Why the sim looks so good

- On the 17 real layouts, three numbers per link (phase slope, α̂ level, α̂ slope) give R² 0.82. They identify
  which link of the block it is, which (point 1) fixes the target.
- On the 85 varied layouts (`--source all`) within-block geometry explains only R² 0.33 of the target, yet SVR
  still gets 4.9 cm (R² 0.74). **So in sim the wall echo is real and usable**: it is a small, clean modulation
  (slope ± 0.1 °/MHz at a fixed link shape, |r| ≈ 0.5 with wall distance).
- In real, the same modulation is ~4× weaker relative to the nuisance. Variation between rows divided by variation
  within a row, for links parallel to Row-1, is 0.2–0.45 in real against 0.6–1.4 in sim.

## Numbers

| | sim (17 layouts) | real v3 |
|---|---|---|
| current SVR (raw θ̂ mod π + α̂), LOO-dedup w100 | 4.7 cm, R² 0.68 | 10.8 cm, R² 0.21 |
| within-block geometry oracle | 0.7 / 0.99 | 2.9 / 0.94 |
| tag-ID-only model | – | 9.1 / 0.50 |
| cos/sin(2θ̂) + log α̂ | 4.1 / 0.77 | 10.0 / 0.35 |
| + per-tag gain calibration (fit on training exps) | – | **9.4 / 0.41** |
| shift test: train exps 1–15 → test 16–17 (w100), mean-of-train | 15.1 | 15.1 |
| shift test, best RF model | – | 13.7 (corr 0.37) |
| shift test w200, best RF model / mean | 25.3 / 29.1 | 33.3 / 28.5 |
| w200 LOO-dedup, best of all models | 16–19 | 33.6 (R² 0.08) |

Things that did **not** help real data:

- sim pretraining, with or without a bank of real−sim residuals as augmentation (zero-shot corr 0.23; joint
  training 13.3 cm, worse than real-only);
- per-tag phase calibration;
- removing the shape-common (antenna) response (10.6 cm, worse).

## Round 2: everything I could change without new measurements (all negative)

Fidelity is scored with `fidelity.py`: per-link ripple correlation real vs sim (0 = unrelated; the real repeat ceiling
is ≈ 0.70), ripple size ratio real/sim, and the same for the differential pairs exp16−exp1 and exp17−exp15. Those pairs
have the same tags in the same slots and columns, with the block moved 3 / 2 rows, so tag hardware, antennas and
neighbour layout cancel.

| sim variant (17 real layouts, ray-traced) | ripple corr θ̂ / log α̂ | size ratio θ̂ | Δ-pair corr θ̂ / log α̂ / level |
|---|---|---|---|
| ExpRoom, vertical dipole (current) | 0.03 / 0.02 | 2.29 | −0.01 / 0.04 / 0.64 |
| isotropic antenna | −0.02 / −0.02 | 1.90 | −0.02 / 0.03 / 0.65 |
| horizontal dipole | 0.01 / 0.02 | 2.29 | −0.01 / −0.01 / 0.67 |
| directional patch (tr38901) | 0.01 / 0.06 | 0.44 | −0.02 / 0.02 / 0.23 |
| half-wave dipole | 0.04 / 0.02 | 2.27 | 0.01 / 0.03 / 0.64 |
| room length from the scan (Edge02 wall 64 cm from col 0) | 0.05 / 0.05 | 2.10 | 0.03 / 0.02 / 0.64 |
| + tags 0.9 / 1.0 / 1.1 m above the floor surface* | 0.07 / 0.05 (best) | 1.7–2.1 | ≤ 0.03 |
| neighbour-tag coupling, ρ = 0.5 / 1 / 2 (post-processed) | ≤ 0 | 1.96–2.30 | ≤ 0.03 |
| tag placement jitter 2 cm (± coupling) | ≤ 0.03 | 2.2–2.3 | ≤ 0.05 |

\* The ExpRoom floor slab's top surface is at z = 0.2 m, so `--z-height 1.0` puts the tags 0.8 m above the floor;
`--z-height 1.2` is the real 1.0 m.

Other tests:

- **Blind modulation-state calibration** (`blind_state_cal.py`, `v4_bidir.py`): the real channel amplitudes are 99.8%
  rank 2, as the model says, but the state subspace is 9–16° (up to 29°) away from the one the VNA S11 predicts. The
  VNA-model fit leaves a 26% residual, which is zero in sim. This is a genuine calibration error. Re-estimating the
  states from the data (subspace + Tyler isotropy + Procrustes to the VNA frame) changes unidirectional θ̂ by ≈ 8°,
  but the ripple mismatch is unchanged (corr 0.03, size ratio 2.34).
- **Delay gating** (`delay_gate.py`): real has 1.6× / 3.3× the sim's energy at 3–8 / 8–15 ns excess delay. Per gate,
  same-link real-vs-sim agreement equals the random-link chance level, because 220 MHz cannot separate the gates from
  the direct-path sidelobes.
- **Reference-differential prediction** (`ref_method.py`: each tag configuration referenced to itself elsewhere in
  the room): a learnt f(ΔF), real-trained or sim-trained, is no better than f = 0.
- **α̂-level-only sim transfer** (`level_transfer.py`): zero-shot correlation is negative.
- **Few-shot site calibration** (`fewshot.py`: train on exps 1–15, reveal k labelled links of exp 16 / 17): with walls
  ≤ 100 cm, model + offset from the k labels gets 12.0–12.8 cm against 14.5–14.6 for the k labels' mean (k = 3–10),
  a ~15% gain that probably comes from link geometry (length), not walls. With walls ≤ 200 cm it is worse than the
  labels' mean.
- **Radio features on top of tag identity:** a random forest on tag-ID gets 9.7 cm (w100) / 27.2 cm (w200); adding
  the radio features makes it worse, 11.4 / 31.7 cm. **The current real data has no wall-distance information
  beyond the layout shortcut.**
- **Tags on the path** (`blockers.py`): the sim's rays pass through the other tags, while the real row/column links
  of 2+ tiles pass through 1–3 tag antennas. Real−sim log α̂ shows no shadowing (+0.56 dB per collinear tag, with
  tag gains and length removed; ±0.8 dB counting tags in the first Fresnel zone), and real ripple is 0.38–0.41 for
  0–3 tags on the path (sim 0.16→0.35). So blocking by intermediate tags is not the missing effect. Real ripple is
  flat in link length while the sim's grows with it, which points to scatterers close to each tag, not along the path.

Sim settings that are unrealistic (ExpRoom, roomsweepTagDatagen, Sionna 1.2.1 PathSolver defaults): specular
reflection only (no diffuse scattering, `scattering_coefficient` 0, no diffraction); empty room (the scan has
furniture at 0.3–2 m); room 11.0 m vs 8.48 m along Direction 0 (Edge02 wall 3.11 m vs 0.64 m from column 0);
tags 0.8 m above the floor slab top (z = 0.2), not 1.0 m; tags are point antennas with no stand, board, battery or
neighbour bodies; vertical dipoles (omnidirectional in the tag plane, so no link-orientation dependence); ideal
envelope detector (no PV non-linearity or clipping); no noise; exciter position random. Of these, only the
room length, tag height and antenna were tested (Round 2). Diffuse scattering and furniture are untested.

Physical reading. The real per-link frequency signature is 2–3× the room multipath the sim predicts, and it correlates
0.70–0.76 between experiments only while the tags stay where they are. It falls as neighbouring tags are moved, and
it is ≈ 0 once the block is re-placed (Δ pairs). No room, antenna, height or coupling change in the sim reproduces it.
It is set by the tag array's own placement (stands, mounts, neighbours, orientation) and dense clutter, at 3–15 ns
excess delay, the same delays as the walls. With 220 MHz it can't be separated from the wall echo.

## How to make real data work

Better processing of the current dataset cannot recover a wall signal that generalises (shift test above, and
round 2). What is needed, in order:

1. **Measure the wall directly, differentially.** Keep all tags fixed and move only a wall/screen between
   measurements (like the metal-wall experiments, whose data is not on this machine). Run-to-run noise is 0.57°, so
   the difference between two runs isolates the wall echo even if it is small. This decides whether this
   hardware/antenna sees walls at all, and gives the echo's real size to calibrate the sim against. If the
   difference is at the noise level, no model will learn wall distance from these links.
2. **Remove the shortcuts in the real dataset.** Shuffle which tag sits in which block slot between experiments, and
   move the block across rows as well as columns (now only exps 16–17 do). Until then, report the tag-ID-only and
   geometry baselines and the shift test next to LOO (`oracle_tests.py`).
3. **Make the sim a twin, and check it before training on it.** In order:
   - put the Edge02 wall where the scan has it;
   - give each tag a gain offset (≈ 1.6 dB sd, plus the outlier tags);
   - use the real tag antenna pattern (a measured or datasheet pattern in Sionna) instead of the ideal one;
   - add the other tags and their stands as scatterers.

   Acceptance test: the per-link ripple correlation real vs sim (`gap_perlink.py`, now 0.03) should approach the
   real repeat ceiling (0.70) before sim-trained models are expected to transfer.
4. **Widen the band.** Separating the array's local clutter (< 3 ns) from 0.5–2 m wall echoes (3–13 ns) needs
   ≈ 2 ns resolution, i.e. ≥ 500 MHz. The VNA calibration covers 702–2998 MHz; in sim the error falls about
   linearly with bandwidth (new_wall_models/README.md).
5. **Keep the processing gains:** v3, per-tag gain calibration fitted on training data, and cos/sin(2θ̂)
   instead of raw θ̂ mod π, which has a wrap jump at 0/π and helps sim too.

## Files

Run with `~/T2TSionnaSim/.venv/bin/python` from this folder. Intermediate tables go to `cache/` (gitignored).

| script | what it does |
|---|---|
| `gap_links.py` | paired real/sim bidirectional tables for exps 1–17 |
| `gap_decomp.py` | real−sim per-link difference; repeatability; per-tag model; writes `gap_df_improvedv3.pkl` |
| `gap_perlink.py` | per-link offset / slope / ripple and real–sim ripple correlation by length (twin fidelity metric) |
| `gap_repeat.py` | ripple repeatability: same label pair vs same tag pair elsewhere vs baseline |
| `gap_transform.py` | real ripple vs sim ripple under mirrors / shifts of the grid |
| `audit_data.py` | dumps the alllinks samples: `real <version> <maxwall>`, `sim x <maxwall>`, `simall x <maxwall>` |
| `audit.py` | information audit: feature subsets × LOO-dedup, sim vs real |
| `oracle_tests.py` | geometry / tag-ID / length oracles and the 1–15 → 16–17 shift test |
| `fix_real.py`, `fix_real2.py` | per-tag gain calibration, phase encodings, model types on real |
| `row_anova.py` | between-row / within-row variance for Row-1-parallel links |
| `inject.py` | sim + real residuals (shuffled within shape): which component destroys the sim's accuracy |
| `bank_transfer.py` | sim + residual-bank augmentation → real (does not transfer) |
| `antcal.py` | shape-common (antenna) calibration test |
| `scan_map.py` | top-down room-scan occupancy at three heights |
| `diff_pairs.py` | exp16−exp1 / exp17−exp15 differential test (same tags, slots, neighbours; block moved in rows) |
| `fidelity.py` | twin-fidelity score of any roomsweepTagDatagen run dir (`REAL_PKL=gap_real_v4.pkl` for v4) |
| `sim_variants.py` | post-process a sim run: neighbour coupling, placement jitter, per-tag gains (no ray tracing) |
| `state_subspace.py` | real channel amplitudes vs the VNA-predicted state subspace |
| `blind_state_cal.py`, `v4_bidir.py` | blind state calibration (v4) and its bidirectional table |
| `delay_gate.py` | real vs sim agreement per excess-delay gate |
| `ref_method.py`, `level_transfer.py` | reference-differential and α̂-level sim transfer |
| `fewshot.py` | few-shot site calibration on exps 16 / 17 |
| `blockers.py` | real−sim α̂ level and ripple vs number of tags on / near the link path |

Sim variants were made with `T2T_TAG_PATTERN` / `T2T_TAG_POLARIZATION`, an environment override added to
`T2TLib/singleExcMultiTag.py` (default unchanged, vertical dipole). The scan-length room is
`xml_writing/ExpRoom/ExpRoom_scanlength.xml` (+ `meshes/Edge02ScanWall.ply`). Runs are in
`datagen_realistic/GeneratedData/run_roomsweep17exps_*_M12D02_*`.

Order: `gap_links.py` → `gap_decomp.py` → `gap_perlink.py` / `gap_repeat.py` / `gap_transform.py`;
`audit_data.py` (5 dumps) → `audit.py`, `oracle_tests.py`, `fix_real*.py`, `inject.py`, `bank_transfer.py`.
