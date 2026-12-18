# DromIA | Simplified models

> Historical AIRUN development record. Source paths, commands, measurements and local datasets refer to the predecessor checkout. See the [Dromia implementation notes](../method.md) for this branch.

**Branch** `codex/simplify-journal-models` · **Source baseline** `210a0e2`

Use **journal** for the next field test. Keep **minimal** for experiments. The standard command retains its previous model choices. Shared fixes for missing data, geometry and provenance apply to all profiles. The exact archived thesis comparator is v5 R1. The standard CLI defaults already disabled ankle relocation before this branch, so rerunning the standard CLI does not recreate R1.

## Running a new video

From the repository root with the usual local model setup, substitute the input path and the actual acquisition rate. The examples assume 240 Hz capture.

```sh
.venv/bin/airun video.mp4 --profile journal --capture-fps 240
.venv/bin/airun video.mp4 --profile minimal --capture-fps 240
```

For programmatic use, call `cfg.journal_profile()` or `cfg.journal_profile(minimal=True)` on an existing AirunConfig. Both return a copy. Effective values are saved in the run manifest. Individual settings can be changed independently for ablations. Use separate runs for each comparison. Manual event overrides are keyed by side and event number, which can change when detection changes.

| Stage | journal | minimal |
|---|---|---|
| Bilateral identity | Four-state sequence decoder and original marginal check | Viterbi path only, no angle-change term. Uncomputed probabilities stored as NaN |
| Shoe masks | Assign to runners and sides for gait, skip ankle relocation | Same |
| Pose quality | Original peak and entropy heuristic for comparison with v5 | Entropy concentration on each actual grid, independent of other runners |
| Repair | Detect unstable intervals, coalesce bilateral anomalies, interpolate, enforce the knee and ankle step bound. No CoTracker | Same |
| Ground | Interpolate stance anchors, extrapolate with the shared slope | Single shared slope with separate shoe intercepts |
| Contact gaps | Historical gap closing and fragment merging | Bridge short unknown gaps only, with no observed opposite contact. No long merge |
| Onset and takeoff | First direct support after filtering. Retain the sustained-lift takeoff trim | Same |
| Strike | Lowest 1.5 pixels of sampled shoe boundary, oriented by travel direction. Rearfoot at or below 0.34 and forefoot at or above 0.66 | Same |

The fixed band changes the region used for classification. The detector still uses the strict and extremity support tests. The observed contact sequence is kept separate from temporally inferred states. The stricter gap rule fragments stances in this sample, which is why the recommended profile keeps the historical gap logic. For a raw direct-run comparison set `gap_policy="none"` and `trim_takeoff=False` with direct onset. The minimum run filter still applies.

## Replay against v5

**Scope of the table.** The [pipeline audit](pipeline-audit.md) found that replay inserts unknown rows when runners disappear. Reproducing the live assignment layout on the same inputs gave 51 complete journal durations and 12.42 ms mean absolute error. Resolve this difference before quoting the replay table as a production result.

Run `.venv/bin/python docs/journal-review/replay_simplified.py` from the repository root. The script (`replay_simplified.py`) reads the local v5 freeze, original run directories, segmentation cache and normalized v2 reference. It checks the reference digest and reproduces all 33 archived identity paths and identity-corrected coordinates before reusing shoe assignments. It recomputes tracker-free repair, the fitted ground, detections, timing, strike labels and one-to-one matching. It uses 240 Hz and the historical 250 ms assignment window. It does not rerun neural inference. The test suite also exercises each live pipeline profile with mocked models.

| Result | Archived R1 comparator | Journal |
|---|---:|---:|
| Matched initial contacts out of 58 | 54 | 54 |
| Extra onsets within scored groups | 7 | 7 |
| Complete matched durations | 54 | 53 |
| Initial contact mean absolute error | 14.97 ms | 10.34 ms |
| Duration mean signed error, automatic minus reader | +11.57 ms | −1.97 ms |
| Duration mean absolute error, available cases | 16.82 ms | 12.19 ms |
| Duration mean absolute error, same 53 reference contacts | 16.75 ms | 12.19 ms |
| Strike agreement out of 58 eligible contacts | 43 | 47 |
| Mean normalized pose error, equal weight per reviewed runner | 0.00384141 | 0.00383453 |

One reference changed in each direction. Only R1 matched task 135 row 47. Only Journal matched task 141 row 70, with a censored endpoint. This explains why the earlier fixed-pair experiment produced a different count. Across the common complete contacts, the reduction in absolute duration error is approximately 1.1 acquisition frames. The [full results](simplified-results.txt) include the timing-by-region comparison and independent changes to the ground and gap rules. The minimal gait row isolates those gait changes on the journal pose. It does not measure the complete minimal profile, which changes identity and quality and would require new assignments.

These are development data from 14 physical runners. The timing reference is a non-specialist video reading. There are no reference forefoot strikes. Extras are counted only within reference-bearing runner and side groups. The 5,870 pose coordinates are model-assisted observations from four runners. The comparison cannot establish external accuracy, three-class validity, general detector precision or runtime savings.

## What to inspect

- **Gait JSON** records the active contact policy, original observations, inferred sources, query x, ground heights, fitted anchors and actual strike region, sample count and fraction. Reconstruct a fit with `GroundLine.from_summary(runner["ground_lines"][side])`. The linear fit statistic describes the summary line. The bounded slope applies outside anchor support. A missing fit remains unknown.
- **Pose archives** record grid dimensions, the repair quality score, selected quality measure and initial versus final repair flags. The historical quality measure uses a fixed entropy reference size. The experimental score uses 1 − H / log(height × width) on normalized maps with zero mass contributing zero entropy. Missing and one-cell grids give unavailable scores.
- **Geometry** withholds angles for degenerate segments, guards against singular projections, respects the calibrated travel axis and records the frame used for each landing projection. Missing projections cannot cause a jump over an intervening step. Missing source frames censor contact endpoints. A missing neighbour or scale cannot turn a finite coordinate into a NaN during displacement enforcement.

Before making an accuracy claim, lock the configuration and test on unseen recordings with independent blinded readers and explicit coverage of zero-event intervals.
