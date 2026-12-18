# AIRUN pipeline review

> Historical AIRUN development record. Source paths, commands, measurements and local datasets refer to the predecessor checkout. See the [Dromia implementation notes](../method.md) for this branch.

Reviewed branch `codex/simplify-journal-models` at `9020546`. Source locations below are relative to src/airun (`../../src/airun/`). The four probes use local data or a temporary fixture. They leave the source runs, models and frozen reference untouched. The full existing suite passed 344 tests. No new neural inference was run.

**First fix how missing runners are represented and how completed caches are identified.** Both can change the evidence available for an event. Then remove unnecessary video work, keep frame indices at the acquisition rate and measure cold and cached runs separately.

## 1. Two journal durations depend on how the assignments are loaded

Live assignment (`../../src/airun/shoes/assignment.py#L324`) emits left and right rows only when a runner is visible. Reload (`../../src/airun/postprocess/gait_analysis.py#L2783`) creates a row with an absent mask for every missing runner and side. It also reads all cached frames regardless of the requested subset. The evaluation replay (`replay_simplified.py#L30`) uses the dense layout. Contact stabilization can fill an unknown row. It cannot update a row that was never created. This changes contact continuity before event extraction in `postprocess/gait_analysis.py` lines 551–721, 1104–1190 and 1350–1400.

I changed only which rows were supplied to the gait code. Both paths used the same archived shoe associations, shoe outlines, calibrated timing and ground, and the same pose within each method. The live layout used the keys in the original assignment JSON. R1 used archived repaired poses. Journal used frozen identity-corrected poses with tracker-free repair. This isolates one implementation difference. It does not measure a fresh production run.

| Method and assignment rows | Matched / 58 | Complete durations | Duration MAE on available pairs | Correct strike labels / 58 |
|---|---:|---:|---:|---:|
| R1 replay | 54 | 54 | 16.821 ms | 43 |
| R1 live layout | 54 | 51 | 16.830 ms | 43 |
| Journal replay | 54 | 53 | 12.186 ms | 47 |
| Journal live layout | 54 | 51 | 12.418 ms | 47 |

Each row had seven additional onsets within scored groups. The matcher used a 250 ms gate at 240 Hz across 18 annotated runner views from 14 physical runners. On the **same 51 complete contacts** in the live layout, journal reduced duration MAE by 4.412 ms versus R1, about one acquisition frame. This is a development comparison with a video reader. It cannot establish independent accuracy.

Journal changed 20 side-by-frame contact states and the event lists for runners 29, 451, 470, 511 and 251. For task 134 row 51, landing stayed at frame 369 and takeoff changed from 412 to unknown. For task 135 row 46, landing stayed at 374 and takeoff changed from 417 to unknown. R1 also lost task 135 row 47. The earlier [53-duration result](simplified-models.md#replay-against-v5) applies to replay only.

**Fix and test.** Construct one sequence per requested runner and side from the input frame indices before stabilization. Distinguish missing source frame, missing runner, missing shoe and observed noncontact. Preserve the observed state and record each inference separately. Keep missing-runner boundaries censored until a bridging rule is validated. Run both loaders on an occlusion fixture and the seven runs. Require equal state histories, event IDs, endpoints and strike labels after save/reload. Check side-and-ordinal manual overrides against their original endpoints before applying them to changed lists. Freeze the resulting policy and regenerate the paper table with denominators.

## 2. Other ways results can change silently

| Priority and location | Evidence | Change and acceptance test |
|---|---|---|
| High · MLX writer (`../../src/airun/sam31/mlx_runner.py#L98`), validation (`../../src/airun/sam31/cache.py#L222`) | A failed read breaks the loop. The writer marks the prefix complete. A synthetic three-frame video passed validation with one, two and three cached frames. Timing (`../../src/airun/timebase.py#L121`) reported the omitted tail without stopping the run. | For full-video jobs compare coverage with the independently decoded timeline before pose. Treat decode/count disagreements explicitly. Require a declared range for intentional subsets. Reject the two short fixtures and accept the full one. Include missing, duplicate and corrupted internal frame IDs. |
| High · cache creation (`../../src/airun/sam31/cache.py#L19`) | Validation checks settings, but different configurations regenerate in the same backend/video directory. An interrupted rewrite can leave mixed files. Fresh generation returns without revalidation. | Key by video and effective segmentation settings, stage in a separate directory, validate, then publish atomically. Interrupt a rewrite and verify the previous cache still works. |
| High · analysis worker (`../../src/airun/annotation/analysis_jobs.py#L450`), initial gait (`../../src/airun/pipeline.py#L533`) | The worker saves calibration. Initial gait omits it. Reanalysis (`../../src/airun/postprocess/gait_analysis.py#L1708`) checks the fingerprint and passes it. Direction fallback, measurement window and metric distances can differ even with unchanged poses. | Share one calibration loader. Compare unchanged initial and reviewed results for valid, absent and mismatched calibration, with no overrides. |
| High · finalization (`../../src/airun/pipeline.py#L604`), retry (`../../src/airun/annotation/analysis_jobs.py#L482`) | A manifest exists before optional multimodal work and provenance finish. Retry treats its existence as success and can proceed to CVAT. | Publish a final completion marker only after required outputs validate. Inject failures after the first manifest and before provenance. Resume missing work without creating duplicate tasks. |
| Medium · measurement window (`../../src/airun/postprocess/gait_analysis.py#L250`) | The exported limitation at line 338 says metrics exclude out-of-range frames. The code flags frames and summarizes retained events. The test (`../../tests/test_gait_analysis.py#L500`) explicitly preserves observable metrics. | Correct the description. If the study requires a restricted analysis, publish a separate denominator and specify the rule for events crossing a boundary. |
| Medium · entry points (`../../src/airun/annotation/analysis_jobs.py#L450`) | The UI builds the standard configuration with multimodal analysis enabled. The CLI journal option only affects CLI runs. | Persist the chosen profile on each job, display effective settings, and compare the UI and CLI manifests before pooling results. |

## 3. Where the computation goes

The seven archived runs recorded 74.48 s in segmentation, 1,691.53 s in pose and 467.51 s in refinement. Pose accounts for about 76% of these broad timers and includes assignment, registration and writing. These runs used cached segmentation and disabled repair, amodal completion and gait. They do not predict cold SAM cost or current journal wall time.

| Isolated operation | Current | Candidate | Check |
|---|---:|---:|---|
| Decode first 64 frames, run 005507 | 679.3 ms | 44.4 ms | 15.3×, identical frame hashes |
| Decode first 64 frames, run 092655 | 699.9 ms | 47.8 ms | 14.6×, identical frame hashes |
| Lower boundary and two point distances on 32 nonempty shoe masks | 443.1 ms | 48.9 ms | 9.1×, equal curves and distances |

Medians of three runs per method, alternating order, OpenCV 4.13.0 with eight threads. Decode timings omit opening and hashing. Mask timings use two floating-point probes per mask from run 005507. **These ratios apply only to the measured operations.**

### Recommended implementation order

1. **Make rendering optional.** The journal profile can request 46 videos for 14 accepted runners on a cache hit. Repair, quality and amodal analysis each request one per runner, gait requests one, and three overlays (`../../src/airun/pipeline.py#L1359`) always run. A cold MLX preview can also be overwritten at the same path. The historical runs stored 21 videos totaling 1,125 MB, 8,300 compact posterior files totaling 322 MB and 35 pose files totaling 25 MB. Add a metrics-only output option and render selected clips later. Preserve manifests, timing, pose lineage, assignments, gait and quality flags. Keep the compact maps for review workflows that consume them. Disabling full heatmaps still writes compact files at `pipeline.py` lines 832–852.
2. **Decode sequentially.** Pose (`../../src/airun/pipeline.py#L699`) and registration (`../../src/airun/pipeline.py#L794`) seek before every read and silently continue on failure. Overlays (`../../src/airun/viz/overlay.py#L114`) repeat the seeks. Share a reader that tracks the next index, seeks only on discontinuities and reports failed reads with their source index. Check consecutive, skipped, repeated and out-of-order requests. Never lower acquisition FPS to speed up rendering.
3. **Remove both blurred crops from the PMPose computation path.** PMPose (`../../src/airun/pose/pmpose.py#L123`) prepares an 81-pixel Gaussian blur, then gives the model the original frame, box and a separately prepared mask. The caller discards the crop. Registration rebuilds it for dimensions and transforms. The measured mean per build was 5.7–12.6 ms across clips, sampling 87 runner observations and three builds each. Save the integer bounds and transforms from crop construction (`../../src/airun/pose/crops.py#L27`), then register without a second RGB pass. Preserve pixel crops for consumers such as ViTPose. Test fractional boxes, clipping, degenerate boxes, affine peaks, entropy and repaired coordinates.
4. **Bound mask memory without changing selection.** The loader (`../../src/airun/pipeline.py#L235`) retains full mask stacks through 2,000 frames. A 1,017-frame pack contains **25.847 GiB** of decompressed masks by NPZ headers. Peak resident memory was not measured. The lazy path (`../../src/airun/pipeline.py#L1583`) substitutes box centers for mask centroids. Endpoint displacement differed for all 33 tracks by up to 89.23 px. No accepted IDs changed here. Compute only first and last mask centroids in both modes, with the same empty-mask fallback. Test a near-threshold track at 2,000 and 2,001 frames. Process masks by frame within a byte budget. Simply forcing lazy access risks repeated decompression through the four-frame cache during track-wise loops.
5. **Reuse shoe geometry.** In assignment (`../../src/airun/shoes/assignment.py#L133`) build the frame set once per track. Compute area and foreground coordinates once per shoe per frame, intersect only within its bounds and reuse the coordinates for both ankle distances. Crop before connected components and restore the global origin. Check empty, border-touching and disconnected masks, equal-area component ties, nonfinite ankles and final side assignments.
6. **Benchmark batching after these changes.** Default PMPose sends one box per call. The local BBoxMaskPose adapter accepts multiple boxes and masks per image. Try batches of 2 and 4 within one frame, record peak device memory and verify output order and downstream events. Keep temporal-feedback inference separate because its prior is runner-specific. In MLX, `memory_mode="off"` makes detection run every frame regardless of `detect_every`. The current runner records resolution without passing it to preprocessing. Changing either setting alone has no demonstrated saving.

### Lower-output configuration available now

The following Python configuration suppresses 43 of the 46 video requests in the 14-runner example. It also omits amodal diagnostics, which initial gait does not consume. Three overlays, quality analysis and compact posterior writes remain. Configuration construction was checked. The full run was not timed. Substitute the actual video and acquisition rate.

```python
from pathlib import Path
from airun import config, pipeline

cfg = config.AirunConfig(
    gait_analysis=config.GaitAnalysisConfig(capture_fps_override=240, draw_debug_video=False),
    auto_pose_repair=config.AutoPoseRepairConfig(
        draw_comparison_video=False, draw_diagnostic_plots=False
    ),
    quality_analysis=config.QualityAnalysisConfig(draw_debug_video=False),
    amodal_mask_completion=config.AmodalMaskCompletionConfig(enabled=False),
).journal_profile()
pipeline.run(Path("video.mp4"), cfg=cfg)
```

## Reproduction and release checks

Run from the repository root. Only the cache fixture is independent of the local v5 data and original videos. Results are saved alongside the scripts for [cache coverage](cache-coverage-results.txt), [gait paths](gait-path-results.txt), [runtime and memory](runtime-results.txt) and [crop cost](crop-cost-results.txt).

```sh
PYTHONPATH=src .venv/bin/python docs/journal-review/check_cache_coverage.py
PYTHONPATH=src .venv/bin/python docs/journal-review/check_gait_paths.py
PYTHONPATH=src .venv/bin/python docs/journal-review/runtime_audit.py
PYTHONPATH=src .venv/bin/python docs/journal-review/check_crop_cost.py
.venv/bin/pytest -q
```

For each optimization, run a solo clip and a pack with the same model, calibration and output policy. Separate empty-cache and warm-cache timings. Record wall time, peak resident and device memory, bytes written, decoded frames, pose model forward passes and seconds per runner-frame. Compare runner IDs, source timestamps, assignments, pose arrays with NaNs aligned, event endpoints, strike labels and missingness. Report accuracy changes from deliberate behavior fixes separately from speedups.
