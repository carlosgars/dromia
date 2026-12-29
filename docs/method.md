# Paper implementation

DromIA implements the paper's selected F11 + R1 system: independent-frame SAM 3.1
segmentation, PMPose-B, temporal bilateral identity correction, shoe assignment and ankle
refinement, bounded CoTracker/interpolation repair, and gait analysis from the active pose
revision and cached shoe evidence.

The expert loop creates immutable pose revisions. Metrics reference exactly one pose revision,
timebase, ground calibration, and configuration fingerprint; changing any input marks them
stale until **Generate Metrics** is selected again.

## Optional journal profiles

The default CLI and the review job launcher retain the standard F11 + R1 recipe.
Use the actual acquisition rate for each recording. These examples assume 240 Hz.

```sh
uv run dromia run video.mp4 --profile journal --capture-fps 240
uv run dromia run video.mp4 --profile minimal --capture-fps 240
```

Both profiles keep PMPose, identity correction, assignment of shoes and the final displacement
bound. They skip ankle relocation and CoTracker repair. The journal method uses the first direct
support after filtering, retains the sustained-lift takeoff trim and classifies strike from the
lowest 1.5 pixels of the sampled shoe outline. The minimal variant also omits the angle term,
marginal swap gate and ground-anchor interpolation. It bridges only short unknown gaps and
scores repair evidence using entropy normalized by the registered grid size.

The CLI writes the effective settings to `config.json`. Reviewed gait analysis reads those
settings again. The posterior archive records grid dimensions, the quality rule and its scores.
Use separate run directories for method comparisons.

## Contact endpoints beside missing footage

All profiles treat stances separated by an unbridgeable gap as separate when trimming takeoff.
A short non-contact run that ends where the footage or shoe evidence stops confirms a landing
or takeoff only if the shoe clears the extremity contact band or shows a sustained lift.
Otherwise the endpoint is censored and no duration is reported. This can lower the number of
complete contacts relative to the archived replays, which predate the rule.

## Historical development evidence

- [Mathematical assessment](journal-review/assessment.md)
- [Journal strategy](journal-review/journal-strategy.md)
- [Simplification and replay results](journal-review/simplified-models.md)
- [Pipeline audit](journal-review/pipeline-audit.md)

The archived results come from the earlier AIRUN implementation and its private evaluation
data. Its journal replay yielded 53 complete durations while the live assignment layout
yielded 51 on the same inputs. Treat these numbers as development evidence only.
Dromia has its own video reader, artifact layout and review workflow. Benchmark it separately
before making performance or accuracy claims. The archived scripts and videos remain in
the original research workspace.

## Dromia replay

[Raw output](journal-review/dromia-replay-results.txt) and [replay code](journal-review/replay_v5.py)
cover seven archived runs. To reproduce them, install Dromia and run the script from the
original research workspace root, where evaluation/pipeline_freeze/v5, runs/pipeline_freeze_v2
and the segmentation caches are available. The script checks the reference digest and identity
outputs before using the archived shoe associations. It does not rerun SAM or PMPose.

The live assignment layout preserves missing runner rows as absent. At 240 Hz both R1 and
journal matched 54 of 58 contacts. On the same 51 complete contacts the respective duration
errors averaged 16.83 ms and 12.42 ms in absolute value. Unknown rows explicitly recorded
for a visible runner are retained. The alternate dense layout is included as a sensitivity check.
