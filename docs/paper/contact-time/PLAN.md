# Contact-time paper: plan and targets

Target: *Sports Engineering* (Springer), Methodology article. Under 3,000 words of main text,
at most five figures and tables. Recheck both limits before submission.

**Main idea.** The shoe outline shows contact where it happens, at the sole. The method also
says when it cannot see enough to measure. Both claims can be tested against readers.

## Files

- `main.tex`: manuscript. Red text is missing. Blue numbers are real development values that
  must be regenerated. `\either{A}{B}` holds two wordings, chosen by the result.
- `values.tex`: every number that depends on new data.
- `references.bib`: cited works only.

## Targets

**These are planning targets, not results. Do not copy them into the manuscript.**

| Outcome | Development value | Target on new runners | Basis for the target |
|---|---|---|---|
| Readable contacts given a duration | 51/58 (88%) | at least 85% | Close to development |
| Mean absolute difference | 12.4 ms | 12 ms or less | Close to development, about 3 frames |
| Bias | not reported for this layout (-2.0 ms in the dense replay) | within 5 ms of zero | About 1 frame |
| 95% limits of agreement | not calculated | about -30 to +30 ms | Rough guess from a 12 ms mean absolute difference, assuming normal errors |
| Outline better than keypoints | not tested | at least 4 ms | One frame, an assumption |
| Duration reported although hidden | not tested | under 10% | Judgement |
| Mean absolute difference between readers | not tested | 4 to 8 ms | One or two frames, an assumption |
| Foot-strike agreement | 47/58 (81%) | about 75 to 80% | Development value is probably optimistic |

Development values come from `docs/journal-review/dromia-replay-results.txt` and
`simplified-results.txt`. They predate the occlusion fix. New data often gives worse results
than development data, so missing a target is a normal outcome and still publishable.

## If a target is missed

| Result | What the paper says |
|---|---|
| Outline is not better than keypoints | Compare both openly. Lead with occlusion and withholding |
| Large but consistent bias | Report it. Do not correct it on the test sample |
| Works only on clear contacts | State that limit as the main finding |
| Readers disagree as much as the method | The limit is what video can show |

## Before the test

1. Make first contact robust to mask noise and choose `\onsetFrames` on the development sample.
2. Build and tune the keypoint-only baseline with the same care. PMPose predicts 23 points and
   the software keeps 17. If the others include the feet, use them, since this is a fairer rival.
3. Confirm that the occlusion fix behaves well on the archived runs.
4. Have the two readers practise on development clips. Agree on written definitions.
5. Set the acceptable bias and the rule for resolving disagreements.
6. Tag the software release. Record the tag in `values.tex`.

## Test data

- About 30 new runners, ideally from more than one race or location. If bias varies between
  runners with a standard deviation of 15 ms (an assumption), the 95% interval is about
  plus or minus 5 ms. Replace this with the variation measured in development.
- Side view at 240 frames per second, with isolated and overlapping runners.
- Ethics decision and image permissions before collection or reuse.
- Force plates for a small subset, if available.

One row per contact and reader:

`video, runner, side, first_frame, last_frame, visibility, strike, reader, notes`

- `visibility`: `clear`, `partial` or `hidden`
- `strike`: `rearfoot`, `midfoot`, `forefoot` or `unclear`
- Leave a frame blank when it cannot be read. Do not guess.
- List inspected intervals without contact in a separate file.

Run the frozen system once on the test videos. If a software error forces a rerun, record what
changed and report it.

## Still to write

- Supplement: full settings, side-correction equations, ground anchors, order of contact rules,
  matching procedure and results per runner.
- Figure 1b, Figure 2 and Figure 3.
- The original race year. The thesis says 2023, but archived names contain `20241201`, the date
  of the 2024 race.
