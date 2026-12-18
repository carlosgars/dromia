# DromIA | Mathematical review for journal submission

> Historical AIRUN development record. Source paths, commands, measurements and local datasets refer to the predecessor checkout. See the [Dromia implementation notes](../method.md) for this branch.

**Decision for the authors.** Keep temporal left–right correction and selective repair as the main methodological contribution. Test an automatic path with interpolation and a displacement bound, leaving ankle relocation and CoTracker as ablations. Put the strongest new analysis on how the choice of initial-contact frame affects foot strike and joint angles. Resolve the ground model and strike definition before polishing the prose.

This is a technical review of Carlos García Sancho's September 2026 UNED thesis, *DromIA: A Computer Vision System for Running Gait Analysis From Crowded Sagittal Marathon Footage*, and the AIRUN working tree. Page numbers refer to printed pages, two less than the PDF viewer's page numbers. Code paths are relative to the repository root, and line numbers refer to the reviewed working tree. The replay (`replay.py`) and [numerical output](replay-results.txt) accompany this review. All new comparisons are exploratory development analyses.

## 1. Decisions in order of importance

|Priority|What to change|Evidence and acceptance test|
|---|---|---|
|Before submission|Write the ground estimator as a piecewise function. Save its anchors.|The published straight line misses the actual ground by more than the strict clearance in 9/54 matched initial-contact frames. Require reconstruction of every saved ground height from exported parameters.|
|Before submission|Describe and log the actual foot-strike rule, including the fallback.|51/54 classifications used a 1.5 px band at the bottom of the shoe. Recreate each position and label from the binary mask and exported branch.|
|Before submission|Distinguish initial repair intervals from final displacement enforcement.|The latter added 138 flags across the two pose runs. Eighty-five were scored coordinates that moved. Show both masks and protect finite observations.|
|Before submission|Correct the quality-score interpretation and record its input map.|The entropy divisor assumes a fixed grid. The maps have variable crop dimensions. Reproduce the historical score first and ablate a replacement separately.|
|Before submission|Reconcile scoring scope, partial contacts and table generators.|The seven extra detections are conditional on annotated side groups. One matched alignment has no valid phases. Two saved summaries disagree with the thesis.|
|Next experiment|Compare F10 plus interpolation and bound against R1.|The simpler path retained 5,870/5,870 coordinates and all 54 matched alignment frames. Its mean hides 86 worsened points. Evaluate paired harms, runtime and new runners.|
|Next experiment|Separate timing from classification and replay both end to end.|The first direct frame gave lower IC error and five fewer correct strike classifications with pairings held fixed.|
|Next experiment|Try removing the marginal gate, then the knee-angle change term, individually.|The gate changed no states on the four complete pose tracks. Removing the angle term changed seven scored frames on one runner. Retest shoe assignment whenever identities change.|
|For a validation claim|Collect independent, blinded references grouped by physical runner and recording.|The current four-runner pose set is model-assisted. The 14-runner gait set contains no reference forefoot strikes. Expert summaries cover two runners without matched event IDs.|

The thesis already distinguishes development evidence from independent validation, warns that marginals are uncalibrated, and acknowledges the limitations of comparing opposite legs. Preserve those distinctions. The most useful changes are to make the executable definitions visible, test which components earn their complexity, and measure downstream consequences.

## 2. Evidence and scope

The frozen chain of evidence is in evaluation/pipeline_freeze/v5 (`../../evaluation/pipeline_freeze/v5/`). I used its configuration, predictions and comparisons, the underlying seven exact-native runs in `runs/pipeline_freeze_v2/`, the v2 normalized gait reference identified by the v5 hash, the physical-runner mapping, and the assigned SAM masks. The similarly named paper-experiment v2 **prediction** summary has 46 matches. Mixing it with v5 would change the results. The mechanism comparison (`../../evaluation/pipeline_freeze/v3_mechanism_ablations/summaries/compact_pose_results.csv`) is an older output. I reconstructed interpolation from v5 and obtained the same published aggregate.

**Reproduction checks.** The script verifies the frozen configuration and gait reference hashes, pose axes, original F10 state paths and coordinates on the four pose runners, and the pre-cap flag mask on all seven runs. It reconstructs the original 54 pair identities, the R1 knee-alignment frames, and all 54 continuous strike positions and classes from masks. It reuses stored neural outputs, tracker results, ground heights and assignments. It does not retrain, repeat neural inference, refit all ground functions, or establish new ground truth. The existing 121 tests in the 11 relevant suites passed. These checks cover the sampled behaviour. The full application was not exercised.

**Terminology.** IC is the first contact frame, KA the operational knee-alignment frame, and TO the final contact frame. F00 is decoded PMPose. F10 corrects bilateral labels. F11 adds shoe-based ankle relocation. R1 adds CoTracker-assisted repair, interpolation and the final displacement bound. Shoe assignment remains necessary for gait when ankle relocation is disabled. Normalized pose distance uses a fixed median height per runner, while temporal decisions use a frame-specific box height.

## 3. What can be removed with the least risk?

### 3.1 Replayed results

Four runners, 1,496 reviewed runner-frames, 5,984 possible knee and ankle coordinates. Of those, 5,870 have a finite reference across 1,473 runner-frames. All rows below retain every scored coordinate. Distances and PCK are calculated per runner, then averaged equally. KA uses the same 54 R1 contact windows and correspondences for every row, with the frame of minimum normalized horizontal knee separation recomputed.

|Configuration|Mean normalized distance ↓|PCK 2% ↑|PCK 5% ↑|KA MAE, ms ↓|
|---|---:|---:|---:|---:|
|F00|0.026240|89.11%|92.36%|12.96|
|F10|0.008779|93.52%|96.85%|12.96|
|F11|0.008384|93.57%|96.95%|12.96|
|F11 + interpolation|0.004899|95.38%|98.67%|5.09|
|F11 + tracker and interpolation|0.004873|95.46%|98.67%|5.09|
|F11 + interpolation and bound|0.003869|96.13%|99.26%|5.09|
|R1, full system|0.003841|96.21%|99.26%|5.09|
|**New replay, F10 + interpolation and bound**|**0.003835**|**96.27%**|**99.26%**|**5.09**|

The locked R1 windows isolate the pose contribution to KA. F00 and F10 need not generate the same shoe assignments if the complete pipeline is rerun. Rerun the whole gait branch before reporting detection performance for a new configuration.

- **Keep temporal correction.** F00 to F10 removes approximately 66.5% of the mean normalized distance. Every runner improves. Runner 36 accounts for about 60% of the sum of the four reductions. Excluding that runner still leaves a mean reduction of about 0.0093. The framewise comparison in Table 2 is useful because it isolates the value of temporal coupling.
- **Test removing ankle relocation from automatic inference.** Only six scored coordinates change before repair. They all improve against the reviewed labels, yet removing the step changes which observations later trigger repair. The final result therefore cannot be predicted by adding isolated stage gains.
- **Make CoTracker optional for automatic repair.** Holding F11 and the bound fixed, it reduces mean normalized distance by 0.0000276, approximately 0.0104 px in runner-balanced mean pixel distance. Table 3's 97 changed, annotated tracker coordinates give a useful diagnostic with 77 improvements and 20 deteriorations. Selecting only changed points answers a different question from the benefit across all points. Preserve the tracker for testing difficult occlusions and expert propagation.
- **Keep interval detection, quality evidence and the displacement bound for now.** Applying the bound alone to F10 lost 18 finite predictions. Removing quality from F10 plus interpolation and the bound lost four. Those variants fail the coverage check despite tempting PCK values. A finite-coordinate guard is needed before comparing them again.

The new configuration differs from R1 at 128/5,870 locations. It moves 42 closer and 86 farther from the reference. The small mean advantage is driven by magnitudes. It is not evidence of superiority or equivalence. The individual means below show how close the configurations are.

|Runner ID|0 (A)|16 (B)|36 (C)|537 (D)|
|---|---:|---:|---:|---:|
|R1|0.0039694|0.0067688|0.0037267|0.0009007|
|F10 + interpolation and bound|0.0039897|0.0067069|0.0037591|0.0008824|

**Implementation decision.** Add a named experimental configuration using the F10 coordinates, the same source quality arrays, newly detected flags and bilateral coalescing, no tracker candidates, interpolation enabled, and the existing cap. Keep R1 frozen. Compare failure severity, side assignment, angles, coverage and wall time on unseen recordings before choosing a new default. No speedup was measured here.

### 3.2 A mathematical reason why the KA result behaves this way

In §3.6.1 the objective is $|x_L-x_R|/h_t$. Swapping the two knees merely reverses the sign inside the absolute value. Ankle relocation changes neither knee. Therefore, for fixed boundaries, finite support and heights, **F00, F10 and F11 must give the same KA**. This follows from the definition. It does not show that temporal correction failed. Side-specific angles and shoe assignments can still change. Repair moves coordinates, so it can change KA. In this sample all five changed KA frames were reproduced by interpolation alone.

## 4. Pose pipeline, equation by equation

### 4.1 Detection, tracking and canonical pose — §§3.3–3.4, Table 7

The runner filter uses detection count, clip coverage, absolute horizontal centre displacement divided by frame width, and mean score. This is a selection model. A runner visible for a short time is less likely to enter the evaluation. Report counts for detected tracks, retained tracks, explicit evaluation overrides, assigned shoes and evaluable events. Distinguish a fragment from a physical runner. The PMPose versus ViTPose comparison changes both model and mask input. It cannot isolate the effect of mask conditioning.

The MLX path constructs the imported SimpleTracker and calls it on detections. In the installed implementation it greedily takes the largest remaining box IoU above or equal to 0.30, removes both candidates, ages unmatched tracks, and assigns new IDs to unmatched detections. It has no best-versus-second ambiguity margin. Replace “ambiguous detections remain unmatched” with the actual threshold and new-ID rule. Pin the evaluated dependency version and check it against the cached run before attributing behaviour to that version.

PMPose supplies a decoded coordinate and a spatial map. Keep them separate. The code maps native probabilities by the affine centre and scale into a **runner crop**, uses bilinear sampling and normalizes. A map with no support or an unrepresentable peak becomes uniform. The original decoded coordinate is retained. The model's temporal-feedback hook requires the temporal model variant. A nested enabled flag in a manifest does not activate that hook for the evaluated PMPose-B.

**Trace.** `src/airun/sam31/mlx_runner.py:38–48,89,158`, `mlx_vlm/models/sam3/generate.py:46–111` in the installed environment, `pipeline.py:1290–1339`, `pose/pmpose.py:217–220`, `probability/heatmaps.py:175–245`. All subsequent source paths start under `src/airun/`.

### 4.2 Four-state temporal correction — §3.5.1, Appendix A.1, pp. 18–19

**Keep the chain and shorten the equations.** Let $s_t=(k_t,a_t)$ be the two binary swap flags, $m_t=k_t+a_t$, and $c_t=\|s_t-s_{t-1}\|_1$. With the hip and ankle vectors from the knee, $u=H-K$, $v=A-K$, define $\phi=\operatorname{atan2}(u\times v,u\cdot v)$. For nonzero segments the internal angle is $\theta=|\phi|$ and signed bend is $b=\sin\phi$. Let $d_i$ be the sign of the median reliable raw bend for side $i$, retaining the existing positive tie and empty-set convention. Write $[z]_+=\max(0,z)$.

For the evaluated zero limb-length weight, the following energy is the negative of Appendix A.1's score up to a state-independent constant. Differences are between adjacent candidate states. Sum finite terms only.

$$
E = \lambda_0m_1+\sum_{t=1}^T\left(\lambda_I m_t+
 \frac{\kappa_d}{2}\sum_i[-d_i b_{ti}]_+^2\right)
 +\sum_{t=2}^T\left(\lambda_s c_t+\frac12
 \left[\kappa_x\sum_j\frac{\|\Delta x_{tj}\|_2^2}{h_t^2}
 +\kappa_\theta\sum_i(\Delta\theta_{ti})^2
 +\kappa_b\sum_i(\Delta b_{ti})^2\right]\right).
$$

|Coefficient|Equivalent original settings|Value|
|---|---|---:|
|$\lambda_0,\lambda_s$|$\log((1-p)/p)$ for initial and transition swap probabilities of 0.01|4.59512 each|
|$\lambda_I$|$0.35\log(0.72/0.28)$|0.33056|
|$\kappa_x$|$1/0.035^2$|816.33|
|$\kappa_\theta$|$0.8/(22\pi/180)^2$ in radians|5.426|
|$\kappa_b$|$0.7/0.28^2$|8.929|
|$\kappa_d$|$1/0.22^2$|20.661|

The scale and weight in every quadratic appear only as $w/\sigma^2$. Keeping both as freely adjustable parameters duplicates a degree of freedom. Retain the original values in the replication file and use the combined coefficients in the article. The angle and bend terms are related nonlinear functions of the same geometry. Their penalties differ, especially near extension and when bend sign reverses. Removing one is a model change. Replacing both with a naive difference of signed angles is unsafe around the $-\pi,\pi$ boundary.

A single swapped pair for $L$ interior frames costs $2\lambda_s+L\lambda_I$ relative to unchanged labels, before geometry. For ten frames that is approximately 12.50. This explains the trade-off between persistence and returning to the model's labels. Both the frame rate and duration of an error matter. If comparing rates, start by replaying the same clips at 240, 120 and 60 Hz with matched timestamps. Rescale time windows in seconds and test velocity thresholds separately.

**Inference.** Minimize $E$ by Viterbi. Under $P(s_{1:T}\mid X)\propto\exp(-E)$ compute state marginals by forward–backward. Apply the decoded nonzero state only when its marginal is at least 0.5. This last operation may break path optimality, as the thesis already states. Adding a constant to all energies preserves both MAP and marginals. Multiplying all energies by a positive constant preserves MAP but generally changes marginals and the final gate. Move the standard recursion to a citation or supplement. Calling the output a calibrated anatomical probability would require independent evidence.

**What the replay says.** All variants below keep the swap and original-label priors. Except for the first ablation, they keep the same marginal gate. Values describe the pre-shoe stage only.

|Change from F10|Mean normalized distance|Frames with different applied state among 1,473|
|---|---:|---:|
|None|0.008779|0|
|Remove marginal gate|0.008779|0|
|Remove angle change|0.008379|7|
|Remove signed-bend change|0.009030|4|
|Remove bend direction|0.011300|19|
|Keep position and direction only among geometric terms|0.009365|17|
|Keep position only among geometric terms|0.015632|85|

The gate made no changes even across the full sequence arrays for these four runners. Viterbi alone is the first candidate for a faster decoder if marginals are unnecessary elsewhere. Retain the gate in the historical description. All of the mean improvement without angle change was in runner 16. Test that ablation separately. Removing direction is poorly supported. The framewise baseline uses the same runner-level bend direction estimated from the clip, so call it independent **decisions** with shared clip statistics.

**Numerical repairs.** A zero-length segment currently gives a spurious 90° angle through denominator flooring. Mask it as missing for geometry. Log how many valid position and angle pairs support each transition. With missing data, omitting costs can benefit states with less evidence. Use a shared valid support across competing permutations as a sensitivity check. Under horizontal reflection the cross-product sign flips. The fixed positive fallback lacks that symmetry. When no reliable bends exist, try a zero direction weight. Test reflection, no motion, missing runs, coincident joints, perfect bilateral swaps, a one-frame swap and exact ties. Compare all 16 transition scores, paths, marginals and gated outputs before merging an algebraic refactor.

**Trace.** `postprocess/temporal_biomechanics.py:144–236,238–315,369–526`, `evaluation/pipeline_freeze.py:700–760`. The implementation computes limb statistics although their evaluated score weight is zero. Skip that computation only when its diagnostic outputs are unused.

### 4.3 Shoe ownership and ankle relocation — §3.5.2, Appendix A.2

**Assignment.** For shoe fragment $s$ and runner $r$, let $T_{sr}$ be their co-visible frames with positive shoe area. The score is a pooled pixel ratio, not the mean of frame ratios.

$$
O_{sr}=\frac{\sum_{t\in T_{sr}}|M^S_{ts}\cap M^R_{tr}|}
{\sum_{t\in T_{sr}}|M^S_{ts}|},\qquad
D_i=\operatorname{median}_{t}\left[\frac{\min_{y\in M^S_{ts}}\|A_{ti}-y\|}{h_{tr}}\right].
$$

Select the largest positive overlap with at least three supporting frames and a 0.02 lead. For the selected runner, compare the two medians over frames where **both** distances are finite. Require three such frames and a difference of at least 0.01 in normalized units. A tie is unresolved. Multiple fragments assigned to the same runner, side and frame are resolved by nearest finite ankle distance, then track ID. The older framewise assignment and two-state stabilizer are alternative paths.

**Weakness.** Larger visible masks weigh more, support sets differ by runner, and ankle coordinates help select the shoe that then influences that ankle. This is correlated evidence. Keep track-level assignment and report support, fraction left unresolved, conflicts and label switches. Compare the pooled score with a frame median only if size dominance appears in reviewed failures. Use a held-out audit of ownership and anatomical side. A detection ID can fragment or change ownership.

**Why the relocation threshold matters.** Write $x_0$ for the rounded decoded coordinate, $x_*$ for the crop-grid MAP candidate and $L$ for registered PMPose mass. With $d$ the shoe-mask distance, the ideal compatibility is $S=0.35+0.65\exp[-d^2/(2(0.04h)^2)]$. The implementation uses a 5-mask L2 distance transform and clips the exponential to $[10^{-4},1]$. Thus $0.350065\le S\le1$. Ignoring the tiny denominator floor when displaying the following ratio,

$$
\frac{Q(x_*)}{Q(x_0)}
=\frac{L(x_*)}{L(x_0)}\frac{S(x_*)}{S(x_0)},\qquad
\frac{S(x_*)}{S(x_0)}\le 2.857.
$$

A fivefold gain in $Q$ requires $L(x_*)/L(x_0)\ge 1.750325$ when the original mass is positive. If the decoded point were already the registered grid maximum of $L$, relocation would be impossible. Furthermore, the 1.25 compatibility test requires $S(x_0)\le0.8$, so an original point inside the mask cannot move. **The rule selects cases where the registered map already favours another pixel and the shoe agrees.** It does not show that the shoe alone corrected a competing peak. The difference between optimized coordinates and map peaks is plausible. The [ProbPose paper, §3](https://openaccess.thecvf.com/content/CVPR2025/papers/Purkrabek_ProbPose_A_Probabilistic_Approach_to_2D_Human_Pose_Estimation_CVPR_2025_paper.pdf#page=4) describes expected-OKS decoding. Verify the evaluated adapter and crop registration for the six actual cases before attributing their cause.

**Exact simplification.** For MAP and the ratio tests, use $W=LS$, $x_*=\arg\max W$, $W_*\ge5\max(W_0,\epsilon\sum_x W_x)$ and $S_*\ge1.25S_0$. This retains the normalized denominator floor. Keep the same rounding, crop validity, normalization fallback and tie order. Compute normalized $Q$ only if needed for entropy, display or persistence. In a separate ablation compare the original decoder, unweighted map peak, current rule, and no relocation after full repair. Log raw and candidate $L,S,Q$, the unweighted grid peak and the eventual repaired coordinate. The extra control isolates a change of decoder from added shoe information.

**Trace.** `shoes/assignment.py:124–322,429–442`, `pipeline.py:920–1036`, `probability/priors.py:39–47` and `probability/posterior.py:56–73`.

### 4.4 Pose quality and selective repair — §3.5.3, Appendix A.3

**The entropy divisor is a concrete discrepancy.** The current index is approximately

$$
q_{tk}=\tfrac12\left(P_{tk}/\max(P_{\max},10^{-6})+
\operatorname{clip}_{[0,1]}(1-H_{tk}/\log 49152)\right).
$$

The paper calls $\log(192\cdot256)$ the maximum entropy of the mapped distribution. The maximum for a normalized map on $N$ cells is $\log N$, attained by the uniform map. The registered maps vary by crop. In the 010701 run, frame 12 of runner 0 has a 287 × 88 spatial array, and frame 141 of runner 16 has 402 × 279. The same uniform distribution concept receives positive sharpness on a small crop and clipped zero on a large crop. The peak normalization uses the maximum over the loaded array, including other joint types and runners. A sharp unrelated joint can therefore alter the balance between peak and entropy. Median thresholding on a sum does not generally cancel that change.

**Historical wording.** Call 49,152 a fixed reference size used by a heuristic concentration index. State that the score is compared with 0.75 of the runner-joint median. For the next version, test $1-H/\log N$ on a common native grid or on the actual valid support, with $N>1$, normalized mass, $0\log0=0$ and explicit unavailable-map handling. Prefer one concentration statistic if it retains coverage. Keep the score separate from presence or correctness probability. Test uniform, point-mass and resampled copies, plus a runner processed alone and in a mixed batch. Removing quality without fixing the cap lost four locations in the replay.

**Source lineage.** The freeze reads quality from the source run's posterior archive while using F11 coordinates. The inspected 010701 source has ankle relocation disabled. In the live pipeline an accepted relocation can replace its posterior map before entropy calculation. Record the exact map source and label permutation used by each configuration. Either freeze pre-relocation quality for all arms or regenerate it for each arm and label that comparison explicitly. Store peak, actual cell count, entropy, normalization group and a checksum.

**Triggers and anchors.** A brief algorithm is clearer than presenting this as one probabilistic model.

1. Open a knee or ankle anomaly for box exit with $0.05h$ padding, a jump over $0.08h$ with low quality, or entry into a bilateral collapse below $0.025h$ with a large jump on either side. At least two large shoulder/hip jumps can trigger a mixed pose across the configured eight joints.
2. Seek three-frame stable blocks. Individual anchors require finite acceptable observations, internal steps at most $0.05h$ and knee/ankle separation at least $0.08h$. If two anchors do not bracket a gap of at most 24 frames, the detector can still flag the seed. A separate bilateral pass uses unflagged finite pairs, internal step limits and the **0.025** separation threshold. It seeks a direct assignment shorter than the crossed one by at least 0.03 times mean endpoint height. These are different tests. The 24-frame bound constrains searches and does not by itself prove a universal maximum for every merged span.
3. For eligible tracker segments, require finite immediate neighbours, a visible endpoint with confidence at least 0.5 and final error at most $0.05h$. With tracked points $z_t$ and anchors $x_l,x_r$, use $a=(t-l)/(r-l)$ and $z_t+(1-a)(x_l-z_l)+a(x_r-z_r)$. Apply visibility, box and anchor-path checks, including the $0.12h$ path tolerance. Fill remaining runs by $(1-a)x_l+a x_r$ between nearest finite points, or hold the one available endpoint. Label holds separately.
4. The cap iteratively reinterpolates both endpoints of excessive steps across all knees and ankles, then projects residual violations forward. The actual projection is $\hat x_t=\hat x_{t-1}+\Delta\min(1,0.08h_t/\|\Delta\|)$ for nonzero $\Delta=x_t-\hat x_{t-1}$. This is a directional feasibility heuristic. It is not a minimum-change solution. A reverse replay is a useful diagnostic.

**Observed scope.** In the two pose runs there are 13 tracked objects, of which four have reviewed coordinates. The 1,036 final flags and 232 retained tracker points are run-wide counts across configured joints. Initial flags total 898. The cap adds 138, with 117 measurable nonzero displacements between finite positions and 85 moves in the scored reference. Replace “frames outside selected intervals remain unchanged” with “initial repair preserves unflagged points, then a separate knee and ankle displacement check may expand the repaired region.” The method code also labels projection as interpolation. Split provenance into detector, gap fill, reinterpolation and projection, and measure final displacement from the pre-repair pose.

**Failure and smaller alternative.** The cap tests array bounds when selecting its immediate endpoints, without ensuring that both coordinates are finite. Interpolating a finite point with NaN can erase a valid prediction. Reproduce the failure on runner 537, frames 812–813, using F10, no quality and interpolation plus cap. Add a synthetic sequence with a missing point beside a jump. Never overwrite finite data with a nonfinite candidate. Split at missing values and treat unavailable heights explicitly.

For protected anchors $l,r$, any path satisfying the bound must have $\|x_r-x_l\|\le\sum_{t=l+1}^r0.08h_t$. In the absence of other constraints this is sufficient too. Allocate the straight segment proportionally to cumulative step budgets, $a_t=\sum_{u=l+1}^t h_u/\sum_{u=l+1}^r h_u$. Each step then obeys the limit and both anchors stay fixed. If infeasible, flag the interval for review or explicitly relax an automatic anchor. This proposed replacement changes behaviour. Compare it against the current cap for boundary motion, coverage and true fast swings.

**Trace.** `pipeline.py:284,327–393,1024–1036,1539–1545`, `evaluation/pipeline_freeze.py:1099–1125`, `postprocess/auto_pose_repair.py:206–353,355–498,559–659,685–777,815–990`.

## 5. Gait branch, equation by equation

### 5.1 The exported ground line cannot reproduce contact — §3.6.1 and Table 7

The lower curve uses the largest connected shoe component, the lowest pixel of each occupied column and up to 80 sampled columns. Image $y$ increases downwards. A frame's query $x_b$ is the median horizontal location of sampled points within one pixel of the bottom. Temporal peaks of the median-filtered bottom trajectory define candidate stance anchors, using a local 94th percentile, preferentially away from the image edge. A spatial envelope is the fallback. At 240 Hz the shortest same-foot cycle is $\operatorname{round}(120\cdot240/260)=111$ frames.

For each eligible side fit the median pairwise slope through the anchors, clip to $\pm\tan(2^\circ)$, and take the median across sides for runner slope $m$. Let $b_s=\operatorname{median}_i(y_i-mx_i)$. **The numerical query is usually not $mx+b_s$.** For sorted anchors with distinct horizontal support, the code uses

$$
g_s(x)=
\begin{cases}
y_1+m(x-x_1), & x<x_1,\\
y_i+(y_{i+1}-y_i)(x-x_i)/(x_{i+1}-x_i), & x_i\le x\le x_{i+1},\\
y_n+m(x-x_n), & x>x_n.
\end{cases}
$$

With one anchor the line passes through it. With degenerate support the implementation falls back to the stored linear parameters. Define a duplicate-$x$ policy and mark missing fits unavailable. The 2° bound applies to the shared extrapolation slope, not the interpolated segments. The reported linear fit quality describes the summary line. It cannot certify the interpolated function.

**Measured consequence.** I reconstructed $x_b$ from the assigned binary masks and compared the saved ground height with the exported $mx_b+b_s$ at each matched IC. Absolute discrepancy was 0.161 px median and 11.842 px maximum. In 9/54 it exceeded the strict tolerance. This documents a reproducibility issue. It does not imply nine detection errors.

**Fix.** Save ordered anchors, fit source, query convention, slope, interpolation and extrapolation policy, support and actual per-frame $g_s$. Make the serialization round trip return identical heights. Compare the current function with the single shared-slope line on a full event replay. A true straight line would be easier to publish, but both timing and strike must be retested. The current detector compares every column to a scalar evaluated at $x_b$. Changing to a separate $g_s(x)$ per column is another ablation.

**Trace.** `postprocess/gait_analysis.py:69–96,310–339,564–644,729–912,1882–1900`. The R1 JSON exports the linear summary without its anchors.

### 5.2 Direct contact, missing evidence and time refinement

Let $O$ denote the sampled lower boundary, $d=g-\max_O y$ the clearance, $C_e=\{(x,y)\in O:y\ge g-e\}$, $f_e=|C_e|/|O|$ and $p_e$ its direction-corrected horizontal position. For valid inputs, the direct detector can be written as

$$
d\ge -b\quad\land\quad
\big[(d\le e_s\land f_{e_s}\ge0.04)\lor
(d\le e_w\land f_{e_w}\ge0.15\land p_{e_w}\in[0,0.34]\cup[0.66,1])\big]
$$

where $e_s=\max(0.002h,0.5)$, $e_w=\max(0.01h,3)$ and $b=\max(0.015h,4)$ are pixels. Strict support takes priority. The wider rule uses the same class boundaries as strike prediction. Changing these thresholds can change **which events exist**, so an isolated classifier sweep would miss part of the effect.

**The temporal order matters.** Initially missing masks are unknown. Gaps up to 0.10 s between positive observations can overwrite observed negatives as well as unknowns. Same-foot fragments with onset separation below 111 frames can also merge when no opposite contact intervenes. Absence of observed opposite contact can reflect missing evidence. Short groups below 0.04 s are removed. A later pass searches backward up to 0.075 s, using the earliest frame within $0.015h$ under the observation-count condition or the frame after the last qualifying bottom peak. Takeoff is trimmed using a sustained rise in the bottom trace. The first qualifying lift frame remains the last contact. The 0.08–0.50 s plausibility rule is a separate quality test. Document this order as pseudocode.

**Simplification to test.** Preserve observed positive, negative and unknown as immutable evidence. Keep a second sequence of inferred states with reasons. Test bridging unknowns only against the historical rule, then test removing the long merge. Use clips with known flight, an opposing contact inside a gap, missing masks and track boundaries. Report the effect on false merges, splits, censored events and global flight. Define IC and TO only with observed negative neighbours, as the code does. Keep a boundary-censored interval available without assigning a full duration.

**Trace.** `postprocess/gait_analysis.py:657–726,1104–1290,1326–1429,2093–2135`.


### 5.3 The dominant strike rule is absent from Appendix A.5

For lower boundary $O$, take the horizontal mean of $C_e$, normalize by the full sampled span, then orient by travel direction. In symbols, $u=(\bar x_C-x_{\min})/\max(1,x_{\max}-x_{\min})$, with $p=u$ for rightward travel and $p=1-u$ for leftward travel. Classify rearfoot (RFS) at $p\le0.34$, forefoot (FFS) at $p\ge0.66$, otherwise midfoot (MFS). The important question is which $C_e$ is used.

The code first reuses a stored position from the contact test. The broad position is selected only when the extremity rule passes and strict contact fails. Otherwise the strict position may be retained even below the contact-support threshold. If no position exists, the code tries **another tolerance**, $e_f=\max(1.5,d+1.5)$ pixels. This branch is missing from Table 7. When $d\ge0$,

$$
y\ge g-e_f=g-(g-y_{\max}+1.5)=y_{\max}-1.5.
$$

The fitted ground cancels **for this position calculation at a fixed frame**. On the integer pixel curve, this selects the bottom row and the row immediately above it. The ground can still influence which frame becomes IC. If fewer than two curve samples or no usable region is available, withhold the class.

**Direct evidence.** The binary-mask replay reproduced 54/54 saved positions and classes. Of these, 51 used the fallback, all with nonnegative clearance, and three used the extremity position. None used the strict position. The 51 had a stored contact fraction of zero because that field describes the earlier support test. This does not mean they had no visible shoe. They accounted for all 43 correct predictions. The other three are too few to compare branch accuracy. The strike record should expose the actual chosen region and sample count.

**A controlled timing check.** I kept each reported stance and its reference pairing, moved IC to the first direct frame inside that stance, and recomputed strike from that frame's mask. The 54 matches all had such a frame. No pairing or ground model was refit.

|Conditional analysis|Signed IC difference|IC MAE|Correct among 54|RFS correct / 24|MFS correct / 30|
|---|---:|---:|---:|---:|---:|
|Reported onset|−9.88 ms|14.97 ms|43|24|19|
|First direct frame within the reported stance|+3.86 ms|10.65 ms|38|23|15|

Eleven labels changed. At the direct frames, 33 used the wider extremity position and 21 the strict position. Thus the comparison changes the sampling time **and** which support rule is active. It cannot isolate either cause. It also cannot estimate how many events a detector without backward extension would miss.

**Next test.** Cross two onset policies (historical refinement, direct onset) with two strike policies (historical region selection, fixed bottom band). Keep the ground model and other event settings fixed. On the same labels, also sample at annotated IC as a diagnostic control for timing, without using it at inference. Record coverage, position, margin to the nearest class boundary, region sample count, confusion matrix, duration bias and downstream angle availability. Do not select thresholds on the eventual test runners. A fixed bottom band is simple but sensitive to a single low pixel and scale. Stress-test erosion, one-pixel outliers, horizontal reflection and partial outsole visibility.

**Trace.** `postprocess/gait_analysis.py:665–706,1174–1290,1357–1362,1406–1413,1882–1945`. Travel direction defaults to first-to-last hip-centre motion with calibration fallback when displacement is weak (`157–184,1973–1981`). Mixed-pose repair can alter hips. The invariance of strike to repair therefore assumes unchanged direction and shoe assignments. Log and freeze direction across arms or explicitly compare it.

### 5.4 Temporal measurements — §§3.6.1–3.6.2, Appendix A.4

Use the half-open interval $[t_0,t_2)$ with $t_0=\tau(IC)$, $t_1=\tau(KA)$ and $t_2=\tau(TO)+\delta(TO)$. Then

$$
(T_{\rm contact},T_{\rm pre},T_{\rm post})=1000(t_2-t_0,\ t_1-t_0,\ t_2-t_1).
$$

This compact form preserves the final contact frame. At 240 Hz one frame is 4.1667 ms. For IC 10, KA 12 and TO 14, the counts are 5, 2 and 3. Use timestamps for variable-duration data. Rename the two operational phases “IC to knee alignment” and “knee alignment to end of contact” in tables. The current computation does not observe a force transition or the maximum knee flexion angle.

KA minimizes horizontal separation normalized by current box height. The earliest frame breaks ties. If the minimizer is an endpoint, code retains the alignment frame but withholds phases. A low-quality event can also suppress phases. A position minimum caused by overlap at a boundary may have little biomechanical meaning. Compare the current rule with the first sustained sign change of the signed knee difference, with explicit abstention when no crossing exists. Keep both definitions distinct and test agreement with blindly annotated alignment. A sign-change rule would depend on reliable bilateral identity.

**New timing analysis.** The matched gait annotations contain all three frame indices. They permit a direct duration comparison without a new expert measurement. Errors below are automatic minus annotated, with equal weight per matched event. Phase comparisons require emitted values on both sides. The reference uses the same operational frame convention.

|Quantity|Pairs|Mean signed difference, ms|MAE, ms|Median absolute, ms|Max absolute, ms|
|---|---:|---:|---:|---:|---:|
|IC|54|−9.88|14.97|12.50|137.50|
|KA|54|−0.15|5.09|4.17|91.67|
|TO|54|+1.70|4.32|4.17|12.50|
|**Contact duration**|54|**+11.57**|**16.82**|16.67|133.33|
|IC to KA|53|+11.24|16.27|12.50|133.33|
|KA to contact end|53|0.00|4.72|4.17|20.83|

For constant frame duration $e_{\rm contact}=e_{\rm TO}-e_{\rm IC}$. Calculate per-pair differences before absolute values. Subtracting MAEs is invalid. The mean signed difference follows from the two signed endpoint means. Most of the positive duration bias comes from early IC. A KA mean near zero hides a 91.67 ms miss. In task 124, left event 0, IC and KA are both frame 111, versus reference 116 and 133. The phase values are correctly withheld. In task 130, left event 1, IC is 33 frames late while KA and TO are one frame late. Inspect both clips blind to the predictions before changing an algorithm or a label.

**Flight and cadence.** Keep three-valued contact. Flight requires both feet explicitly negative, continuous source frames and observed bounding states within the activity window. Never substitute same-foot swing for global flight. For cadence, use $60{,}000\,k/\operatorname{median}(D_k)$ with milliseconds and $k=2$ for valid consecutive L–R–L or R–L–R triples. Only when none exist use $k=1$ for adjacent opposite sides. Preserve evidence counts, the two-contact extrapolation label and the raw value outside 100–260 steps/min. An overlapping pair of cycles shares events. Report the duration and derived cadence together. Changing the upper cadence bound also changes contact merging and ground-anchor spacing.

**Trace.** `postprocess/gait_analysis.py:1326–1429,1484–1557,2031–2135,2144–2210` and `timebase.py`. The historical matched timing analysis uses calibrated acquisition time, not the slightly different media FPS stored in some files.

### 5.5 Angles and step length — §§3.6.4 and 3.6.6

For nonzero vectors write $\alpha(u,v)=\operatorname{atan2}(|u\times v|,u\cdot v)$ in degrees. The knee uses $\alpha(H-K,A-K)$, the tibial angle uses $\operatorname{atan2}(|K_y-A_y|,|K_x-A_x|)$ in degrees, and the foot–tibia angle uses $\alpha(f,K-A)$ with the outsole vector $f$ oriented along travel. The fitted outsole axis uses iterative residual rejection, at least 12 px horizontal extent, RMSE at most 2.5 px, and local consistency within 10° with at least three valid axes in a five-frame window. An angle with the horizontal loses the forward/backward sign. It cannot be directly scored against the expert's verbal categories.

**Isolate frame-selection sensitivity.** I sampled the same automatic R1 trajectory at its IC and at the annotated IC. This controls the pose estimator. The following differences measure how much the chosen frame changes the output. They do not measure error against a manual angle. The rationale is consistent with [Mundt et al., 2024](https://onlinelibrary.wiley.com/doi/10.1111/sms.14693).

|Angle|Available at both frames|Mean absolute change|Median absolute change|Max absolute change|
|---|---:|---:|---:|---:|
|Internal knee|54/54|4.61°|2.24°|77.57°|
|Tibia to horizontal|54/54|4.59°|2.81°|39.92°|
|Foot to tibia|38/54|3.49°|2.26°|36.77°|

For the next study, annotate angles at the same event frames. Separate the pose contribution at reference IC from the additional shift caused by automatic IC. Export the reason for every withheld angle and show available counts alongside angle differences.

**Step length.** Let $z_i=H[x_i,y_i,1]^\top$ for the image-to-ground homography. Use $X_i=z_{i1}/z_{i3}$ for a longitudinal first axis and $100|X_{i+1}-X_i|$ in centimetres for adjacent opposite-foot events. Guard the denominator and retain a signed displacement check against travel direction. The code uses a near-ground centroid with broad clearance and penetration bounds. This differs from the strike-region centroid. If unavailable, it searches through TO or up to ten frames when TO is missing. Require the projected point inside the calibration area with the implemented 0.05 m margin and record the actual sampled frame.

**Order of operations matters.** The current code removes contacts without projected points before pairing. In L–R–L–R with only the first and fourth projections available, it can report a three-step displacement as one step. Build adjacent pairs in the full ordered contact sequence first, require opposite sides and two valid projections, then calculate distance. Include the four-event example as a regression test. In the six R1 tracks with reported step lengths I inspected, the endpoint pairs were adjacent. This is a prospective failure mode. Validate the homography with independent ground distances at several positions and report sensitivity to corner perturbations. Four fitting corners cannot independently establish accuracy.

**Axis selection.** In `distance_record`, a configured world-y direction selects y. Otherwise a larger transverse displacement can override even an explicit world-x setting. With world-x and displacements (0.20, 0.30) m the code would report 30 cm instead of 20 cm. Always honour the calibrated axis and flag implausible lateral movement separately. The six available R1 pairs have dominant world-x motion, so this issue does not change those values.

**Trace.** `postprocess/gait_analysis.py:389–490,697–726,1291–1325,1432–1481,2345–2401,2486–2560,2656–2680`.

### 5.6 Expert correction — §3.7 and Appendix A.6

Separate a trusted edit from a tracker seed. Under current defaults an ordinary changed point can become trusted above 0.5 px. Material lower-limb tracker corrections require at least 3 px and exclude merely accepted points. The active selector limits anchors per runner and joint to six. Tracking uses ±24 frames. Connected anomaly, review status and visible-track gates restrict propagation. Identity inference and smoothing can change the centre used for the dynamic prior.

The proposal can be described by a weighted score $\log L+w_D\log D+w_M\log M+w_G\log G+w_E\log E$ for stored evidence, dynamic centre, local motion, limb geometry and contralateral separation. Factors are floored numerically and unavailable optional terms are omitted. The code can return the predicted centre when the map is absent. A later length projection can move the maximizer. Call the output a review proposal and distinguish the score maximum from the final constrained coordinate. Enforcing constant 2D lengths can suppress legitimate projection changes. Compare a soft tolerance with the hard projection. Test that all reviewed coordinates remain bitwise unchanged and proposals stop when tracking fails.

The current paper can move the details to supplementary material. A separate study should compare correction only, tracker proposals and full conditioning on held-out hidden landmarks, measuring harmful propagation, corrections per minute and final error. Do not infer time savings from the existence of the interface.

**Trace.** `annotation/propagation.py:31–40,95–173,242–258`, `annotation/human_conditioning.py:39–76,158–234,601–645,720–831,937–1003,1112–1183`.


## 6. Evaluation and claims — §§5–7 and Appendix D

### 6.1 Pose agreement and the reference

The paper's runner-balanced definitions are appropriate for the stated descriptive target. Let $I_r$ be the finite reviewed locations, $h_r$ the fixed median valid height on that runner's evaluation frames and $e_{rj}=\|\hat x_{rj}-x_{rj}\|/h_r$. Report

$$
\bar e=\frac1R\sum_r\frac1{|I_r|}\sum_{j\in I_r} e_{rj},
\qquad
\mathrm{PCK}(\alpha)=\frac1R\sum_r\frac{\#\{j\in I_r:e_{rj}\le\alpha\}}{|I_r|}.
$$

Include missing predictions as failures for all-reference PCK. For mean distance report available-case counts and compare on common support if outputs differ. Do not silently drop difficult observations. The freeze scoring contract includes PCK@0.10. The thesis uses 0.02 and 0.05. Recompute from the row-level distances, document when those thresholds were chosen, and preserve the original metric in the supplement.

**Main validity risk.** Exactly 3,412/5,870 F00 predictions and 3,728/5,870 R1 predictions equal the reviewed coordinates in both float32 components. These are geometric coincidences, not an edit-history reconstruction. They are consistent with retaining model suggestions. They cannot establish accuracy or quantify annotation bias. Preserve all points for the development analysis. Selecting only edited locations would change the target again. For a test set, draw frames without conditioning on model failure, independently mark landmarks on unassisted images, record visibility and obtain a duplicate blinded subset. Include difficult occlusions as a separately identified stratum. Report within-runner quantiles and large errors, plus an identity error rate on pairs sufficiently separated to distinguish sides.

**Trace.** `evaluation/pipeline_freeze.py:2048–2061,2298–2347,2374–2399,2538–2556`, `evaluation/mechanism_ablations.py:356–395` and v5 `predictions/pose_predictions.csv`.

### 6.2 Matching and denominators

The chronological matching objective is sound. Within each task, runner and side maximize the number of ordered pairs satisfying $|t_p-t_r|\le W$, then minimize their summed absolute IC offsets. It is an assignment rule, separate from a tolerance for reporting acceptable timing. On the same acquisition clock the dynamic program reproduced every original pair.

|Window|Paired|Missed references|Extra predictions in scored groups|IC MAE on pairs|
|---|---:|---:|---:|---:|
|25 ms|53|5|8|12.66 ms|
|50 ms|53|5|8|12.66 ms|
|100 ms|53|5|8|12.66 ms|
|250 ms, reported|54|4|7|14.97 ms|

The lower error for smaller windows comes with dropping the 137.5 ms case. Do not optimize the window on these results. Keep 250 ms for replication and report the sensitivity. For additional clarity give the fraction of all 58 references matched within a prespecified accuracy tolerance.

**A scope issue worth resolving before a reviewer finds it.** The scoring loop only creates groups containing an eligible reference. Of 88 R1 predicted onsets, 61 fall in these groups, two are mapped to task 138, right side, frames 571 and 726, outside such groups, and 25 have no mapped task. Seven extras is correct **inside the scored groups**. The others cannot be called false positives without negative annotation coverage. Define an observation mask for runner, side and time, including explicitly inspected zero-event intervals. Iterate over all covered groups. Exclude predictions in unobservable intervals with reason codes. Only then describe event precision as detector performance. Within the current groups the descriptive ratios are 54/58 reference coverage and 54/61 paired predictions.

Give both contact-weighted and runner-balanced timing summaries. Mean absolute IC, KA and TO differences are 14.97, 5.09 and 4.32 ms per matched contact, versus 13.38, 4.00 and 4.33 ms when first averaging within each of 14 matched physical runners. Keep paired views together when splitting data. With this amount of development data show individual effects and leave-one-runner-out sensitivity. In a larger independent sample, obtain uncertainty by resampling physical runners with all their observations intact, and account for shared recording conditions. For agreement limits use matched repeated measurements and a repeated-measures approach such as [Bland and Altman, 2007](https://www.tandfonline.com/doi/abs/10.1080/10543400701329422). Do not use the unmatched expert means for this purpose.

**Strike.** Preserve 43/58 agreement overall and 43/54 conditional on a prediction. Report 24/26 RFS and 19/32 MFS recall including misses, with no FFS recall estimate. The two missing predictions per reference class should be visible in the matrix. Ten MFS contacts became RFS. To test the three-class claim collect independent FFS examples and record ambiguous human labels. Keep the runner-mode analysis exploratory. Its 10/14 overall and 10/11 decisive agreement answer different questions. More observed contacts and paired views give some runners more evidence.

**Trace.** `evaluation/paper_experiments.py:1268–1312`, `evaluation/pipeline_freeze.py:1398–1510`, `evaluation/runner_footstrike.py:36–44,113–198`, mapping (`../../evaluation/runner_footstrike/v1/physical_runner_mapping.csv`) and original comparison (`../../evaluation/pipeline_freeze/v5/comparisons/gait_event_comparisons.csv`).

### 6.3 What can stay in the comparison tables?

- **Two sagittal views.** $|\bar y_{L,\mathrm{left\ leg}}-\bar y_{R,\mathrm{right\ leg}}|$ combines view, leg, event selection and genuine asymmetry. The two views can be similar even if both share a timing bias. Keep the three profiles as feasibility examples, with counts per metric. No valid paired step length exists. To estimate a camera effect, synchronize the views and compare the same anatomical leg at the same contacts. The categorical CSV (`../../evaluation/paired_views/v2/reports/categorical_comparison.csv`) and thesis correctly mark B's left view tied. The paired-view digest (`../../evaluation/paired_views/v2/results_digest.md`) incorrectly says all three agree.
- **Expert measurements.** The paper's descriptive comparisons use per-side means, modes and median cycles. The v5 expert digest (`../../evaluation/pipeline_freeze/v5/summaries/expert_descriptive_digest.md`) describes first observations, three available step lengths and a 654.17 ms cycle for A. R1 event data support two available sides for A and C and A's **656.25 ms** median, yielding **182.86 steps/min**, as in Tables 12–13. The digest contains hard-coded numerical prose in `evaluation/pipeline_freeze.py:1967–1989`. `scripts/build_expert_descriptive_comparison.py:23–65` also selects first observations. Replace both reporting paths with a single function returning the contributing event IDs, summary type, count, value and missing reason.
- **Do not force additivity across different samples.** In Table 11 C's left contact mean is 209.72 ms across three contacts. The two phase means sum to 208.33 ms across two. Explain the differing support, or give a second contact mean restricted to complete phases. Keep cadence beside cycle duration as its reciprocal transformation. Avoid taking the first complete global flight as representative of an entire recording. If preserving it for historical comparison, label it as such.
- **Claims.** The four expert-side contact differences are all positive, 15.08–31.72 ms. Highlight this directional discrepancy alongside the matched development bias of +11.57 ms. The two sources have different samples and reference definitions, so they cannot be pooled. “Close correspondence” in the abstract needs a named metric and denominator. Avoid positioning expert review as validated labour saving.

## 7. A smaller article and a reproducible revision

### Suggested main result

> On four runners with model-assisted pose references, temporal bilateral correction reduced the runner-averaged normalized knee and ankle distance from 0.02624 to 0.00878. In an exploratory replay, selective interpolation and a displacement bound after correction gave 0.00383, compared with 0.00384 for the full system. Both produced identical knee-alignment frames within the same 54 matched contact windows. In the separate gait development analysis, initial contact was detected 9.88 ms early on average and contact duration was overestimated by 11.57 ms. These findings motivate independent evaluation of a simpler pipeline and of how contact timing affects strike classification.

Use this only after coauthor review, with the new replay identified as post hoc. Keep the full R1 system as the historical reference. A suitable main research question is whether temporal identity correction and selective repair improve lower-limb trajectories and the events derived from them. A second question is how robust the shoe-derived measurements are to onset selection. Place the expert interface, view profiles and unmatched expert summaries in a short feasibility section or supplement.

### Editing map

|Current text|Revision|
|---|---|
|§3.2 and Figure 1|Show fixed shoe assignments, pose repair and the travel-direction dependency. Mark tracker and relocation as optional only for the new configuration.|
|§3.5.1 and A.1|Use the compact energy, one sentence on dynamic programming, the gate rule and a coefficient table. Move recursions and implementation tolerances out of the main text.|
|§3.5.2, A.2 and Figure 2|Show the unweighted grid maximum separately from the decoded point. Report the two likelihood and compatibility ratios for the illustrated relocation.|
|§3.5.3 and A.3|Name both anchor tests, variable crop dimensions, one-sided holds and the global cap. Distinguish initial and expanded repair flags.|
|§3.6.1, A.5 and Table 7|Add piecewise ground, support and fallback equations, order of temporal edits, actual sampling at IC and missing-state rules.|
|§3.6.2, A.4 and Figure 3|Use the three timestamps, inclusive TO convention, phase availability and a separate global-flight definition.|
|§§5.1.2, 7.6 and Appendix B|Reconcile “influence cannot be established” with “used for parameter selection.” Record known adjustments, including strict clearance, and state what remains unknown.|
|Tables 2–5|Retain original comparisons. Add the no-relocation/no-tracker arm, coverage and changed-point counts, duration errors, and the timing-versus-strike diagnostic.|
|Tables 6 and 9–13|Keep separate units and denominators. Label ties, censored events and descriptive comparisons. Generate every number and narrative from the same structured summaries.|

### Execution order and stop conditions

1. **Archive the reference.** Snapshot the evaluated working files and dependencies, effective parameters, native-output checksums, clip-to-source mapping, assigned masks, calibration, references and table-generation code. The v5 configuration points to revision `21e05d37`. Its Git tree does not contain the current repair or freeze modules. The current HEAD during review was `b9e7c77` with local changes. Neither hash alone reconstructs the full experiment. The thesis names the 2023 event while several cache paths contain `VID_20241201`. Check the original capture records and the relationship between clips and parent recordings. Filenames alone cannot date footage.
2. **Make reporting changes without changing predictions.** Add branch identifiers, anchors, grid shape, event provenance and phase exclusions. Check every v5 table against machine-generated rows. Require identity of coordinates, matches, classes and counts before moving to new models.
3. **Repair correctness on a new branch.** Protect finite points, enforce temporal adjacency for spatial distances and honour the configured travel axis. Test exact boundaries, masked negatives, nonconsecutive frame IDs, zero vectors, unknown directions and missing calibration. Publish the difference from frozen v5 separately.
4. **Run isolated comparisons.** Start with F10 plus interpolation and bound, then change the gate and angle term one at a time. Compare the historical versus linear ground model. Cross the two timing and two strike choices from §5.3. Recompute assignments whenever identity changes, refit events, rematch, recompute angles, duration and coverage. Record per-runner harm, catastrophic tails, GPU/CPU time and tracking failures. Do not call two configurations equivalent from close rounded means.
5. **Lock the system before independent evaluation.** Obtain a distinct recording group with different runners and conditions. Predefine primary outcomes, acceptable degradation and precision with the biomechanics team, using repeat annotations to estimate viable margins. Have two blinded reviewers mark common events, difficult landmarks and strike classes, including FFS, with adjudication and unobservable intervals recorded. Match expert measurements by runner, side, event and frame. Size the study by runner-level variability and desired precision, not the number of pixels or frames. If those references are unavailable, submit a development and feasibility study with the corresponding claim limits.

### Reproduce this review

From the repository root, with the existing environment, local caches and run manifests available, execute

```sh
.venv/bin/python docs/journal-review/replay.py
```

The script reads local data and prints results. It makes no external calls or changes to the production code. Full paths stored in the source manifests may need rebasing on another machine. The [saved output](replay-results.txt) contains the per-runner results and assertions are in the script (`replay.py`). Keep all source videos, masks, identifiers and annotation records within the project's approved data-access arrangements.

The focused test run used `.venv/bin/pytest -q` on the files in `tests/` named `test_temporal_biomechanics.py`, `test_auto_pose_repair.py`, `test_shoes.py`, `test_gait_analysis.py`, `test_pipeline_freeze.py`, `test_paper_experiments.py`, `test_human_conditioning.py`, `test_timebase.py`, `test_probability.py`, `test_runner_footstrike.py` and `test_view_comparison.py`.
