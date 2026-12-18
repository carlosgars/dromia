# DromIA | From a marathon video to a defensible contact time

> Historical AIRUN development record. Source paths, commands, measurements and local datasets refer to the predecessor checkout. See the [Dromia implementation notes](../method.md) for this branch.

**Recommendation for the authors · 16 December 2026**

Target **Sports Engineering (Springer), Methodology** first. Develop one measurement paper around ground contact time from crowded race footage. Use foot strike to show why the choice of frame matters. Before submitting, freeze the simplified method and evaluate it on unseen runners. If fresh footage is unavailable, the defensible alternative is an explicitly exploratory methods paper with a second blinded reading of the existing clips and complete scoring of observable intervals.

**Working title**
*Estimating ground contact time from side-view video of runners in crowded marathon races*

**Question**
How closely do automatic contact durations agree with frame-by-frame video annotations, and how much does the rule for selecting the first contact frame change that agreement?

**Why this question earns a paper.** A shoe can approach the road before the image provides direct evidence of contact. The system can backdate contact from its motion. That decision also determines which shoe outline the system sees when it assigns a strike type. On the existing recordings, the timing error and the classification result depend on different parts of that decision. A reader can use this finding to design a measurement procedure even if they never install DromIA.

## 1 · Choosing a journal

| Decision | Sports Engineering | Proceedings of the IMechE, Part P, Journal of Sports Engineering and Technology |
|---|---|---|
| Editorial fit | [Scope](https://link.springer.com/journal/12283/aims-and-scope) explicitly includes computer vision and sports instrumentation. Lead with the computational measurement problem. | [Scope](https://journals.sagepub.com/home/pip) covers sports technology, processes and instrumentation. Lead with field use, reference agreement and operating limits. |
| Submission | **Methodology**, under 3,000 main-text words, five figures and tables combined. Abstract 150–250 words. Captions, abstract and references excluded from main count. [Springer instructions](https://link.springer.com/journal/12283/submission-guidelines) | **Original Research Article**, normally up to 5,000 words and ten illustrations. Unstructured abstract 150–200 words, at least five keywords, Sage Vancouver references. [Sage instructions](https://journals.sagepub.com/author-instructions/PIP) |
| What would change the choice? | Use **Research article** if a new study of how occlusion or onset choice affects error across recordings becomes the main contribution. Plan for at most 4,000 words and ten figures and tables combined. | Put Part P first if the team can benchmark a usable instrument, including repeatability, operator effort, camera setup, failure rates and comparisons with a reference across conditions. Its 1,500-word Short Communication would squeeze out critical scoring details. |

Prepare one manuscript and submit sequentially. Use the regular Springer route. The relevant [computer vision collection](https://link.springer.com/collections/iggefhfgaa) is closed. The journal’s [editorial on preparing a paper](https://link.springer.com/content/pdf/10.1007/s12283-020-00335-w.pdf) is useful for framing a specific engineering purpose and quantifying error. Use the current instructions for article categories.

### What comparable papers tell us

- **Springer.** A [single-camera walking study](https://link.springer.com/article/10.1007/s12283-023-00419-3) tested one processing choice, video frame interpolation, and reported different gains in precision for timing and angles. A [football study](https://link.springer.com/article/10.1007/s12283-026-00549-4) compared detected events with tracking and manual records. For DromIA, make visibility, event definitions and downstream errors central. The [running field study](https://link.springer.com/article/10.1007/s12283-025-00522-7) also makes systematic differences between instruments a substantive result.
- **Part P.** The [OptoGait running study](https://journals.sagepub.com/doi/10.1177/1754337120977409) separates reliability and criterion agreement. The [sprint timing study](https://journals.sagepub.com/doi/10.1177/17543371231203440) illustrates why highly correlated instruments can still disagree. The [automated table tennis study](https://journals.sagepub.com/doi/full/10.1177/17543371231171433) shows room for vision systems when the authors evaluate the sporting decision itself. For this audience, add a repeated reading and an operating guide with measured limits.
- **Novelty boundary.** Prior [smartphone running work](https://pmc.ncbi.nlm.nih.gov/articles/PMC9866353/) already estimated contact time and strike location on a treadmill. [Research on human video readings](https://www.sciencedirect.com/science/article/pii/S0966636215000326) already considers frame selection and strike pattern. The contribution worth testing is how contact inference and visible shoe geometry interact in crowded competition footage. Quantify crowding before claiming robustness to it. Avoid priority claims.

These are selected precedents, not a systematic review or evidence of acceptance probability.

## 2 · What to take from the hockey article

[Dehghan et al., 2026](https://link.springer.com/article/10.1007/s12283-026-00559-2) report a proof of concept for estimating individual planar velocity from a panning side-view camera. Springer labels it an Original Paper. I could verify the public abstract and article record. The full text requires subscription access, so the comparison below concerns the reported evidence and makes no assumptions about unpublished details or exact section order.

| What the authors demonstrate | The DromIA equivalent |
|---|---|
| A specific sporting quantity motivates the whole system. Closing velocity remains a future application. | Specify the contact interval of an identified foot. Keep injury interpretation, coaching recommendations and general gait assessment outside the claim. |
| Tracking changes reduce identity switches from 172 to 53 over 100 three-second clips. Rink localization connects image coordinates to velocity. | Show a shoe assignment through overlap, a direct contact and a backdated contact. Count wrong-runner or wrong-side assignments on labelled clips. Show which errors affect duration. |
| A synchronized overhead drone provides a separate velocity comparison across 16 skating trials. The authors report 8.33% mean percentage error. | Compare duration on the same steps against independent readers. If claiming agreement with force-defined contact, add a synchronized instrumented subset and specify its contact threshold. |

The most valuable borrowing is the **separate check of the final measurement**. Human review of the same imagery can establish agreement with visible contact. It shares the camera’s blind spots. The hockey percentage is specific to its outcome and protocol and supplies no target for running.

## 3 · The result that changes the paper

The [v5 replay](replay-results.txt) uses the frozen full system, R1. A non-specialist annotated the videos without seeing model output. Of 60 contacts, 58 met the existing joint eligibility criteria across 14 physical runners. Earlier use in tuning cannot be ruled out. Treat them as development observations. For a duration study, reassess eligibility independently of strike visibility and knee alignment.

**Start with coverage.** The original system matched 54/58 contacts, missed four and supplied seven extra predictions within the scored groups. Another two mapped detections outside those groups and 25 unmapped detections need coverage adjudication. Overall detector precision remains unknown. The 250 ms matching window establishes correspondence. Tightening it to 25, 50 or 100 ms drops the same 137.5 ms onset discrepancy and leaves 53 pairs.

**Then explain the error.** With first and last visible contact frames i and j, duration in milliseconds is 1,000 × (j − i + 1) / 240. One frame is 4.17 ms. The signed duration error is the last-frame error minus the first-frame error. The original first frame averaged 9.88 ms early and the last averaged 1.70 ms late. Together these explain the 11.57 ms overestimate, allowing for rounding. Last-frame mean absolute error was only 4.32 ms. This is why onset deserves the next experiment.

### New exploratory comparison

I held event matches, stance windows, last frames, masks, ground estimates and direction fixed. I compared the reported onset after backward refinement with the first frame inside that stance passing the direct shoe–ground test. At both frames I recomputed two strike rules. The original selects a region using ground thresholds and a fallback. The simple version always uses the lowest 1.5 pixels of the visible shoe outline. Both use the same direction and class boundaries.

| Onset used on the same 54 pairs | Onset mean absolute error | Duration bias | Duration mean absolute error | Correct strikes, original region rule | Correct strikes, fixed band |
|---|---:|---:|---:|---:|---:|
| Reported | 14.97 ms | +11.57 ms | 16.82 ms | 43/54 | 43/54 |
| First direct evidence | 10.65 ms | −2.16 ms | 12.19 ms | 38/54 | 46/54 |

![Changes in duration error per runner and strike agreement under both region rules](contact-sensitivity.png)

*Figure for the authors. Each row represents a physical runner. Parentheses give matched contacts. The right panel shows how the direction of the strike result depends on the region rule. Both panels use the same frozen matches.*

- **Timing.** Duration was closer on 40 contacts, tied on five and farther on nine. Average absolute error fell for 11 runners, tied for one and rose for two. Giving each runner equal weight changes the means from 15.42 to 9.72 ms. Omitting each runner in turn leaves a contact-weighted reduction of 3.61–6.29 ms. This range describes sensitivity to individual runners.
- **Strike.** At the reported frame, 51/54 classifications used the fallback. For those cases the ground height cancels out of the selected region. At the direct frame the original rule instead used 33 wide regions and 21 strict regions. Changing frames therefore also changes the region used. With the band held fixed there were five gains and two losses. Removing one runner can erase the net gain. No intrinsic timing-versus-classification trade-off is established.
- **What can be claimed.** Original strike agreement is 43/58 across eligible contacts and 43/54 among matches. Show 24/26 rearfoot and 19/32 midfoot including misses. There were no reference forefoot strikes. The 46/54 result is a post hoc comparison conditional on successful original matching. The fixed pixel band may be fragile to image scale and stray pixels.

The 4.63 ms mean duration improvement is about **one frame**. Reader disagreement and practical tolerance will determine whether that matters. Re-running event discovery could also change coverage. Do not replace the original results with the best exploratory combination.

## 4 · Manuscript plan for Springer

Use the current four research questions (`../paper/paper_v1_sections_latex/02_introduction.txt`) as source material. Promote the timing part of the second question. Retain the first only where it explains tracking failures. Set aside the paired-view and expert-summary questions. Reconcile the writing dashboard (`../paper/control/paper_status.md`), which still points to a provisional venue and v3, with the frozen v5 evidence (`../../evaluation/pipeline_freeze/v5/`) before drafting results.

| Section | Words | Argument and content |
|---|---:|---|
| Introduction | 350 | Introduce the difficulty of observing a particular foot in a race. Position against single-runner studies. End with the duration question and secondary strike analysis. |
| Methods | 1,150 | Recording, eligibility by endpoint, ethics and independent reading, 300. Runner and shoe association, 150. Ground function, direct evidence, temporal edits and duration, 350. Strike region and abstention, 100. Matching, paired comparisons and uncertainty, 250. |
| Results | 600 | Coverage first. Then timing agreement and variation across runners. Finish with the crossed comparison and a failure case. Separate development from any new test cohort. |
| Discussion | 550 | Explain the bias, why the region changes and whether a frame matters. Discuss visibility, pixel scale, repeated observations, the shared camera and absent forefoot cases. Give the analyst a rule for referring ambiguous events to review. |
| Conclusions | 100 | One paragraph defining the supported setting, measured error and remaining uncertainty. |
| **Main body** | **2,750** | Leaves room under the limit. Add abstract, keywords, counts, acknowledgements, statements and declarations, and references per the instructions. |

### Five display items

1. **Figure 1 — What counts as contact?** One anonymized sequence with shoe outline, ground, reported onset, first direct evidence, reader onset and last contact. Add a failure through overlap. Use diagrams if image permissions are uncertain.
2. **Table 1 — Which observations contribute?** Physical runners, recordings, views, visible intervals, exclusions by endpoint, missed contacts, extra predictions and abstentions. Separate development and test columns.
3. **Figure 2 — How large are the disagreements?** Plot signed duration difference against mean duration, identify runners and mark the largest miss. Add first- and last-frame differences in a second panel. Use a repeated-measures approach for agreement limits if estimated.
4. **Table 2 — Does simplification cost coverage?** For each complete detector show matches, misses, extras, bias, median absolute error, mean absolute error and runner-balanced uncertainty. Keep same-pair diagnostics separate.
5. **Figure 3 — Why can the strike conclusion reverse?** Adapt the figure above using locked test results if collected. Include the full confusion tables with missed and withheld cases in the supplement.

**Keep in the supplement.** Piecewise ground anchors, detector pseudocode, thresholds, missing-state handling, direction, timebase, matching sensitivity, per-runner errors and the exact pose configuration. The four-runner model-assisted pose experiment is useful technical context. A simpler correction plus interpolation and displacement bound preserved all 54 knee-alignment frames in fixed windows, yet worsened 86 individual coordinates. It does not demonstrate a contact-time benefit.

**Cut from the article.** The interface tour, annotation propagation, unmeasured labour savings, full angle catalogue, cadence, calibrated distance, two unmatched expert summaries and three opposite-leg view comparisons. Avoid leading with 10/11 decisive runner classifications. That result excludes three runners. A future pose paper would need independently labelled trajectories and a downstream comparison that actually depends on repaired coordinates.

### If submitting to Part P

Use *Field evaluation of a video system for measuring ground contact time during marathon running*. Retain the same timing endpoint. Expand to about 4,200 words with a camera setup diagram, a repeated annotation study, a comparison with an independent instrument if available, an error breakdown by visibility and a runtime table including manual intervention. Put the measured conditions under which an analyst should accept or review a result in the discussion. Collect the missing operational evidence before using this framing.

## 5 · The next experiment, in priority order

1. **Make the method reproducible.** Export every ground anchor and the region actually used. The saved line alone misses the implemented ground by more than the strict tolerance at 9/54 matched onsets. Reproduce all historical positions and retain the original branch as a comparator. See the [mathematical audit, sections 5–6](assessment.md).
2. **Freeze the comparison.** Run the original and a direct-onset detector from complete sequences. Keep the same shoe assignments initially, then run each final pipeline end to end. Preserve missing masks separately from observed flight. Count events with no direct evidence. Cross both onset choices with both region rules. Add a simple baseline such as first and last direct support in unextended runs. Predefine allowable loss of coverage, an error tolerance useful to analysts, and handling of ties and censored contacts.
3. **Invest first in new reference labels.** Reserve untouched recordings with new runners. Keep paired views together. Two trained readers independently mark every observable side and interval, including zero-event periods, blind to system outputs. Record uncertainty, visibility and overlap before comparing results. Label onset, last contact and strike separately. Retain both readings before adjudication. Include forefoot contacts if making a three-class claim. A new reading of old clips only estimates reader effects.
4. **Evaluate all attempts.** Within each runner, recording and side, maximize ordered one-to-one matches then minimize total onset discrepancy. Report coverage and the fraction of all eligible contacts measured within the prespecified duration tolerance alongside errors on matches. Compare algorithms on shared contacts too. Estimate uncertainty by physical runner, accounting for shared recordings. Plan sample size from the desired precision of the paired difference and between-runner variation. For repeated agreement limits see [Bland and Altman](https://www.tandfonline.com/doi/abs/10.1080/10543400701329422).
5. **Choose the claim before submission.** If the simpler rule preserves coverage and meets the agreed error criterion on unseen runners, lead with simplification. If it loses events, report the cost and retain the original where justified. If differences are small relative to reader disagreement, lead with observability and uncertainty. Resolve capture metadata, institutional ethics approval or waiver, consent and publication permissions, data access, funding, conflicts and substantive AI assistance. The existing ethics draft (`../paper/paper_v1_sections_latex/09_ethical_considerations.txt`) describes blurring but leaves the institutional determination to be documented.

## 6 · Draft abstract for the existing evidence

*Development study only. Replace the results with the locked evaluation if conducted.*

Estimating how long a runner’s foot remains on the ground is difficult when other runners obscure the shoe. We developed a method that tracks runners and shoes in side-view marathon video, estimates the local ground position and identifies contact intervals from shoe motion and shape. A reader who had not seen the automatic results annotated footage recorded at 240 frames per second. The system matched 54 of 58 eligible contacts from 14 runners. Across matched contacts, automatic durations averaged 11.6 milliseconds longer than annotated durations, with a mean absolute difference of 16.8 milliseconds. Initial contact was detected 9.9 milliseconds early on average. In an exploratory analysis holding matches and last contact frames fixed, selecting the first frame with direct shoe–ground evidence reduced the mean absolute duration difference to 12.2 milliseconds. The effect on foot-strike agreement depended on which portion of the shoe outline was sampled. These development results identify initial contact as the main source of duration bias and motivate independent testing of a simpler onset rule in crowded races.

**Keywords** · markerless motion analysis, event detection, running biomechanics, shoe segmentation, measurement agreement, occlusion

### Reproducibility

The replay code (`contact_sensitivity.py`) uses the existing helpers (`replay.py`), archived predictions and assigned shoe masks. It checks all original strike positions and labels. From the repository root with the local run caches available, regenerate the [numerical output](contact-sensitivity-results.txt) and [figure](contact-sensitivity.png) with the following commands. The plot script (`contact_figure.py`) also works directly from the saved numerical output without the videos.

    .venv/bin/python docs/journal-review/contact_sensitivity.py > docs/journal-review/contact-sensitivity-results.txt
    .venv/bin/python docs/journal-review/contact_figure.py

This is a post hoc reanalysis of archived development outputs. No model was retrained, no new reference was obtained and no detector was changed in production.
