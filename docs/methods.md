# Study design and interpretation

## Selection and provenance

The [first study](../studies/bcr-2024.toml) fixes a journal, title phrase and calendar year. This deliberately small pilot tests the workflow. It misses papers using other terms, studies outside the journal, closed articles and supplements. Do not extrapolate a prevalence estimate from it.

The [six-year study](../studies/bcr-2020-2025.toml) changes only the first-publication window and the maximum response size. It uses 1 January 2020 through 31 December 2025 inclusive, a single 1,000-record page, the same journal and title phrase, MED source, open access, CC BY, full text and review exclusion. It deduplicates across the whole interval before collection. This is a new snapshot, including a new search for the pilot year. Keep it separate from the original pilot. Compare the selected versions and digests before treating the two 2024 slices as equivalent.

1. Query [Europe PMC](https://europepmc.org/RestfulWebService) for the specified open-access records. Reject a response if it is empty, exceeds the configured bound or does not contain every reported hit. A study fits in one page of at most 1,000 records. Split larger studies into disjoint windows before retrieval.
2. Keep records with a PMCID, an open-access indicator and the research-article type. Sort by PMCID and deduplicate by PMCID, normalized DOI and normalized title. Titles can collide. For a consequential comparison inspect exclusions in the cached response.
3. List matching versioned metadata in the [NLM cloud archive](https://pmc-oa-opendata.s3.amazonaws.com/README.txt), then take the highest version. Require a matching ID, open-access status, CC BY metadata, and explicit negative manuscript and retraction flags. This check is a snapshot. Later corrections can change the context. A figure credited to another source can have separate terms.
4. Match main figures in research-article JATS to JPEG or PNG media entries from the same version. Exclude supplements. Fetch from the fixed archive host with redirects disabled, one request at a time, at most 2.5 starts per second. Transfers are bounded to 16 MiB per object. Verify the archive transfer checksum for XML and images. Save SHA-256 digests of the search, metadata, XML and figure bytes.
5. Keep all records in `.audit/RUN/`. The working manifest checkpoints the first record and then every ten records, with a final save after collection. Objects are cached on arrival. A resumed run rechecks the cache and rejects a changed search. An incomplete collection blocks screening. A reference with no eligible media is counted separately. A later run under a different name may return a different cohort.

The cache accepts earlier raw responses and gzip-compressed XML or JSON. Compression is lossless and used only on responses of at least 8 KiB when it saves more than 4 KiB. The same 16 MiB limit applies after decompression. All digests refer to the uncompressed response bytes. Published figure files retain their original encoding.

## Matching distinct figure files

The detector sees image bytes without author, paper title, retraction status or caption features. Results link back to the paper only after comparison. It is an independent CPU implementation, with different retrieval and validation rules from [Handmer’s GPU pipeline](https://github.com/CHandmer/figure-screen).

| Stage | Rule |
| --- | --- |
| Decode | Accept one JPEG or PNG frame up to 16 megapixels. Composite transparent areas over white. |
| Whole file | Group exact RGB pixels and dimensions by SHA-256. Skip nearly blank frames with grayscale standard deviation below 3 at working resolution. |
| Region features | Limit the long edge to 1,024 pixels. Select SIFT features near midtones and local detail. Sample across 64-pixel cells, keeping at most 1,200 keypoints. Apply the square root to each L1-normalized descriptor. |
| Retrieval | Search a seeded FLANN index of RootSIFT vectors using the original, reflected, contrast-reversed and combined orientations. Remove hits in the same file. At least four votes in either direction propose a pair. Distance must be below 0.6 and below 0.8 times the next distance. |
| Geometry | Rematch the pair with brute-force L2, a 0.75 nearest-neighbor ratio and reciprocal matches. Count each rounded pixel location once. Fit a similarity transform by RANSAC within 2.5 pixels. Require at least 10 inliers, scale from 0.33 to 3, at least 24 pixels in each dimension and a hull of at least 900 square pixels on both sides. |
| Aligned detail | Compare high-pass luminance over at least 800 valid pixels in the target hull. Subtract a Gaussian blur with σ = 2 pixels. Require Pearson correlation ≥ 0.60 and a gain ≥ 0.20 over the strongest of four controls shifted six pixels left, right, up or down. Retain the best accepted transform per pair. |

To limit peak memory, contiguous groups of complete files contribute at most 400,000 descriptors to a resident index. Each group uses four trees and 64 checks. Each query searches **all** groups. Merge their six nearest candidates by distance, keep the closest six globally, then remove hits in the query file and apply the vote rule once. Years are never separate retrieval pools. Adding files or changing the partition can change the approximate neighbours and therefore a shortlist.

One additional check targets low-texture charts and other files that can lack enough keypoints. For pairs still unmatched, look for one complete image inside another at native scale. Both images must have sides between 64 and 4,096 pixels, and the smaller must cover at least 10% of the larger by area. The check uses grayscale previews of non-overlapping 8 × 8 blocks, excluding nearly flat previews. It refines a coarse correlation of at least 0.50 within eight pixels of the proposed location in each direction.

The native-scale check requires luminance correlation ≥ 0.98, high-pass correlation ≥ 0.92 and a gain of at least 0.02 over the strongest shifted control. It also requires that 1 minus the high-pass correlation be at most one fifth of the same quantity for that control. This accommodates long edges that stay similar under a parallel shift, while rejecting equally good alignments of periodic patterns. The scale and orientation must remain unchanged. This check is quadratic in the number of files and is intended for bounded studies.

The search is approximate. The report distinguishes all possible file pairs from the subset selected for geometric verification. Smooth images, small panels, compression, repeated motifs and large rescalings can reduce recall. Similar figure templates can produce strong correlations even when the displayed values differ. Correlation scores measure agreement in image detail. They do not give probabilities of inappropriate reuse.

## Matching regions within one figure

The original pilot searched distinct files only. New screens also search each individual figure on the 1,024-pixel working canvas, even in a one-file study. A panel candidate is a pair of spatially separate regions. It may show part of a panel, a shared component or a larger area containing several panels. The sheet registers the gold region to the cyan region. Their order says nothing about which came first.

| Search | Proposal | Additional verification |
| --- | --- | --- |
| Textured regions | Up to 2,000 masked RootSIFT points. Require reciprocal, nonlocal matches under each descriptor orientation. | Test the inlier hull. Detail correlation ≥ 0.80 and gain ≥ 0.30 over the best six-pixel shift. |
| Large rectangles | Up to 1,200 points with no texture mask. Require at least 80 pixels per side in the target rectangle and comparable extent in the source. | Test the full bounding rectangle, including the area between matching axes or labels. Use the stricter detail rule below. |
| Components | Close gaps with a 5 × 5 kernel on luminance below 240. Retain connected boxes with both sides ≥ 52 and at least 5% occupancy. Compare disjoint boxes differing by at most six pixels on each side. Skip this path above 64 boxes. | Translate an interior inset by the greater of seven pixels or one twelfth of the shorter side. Require standard deviation ≥ 5, luminance correlation ≥ 0.98 and the stricter detail rule. This path does not rescale or reflect. |

Both point searches require at least 20 descriptors. Exclude neighbours closer than 24 pixels in the original coordinates, including the identity match. Require distance below 0.55 and a ratio below 0.75. Allow two reciprocal alternatives when the second distance is below 0.15 and below 0.75 times the third, to handle three near-identical copies. Deduplicate unordered location pairs. Group by distinct component pairs when available and try both horizontal and vertical orderings. With OpenCV's default initial SIFT upsampling, subtract 0.25 pixel per coordinate before fitting to compensate for the half-pixel translation bias on reflection.

Fit successive similarity models using the same RANSAC and footprint bounds as the between-file search. Remove each consensus before looking for another. Require ten distinct pixel locations on each side and separation of the two complete footprints on at least one axis. A single noisy cluster or intersecting source and destination should not qualify. Only the within-file search uses the extra points and coordinate correction.

The stricter detail rule requires correlation ≥ 0.94, gain ≥ 0.05, and residual disagreement at most one fifth of the best shifted control. All paths require at least 800 valid pixels. For a further spread check, erode the hull mask by three pixels, suppress near-saturated pixels for the textured search, and remove long dark lines for the two other paths. At least four cells in a 3 × 3 grid must retain at least 32 pixels and 20% of their area, with detail standard deviation ≥ 2 on both sides and correlation ≥ 0.70. Also reject a repeated target pattern if a central high-pass template has correlation ≥ 0.98 at a displacement outside ±3 pixels, searching each axis up to 24 pixels or a quarter of its extent.

Prefer larger candidates and merge duplicate detections when both locations overlap by at least 60% of the smaller corresponding area, in either order. The review ID binds the original file and both rounded footprints. Each region pair has separate evidence and history. Within-figure counts are not part of the denominator of distinct file pairs. “Eligible” means a point search had sufficient features or at least one component pair qualified for comparison. There is no known denominator of all true panels.

This design deliberately misses some adjacent or overlapping regions, small strips, sparse charts, transformations outside the fitted family and copies indistinguishable from periodic tiling. The detector cannot tell whether repeating a control or illustration was intended. Shared legends can still pass. A failure to find a repetition cannot establish uniqueness.

## Calibration

The controls use generated textures. Each repetition has seven positive pairs and four extra images with a common typographic frame. The expected pair IDs are stored separately and scored after screening. The rotated crop is reduced from 164 to 142 pixels per side. The small crop is 76 pixels square inside a 360-pixel canvas.

The first development run detected 18 of 21 planted overlaps at a 600-feature cap. All three misses were small crops. Increasing spatial feature coverage to 1,200 recovered those three without changing the required inlier count. A second seed tested new textures with the same transformations.

~~~sh
uv run --offline oncofig controls --run validation --seed 834701 --repeats 6
~~~

| Texture set | Planted pairs detected | Other pairs flagged |
| --- | ---: | ---: |
| Development, seed 2024 | 21 / 21 | 0 / 1,410 |
| Second seed, 834701 | 42 / 42 | 0 / 5,736 |

These are local engineering checks on generated images. The pairs share source material and are not independent statistical observations. Passing them cannot establish a real-world false-positive rate or sensitivity. Approximate retrieval and floating-point results can vary across platforms.

The original between-file controls were also checked using a deliberately small block size of 32,000 descriptors. Three blocks on the first seed and five on the second retained all the expected pairs and no others. The candidate shortlists differed.

### Within-figure controls

Each repetition has twelve positive plates containing fifteen known relationships, including two independent pairs and three copies in one figure. The other plates exercise lossless copying, JPEG compression, reflection, contrast reversal, combined reflection and reversal, a quarter turn, a 14° rotation at 77% scale, an 88-pixel embedded crop, a repeated sparse chart and touching panels. Eight distractor plates use shared axes with changed values, repeated legends, independent bands, centred round fields, labels and scale bars, checkerboards, uniform panels and unrelated textures. Uniform and periodic repetition is treated as an ordinary pattern in this test.

Hold the expected regions outside the detector. Require the correct reflection and contrast flags, at least 80% of the recovered source footprint inside the planted box, support covering at least 5% of that box and a maximum mapping error of three pixels at the recovered vertices. Check both directions. Each planted region can score once. Count extra detections separately, including on positive plates. Other matches between different generated files are outside this score.

An initial run recovered 43/45 and flagged three periodic plates. Six-pixel shifts alone missed longer periods. A luminance-only ambiguity check also rejected repeated bars in sparse charts. The revised check tests periodicity in high-pass detail on both axes. Tests with new crops exposed a feature budget issue, addressed by increasing only the within-figure cap. An unrestricted point search improved low-detail recovery but flagged shared legends. The final large-rectangle path tests the intervening pixels with a higher threshold. The development and second seeds informed these choices.

~~~sh
uv run --offline oncofig controls --panels
uv run --offline oncofig controls --panels --run panel-validation --seed 834701 --repeats 6
uv run --offline oncofig controls --panels --run panel-holdout --seed 968245 --repeats 6
~~~

| Generated plates | Planted regions localized | Distractor figures flagged | Extra regions overall |
| --- | ---: | ---: | ---: |
| Development, 2024 | 45 / 45 | 0 / 24 | 0 |
| Second seed, 834701 | 90 / 90 | 0 / 48 | 0 |
| Further seed, 968245 | 90 / 90 | 0 / 48 | 0 |

These synthetic checks cover one implementation and input family. Multiple observations share pixels, templates or layouts. The third seed generates new content under the same transformations. Keep the inputs, expected locations, recorded misses and extra detections from each trial in separate private run directories.

### Harder examples and misses

The [additional experiment](../scripts/check_panel_limits.py) applies the frozen panel detector directly to 72 invented JPEG plates. Run `uv run --offline python scripts/check_panel_limits.py` from the checkout. The inputs, locations, transformations and all outcomes stay under `.audit/panel-limits/`. Use `--run` with a fresh name to repeat the experiment.

Each condition uses the same twelve seeds. The textured copies start as 150-pixel squares unless specified. Each appears inside an independently generated texture, and each complete plate is encoded at JPEG quality 78. The same location and orientation rules apply.

| Condition | Localized / planted | Flagged / distractors |
| --- | ---: | ---: |
| Area-resampled to 80% of original width and height | 12 / 12 | — |
| Area-resampled to 60% | 4 / 12 | — |
| 64-pixel square at original size | 10 / 12 | — |
| 30-pixel horizontal strip painted over the copy | 0 / 12 | — |
| Similar grids of round objects with independent detail | — | 0 / 12 |
| Shared axes, tick labels and grid with distinct curves | — | 0 / 12 |

No extra regions passed on these plates. A strip covering one fifth of the copied area prevented recovery in all twelve trials. Resizing and partial obstruction therefore deserve particular attention during manual inspection. The numbers describe these specific examples and should stay separate from the calibration table.

### Testing a local collection

The `probe` command sorts unique files by SHA-256, skips `--offset` entries and alternates the next files between two transformations. JPEG quality is 78 for both. The second transformation first crops to roughly half the width and height, removing one quarter from each edge by default. With `--offset-crop` the last four digest bytes choose reproducible positions. A run requires at least twice `--per-case` distinct files beyond the offset.

The augmented index contains all original files and all probes. To test a known pair, both the source and the copy query the complete index. No third file can cast a vote for this pair, though its descriptors can compete for nearest neighbours. Only the known source–copy pairs are verified and counted. Reports record the source index and which check accepted each pair or where it was missed. Probe images stay in memory and the original screen and review notes remain untouched. Two digest ranges separate the tested source files. They still share the same retrieval background and may include figures from the same paper.

`probe --panels` instead cycles through three distinct sources per repetition in digest order. Each plate contains a square crop up to 240 pixels across and either an unchanged, horizontally reflected or 76%-scale copy. The two regions are separated by a white gutter and the complete plate is JPEG-encoded at quality 78. The same localization rules apply as in the generated plates. The output retains the original index, crop, transform, plate hash, matching geometry and outcome, including misses. These experiments sample whatever falls in the crop, including labels and blank space. They do not measure performance on all natural panel boundaries. Incidental matches in real material have no assigned ground truth.

### Replaying a study

Use `verify` on a new literature screen with the original archive cache present. It opens no connection. It checks the study settings, cached search digest and full selection, replays the version listings, metadata flags, XML and eligible figure references, and checks image transfer checksums and SHA-256 digests. It then recomputes the complete screen, comparing all fields except the measurement time. The saved screen and review history are never replaced during verification. A successful replay produces a coverage file bound to that manifest and screen. The report hides the replay summary if either changes.

Annual counts use the search record’s first publication date. Missing dates have a separate unknown bucket. Conflicting years for a selected identifier, dates outside a configured window or inconsistent totals stop verification. The local summary records exclusions, unavailable graphic references, files with usable previews or features, panel eligibility and matches by year. Between-file matches are grouped by year pair to avoid counting a cross-year comparison twice. Replay checks agreement with cached bytes and the recorded software environment. It cannot detect later updates at the source, determine that the search found every relevant article, or provide an independent human assessment.

## Human review

1. Inspect both layouts, the marked areas, the registered crops and the shifted comparison. Distinguish shared text, axes, layout and illustrations from image content.
2. Open both source articles. Check the captions, methods, linked corrections, shared datasets and credit lines. A reuse can be appropriate.
3. Write down the strongest ordinary explanation and any evidence still needed. Get an independent review when interpretation matters. Keep unresolved cases private. Check the current article and allow a response before considering a public conclusion.
4. Preserve uncertainty. A negative screen only means that no pair met the configured criteria. No automatic decision establishes intent.

## Next validation

Compare chart-heavy, photographic and low-detail material separately. Use held-out, permission-cleared examples with known regions, and have reviewers label a blinded mix of positives and ordinary pairs. Freeze thresholds before evaluating a new cohort. Review failures on rescaled, obscured and very small panels before changing the search again.
