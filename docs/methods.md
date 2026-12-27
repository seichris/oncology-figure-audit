# Study design and interpretation

## Selection and provenance

The [first study](../studies/bcr-2024.toml) fixes a journal, title phrase and calendar year. This deliberately small pilot tests the workflow. It misses papers using other terms, studies outside the journal, closed articles and supplements. Do not extrapolate a prevalence estimate from it.

1. Query [Europe PMC](https://europepmc.org/RestfulWebService) for the specified open-access records. Reject a response if it is empty, exceeds the configured bound or does not contain every reported hit. A study fits in one page of at most 1,000 records. Split larger studies into disjoint windows before retrieval.
2. Keep records with a PMCID, an open-access indicator and the research-article type. Sort by PMCID and deduplicate by PMCID, normalized DOI and normalized title. Titles can collide. For a consequential comparison inspect exclusions in the cached response.
3. List matching versioned metadata in the [NLM cloud archive](https://pmc-oa-opendata.s3.amazonaws.com/README.txt), then take the highest version. Require a matching ID, open-access status, CC BY metadata, and explicit negative manuscript and retraction flags. This check is a snapshot. Later corrections can change the context. A figure credited to another source can have separate terms.
4. Match main figures in research-article JATS to JPEG or PNG media entries from the same version. Exclude supplements. Fetch from the fixed archive host with redirects disabled, one request at a time, at most 2.5 starts per second. Transfers are bounded to 16 MiB per object. Verify the archive transfer checksum for XML and images. Save SHA-256 digests of the search, metadata, XML and figure bytes.
5. Keep all records in `.audit/RUN/`. The working manifest records omissions and errors. A failed transfer blocks screening until the collection succeeds. A reference with no eligible media is counted separately. A later run under a different name may return a different cohort.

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

One additional check targets low-texture charts and other files that can lack enough keypoints. For pairs still unmatched, look for one complete image inside another at native scale. Both images must have sides between 64 and 4,096 pixels, and the smaller must cover at least 10% of the larger by area. The check uses grayscale previews of non-overlapping 8 × 8 blocks, excluding nearly flat previews. It refines a coarse correlation of at least 0.50 within eight pixels of the proposed location in each direction.

The native-scale check requires luminance correlation ≥ 0.98, high-pass correlation ≥ 0.92 and a gain of at least 0.02 over the strongest shifted control. It also requires that 1 minus the high-pass correlation be at most one fifth of the same quantity for that control. This accommodates long edges that stay similar under a parallel shift, while rejecting equally good alignments of periodic patterns. The scale and orientation must remain unchanged. This check is quadratic in the number of files and is intended for bounded studies.

The search is approximate. The report distinguishes all possible pairs from the subset selected for geometric verification. Smooth images, small panels, compression, repeated motifs and large rescalings can reduce recall. Similar figure templates can produce strong correlations even when the displayed values differ. A single file containing two similar panels is outside this pilot. Correlation scores measure agreement in image detail. They do not give probabilities of inappropriate reuse.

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

### Testing a local collection

The `probe` command sorts unique files by SHA-256, skips `--offset` entries and alternates the next files between two transformations. JPEG quality is 78 for both. The second transformation first crops to roughly half the width and height, removing one quarter from each edge by default. With `--offset-crop` the last four digest bytes choose reproducible positions. A run requires at least twice `--per-case` distinct files beyond the offset.

The augmented index contains all original files and all probes. Only the known source–copy pairs are verified and counted. Reports record the source index and which check accepted each pair or where it was missed. Probe images stay in memory and the original screen and review notes remain untouched. Two digest ranges separate the tested source files. They still share the same retrieval background and may include figures from the same paper.

## Human review

1. Inspect both layouts, the marked areas, the registered crops and the shifted comparison. Distinguish shared text, axes, layout and illustrations from image content.
2. Open both source articles. Check the captions, methods, linked corrections, shared datasets and credit lines. A reuse can be appropriate.
3. Write down the strongest ordinary explanation and any evidence still needed. Get an independent review when interpretation matters. Keep unresolved cases private. Check the current article and allow a response before considering a public conclusion.
4. Preserve uncertainty. A negative screen only means that no pair met the configured criteria. No automatic decision establishes intent.

## Next validation

Extend the recovery checks to rescaled patches pasted inside larger figures, then compare chart-heavy, photographic and low-detail material. Use held-out, permission-cleared examples with known regions, and have reviewers label a blinded mix of positives and ordinary pairs. Freeze thresholds before evaluating a new cohort. A separate within-figure detector would require its own controls for repeated axes, shared components and adjacent panels.
