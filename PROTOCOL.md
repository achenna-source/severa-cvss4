# Evaluation protocol (frozen 2026-11-21, before any result was computed)

This file records the protocol as it was written before the experiments, and every amendment made afterwards, with its date and reason.

## Data
- Source: NVD API 2.0, downloaded on 2026-11-21. All CVE records published from 2023-01-01 to 2026-11-20, excluding rejected records.
- File: `data/splits.jsonl` (SHA-256 of the frozen file used in the experiments: `15cfe7803b5d6ddddfda80057899f6e7c9220246bd2554c5b85fa563460696af`; the published copy masks the names of one vendor's products in 90 descriptions, see README).
- Label: the eleven base metrics of the CVSS v4.0 vector published by the CVE's own CNA. The CVSS-B score is recomputed from the base metrics (see amendment A4 for the rounding), without threat metrics.
- Inputs: the description, the CWE identifiers attributed by the CNA, and the CNA's CVSS v3.1 vector when present.
- Temporal splits:
  - training of perception modules: published before 2026-03-01;
  - development: 2026-03-01 to 2026-03-31, held out from model training (knowledge layer, hyperparameters); its first half fits the per-metric combiner, its second half selects the compatibility weight λ;
  - calibration: 2026-04-01 to 2026-06-30 (abstention thresholds only);
  - test: 2026-07-01 to 2026-11-20, read once per system after all choices were frozen.
- Provenance groups: VulDB, VulnCheck, GitHub, all other CNAs.

## Systems
| Code | System |
|---|---|
| B0 | Majority value per metric; majority per CWE group |
| B1 | TF-IDF (word 1-2 and character 3-5 n-grams) and one logistic regression per metric |
| B2 | DeBERTa-v3-base, eleven heads, three seeds |
| B3 | Most frequent v4.0 vector observed in training for each v3.1 vector (only where a v3.1 vector exists) |
| B4 | Qwen2.5-7B-Instruct without fine-tuning: v4.0 metric summary in the prompt and eight BM25-retrieved training examples, on a stratified sample of 2,000 test CVEs |
| B5 | Qwen2.5-7B with 4-bit low-rank adapters, eleven heads, per-metric argmax (three seeds if the free GPU budget allows, otherwise fewer, declared) |
| SEVERA | B5 perception module, knowledge layer (per-metric temperature, pairwise compatibility, CWE factor, v3.1 factor, fitted on development data), minimum-Bayes-risk decoding, per-group risk-controlled abstention, explanation |
| SEVERA-enc | the same layer on B2 |

## Decoding
- Absolute score loss: median of the predictive score distribution, then the most probable vector with that score.
- Band loss: most probable band, then the most probable vector in that band.

## Abstention
- Confidence: probability of the returned band.
- Thresholds chosen on the calibration split with Learn-then-Test, exact binomial p-values, δ = 0.05.
- Target band-error levels α ∈ {0.05, 0.10, 0.15}.
- Two variants: one global threshold, one threshold per provenance group (Mondrian).
- Check: realised selective error and coverage on the test split, overall and per group.

## Measures
- Exact vector; exact MacroVector; accuracy and macro-F1 per metric.
- Mean absolute error of the CVSS-B score; exact band; quadratically weighted kappa of the band.
- Risk-coverage curve; AURC.

## Statistics
- Percentile bootstrap with 2,000 resamples (see A3).
- Exact McNemar tests for exact band and exact vector: SEVERA vs B5, SEVERA vs B1, B5 vs B2; Holm correction.

## Analyses fixed in advance
- Per provenance group; CNAs unseen in training; with and without a v3.1 input.
- Ablations: without pairwise compatibility, without CWE factor, without v3.1 factor, argmax instead of minimum-Bayes-risk decoding, global instead of per-group thresholds.

## Amendments
- **A1 (2026-11-21, before the test split was read).** Learn-then-Test uses a fixed threshold grid: 1 − 10^k for 13 values of k evenly spaced in [−4, −1], then 0.89 to 0.50 in steps of 0.01 (53 values). The first implementation used the observed confidences as the grid, so the sequence started on selections of one or two CVEs whose p-value can never fall below δ. An empty selection has zero selective risk and does not stop the sequence.
- **A2 (2026-11-21, before the test split was read).** The primary procedure becomes Learn-then-Test with Bonferroni correction over the fixed grid (level δ/53 per threshold); the fixed-sequence procedure is still reported for comparison. Reason: on development data with the TF-IDF module, the fixed sequence stopped at the first strict threshold, where a few errors suffice to prevent rejection, and per-group calibration then certified VulDB only. The primary variant is per group with Bonferroni.
- **A3 (2026-11-21, before the test split was read).** Intervals for absolute levels use a bootstrap over CVEs stratified by provenance group; intervals for paired differences between systems use a bootstrap clustered by CNA (2,000 resamples each). Reason: three CNAs hold most labels, so a clustered bootstrap of absolute levels mostly measures the heterogeneity between those three CNAs and gives uninformative intervals.
- **Freeze (2026-11-22, 02:00, before the test split was read).** Primary decoder: score decoder; secondary: band decoder. Primary abstention: per group with Bonferroni. λ chosen on the second half of the development split by joint log-likelihood for every system.
- **A4 (2026-11-22, after the first reading of the test split).** Correction of the scoring function's rounding. The Red Hat `cvss` 3.6 library adds an epsilon before rounding to one decimal and disagrees with FIRST's calculator validation set (`FIRSTdotorg/cvss-resources`, `vectorFiles/reference-scores`) on 46 of its 10,000 base-only vectors (always +0.1). With the rounding of FIRST's calculator, `Math.round(x * 10) / 10` on the raw double, all 41,270 scored vectors of the set agree. The score table of the 104,976 base vectors was recomputed: 522 scores change by 0.1 and no band changes. All results were recomputed with the corrected table; no other choice changed.
- **Additional and post hoc analyses (2026-11-22).** Requested by an internal review and labelled as such in the paper: practitioner baselines (v3.1 band read directly; B3 where a v3.1 vector exists, the model elsewhere), additional ablation rows (K2 with Bayes decision; recalibration with Bayes decision; joint MAP), Clopper-Pearson intervals for realised selective errors, realised errors per (month, group) cell, CNA-level sign-flip permutation tests, a severity-cue audit of descriptions, the explanation-facility check, and a per-group calibration split by availability of a v3.1 vector.
- **Measurement of the standard in use (2026-12-23, after the test split was read).** Section 3.1 of the paper (`code/standard_in_use.py`) compares the published `baseScore` with the recomputed CVSS-B score, and measures the sensitivity of the score and the rounding of the `cvss` library. The measurements are descriptive, use no prediction, and changed no result.

## Addendum of 2026-12-24: empirical study across scoring authorities (written before the analyses it describes)

Status. The study questions below were formulated after the prediction results of this repository were known and after a first exploratory look, on the same day, at the data. What had been seen: the monthly use of Exploit Maturity by VulDB in 2025; the number of base vectors published in more than one band; an unmatched comparison of within-CNA and between-CNA agreement at equal v3.1 vector; and a one-draw TF-IDF transfer matrix evaluated on the **calibration** split. The transfer matrix had not been computed on the test split. RQ1 and RQ2 are therefore exploratory and descriptive; RQ3 is confirmatory on the test split, which had been read before for other questions.

### RQ1. What does the published v4.0 score contain?
Monthly share of records with Exploit Maturity set, per provenance group; share of records whose published band differs from the CVSS-B band; probability that two records with the same base vector were published in different bands.

### RQ2. Do CNAs apply v4.0 in the same way?
- Population: records with a CNA v3.1 vector. Stratum: identical v3.1 vector.
- For a stratum and a pair of CNAs with at least 5 records each: within = mean of the two within-CNA probabilities that two records carry the same v4.0 base vector; between = the same probability across the two CNAs; excess = within - between. Strata are averaged within a pair, then pairs are averaged with equal weight. The same is done for the severity band and for each metric.
- The expected excess is never negative, so significance is tested by permuting CNA labels inside strata (1,000 permutations), and the size is reported with an interval from a bootstrap over CNAs (2,000 resamples).
- Primary set: all CNAs except VulDB. Sensitivity: all CNAs; without VulDB and VulnCheck; strata defined by v3.1 vector and CWE; identical records of one CNA on one day collapsed to one.
- **H2**: on the primary set, the excess for the exact vector is at least 5 points and its permutation p-value is below 0.05.

### RQ3. Does a model trained on some sources hold for others?
- Training sources: VulDB, VulnCheck, GitHub, other CNAs, and an equal mixture (500 records each); 2,000 records per source, drawn from the training split. Inputs: description and CWE only, because GitHub labels carry no v3.1 vector. Target sources: the four groups in the test split.
- Models: TF-IDF with logistic regression (word 1-2 and character 3-5 n-grams, C = 4), 10 draws; DeBERTa-v3-base, 10 epochs, batch 16, learning rate 3e-5, 3 seeds, which use the same draws as TF-IDF draws 1 to 3. Decoding: most probable value of each metric. Primary measure: band accuracy. Secondary: exact vector, score error, per-metric accuracy.
- Transfer loss of a target: in-source accuracy minus the mean accuracy of the three models trained on another source. Overall loss: mean over the four targets. Intervals: bootstrap of test records clustered by publication day within each target (2,000 resamples), on accuracies averaged over draws or seeds.
- References: majority band of the target in the training split; majority vector of the target in the training split.
- Sensitivity: without VulDB as source and target; test records whose first CWE occurs at least 20 times in every source's training pool.
- **H3**: with DeBERTa-v3, the overall transfer loss is at least 5 points and its interval excludes zero.

### Stopping rule
If H2 or H3 is not supported, the result is reported to the author as such and the angle of the article is reconsidered before any writing.

## Second addendum of 2026-12-24: scoring conventions (written before the analyses it describes)

Status. RQ3 supported H3 to the letter (DeBERTa-v3, overall transfer loss 20.4 points), but the loss falls to 2.7 points without VulDB. The author therefore chose to centre the study on scoring conventions. What had been seen before this addendum: for CWE-79, CWE-89, CWE-22 and CWE-78, the share of records with VC, VI and VA all Low and the median band per source; for CWE-89, the bands per source (VulDB rates none of its 608 records High or Critical, the three other groups 87% to 95%). These four weaknesses are excluded from the confirmatory test H4. For the controls below, only the number of available records had been counted, not their scores.

Outcome: the recomputed CVSS-B band is High or Critical. Difference: rate of the other sources minus rate of VulDB, in points, standardised to the VulDB records of the strata in which both sides have at least one record (H5, H6) or at least 20 records per weakness on each side (H4). Weakness: first CWE of the CNA. Context (`code/extract_context.py`): vendor and product named by the CNA; SSVC decision points published by CISA (technical impact, automatable, exploitation); CVSS v3.1 vector that the NVD assigned itself.

- **H4, same weakness and same CISA assessment.** Strata: weakness x technical impact x automatable, over all weaknesses except the four above. Supported if the difference is at least 20 points and its interval (bootstrap clustered by publication day, 2,000 resamples) excludes zero. Reported per weakness as well.
- **H5, same product.** Strata: vendor and product. Supported if the difference is at least 10 points and its interval (bootstrap over products) excludes zero. Sensitivity: product and weakness.
- **H6, same second opinion.** Strata: v3.1 vector assigned by the NVD. Supported if the difference is at least 10 points and its interval (clustered by publication day) excludes zero. Sensitivity: NVD vector and weakness.
- **H7, beyond VulDB.** For every CNA with at least 100 records, VulDB excluded: observed rate minus the rate expected from the other CNAs in the same weakness x technical impact x automatable strata. Supported if the standard deviation of these shifts, after subtraction of the variance expected under permutation of CNA labels inside strata (1,000 permutations), is at least 5 points with p < 0.05. If H7 fails, the finding concerns one CNA and the article must say so.

## Correction and post hoc analyses of 2026-12-24 (after the results of H4 to H7)

- **C1, weakness of a record.** The second addendum took the first CWE listed. Most records with several CWEs list them in ascending order (10,977 of 11,139 for VulDB), so the first is often a general class: 3,732 SQL injections of VulDB were filed under CWE-74. This also let a weakness seen before enter the test of H4. The weakness is now the most specific CWE listed (`common.weakness`, hierarchy of CWE 5.1): ancestors of another listed CWE are removed, then the lowest abstraction level is kept, then the listed order. H4 now excludes every record that lists CWE-79, CWE-89, CWE-22 or CWE-78. H4 changes from 33.6 points [26.7, 40.3] to 27.8 [24.2, 30.9] and H7 from 10.5 to 10.6 points; H5 and H6 do not use the weakness. All hypotheses keep their verdicts. The results under the original rule are kept in `results/conventions_first_cwe.json`. The sensitivity analysis of RQ3 on frequent weaknesses uses the new rule as well (22.6 points instead of 19.8).
- **C2, status of H2.** An unmatched version of this comparison had been seen before the first addendum, as stated there. H2 is therefore reported as exploratory.
- **Post hoc analyses.** Other outcomes for H4 to H6 (`conventions_outcomes.py`); strata by quarter or half-year and H7 without same-day copies (`conventions.py`); threshold effect and version 3.1 comparison with the NVD (`conventions_threshold.py`, `conventions_check.py`); comparison with the public scoring guide of VulDB, archived on 2026-04-06, including the split between network devices and other products (`guide_check.py`). The list of vendors of that split was drawn up after the data had been seen.
