# What transfers across cancer lineages? Predicting drug sensitivity from RNA and mutation profiles

## Abstract

**Question.** Does a model that predicts drug sensitivity across cancer cell lines also distinguish more sensitive from less sensitive lines within an unseen cancer lineage?

**Methods.** We linked 12,637 GDSC2 log IC50 measurements for 20 drugs to 642 DepMap cell lines across 16 lineages. We compared lineage-stratified random five-fold validation with leave-one-lineage-out validation. Models used a binary mutation proxy, a 538-gene mutation panel, 2,000 training-selected RNA features or both panels. We evaluated pooled and within-lineage correlations separately.

**Results.** For the RNA ensemble, mean pooled Pearson r fell from 0.613 to 0.526, with declines for all 20 drugs. Mean within-lineage r changed less, from 0.352 to 0.346. RNA exceeded the binary proxy in pooled correlation for all drugs, but only 15 paired 95% intervals excluded zero. The proxy produced constant predictions in 98 of 320 held-out drug–lineage groups. Among the other 222 groups, mean r was 0.374 for RNA versus 0.116 for the proxy. For dabrafenib, the comparison reversed: BRAF outperformed RNA within the ten lineages where both varied.

**Interpretation.** The apparent transfer penalty depended on the question asked. Pooled comparisons mix differences between tissues with ranking within tissues, and they can penalize weak models through fold-specific intercepts. These in vitro results do not compare clinical tests or predict patient benefit.

## 1. Introduction

Large cancer cell-line screens link molecular measurements to pharmacological response [1–3]. Prior benchmarking has shown that gene expression can predict drug sensitivity [4]. That observation leaves two practical questions. Can a model trained on other lineages locate the response range of an unseen lineage? Can it distinguish two cell lines from that lineage? A model that accurately estimates tissue averages may answer the first question while assigning every line in a tissue the same score.

We compared these tasks on the same observations and examined where a simple mutation proxy remained competitive. The contribution is a paired analysis of these particular models and splits, not a claim that cross-lineage testing or transcriptomic prediction is new.

## 2. Methods

### 2.1 Cohort and response

We used GDSC2 release 8.5 fitted responses dated 27 October 2023 and DepMap Public 24Q4 [5,6]. The continuous outcome was the natural logarithm of the fitted half-maximal inhibitory concentration (IC50). Lower values indicate higher in vitro sensitivity. We fitted a separate regression for each drug; the target was not a pooled concentration across drugs.

Of 242,036 GDSC2 rows, 19,039 matched the 13 targeted and seven cytotoxic drugs by name and identifier. We mapped 18,587 by COSMIC ID and 413 more by Sanger ID, leaving 39 unmatched. The 19,000 linked observations had no duplicate drug–model pairs. Of 712 lines with expression, 711 also had somatic mutation records. We retained OncotreeLineage groups with at least 15 lines in the matched cohort, reducing 27 lineages to 16. The 642 remaining models had 642 distinct DepMap PatientIDs. The threshold was cohort-wide: a drug–lineage group could have as few as 14 responses. All models for a given drug used identical rows, with 525–642 lines per drug. No missing response was imputed.

### 2.2 Predictors

The simple comparator was ordinary least squares on one binary indicator. We flagged a gene if DepMap annotated a hotspot, likely loss of function, high-impact oncogene event or high-impact tumor suppressor event. Olaparib used either BRCA1 or BRCA2. For cytotoxics we used TP53 as an exploratory comparator. A constant training indicator led to a training-mean prediction. These flags are not allele-specific companion diagnostics and do not represent amplification, rearrangement, expression or functional deficiency. The panel vocabulary came from high-impact gene annotations across the source release plus comparator genes, without using drug response. It was not rediscovered within each fold.

The mutation panel averaged ridge regression and LightGBM. For RNA, we selected the 2,000 highest-variance features from 19,193 protein-coding log2(TPM + 1) measurements using each outer training partition. We averaged ridge regression, elastic net and LightGBM predictions equally. The combined model appended mutation flags to the same RNA features. We standardized linear inputs on training rows. RidgeCV selected penalties by internal leave-one-out scoring, using grids spanning 1–1,000 for mutations and 10–10,000 for RNA and combined models. Elastic net used penalty 0.05 and L1 ratio 0.5. Boosting used 120 trees, 15 leaves and learning rate 0.06. We did not tune these choices against an external screen.

### 2.3 Validation and inference

Each line received one out-of-fold prediction per drug and scheme. Random five-fold partitions were stratified by lineage. Leave-one-lineage-out validation (LOCO) excluded all lines of one lineage at a time. An additional baseline predicted the training mean for the relevant lineage in random folds. That mean is unavailable under LOCO. We examined the overall training mean for each held-out fold separately as a negative control.

For each drug we computed Pearson r across all held-out predictions, Spearman correlation, R² and root mean squared error (RMSE). We averaged drug metrics equally. We also averaged Pearson correlations equally across lineages within each drug. A constant score has undefined correlation. The all-lineage ranking summary counts it as zero information by convention. A separate analysis excludes it for both models and weights each remaining drug–lineage group equally. We report both because restricting to variable proxies changes the population.

For each drug, 2,000 paired bootstrap replicates sampled 16 lineages with replacement and independently resampled lines within each selected occurrence, preserving that lineage’s size. We used identical draws across models and schemes, seed 2026, and percentile limits. Intervals condition on fitted predictions; they omit retraining variability. They are exploratory, with no multiplicity correction. Drugs share lines and mechanisms, so directions across drugs are not independent trials. We did not test equivalence. The common-support, negative-control and tissue-exclusion analyses were post hoc.

## 3. Results

### 3.1 Holding out an entire lineage

The RNA ensemble lost 0.087 pooled correlation on average. The paired interval for the change was entirely below zero for 11 of 20 drugs. Selumetinib fell from 0.615 to 0.361; palbociclib changed from 0.691 to 0.673. A training-only lineage mean reached 0.475 in random folds without molecular inputs. Adding mutations to RNA changed mean LOCO r by just 0.009. This average does not establish that mutations lack value for particular drugs.

**Table 1.** Equal-weight means across 20 drugs. Pooled correlations use all held-out lines for one drug. RMSE is in natural-log IC50 units. Within-lineage scores count constant predictions as zero.

| Predictor | Random r | LOCO r | LOCO within | LOCO R² | LOCO RMSE |
|---|---:|---:|---:|---:|---:|
| Binary proxy | 0.120 | −0.096 | 0.080 | −0.009 | 1.775 |
| Mutation panel | 0.342 | 0.157 | 0.125 | 0.018 | 1.754 |
| RNA | 0.613 | 0.526 | 0.346 | 0.285 | 1.479 |
| RNA + mutations | 0.615 | 0.535 | 0.341 | 0.294 | 1.472 |

**Figure 1.** `figures/fig1_random_vs_loco_transfer.png` — RNA predictions under the two validation schemes. Each segment connects correlations from the same lines for one drug.

### 3.2 The mutation comparison depends on the comparator

All 20 pooled point differences favored RNA. Paired intervals included zero for dabrafenib, trametinib, selumetinib, Nutlin-3a (−) and alpelisib. For dabrafenib the RNA and BRAF correlations were 0.457 and 0.385, respectively, a difference of 0.072 (95% interval −0.274 to 0.547). By contrast, only one of 634 venetoclax lines carried the selected BCL2 flag. Such a proxy offers essentially no test of within-lineage discrimination. The venetoclax comparison should not be interpreted as evidence against BCL2 biology.

**Figure 2.** `figures/fig2_multigene_vs_single_biomarker.png` — Paired change in pooled LOCO correlation relative to the indicated binary proxy. Orange intervals span zero. Intervals reflect the selected lines and lineages, not an independent clinical cohort.

### 3.3 Ranking lines within an unseen tissue

Within-lineage RNA correlation changed by only −0.007 on average. This was also apparent in the targeted subset (0.309 to 0.307) and cytotoxics (0.434 to 0.419). The stability of the average masks heterogeneity across drugs. Excluding lymphoid and myeloid test observations without refitting left 10,323 responses. Pooled RNA r was then 0.536 under random validation and 0.438 under LOCO. Blood-derived lines alone did not account for the gap.

RNA produced varying predictions in all 320 held-out groups. In the 222 groups where the binary proxy also varied, RNA ranked higher by correlation in 165. The combined model averaged 0.372, close to RNA alone (0.374). For dabrafenib, in ten informative lineages BRAF averaged 0.390 versus 0.184 for RNA. The corresponding comparisons for alpelisib and Nutlin-3a (−) also favored the proxy descriptively, by 0.062 and 0.004. These differences were not independently confirmed.

**Figure 3.** `figures/fig3_pooled_vs_within.png` — Pooled versus equally weighted within-lineage correlations for RNA under LOCO. The two summaries differ both in the variation measured and in how they weight lineages.

## 4. Discussion

A useful warning emerged from the negative control. The overall training mean is constant within each held-out lineage and cannot rank its cell lines. Yet concatenating these predictions across folds produced a mean pooled correlation of −0.443. When a high-response lineage is removed, the remaining mean falls; removing a low-response lineage has the opposite effect. A nearly constant mutation model inherits this pattern. Negative pooled correlations therefore do not imply an inverse biological association. This is why the pooled 20-of-20 comparison alone overstates what we learned.

The matched analysis still favored expression on average, but its clearest exception was instructive. For dabrafenib, the pooled ordering was opposite to the ordering among comparable lines within tissues. A laboratory choosing lines for follow-up should consider that second comparison. Neither ranking establishes a treatment effect.

Several limitations matter. The 20 drugs and 16 lineages were selected rather than randomly sampled. GDSC response fits may extrapolate beyond assayed concentrations. The RNA ensemble has greater flexibility than binary regression, so model capacity and feature information are not isolated. Mutation flags omit important clinical alterations. Sparse carriers make correlations unstable. Neither bootstrap resampling nor LOCO creates an independent laboratory, and no adjustment was made for assay batch, proliferation or lineage-related confounding. The next test should lock the models and allele-specific comparators before evaluating another screen.

## 5. Conclusion

RNA retained measurable within-lineage signal on unseen tissues. The decrease in pooled correlation was much larger than the change in average within-lineage ranking. Reporting both, with the number of groups a comparator can rank, makes the exceptions visible.

## Data, code and declarations

This retrospective analysis used public cell-line resources, not patient treatment outcomes. The project includes source identifiers, hashes, training code, drug-level results and a matched-stratum table. The source datasets remain subject to their providers’ terms. AI tools assisted code generation, analysis checks and drafting. Funding: None. Competing interests: None. Ethics: Public de-identified cell-line datasets (IRB exempt).

## References

1. Garnett MJ et al. Systematic identification of genomic markers of drug sensitivity in cancer cells. Nature. 2012. https://doi.org/10.1038/nature11005
2. Iorio F et al. A landscape of pharmacogenomic interactions in cancer. Cell. 2016. https://doi.org/10.1016/j.cell.2016.06.017
3. Ghandi M et al. Next-generation characterization of the Cancer Cell Line Encyclopedia. Nature. 2019. https://doi.org/10.1038/s41586-019-1186-3
4. Costello JC et al. A community effort to assess and improve drug sensitivity prediction algorithms. Nature Biotechnology. 2014. https://doi.org/10.1038/nbt.2877
5. Genomics of Drug Sensitivity in Cancer. Release 8.5. https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/
6. DepMap. Public 24Q4. https://figshare.com/articles/dataset/27993248
