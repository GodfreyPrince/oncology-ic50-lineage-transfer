# What Transfers Across Cancer Lineages? Predicting Drug Sensitivity from RNA and Mutation Profiles

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25875769.svg)](https://doi.org/10.5281/zenodo.25875769)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Dr. Godfrey Prince, MBBS, MBA  
**Affiliation:** Department of AI & Analytics, Apollo Hospitals, Chennai, Tamil Nadu 600008, India  
**ORCID:** [0009-0000-0746-7947](https://orcid.org/0009-0000-0746-7947)  
**Preprint (Zenodo):** [10.5281/zenodo.25875769](https://doi.org/10.5281/zenodo.25875769)  
**Contact:** drgodfreyprince_a@apollohospitals.com

## Abstract

We linked 12,637 GDSC2 release 8.5 log IC50 measurements for 20 drugs (13 targeted, 7 cytotoxic) to 642 DepMap 24Q4 cell lines across 16 Oncotree lineages, comparing lineage-stratified random 5-fold validation with leave-one-lineage-out (LOCO) validation across binary mutation proxies, a 538-gene mutation panel, 2,000 training-selected RNA features, and combined RNA + mutations. For the RNA ensemble, mean pooled Pearson r fell from 0.613 to 0.526 (declining for all 20 drugs; 11/20 95% CIs excluded zero), while mean within-lineage r changed far less (0.352 to 0.346). RNA exceeded the binary proxy in pooled correlation for all 20 drugs (15/20 intervals excluded zero), whereas the proxy produced constant predictions in 98/320 held-out drug-lineage groups. In the remaining 222 groups, mean r was 0.374 (RNA) vs. 0.116 (proxy); for dabrafenib, BRAF reversed the ordering within the 10 informative lineages (0.390 vs. 0.184).

## Included Release Artifacts

| File | Size |
| --- | ---: |
| `CITATION.cff` | 815 B |
| `LICENSE` | 1,071 B |
| `bundle_manifest.json` | 3,657 B |
| `code/configs/oncology_config.json` | 9,883 B |
| `code/data/build.log` | 1,336 B |
| `code/data/build_gdsc_dataset.py` | 21,749 B |
| `code/figures/generate_carousel.py` | 2,148 B |
| `code/figures/generate_dashboard.py` | 37,509 B |
| `code/figures/generate_figures.py` | 2,300 B |
| `code/requirements.txt` | 144 B |
| `code/results/eval_run.log` | 4,130 B |
| `code/results/oncology_summary_table.csv` | 17,061 B |
| `code/results/within_lineage.csv` | 16,133 B |
| `code/src/evaluate_oncology.py` | 41,988 B |
| `code/src/recheck.py` | 1,772 B |
| `code/src/within_check.py` | 1,145 B |
| `fig1_random_vs_loco_transfer.png` | 263,686 B |
| `fig2_multigene_vs_single_biomarker.png` | 336,979 B |
| `fig3_pooled_vs_within.png` | 271,107 B |
| `gdsc_audit.json` | 22,822 B |
| `metadata.json` | 2,380 B |
| `oncology_eval_results.json` | 600,607 B |
| `oncology_predictions.csv.gz` | 913,100 B |
| `oncology_summary_table.csv` | 17,061 B |
| `p8_oncology_ic50_dashboard.html` | 110,121 B |
| `paper.pdf` | 994,348 B |
| `project_08_oncology_ic50.md` | 12,905 B |
| `reproduction.zip` | 51,634 B |
| `slide_01.png` | 79,586 B |
| `slide_02.png` | 73,261 B |
| `slide_03.png` | 70,537 B |
| `slide_04.png` | 81,065 B |
| `slide_05.png` | 75,932 B |
| `slide_06.png` | 72,569 B |
| `within_lineage.csv` | 16,133 B |

## Citation

See [`CITATION.cff`](CITATION.cff) or cite the Zenodo preprint:

> Prince, G. (2027). *What Transfers Across Cancer Lineages? Predicting Drug Sensitivity from RNA and Mutation Profiles*. Zenodo. https://doi.org/10.5281/zenodo.25875769

## License

Code and repository release metadata are released under the [MIT License](LICENSE). The preprint manuscript (`paper.pdf`) and aggregate results are released under CC-BY-4.0. Third-party public datasets remain subject to their original providers' terms.
