# Paper 08 · Drug sensitivity across cancer lineages

Godfrey Prince · research draft, not patient evidence. Read `zenodo_release/paper.pdf` or open the HTML in `figures/` locally. The manuscript reports exploratory results, not clinical biomarker validation. Binary proxy labels used in the analysis must not be read as guideline tests. The analysis uses GDSC2 only, despite also auditing GDSC1.

## Rebuild from the project directory

Python 3.12, Linux, CPU only. Install `requirements.txt` in an isolated environment. Source URLs, hashes, drug IDs and settings are in `configs/oncology_config.json`. Respect provider terms. The builder expects network access and writes raw and derived files locally. Start from an empty data cache. Use the `reproduction.zip` supplement alongside the draft bundle in Drive; the common bundle alone omits the data and graphics scripts. The private repository includes these scripts directly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 data/build_gdsc_dataset.py
python3 src/evaluate_oncology.py --drugs Dabrafenib --n-bootstrap 100 --output-dir /tmp/p8_smoke
python3 src/evaluate_oncology.py --workers 1 --n-bootstrap 2000
python3 src/within_check.py
python3 figures/generate_figures.py
python3 figures/generate_carousel.py
python3 figures/generate_dashboard.py
```

To check the deposited predictions without training, put `oncology_predictions.csv.gz` and the results JSON in `results/`, run the data builder, then `python3 src/recheck.py` (rewrites JSON and summary CSV) and `python3 src/within_check.py`. The predictions file is stored privately in Drive, not in Git. The raw source datasets are not included. Figures use DejaVu Sans. From the repository root, run `python3 orchestration/build_zenodo_bundle.py project-08-oncology-ic50` to typeset the draft (Chrome and PyMuPDF required; see orchestration/README_RELEASE_TOOLS.md).

## Reading the outputs

The CSV delta columns are point estimates; JSON `point_delta` is the observed difference, `delta` the bootstrap mean. The all-lineage summary scores a constant predictor as zero information, not a defined correlation. `within_lineage.csv` leaves undefined correlations blank. The held-out tissue-mean column in the private predictions is the training-mean negative control, constant inside each fold, not an available tissue predictor. Data-driven mutation vocabulary is release-wide; expression variance selection and scaling are training-only. The analysis uses RidgeCV grids in code rather than the unused fixed ridge defaults in the configuration. The original fitting log is historical. We corrected padded bootstrap centering, the R² formula and independent cell resampling for repeated clusters, then regenerated intervals from saved predictions. Model fits were unchanged. The full pipeline has not been independently reproduced from a clean clone.

Hardware reported by the sandbox: Intel Xeon CPU @ 2.80 GHz, ~3.8 GiB RAM. Saved run: 1,660.7 seconds including original scoring. No GPU VM ($0 GPU charges). Agent/subscription costs were not independently itemized. No public deposition or DOI is implied.
