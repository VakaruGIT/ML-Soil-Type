# ML-Soil-Type

What can borehole logs from California's Central Valley tell us about the sediment underground?
This project looks at 45,669 driller's logs (826k layers) and asks how far elevation, depth,
layer thickness and location go in predicting whether a layer is **fine** (clay, silt) or
**coarse** (sand, gravel). It also asks what the dataset's `IS_LITH_HQ` flag actually measures.

Started as a 2025 data science capstone and rebuilt in December 2026 with corrected methods
([what changed](#what-changed-from-the-2025-capstone)).

![Boreholes coloured by share of coarse sediment](figures/wells_frac_coarse.png)

## Research questions and answers

All model scores are 5-fold cross-validation, ROC AUC (0.5 = chance). **Spatial** means
the model is tested on 25 km × 25 km areas it has never seen. This is the honest
setting for "would this work somewhere new".

| # | Question | Answer |
|---|---|---|
| RQ1 | Is elevation related to sediment type or to `IS_LITH_HQ`? | **Not to sediment type** (Spearman rho = 0.007 between elevation and the coarse share of a log). Weakly to `IS_LITH_HQ` (AUC 0.62), but only as a proxy for how deep logs are drilled. |
| RQ2 | Does layer thickness differ by sediment type, and can one predict the other? | **No, not usefully.** Fine layers are marginally thicker (median 3.35 m vs 3.05 m), but thickness separates fine and coarse with AUC 0.54, and type explains 0.5 % of the variance in log thickness. |
| RQ3 | How well do elevation, depth and thickness together predict sediment type in unseen boreholes? | **Weakly:** AUC 0.60 with gradient boosting on the spatial split, against 0.55 for logistic regression. Coarse layers are least common in the top 10 m (40 %) and peak at 25–50 m (53 %). |
| RQ4 | Does location determine sediment type or `IS_LITH_HQ`, and what is `IS_LITH_HQ`? | Location adds a little to sediment prediction (AUC 0.60 to 0.62 spatial). **`IS_LITH_HQ` is a log-quality flag, not soil quality:** a two-level tree on log depth and layer thickness reproduces it for 97 % of wells. The original 99.7 % "location predicts soil quality" result came from borehole leakage and drops to balanced accuracy 0.54 in new areas. |
| RQ5 | Can boreholes be grouped into zones by sediment composition? | **Loosely.** k-means on the coarse share above and below 30 m gives four groups (fine throughout, fine over coarse, coarse over fine, coarse throughout). They form spatially coherent zones even though location is not used: 39 % of nearest neighbours share a cluster, against 26 % by chance. |

![What predicts IS_LITH_HQ in unseen regions](figures/rq4_lith_hq.png)

## Why the split matters

Location, elevation and `IS_LITH_HQ` are constant within a borehole, and a borehole has
18 layers on average. A random row split puts sibling layers of each test layer into
training, so the model can score well by memorising boreholes:

| Predicting `IS_LITH_HQ` from lat/lon (random forest) | ROC AUC | Balanced accuracy |
|---|---|---|
| random row split (original setup) | 0.99 | 0.96 |
| split by borehole | 0.90 | 0.84 |
| split by 25 km area | 0.68 | 0.54 |

Every model in this repo reports all three splits (`src/soil/evaluate.py`).

## Repository layout

```
src/soil/data.py       raw export -> layer table (with depth) -> well table
src/soil/evaluate.py   random / by-borehole / spatial cross-validation
notebooks/
  01_data.ipynb                         parsing, cleaning decisions, overview
  02_rq1_elevation.ipynb
  03_rq2_thickness.ipynb
  04_rq3_joint_model.ipynb
  05_rq4_location_and_log_quality.ipynb
  06_rq5_clustering.ipynb
figures/               plots used in this README
tests/                 unit tests for parsing and splitting
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
jupyter lab notebooks/
```

The data is not committed. See [data/README.md](data/README.md) for the download.
RQ3 and RQ4 fit a few dozen models on 760k rows and take a few minutes each.

## Data

[SedimentTypeLocation](https://redivis.com/datasets/ahv5-95den8924) on Redivis: one row per
borehole log, with layer thickness, a simplified sediment type (`fine`, `coarse`, `rock`,
`unknown`), USCS symbol and the driller's original description. Coordinates are WGS84
lat/lon and NAD83 California Albers (`UTMX`, `UTMY`, metres). Elevation is in metres
and is missing for the `stanfordenvgp` source.

## Limitations

- The meaning of `IS_LITH_HQ` is inferred from the data. The dataset documentation was not
  available to confirm it.
- Sediment type is only fine vs coarse. The 2026 export no longer has the finer classes
  (clay, sand, gravel, ...) that the 2025 version had. Only `ORIGINAL_DESCRIPTION` keeps them,
  as free text.
- Driller's logs are recorded in feet and by hand, so thickness is rounded and the
  descriptions vary between drillers.
- Spatial blocks of 25 km are one choice. Smaller blocks give scores between the
  "borehole" and "spatial" columns.

## What changed from the 2025 capstone

The original notebooks are kept at the tag
[`capstone-2025`](https://github.com/VakaruGIT/ML-Soil-Type/tree/capstone-2025).

- **Leakage:** every model used a random row split. All results are now cross-validated by
  borehole and by area.
- **`IS_LITH_HQ`** was treated as soil quality. It tracks log depth and detail.
- **Missing elevation** was filled with the median. It is missing for one data source
  only, so the fill created a fake signal. It is now left missing.
- **Contradictions** between notebooks are gone: swapped medians in the EDA, opposite
  conclusions on elevation, R² reported as "accuracy", "9 clusters" for 8.
- **Clustering** used label-encoded sediment codes as numbers and included coordinates.
  It now uses composition only and tests spatial coherence separately.
- **Reproducibility:** the notebooks now share one data module and one data path, and
  every notebook runs top to bottom. Unit tests and CI are added. The 55 MB of HTML exports
  and the unused TensorFlow models are removed.

## Contributors

2025 capstone: Andrei-Flavius Văcaru, Lunic Dumitru, mihailupasco, Gheorghe Tutunaru, xDGeo.
2026 rebuild: Andrei-Flavius Văcaru.
