# ML-Soil-Type

What can borehole logs from California's Central Valley tell us about the sediment underground?
This project looks at 45,669 driller's logs (826k layers) and asks how far elevation, depth,
layer thickness and location go in predicting whether a layer is **fine** (clay, silt) or
**coarse** (sand, gravel). It also asks what the dataset's `IS_LITH_HQ` flag actually measures.

Started as a 2025 data science capstone and rebuilt in December 2026 with corrected methods
([what changed](#what-changed-from-the-2025-capstone)).

![Boreholes coloured by share of coarse sediment](figures/wells_frac_coarse.png)

## Research questions and answers

All model scores are 5-fold cross-validated ROC AUC (0.5 = chance). **Well** means no
borehole site is in both train and test. **Spatial** means the model is tested on whole
regions (10 contiguous areas from k-means on borehole locations), and training boreholes
within 25 km of any test borehole are left out. This is the honest setting for "would this
work somewhere new".

| # | Question | Answer |
|---|---|---|
| RQ1 | Is elevation related to sediment type or to `IS_LITH_HQ`? | **Weakly, and not in a straight line.** The coarse share of a log rises from 0.37 below 10 m to 0.50 at 50–100 m, then eases. Elevation band explains about 3 % of the variance. Its link to `IS_LITH_HQ` (AUC 0.63) is not consistent: it holds for logs under 30 m but reverses (AUC 0.34–0.40) for deeper logs. |
| RQ2 | Does layer thickness differ by sediment type, and can one predict the other? | **No, not usefully.** Within a log, fine layers are thicker than coarse ones in 57 % of wells (median gap 0.30 m). Thickness separates the classes with AUC 0.54, and type explains 0.5 % of the variance in thickness. |
| RQ3 | How well do elevation, depth and thickness together predict sediment type in unseen boreholes? | **Weakly:** AUC 0.61 near known boreholes, 0.56 in new regions (gradient boosting). The steadiest pattern is depth: coarse layers make up 40 % of the top 10 m and peak at 53 % at 25–50 m. |
| RQ4 | Does location determine sediment type or `IS_LITH_HQ`, and what is `IS_LITH_HQ`? | **`IS_LITH_HQ` is a rule on log depth and resolution, not soil quality.** A depth-2 tree on total depth, layer count and mean layer thickness matches 97.3 % of wells in-sample (baseline 78.1 %), and log shape predicts it in new regions with AUC 0.97. The original 99.7 % "location predicts soil quality" result was leakage: in new regions the same lat/lon forest scores AUC 0.52. Location helps sediment prediction only near known boreholes. |
| RQ5 | Can boreholes be grouped into zones by sediment composition? | **Loosely, as local zones.** k-means on the coarse share above and below 30 m gives four groups: fine throughout, fine over coarse, coarse over fine and coarse throughout. Location is not used, yet 38 % of nearest neighbours share a cluster against 26 % by chance, also within a single data source. The zones help between nearby boreholes but do not extend to new regions. |

![What predicts IS_LITH_HQ in unseen regions](figures/rq4_lith_hq.png)

## Why the split matters

Location, elevation and `IS_LITH_HQ` are constant within a borehole, and a borehole has
18 layers on average. A random row split puts sibling layers of each test layer into
training, so the model can score well by memorising boreholes:

| Predicting `IS_LITH_HQ` from lat/lon (random forest) | ROC AUC | Balanced accuracy |
|---|---|---|
| random row split (original setup) | 0.99 | 0.97 |
| split by borehole site | 0.88 | 0.81 |
| split by region, 25 km buffer | 0.52 | 0.51 |

Even the borehole split is optimistic, because neighbouring boreholes from the same
drilling campaign share the flag. Every model in this repo reports all three splits
(`src/soil/evaluate.py`). Balanced accuracy uses the training positive rate as the
threshold, so a skewed target is not mistaken for "no signal".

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
- Ten regions with a 25 km buffer are one choice; smaller regions or no buffer give scores
  between the "well" and "spatial" columns. Fold spread (`roc_auc_sd`) comes from one
  partition. It is about 0.005 for the well split but 0.03–0.11 for the spatial split, so
  read spatial differences smaller than that as noise.
- Some boreholes appear twice, exported by two sources at the same coordinates
  (7,741 logs sit within 1 m of another log; linked logs form one site, at most 2.5 m across). Cross-validation keeps each site together, and RQ5 uses
  one log per site, but the duplicates are not removed.

## What changed from the 2025 capstone

The original notebooks are kept at the tag
[`capstone-2025`](https://github.com/VakaruGIT/ML-Soil-Type/tree/capstone-2025).

- **Leakage:** every model used a random row split. All results are now cross-validated by
  borehole site and by area, with a buffer.
- **`IS_LITH_HQ`** was treated as soil quality. It tracks log depth and detail.
- **Missing elevation** was filled with the median. It is missing for one data source
  only, so the fill created a fake signal. It is now left missing.
- **Composition** is measured as coarse / (coarse + fine), so the share of `unknown`
  (much higher in mountain logs) no longer masks the elevation pattern.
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
