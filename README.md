# ML-Soil-Type

**How predictable is underground sediment from borehole logs, and how much do common
evaluation shortcuts overstate it?**

45,669 driller's logs (826k layers) from California's Central Valley, each layer labelled
**fine** (clay, silt) or **coarse** (sand, gravel).

The 2025 version of this project reported **99.7 % accuracy** predicting "soil quality" from
latitude and longitude. Neither part held up:

- The target, `IS_LITH_HQ`, is not soil quality. It flags how deep and detailed a log is.
- The 99.7 % came from leakage. Every borehole has about 18 layers sharing the same
  coordinates and label, and a random row split puts them on both sides of the split.
  Tested on regions the model has not seen, the same model scores **AUC 0.52**, which is chance.

The rebuild re-asks the questions with evaluation that respects boreholes and distance. It
ends with a model that works where it should: near known boreholes.

![Prediction quality falls with distance to the nearest known borehole](figures/rq4_neighbour_distance.png)

## Research questions and answers

Scores are 5-fold cross-validated ROC AUC (0.5 = chance, 1 = perfect). Each model is tested
three ways:

- **random**: shuffled rows, the 2025 setup, which leaks
- **well**: no borehole site in both train and test, so the score is for nearby unseen boreholes
- **spatial**: whole regions held out (10 contiguous areas), and training boreholes within
  25 km of any test borehole dropped, so the score is for new regions

| # | Question | Answer |
|---|---|---|
| RQ1 | Which single factors (elevation, depth, layer thickness) relate to sediment type? | **Depth** is the clearest: coarse layers are 40 % of the top 10 m and 53 % at 25–50 m. **Elevation** is weak and not in a straight line: the coarse share rises from 0.37 to 0.50, then eases; elevation explains about 3 % of the variation. **Thickness** has no useful link (AUC 0.54). |
| RQ2 | How well can sediment type be predicted near known boreholes, and in new regions? | **Weakly.** Gradient boosting on elevation, depth and thickness: AUC 0.61 near known boreholes, 0.56 in new regions. Coordinates help only near known boreholes (0.61 to 0.65). |
| RQ3 | What does `IS_LITH_HQ` measure, and why did the 99.7 % result fail? | **A rule on log depth and resolution.** A depth-2 tree on total depth, layer count and mean layer thickness matches 97.3 % of wells in-sample (always guessing "flagged" gets 78.1 %). Log shape predicts it in new regions with AUC 0.97, against 0.58 for location. The 2025 lat/lon model scores AUC 0.99 on a random split, 0.88 when boreholes are kept apart and 0.52 in new regions. |
| RQ4 | Can a borehole's layers be predicted from its nearest neighbours at the same depth? | **Yes, nearby.** Inverse-distance interpolation from the 20 nearest boreholes, added to the RQ2 model, lifts AUC from 0.61 to 0.66. It reaches 0.69 within 500 m of a known borehole and fades to about 0.60 beyond 1 km. In new regions it adds nothing. |
| RQ5 | Can boreholes be grouped into zones by sediment composition? | **Loosely, as local zones.** Four groups: fine throughout, fine over coarse, coarse over fine, coarse throughout. Location is not used, yet 38 % of nearest neighbours share a cluster against 26 % by chance, also within a single data source. |

![Borehole clusters by sediment composition](figures/rq5_clusters_map.png)

## Why the split matters

| Predicting `IS_LITH_HQ` from lat/lon (random forest) | ROC AUC | Balanced accuracy |
|---|---|---|
| random row split (2025 setup) | 0.99 | 0.97 |
| split by borehole site | 0.88 | 0.81 |
| split by region, 25 km buffer | 0.52 | 0.51 |

Even the borehole split is optimistic, because neighbouring boreholes from the same drilling
campaign share the flag. Balanced accuracy uses the training positive rate as the threshold,
so a skewed target is not mistaken for "no signal".

## Repository layout

```
src/soil/data.py         raw export -> layer table (with depth) -> well table; site keys, regions
src/soil/evaluate.py     random / by-site / spatial cross-validation
src/soil/neighbours.py   depth-matched inverse-distance interpolation from nearby boreholes
notebooks/
  01_data.ipynb                  parsing, cleaning decisions, overview
  02_rq1_single_factors.ipynb
  03_rq2_predictability.ipynb
  04_rq3_lith_hq.ipynb
  05_rq4_neighbours.ipynb
  06_rq5_zones.ipynb
figures/                 plots used in this README
tests/                   unit tests for parsing, splitting and neighbour features
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
jupyter lab notebooks/
```

The data is not committed. See [data/README.md](data/README.md) for the download.
RQ2 to RQ4 fit dozens of models on 760k rows and take a few minutes each.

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
- Some boreholes appear twice, exported by two sources at the same coordinates (7,741 logs
  sit within 1 m of another log; linked logs form one site, at most 2.5 m across).
  Cross-validation keeps each site together, and RQ5 uses one log per site, but the
  duplicates are not removed.
- The neighbour model (RQ4) is plain inverse-distance weighting, and k = 20 was picked on one
  fold. Kriging or a model of layer sequences could do better near boreholes; nothing will do
  much far from them.

## What changed from the 2025 capstone

The original notebooks are kept at the tag
[`capstone-2025`](https://github.com/VakaruGIT/ML-Soil-Type/tree/capstone-2025).

- **Leakage:** every model used a random row split. All results are now cross-validated by
  borehole site and by region, with a buffer.
- **`IS_LITH_HQ`** was treated as soil quality. It tracks log depth and detail.
- **Missing elevation** was filled with the median. It is missing for one data source
  only, so the fill created a fake signal. It is now left missing.
- **Composition** is measured as coarse / (coarse + fine), so the share of `unknown`
  (much higher in mountain logs) no longer masks the elevation pattern.
- **Contradictions** between notebooks are gone: swapped medians in the EDA, opposite
  conclusions on elevation, R² reported as "accuracy", "9 clusters" for 8.
- **Clustering** used label-encoded sediment codes as numbers and included coordinates.
  It now uses composition only and tests spatial coherence separately.
- **Research questions** were regrouped: single factors, predictability, the `IS_LITH_HQ`
  audit, a new neighbour-based model, and zones.
- **Reproducibility:** the notebooks share one data module and one data path, and every
  notebook runs top to bottom. Unit tests and CI are added. The 55 MB of HTML exports and the
  unused TensorFlow models are removed.

## Contributors

2025 capstone: Andrei-Flavius Văcaru, Lunic Dumitru, mihailupasco, Gheorghe Tutunaru, xDGeo.
2026 rebuild: Andrei-Flavius Văcaru.
