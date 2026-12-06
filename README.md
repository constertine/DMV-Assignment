# DMV Assignment

**Start with the notebooks** (`Topic44_Road_Fatalities.ipynb`, `Topic30_Undertrial_Detention.ipynb`): they show the code, console output and charts together and render directly on GitHub, no setup needed. The same code is also available as plain Python scripts.

Two end-to-end analytics studies (synthetic datasets seeded with `np.random.seed(12413006)`):

| Topic | Notebook | Script | Data | Charts |
|---|---|---|---|---|
| 44 - Reducing Road Fatalities (Pedestrians & Cyclists) | `Topic44_Road_Fatalities.ipynb` | `topic44_road_fatalities.py` | `data/road_crashes_police.csv`, `data/emergency_response.json` | `outputs/topic44/` |
| 30 - Undertrial Detention & Prison Overcrowding | `Topic30_Undertrial_Detention.ipynb` | `topic30_undertrial.py` | `data/prisons_dept.csv`, `data/legal_aid_courts.json`, `data/daily_census.csv` | `outputs/topic30/` |

The notebooks are self-contained (helper functions are defined inside them). `dmv_lib.py` holds the shared, commented functions (imputation, outliers, binning, redundancy tests, leakage-free
pipelines, PCA, Haar wavelet, numerosity reduction, normalisation, supervised discretisation, ANOVA, plots).


