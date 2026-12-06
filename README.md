# Data Analytics & Visualization (DMV) Assignment

This repository contains my two mandatory DMV assignment as Jupyter notebooks, with the datasets, console outputs and high-resolution charts.

## Assignments and notebooks

| # | Topic (from Table 2) | Notebook |
|---|---|---|
| 1 | **Topic 44** - Reducing Road Fatalities in India with Special Focus on Pedestrians and Cyclists | [`Topic44_Road_Fatalities.ipynb`](Topic44_Road_Fatalities.ipynb) |
| 2 | **Topic 30** - Undertrial Detention and Prison Overcrowding in India | [`Topic30_Undertrial_Detention.ipynb`](Topic30_Undertrial_Detention.ipynb) |

**Each notebook shows the well-commented code, console output and charts together and opens directly on GitHub, so nothing needs to be installed to read it.** Each notebook is self-contained: the helper functions are defined in its first section, and it creates its own `data/` and `outputs/` folders when run.

## Repository structure

```
README.md
requirements.txt
Topic44_Road_Fatalities.ipynb        Assignment 1
Topic30_Undertrial_Detention.ipynb   Assignment 2
make_qr.py                           helper to generate the repository QR code
data/                                generated datasets (CSV and JSON)
outputs/topic44/                     16 charts for Topic 44 (200 dpi PNG)
outputs/topic30/                     16 charts for Topic 30 (200 dpi PNG)
console_output/                      console logs of the submitted run
report/                              printable report (Word)
```

## How to run

**Google Colab (easiest)**
1. Open Colab, choose File, then Upload notebook, and select a `.ipynb` file from this repo.
2. Click Runtime, then Run all.
3. Data and charts are created automatically in the `data/` and `outputs/` folders.

## Datasets

Both datasets are **synthetic**, generated in Python as permitted by the assignment brief. The generators are seeded with my roll number (`np.random.seed(12413006)` and `np.random.default_rng(12413006)`), so every run reproduces the same data. Realistic data-quality problems were injected deliberately (missing values, impossible values, duplicates, inconsistent spellings, conflicting values across sources) so the preprocessing pipeline could be demonstrated.

| Topic | File | Format | Content |
|---|---|---|---|
| 44 | `road_crashes_police.csv` | CSV | 2,400 police-recorded crashes (12 Haryana districts, 2022-2024) |
| 44 | `emergency_response.json` | JSON (nested) | Emergency-services feed: response time, hospital level, trauma centre |
| 30 | `prisons_dept.csv` | CSV | 660 prison-year records (220 prisons, 14 states, 2021-2023) |
| 30 | `legal_aid_courts.json` | JSON (nested) | Legal-aid lawyers, paralegals, video hearings, review-committee meetings |
| 30 | `daily_census.csv` | CSV | Daily undertrial population of one jail (512 days) |
