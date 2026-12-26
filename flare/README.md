# Full-disk Solar Flare Forecasting Dataset Generator

## Description

This module downloads the **NOAA NCEI GOES Level 2 Science-Quality Flare Report** (`xrsf-l2-flrpt_science`) and generates flaring activity labels using a 24h rolling prediction window (1h cadence). The output includes binary labels based on both the **maximum flare class** and **cumulative flare intensity** within each window.

> **Why NOAA Level 2 instead of HEK?**
> The NOAA Level 2 Science-Quality Flare Report (`xrsf-l2-flrpt_science`, GOES-08 through GOES-19) is already **retrospectively reprocessed and cross-calibrated across GOES satellites**, removing inter-satellite calibration differences. In contrast, the legacy **HEK flare catalog is not cross-calibrated across GOES satellites**.

- Data repository: https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/xrsf-l2-flrpt_science/
- Documentation: [GOES Flare Report ReadMe (PDF)](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/docs/GOES_Flare_Report_ReadMe.pdf)

## Project Structure

```bash
flare/
├── flare_catalog.py        # Downloads & normalizes the latest NOAA NCEI Level 2 flare catalog
├── flare_catalog.csv       # Generated output from flare_catalog.py (not checked into git)
├── flare_index_creator.py  # Generates rolling-window flare labels and split CSVs
└── flare.py                # (Dataloader) Loads 4096×4096 input raster images and flare labels
```

## Features

- Downloads the latest NOAA Level 2 cross-calibrated composite flare report (`sci_xrsf-l2-flrpt_geo_*.csv`), preserving all raw NOAA columns and normalizing core columns (`event_starttime`, `event_peaktime`, `event_endtime`, `fl_goescls`)
- Converts GOES flare classes (C/M/X) into numeric sub-class values (`A`/`B` excluded from the cumulative sum as `0.0`)
- Ranks `max_goes_class` and evaluates `label_max` using numeric magnitude across all classes (`A`/`B`/`C`/`M`/`X`)
- Applies a 24h rolling window (`23h 59m 59s`) with a 1h cadence using `timestep` as the index column
- Generates binary labels:
  - `label_max`: `1` if the maximum flare class in the window is `>= M1.0`, else `0`
  - `label_cum`: `1` if the cumulative C/M/X sub-class intensity in the window is `>= 10.0`, else `0`
- Optionally filters timestamps with an external input index file (`--valid_input_df` / `--input_index_path`)

## Converting Flare Classes to Sub-Class Values

| Flare Class | Cumulative Multiplier (`sub_cls`) | Example |
|-------------|-----------------------------------|---------|
| A / B       | Excluded (`0.0`)                  | B3.8 → 0.0 |
| C           | ×1                                | C3.2 → 3.2 |
| M           | ×10                               | M1.0 → 10.0 |
| X           | ×100                              | X2.5 → 250.0 |

## Data Split Strategy

Implemented in `assign_split()` in `flare_index_creator.py` (statistics below cover `2010-05-12 00:00:00` to `2026-12-12 23:00:00`, 1h cadence — the last complete 24h window available in the catalog):

| Split | Date Rule |
|-------|-----------|
| `training` | All days in `2010`, and all days in `2011–2019` excluding `validation` and `leaky_validation` dates |
| `validation` | **January 15–31** for each year in `2011–2019` |
| `leaky_validation` | **January 1–14** and **February 1–14** for each year in `2011–2019` (buffer around validation windows to prevent temporal leakage) |
| `test` | All days from **`2020-01-01` onward** |

## Dataset Statistics

Computed from NOAA Level 2 release `sci_xrsf-l2-flrpt_geo_s19950103_e20261213_v1-0-1.csv` (updated `2026-12-14`, 82,345 total events spanning `1995-01-03` to `2026-12-13`: **A=15, B=29,981, C=46,276, M=5,707, X=366**). Numbers may change slightly when newer NOAA releases are downloaded.

### 1. Rolling-Window Index Samples by Split (`2010-05-12` to `2026-12-12 23:00:00`)

Generated with `--start 2010-05-12 --stop "2026-12-13 00:00:00"` (1h cadence, `23h 59m 59s` rolling window). Counts reflect the highest flare class (`max_goes_class`) occurring inside each 24h forecasting window (`FQ` = no flare in window):

| Split | Samples | Share | FQ | A | B | C | M | X | `label_max=1` (`≥M1.0`) | `label_cum=1` (`≥10`) |
|-------|--------:|------:|---:|--:|--:|--:|--:|--:|------------------------:|----------------------:|
| `training` | 74,784 | 51.43% | 17,368 | 0 | 17,750 | 27,774 | 10,443 | 1,449 | 11,892 (15.90%) | 23,841 (31.88%) |
| `validation` | 3,672 | 2.53% | 627 | 0 | 922 | 1,570 | 505 | 48 | 553 (15.06%) | 1,016 (27.67%) |
| `leaky_validation` | 6,048 | 4.16% | 1,282 | 0 | 1,358 | 2,229 | 1,107 | 72 | 1,179 (19.49%) | 2,098 (34.69%) |
| `test` | 60,912 | 41.89% | 8,559 | 0 | 7,729 | 25,705 | 16,800 | 2,119 | 18,919 (31.06%) | 33,184 (54.48%) |
| **Total** | **145,416** | **100.00%** | **27,836** | **0** | **27,759** | **57,278** | **28,855** | **3,688** | **32,543 (22.38%)** | **60,139 (41.36%)** |

### 2. Full NOAA Level 2 Catalog Flare Class Counts (`1995-01-03` to `2026-12-13`)

Total individual flare events in `sci_xrsf-l2-flrpt_geo_s19950103_e20261213_v1-0-1.csv`:

| Flare Class | A | B | C | M | X | Total Events |
|-------------|---:|---:|---:|---:|---:|---:|
| Count | 15 | 29,981 | 46,276 | 5,707 | 366 | **82,345** |
| Share | 0.02% | 36.41% | 56.20% | 6.93% | 0.44% | **100.00%** |

*(Within the `2010-05-12` to `2026-12-13` forecasting period alone, the catalog contains 43,932 events: A=7, B=14,493, C=26,019, M=3,234, X=179.)*

## Requirements

- Python 3.9+
- `pandas`
- `numpy`
- `requests`
- `beautifulsoup4`

Install dependencies (e.g., inside the `surya-bench` conda environment):

```bash
pip install pandas numpy requests beautifulsoup4
```

## Usage

```bash
# 1. Download the full NOAA Level 2 science-quality flare catalog
python flare/flare_catalog.py

# 2. Generate train/validation/leaky_validation/test index CSVs (2010-2026)
python flare/flare_index_creator.py --start 2010-05-12 --stop "2026-12-13 00:00:00"
```

### Download and Train with Surya AR Flare Dataset

- Download the processed data from Hugging Face:
```bash
hf download nasa-ibm-ai4science/surya-bench-flare-forecasting --repo-type dataset --local-dir surya_flare_forecasting
```
- Train models using Surya/UNet: https://github.com/NASA-IMPACT/Surya/tree/main/downstream_examples/solar_flare_forcasting

## Contact

- Jinsu Hong [jhong36@gsu.edu]
- Kang Yang [kyang30@student.gsu.edu]
- Berkay Aydin [baydin2@gsu.edu]
