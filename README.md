# Does gold still hedge SMI losses in Swiss francs?

Advanced Data Analytics (HEC Lausanne), semester project, autumn 2026. Author: Méline Carpin.

The project asks whether gold still rises in Swiss francs when the SMI falls sharply, or whether the franc's own appreciation cancels the protection gold offers in US dollars (linear regression, Gaussian process regression, Gaussian mixture regimes). It then asks whether next month's correlation between gold in francs and the SMI can be forecast, and what that forecast is worth to a franc investor holding a portfolio of the SMI and gold.

## Install

Requirements: Python 3.12 or later and an internet connection (to download the packages and the Yahoo Finance data). Developed with Python 3.14.3; `requirements.txt` pins the exact package versions used.

```
git clone https://github.com/MelineCarpin/gold-chf-hedge.git
cd gold-chf-hedge
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then start Jupyter from the same terminal, so that the notebooks use this environment:

```
jupyter lab
```

In VS Code, open the repository folder and select the `.venv` kernel instead.

Tested in a fresh clone in the Nuvolos workspace (Python 3.12) with these commands: all pinned versions install and every notebook runs. If an older Python cannot install these exact versions, remove the `==…` parts and install the latest versions instead.

## Run

Open the notebooks in `notebooks/` and run each one from top to bottom on a fresh kernel (Restart Kernel and Run All), **in this order**:

| Notebook | What it does | Time |
| --- | --- | --- |
| `01_get_data` | Downloads daily prices from Yahoo Finance into `data/raw/` (needs internet) | < 1 min |
| `02_clean` | Aligns the series, builds gold in CHF, weekly returns, the large-loss flag; counts the 270 monthly correlations | < 1 min |
| `03_linear` | Step 1: regression of gold on the SMI with a large-loss slope (CHF, USD, USD/CHF) | < 1 min |
| `04_gp` | Step 2: Gaussian process response curves; robustness without the SNB week and with a Matérn kernel | ≈ 4 min |
| `05_regimes` | Market regimes with a Gaussian mixture; gold's return in each regime | < 1 min |
| `06_hedge_forecast` | Forecast of next month's gold–SMI correlation, expanding window 2018–2026 | ≈ 6 min |
| `07_portfolio` | SMI + gold portfolios in CHF: value of gold and of the forecast | < 1 min |

`02` must run after `01`, and `07` after `06` (it reads `results/forecasts_hedge.csv`). Notebooks `03` to `06` only need the output of `02`. Shared functions are in `src/utils.py`.

To run all notebooks from a terminal instead (Linux, macOS or Nuvolos):

```
for n in 01_get_data 02_clean 03_linear 04_gp 05_regimes 06_hedge_forecast 07_portfolio; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/$n.ipynb || break; done
```

**Total running time: about 12 minutes** on a laptop or in the provided Nuvolos workspace. No other computing resource is used.

All random steps use a fixed seed. The Gaussian process hyperparameters are found by numerical optimisation, which can end at very slightly different values on another machine: re-running `04_gp` and `06_hedge_forecast` elsewhere can change the GP figures in the third decimal (for example the GP's RMSE in Table 10), without changing any conclusion. All other results are identical.

## Outputs

- `figures/`: every figure in the paper (`fig1` to `fig9`).
- `results/`: every table in the paper as CSV (`table0` to `table15`), plus the monthly forecasts and portfolio returns.
- `data/raw/` and `data/processed/`: the downloaded and cleaned data, created by `01_get_data` and `02_clean` (not stored in the repository, see Data).

## Data

Source: Yahoo Finance, downloaded with the `yfinance` package (`01_get_data`). Daily closing prices from 17 September 2003 (first USD/CHF price) to 30 September 2026:

- gold futures, USD per ounce (`GC=F`);
- USD/CHF exchange rate, CHF per USD (`CHF=X`);
- Swiss Market Index, price index without dividends (`^SSMI`).

Cleaning (`02_clean`): only days with all three prices are kept, which gives 5,623 days; 384 days are dropped. Gold in CHF = gold in USD × USD/CHF. Friday-to-Friday log returns give 1,202 non-overlapping weeks; 110 are large-loss weeks (SMI return below its 10th percentile, computed on 2003–2017 only). Training sample 2003–2017, test sample 2018–2026.

**Licence.** Yahoo Finance data are provided for personal use and may not be redistributed, so the data files are not stored in this public repository (Requirement 4.15). `01_get_data` downloads them; it needs an internet connection and the `yfinance` package. Yahoo occasionally revises past prices, so a new download can differ slightly from the data used in the paper (5,623 days, 1,202 weeks); small differences in the last digits of some results are then expected.

## Paper and AI tools

- Paper: [paper/report_MélineCarpin.pdf](paper/report_MélineCarpin.pdf)

- The AI tools used and what they were used for are declared in the appendix of the paper.

## Video presentation

Recording of the presentation (12 min 30 ): [watch on Google Drive](https://drive.google.com/file/d/14tJF0QII_r7xw_xuj99kDSDXRC8AiKIY/view?usp=sharing)
the file is too large for the repository;
