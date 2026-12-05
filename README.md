# COVID-19 vaccines: who supplied the doses and who rolled out fastest?

> **[Open the live dashboard](https://devk-stack.github.io/COVID-vaccine-rollout/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_supplier_share.png)


## The answer
**Two mRNA makers supplied 87% of the 3.5 billion doses** reported by manufacturer, and **national income set the pace of rollout.** A clustering model sorts 157 countries into four archetypes, and a driver model shows which country traits predict final coverage.

## Charts

![01 supplier share](charts/01_supplier_share.png)

![02 mrna share distribution](charts/02_mrna_share_distribution.png)

![03 rollout speed by income](charts/03_rollout_speed_by_income.png)

![04 coverage drivers](charts/04_coverage_drivers.png)

![05 rollout archetypes](charts/05_rollout_archetypes.png)

_Interactive dashboard: download `dashboard.html` and open it in any browser (GitHub shows HTML files as code, not as a page)._

## What we found
1. **Supply was concentrated.** Pfizer/BioNTech supplied 66% and Moderna 21%.
2. **Country mixes differed sharply.** mRNA share ranged from 20% to 100%.
3. **Income set the pace.** Lowest income: 458 days to 40% (43% got there); Lower-middle: 257 days to 40% (64% got there); Upper-middle: 245 days to 40% (80% got there); Highest income: 191 days to 40% (100% got there)
4. **Drivers.** A random forest explains 45% of final-coverage variation (5-fold cross-validated, 157 countries); top factor: life_exp.
5. **Four archetypes.** Fast and high coverage (67 countries, median peak 76%); Steady, mid coverage (46 countries, median peak 55%); Plateaued below 40% (22 countries, median peak 31%); Low income, low coverage (22 countries, median peak 21%)

## What we recommend
- Diversify supplier contracts to avoid single-supplier risk.
- Direct support to the two low-coverage archetypes.
- Use the driver model for screening and forecasting, not for proving cause.

> **[Open the live dashboard](https://devk-stack.github.io/COVID-vaccine-rollout/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_supplier_share.png)
- Publish manufacturer-level data everywhere.

> **Data note:** Manufacturer data covers 44 countries only. Driver model shows association, not cause; with ~170 countries its accuracy is indicative.

## How we got there
1. Query 196k country-day and 68k manufacturer rows in SQL (DuckDB): window functions, QUALIFY, FILTER, LAG, joins (`queries.sql`).
2. Compute supplier shares, mRNA share and a concentration index (HHI) per country.
3. Measure rollout speed: days from first dose to 10% and 40% fully vaccinated.
4. Fit a random forest on income, age, development index, life expectancy and beds; judge by 5-fold cross-validation.
5. Cluster countries with K-means into four archetypes (see `ML_EXPLAINED.md`).

**Data:** Our World in Data COVID-19 vaccination data (github.com/owid/covid-19-data); 196k country-day and 68k manufacturer records

## What is in this folder
| File | Purpose |
|---|---|
| `analysis.py` | Pipeline: SQL + ML |
| `queries.sql` | Four SQL queries |
| `ML_EXPLAINED.md` | Plain-English ML guide + interview Q&A |
| `dashboard.html` | Interactive dashboard |
| `charts/` | Five consulting-style charts |
| `excel/` | Formula dashboard and native PivotTables |
| `data/` | Query outputs |

## Reproduce
```bash
pip install pandas matplotlib plotly xlsxwriter duckdb scikit-learn
python analysis.py
```

## Raw data
Download from https://github.com/owid/covid-19-data/tree/master/public/data and save next to `analysis.py`: `covid.csv` (from `owid-covid-data.csv`), `vax.csv` (from `vaccinations/vaccinations.csv`) and `vax_mfr.csv` (from `vaccinations/vaccinations-by-manufacturer.csv`). Not stored here because of size.
