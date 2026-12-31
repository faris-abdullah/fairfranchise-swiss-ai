# FairFranchise — Explainable AI Navigator for Swiss Health Insurance

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://fairfranchise-swiss-ai.streamlit.app/)
[![CI](https://github.com/faris-abdullah/fairfranchise-swiss-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/faris-abdullah/fairfranchise-swiss-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

> **Which Swiss basic health insurance franchise (deductible) is cheapest for me—and can I actually afford it in a bad year?**

**[Try the Live App on Streamlit](https://fairfranchise-swiss-ai.streamlit.app/)**

---

## Business & Social Problem

Switzerland relies heavily on out-of-pocket health spending: households directly funded **21.3%** of total healthcare costs in 2024 (FSO, 2026). Every autumn, adults choose a statutory franchise between **CHF 300 and CHF 2,500** plus a 10% co-payment capped at **CHF 700**—meaning a high franchise saves premiums but exposes households to up to **CHF 3,200** in regular annual cost sharing.

Official comparison tools (such as Priminfo) only calculate totals for *user-entered* costs; they neither estimate likely costs nor check whether a household's savings cover a bad year. In 2024, **5.5%** of Swiss residents aged 16+ forwent necessary medical or dental care for financial reasons—rising to **9.8%** among those at risk of poverty (FOPH & Obsan, 2026).

**FairFranchise** bridges these three sequential gaps (**Predict → Explain → Protect**) to advance **UN SDG Target 3.8** (financial risk protection & universal healthcare access):

```mermaid
flowchart LR
    A[User Inputs<br/>Age, BMI, Smoking, Savings,<br/>Canton, Chronic History] --> B[Predict<br/>Depth-3 Decision Tree<br/>+ Swiss FOPH Age Scaling]
    B --> C[KVG / KVV Financial Engine<br/>6 Franchise Levels CHF 300–2,500<br/>70% Max Discount + CHF 700 Cap]
    C --> D[Explain<br/>Plain-Language Trade-Offs<br/>EN / DE / FR / IT]
    C --> E[Protect<br/>Bad-Year Savings Check<br/>Cantonal Subsidies & Budget Help]
```

---

## Key Features

- **Predict (Explainable ML):** Trains an interpretable depth-3 `DecisionTreeRegressor` (`criterion="absolute_error"`, `max_depth=3`, `min_samples_leaf=20`, `random_state=42`) on age, BMI, and smoking status to assign users to one of **8 transparent cost groups**, scaled to Swiss expenditure levels using 2024 FOPH (BAG) age-group averages. Users with chronic conditions can enter prior-year costs (`max(predicted, last_year_costs)`).
- **Explain (Swiss KVG / KVV Math):** Computes exact annual totals (`annual premium − legal max 70% discount + min(costs, f) + min(0.1 × max(costs − f, 0), 700)`) across all 6 franchise levels and generates deterministic plain-language summaries.
- **Protect (Liquidity Safeguard):** Flags when a user's current franchise exceeds available savings (`franchise + CHF 700 > savings`), links to the relevant cantonal premium-subsidy office, and—when savings are under CHF 1,000 so no level is covered—recommends CHF 300 as the **lowest-risk level** with a referral to free budget counselling ([Budgetberatung Schweiz](https://budgetberatung.ch/)).
- **Four Swiss Languages:** Full UI, cost-group labels, warnings, and cantonal names in **English (EN)**, **German (DE)**, **French (FR)**, and **Italian (IT)**, plus one-click presets for the paper's benchmark personas (**Lea** and **Marco**).

---

## Model Evaluation & Worked Personas

### 1. Out-of-Sample Accuracy (5-Fold CV & 80/20 Holdout Test)

| Method | 5-Fold CV MAE (USD) | Holdout Test MAE (USD) | Reduction vs. Median Baseline |
| :--- | :---: | :---: | :---: |
| Overall Average Baseline | 9,004 ± 339 | 9,593 | — |
| Overall Median Baseline | 8,283 ± 480 | 8,642 | — |
| **Depth-3 Decision Tree (FairFranchise)** | **2,551 ± 319** | **2,361** | **−69% (CV) / −73% (Test)** |

- **Franchise Decision Quality:** In a Swiss-scaled simulation, the depth-3 tree selected the cheapest franchise for **92.5%** of records (vs. **57.9%** for the median baseline).
- **Why Depth-3 Instead of a Black Box?** A depth-4 tree or Random Forest reduced CV MAE by a further 13%–17%, but replaced 8 readable, auditable cost groups with 15 groups or 300 averaged trees. We intentionally kept the depth-3 tree for transparency and trust in social/counselling contexts.

### 2. Benchmark Personas (Paper Validation)

| Metric | Lea (Healthy, Young Adult) | Marco (Chronic Condition, Low Savings) |
| :--- | :--- | :--- |
| **Profile** | 27, BMI 22, non-smoker | 55, BMI 31, non-smoker, diabetes |
| **Available Savings** | CHF 8,000 | CHF 2,000 |
| **Annual Costs Used** | CHF 609 *(model estimate)* | CHF 6,000 *(prior year > CHF 3,137 model estimate)* |
| **Recommended Franchise** | **CHF 2,500** *(saves CHF 1,262/yr)* | **CHF 300** *(CHF 2,500 costs CHF 440 more)* |
| **Protect Status** | Covered *(CHF 3,200 max ≤ CHF 8,000)* | **Warning triggered** *(CHF 3,200 max > CHF 2,000)* + subsidy link |

---

## Repository Structure

```text
fairfranchise-swiss-ai/
├── app.py                     # Main Streamlit app (model training, Swiss scaling, KVG/KVV math, UI)
├── translations.py            # Multilingual strings & canton labels (EN, DE, FR, IT)
├── fairfranchise_model.joblib # Serialised model artifact (app.py trains & caches live via @st.cache_resource)
├── requirements.txt           # Python dependencies (streamlit, pandas, numpy, scikit-learn, joblib)
├── tests/
│   └── test_kvg_math.py       # Pytest verification of Swiss KVG/KVV rules, cost groups, and i18n parity
├── .github/workflows/ci.yml   # Automated pytest CI workflow
└── LICENSE                    # MIT License
```

---

## Run Locally & Run Tests

```bash
git clone https://github.com/faris-abdullah/fairfranchise-swiss-ai.git
cd fairfranchise-swiss-ai
pip install -r requirements.txt
streamlit run app.py
```

Run the automated test suite:

```bash
pip install pytest
pytest -v
```

---

## Data Sources & Methodology

- **Training Data:** 1,338-row [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) (M. Choi, 2018), loaded from its public GitHub CSV mirror (`krish1407/Medical-Cost-Personal-Datasets`).
- **Swiss Level Calibration:** 2024 Federal Office of Public Health (FOPH / BAG) average gross basic-insurance costs per insured person by age group (`SWISS_BY_AGE` in `app.py`) and the 2027 Swiss mean monthly benchmark premium of CHF 412 (FOPH, 2026).

---

## Known Limitations

- **US Training Data:** The predictive model is trained on US medical charges; age-specific Swiss scaling calibrates the average cost level as a modelling assumption, not the underlying Swiss cost structure or variance. Swiss data validation is the primary planned next step.
- **Illustrative Premiums for 8 Cantons + Swiss Average:** `CANTON_BASE_PREMIUM` uses illustrative monthly premiums for 8 cantons (`ZH`, `AG`, `BE`, `BS`, `GE`, `VD`, `LU`, `TI`) plus `CH_AVG` (CHF 412/month), applying the statutory maximum 70% franchise discount (Art. 95 para. 2bis KVV).
- **Standard Basic Model Only:** Does not model managed-care discounts (HMO, Telmed, family-doctor), accident-cover exclusion, or the CHF 15/day hospital contribution.
- **Simplified Liquidity Check:** Compares available savings only against maximum regular cost sharing (`franchise + CHF 700`), without accounting for monthly income, fixed expenses, or debt.
- **Privacy Notice:** A short one-line disclaimer ("No data is stored") is displayed at the bottom of the app; a dedicated privacy notice text exists in `translations.py` (`"privacy"`) and is planned for UI display in a future iteration.

---

## Academic Context & Disclaimer

Developed by **Group 6** (*Gregory Pestalozzi, Serena Dos Santos, Florian Walter, Carina Metzger, and Abdullah Faris*) at the **ZHAW School of Management and Law** for the course *Leading Digital Transformation and AI* (`w.BA.XX.WPM-LDT.XX.2026-HS`, Winterthur, December 2026).

*Disclaimer: Orientation only—this educational prototype does not constitute medical, legal, or official health insurance advice. No personal data entered in the app is stored or logged.*
