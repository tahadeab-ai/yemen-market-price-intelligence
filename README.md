# 🇾🇪 Yemen Food & Fuel Price Forecasting & Vulnerability Clustering
[![MIT license for repository code](https://img.shields.io/badge/Code%20license-MIT-334155?style=flat-square)](LICENSE)
[Notebook and baseline validation](https://github.com/tahadeab-ai/yemen-market-price-intelligence/actions/workflows/notebook-validation.yml)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1lv1Luwh1FB95G-qqsmTQsVYsocHs21Yj)
[![Data Source: UN WFP / HDX](https://img.shields.io/badge/Data-UN%20WFP%20%2F%20HDX-red.svg)](https://data.humdata.org/dataset/wfp-food-prices-for-yemen)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Research / Prototype](https://img.shields.io/badge/Status-Research%20%2F%20Prototype-blue.svg)]()

---
[![Data Source: UN WFP / HDX](https://img.shields.io/badge/Data-UN%20WFP%20%2F%20HDX-red?style=flat-square)](https://data.humdata.org/dataset/wfp-food-prices-for-yemen)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Static%20Dashboard-blue?style=flat-square)](https://huggingface.co/spaces/tahadhiab/yemen-market-price-intelligence)

### Experimental Forecasting and Spatial Market Analysis


---

## 📌 Executive Summary & Problem Framing

Protracted geopolitical conflict, dual monetary regimes, and supply chokepoints in Yemen have created one of the world's most severe food security crises. Regional markets across Yemen's 22 governorates exhibit extreme structural price volatility and hyperinflationary dispersion: commodity prices in the official dataset range from **24 YER** up to **500,000 YER** with an initial positive skewness exceeding **6.98**.

Standard machine learning approaches in economics often fail due to:
1. **Severe Data Leakage**: Employing random $K$-fold cross-validation allows future macroeconomic price shifts to leak into historical training splits, producing unrealistically optimistic $R^2$ scores that collapse in deployment.
2. **Gradient Instability**: Extreme right-skewed prices destabilize quadratic loss functions and tree gradient split calculations.
3. **Spatial Heterogeneity**: Treating divergent regional markets uniformly ignores localized supply shocks and conflict zone transport premiums.

This repository explores **market clustering (K-Means + PCA)**, **historical anomaly detection (Isolation Forest)** and **price forecasting (Ridge, LightGBM and Random Forest)**. The current [rolling-origin benchmark](docs/rolling-origin-evaluation.md) uses only observations available before each forecast origin and evaluates forecasts against the last known price. The original notebook scores below are historical, not clean forecast results.

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart TD
    A["Raw Data Ingestion<br/>(UN WFP / HDX Live CSV)"] --> B["Data Sanitization & Audit<br/>(Drop HXL tags, Type casting, Date parsing)"]
    B --> C["Domain Feature Engineering<br/>(Cyclical Sine/Cosine, Trend step, log1p transformation)"]
    
    subgraph Unsupervised Layer
        C --> D["Market Dynamics Aggregation<br/>(Mean, Volatility, CV, Records)"]
        D --> E["K-Means Clustering & 2D PCA<br/>(Optimal K=3, Silhouette=0.6629, Var=96.14%)"]
        C --> F["IsolationForest Anomaly Detection<br/>(Contamination=0.03, Shock Regime Detection)"]
    end
    
    subgraph Supervised Preprocessing & Temporal Protocol
        C --> G["Exploratory date cutoff<br/>Train before 2023; evaluate from 2023"]
        G --> H["Unified ColumnTransformer Pipeline<br/>Numeric Imputer + Scaler | Categorical OneHotEncoder"]
    end
    
    subgraph Model Benchmarking & Serialization
        H --> I["Model Training & Evaluation Matrix<br/>Ridge | Random Forest | LightGBM"]
        I --> J["Evaluation on Real Financial Scale (YER)<br/>Invert via expm1: MAE, RMSE, Log R²"]
        J --> K["Experimental outputs<br/>candidate pipeline + metadata"]
    end
```

---

## 🔬 Mathematical & Methodological Rationale

### 1. Currency Transformation via $\log(1 + \text{price})$ (`log1p`)
In conflict economics with localized currency collapse, raw prices $y \in [\text{24 YER}, \text{500,000 YER}]$ exhibit severe heteroscedasticity. By applying the non-linear monotonic transformation:
$$z = \log(1 + y)$$
the feature skewness drops from **6.98 to 1.07** (near-Gaussian normality). Loss functions such as Mean Squared Error (MSE) optimize residual variance symmetrically, preventing high-price commodities (e.g. bulk cooking gas or fuel drums) from dominating gradient updates. For business interpretability, final model predictions $\hat{z}$ are restored to actual Yemeni Rial (YER) using the exact inverse:
$$\hat{y} = \exp(\hat{z}) - 1$$

### 2. Exploratory Fixed-Date Split
Random splits on time-series records inject severe lookahead bias. We mandate a strict split-first boundary:
* **Training Partition**: All historical observations prior to January 1, 2023 ($N = 45,096$ records, 75.1%).
* **Out-of-Sample Test Partition**: All observations from January 1, 2023 through September 2026 ($N = 14,917$ records, 24.9%).
The notebook fits categorical encoders and continuous scalers on the training partition. Full-history clusters are excluded from forecasting inputs. The fixed split is exploratory; selecting a model on it does not independently validate the winner.

### 3. Descriptive Market Clustering (Not a Forecast Input)
Markets differ radically by security access and port proximity. We compute market behavioral vectors:
$$\mathbf{x}_{\text{market}} = [\mu_{\text{price}}, \sigma_{\text{price}}, \text{CV}_{\text{price}}, \max_{\text{price}}, N_{\text{records}}]$$
Multi-evidence K-Means analysis demonstrates optimal cluster separation at $K=3$ (Silhouette score: **0.6629**). A 2D PCA projection captures **96.14%** of variance:
* **Cluster 0 (Stable / Lower Volatility)**: Primary regional hubs with consistent supplies.
* **Cluster 1 (Acute Volatility & Price Shock Zones)**: Aden City and fragmented southern markets exhibiting hyper-inflated volatility.
* **Cluster 2 (High Reporting Density Core Markets)**: High-liquidity commercial centers (e.g., Sana'a, Al Hudaydah).

---

## Historical notebook results (exploratory, not a clean holdout)

The original run used a date cutoff, but the market clusters fed to the models were fitted on prices from both sides of that cutoff. The archived results below are retained for provenance and should not be cited as deployment accuracy or compared directly with the rolling-origin monthly benchmark.

| Model Family | Algorithm Type | MAE (YER) ⬇️ | RMSE (YER) ⬇️ | Log $R^2$ Score ⬆️ | Fit Duration (s) | Selection Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | L2-Regularized Linear Baseline | 5,832.81 YER | 22,312.10 YER | 0.9286 | 0.36 s | Baseline |
| **LightGBM** | Histogram Gradient Boosting | 4,401.45 YER | 19,611.14 YER | **0.9592** | **1.59 s** | High Efficiency |
| **Random Forest** | Bagging Ensemble (100 Trees, Depth=16) | **3,895.20 YER** | **18,046.59 YER** | 0.9591 | 53.91 s | Lowest archived MAE |

> In the separate [rolling-origin run](docs/rolling-origin-evaluation.md#wfp-snapshot-result-2026-12-15-utc), the last-observed price was at least as accurate as the simple growth estimator at both horizons. Fold-local evaluation of the notebook models is not yet reported.

---

## 📊 Visual Analytics & Diagnostic Figures

| Price Distribution Normalization | Unsupervised Market Clustering (2D PCA) |
| :---: | :---: |
| ![Price Distribution](figures/price_transformation.png) | ![PCA Clusters](figures/pca_clusters.png) |
| *Skewness reduction from 6.98 to 1.07 via log1p.* | *Market vulnerability tiers across 22 governorates.* |

| Historical Anomaly Detection Timeline | Model Prediction vs Actual Benchmarks |
| :---: | :---: |
| ![Anomalies](figures/historical_anomalies.png) | ![Model Benchmarks](figures/model_benchmarks.png) |
| *1,800 historical price shocks isolated by IsolationForest.* | *Archived comparison; incorporates a future-informed market-cluster feature.* |

---

## 📁 Repository Directory Structure

```text
yemen-market-price-intelligence/
├── data/
│   └── raw/
│       └── README.md                         # Ingestion instructions & HDX mirror links
├── notebooks/
│   └── yemen_market_forecasting.ipynb        # Cell-by-cell executable Jupyter Notebook (Colab / Kaggle)
├── artifacts/
│   ├── best_forecasting_pipeline.joblib      # Serialized Scikit-Learn / LightGBM pipeline
│   ├── market_clustering_pipeline.joblib     # Serialized K-Means & PCA clustering artifacts
│   └── metadata.json                         # Audit-ready metadata & schema contract
├── figures/
│   ├── price_transformation.png              # Distribution & skewness plots
│   ├── pca_clusters.png                      # 2D PCA spatial vulnerability map
│   ├── historical_anomalies.png              # IsolationForest shock trajectory
│   └── model_benchmarks.png                  # True vs. Predicted price benchmarks
├── social_posts/
│   ├── linkedin_post.md                      # Executive summary (English & Arabic)
│   └── facebook_post.md                      # Community impact post (Arabic)
├── requirements.txt                          # Strict production dependencies
├── .gitignore                                # Version control ignore rules
└── README.md                                 # Technical documentation
```

---

## 🚀 Quickstart & Reproducibility Guide

### Option 1: Run in Google Colab (1-Click Execution)
Open the notebook directly in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahadeab-ai/yemen-market-price-intelligence/blob/main/notebooks/yemen_market_forecasting.ipynb)

1. Select **Runtime** > **Run all**.
2. The notebook automatically fetches the live UN WFP dataset from the HDX endpoints, trains all models, and exports the figures and artifacts into the local Colab filesystem.

---

### Option 2: Local Execution

```bash
# 1. Clone the repository
git clone https://github.com/tahadeab-ai/yemen-market-price-intelligence.git
cd yemen-market-price-intelligence

# 2. Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install production dependencies
pip install -r requirements.txt

# 4. Launch Jupyter Notebook or JupyterLab
jupyter notebook notebooks/yemen_market_forecasting.ipynb
```

---

## 📄 License & Attribution

* **Source Code**: Released under the [MIT License](LICENSE).
* **Primary Data Source (UN WFP / HDX)**: Yemen Food Prices dataset sourced from the **United Nations World Food Programme (WFP)** via the **Humanitarian Data Exchange (HDX)** (`https://data.humdata.org/dataset/wfp-food-prices-for-yemen`), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
* **Third-Party Libraries**: Built with `pandas`, `numpy`, `scikit-learn` (BSD-3-Clause), and `LightGBM` (MIT).

## 🧹 Notebook Hygiene

* **Output Preservation**: Key presentation outputs in `notebooks/yemen_market_forecasting.ipynb` are retained for academic submission provenance.
* **Clean Diffs (`nbstripout`)**: Before committing new notebook edits, strip transient execution metadata or local machine state using [`nbstripout`](https://github.com/kynan/nbstripout) (`pip install nbstripout && nbstripout --install`) and ensure no local file paths or API tokens are present.
* **Line Endings**: `.gitattributes` enforces LF line endings for `.ipynb`, `.py`, and `.md` files.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
