# ⚡ K-means Electricity Consumer Clustering

A **Streamlit** dashboard for clustering electricity consumers using K-means, built on the **Irish Smart Meter Trial (CER) dataset**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/badiss29/k/main/app.py)

---

## 📋 Features

- **Feature Extraction** — 14 consumer-level features:
  - % consumption in 6 time segments (Early Morning, Morning, Early Afternoon, Late Afternoon, Evening, Night)
  - Total, annual, monthly, weekly, daily, hourly average kWh
  - % weekend vs workday consumption

- **K-means Clustering** — runs for k = 2 to 10 with elbow method

- **3 Validity Indices** with automatic best-k recommendation:
  - 📐 Silhouette Score (higher = better)
  - 📉 Davies-Bouldin Index (lower = better)
  - 📏 Dunn Index (higher = better)

- **Interactive Visualizations** (Plotly):
  - Consumption timeline & hourly profiles
  - PCA 2D scatter plot of clusters
  - Radar chart of cluster consumption profiles
  - Feature heatmap, box plots, correlation matrix

---

## 🚀 Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/badiss29/k.git
cd k
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add real data (optional)
Download and extract the Irish Smart Meter Trial CSVs:
```
data/
├── Residential/Residential/*.csv   ← 2,260 CSV files
└── SME/SME/*.csv                   ← 485 CSV files
```

Without the data folder, the app runs in **Demo Mode** with realistic synthetic data.

### 4. Launch
```bash
streamlit run app.py
```

Open **http://localhost:8501**

---

## 🌐 Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (already done)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub → **New app**
4. Select `badiss29/k` · branch `main` · file `app.py`
5. Click **Deploy!**

> **Note**: In cloud mode the app runs with synthetic data. To use real data, upload your CSVs to a cloud storage and modify `data_loader.py` accordingly.

---

## 📁 Project Structure

```
├── app.py                  ← Streamlit dashboard (entry point)
├── data_loader.py          ← Loads real CSV data
├── data_generator.py       ← Synthetic data generator (demo/cloud mode)
├── feature_extraction.py   ← 14-feature extraction
├── clustering.py           ← K-means + elbow method + PCA
├── validation.py           ← Silhouette, Davies-Bouldin, Dunn indices
├── visualization.py        ← Plotly charts
├── requirements.txt
└── .streamlit/config.toml  ← Dark theme
```

---

## 📊 Dataset

The **Irish CER Smart Meter Trial** (2009–2010) contains hourly electricity readings for:
- **2,260 Residential** consumers
- **485 SME** (Small & Medium Enterprise) consumers

---

## 🔬 Methodology

```
Raw CSVs → Feature Extraction (14 features) → StandardScaler
    → K-means (k=2..10) → Elbow Method → Validity Indices
    → Cluster Profiles (Radar, Heatmap, PCA)
```
