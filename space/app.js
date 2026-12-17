const CHART_INFO = {
  benchmarks: {
    src: 'assets/figures/model_benchmarks.png',
    alt: 'Model Benchmarks',
    caption: 'Comparison of Ridge, Random Forest, and LightGBM on temporal holdout test data.',
  },
  anomalies: {
    src: 'assets/figures/historical_anomalies.png',
    alt: 'Historical Anomalies',
    caption: 'IsolationForest anomaly detection (3.0% contamination) across historical YER price observations.',
  },
  clusters: {
    src: 'assets/figures/pca_clusters.png',
    alt: 'PCA Market Clusters',
    caption: 'K-Means clustering (k=3) projected onto the first two principal components.',
  },
  transformation: {
    src: 'assets/figures/price_transformation.png',
    alt: 'Price Transformation',
    caption: 'Distribution of raw price (YER) vs log1p-transformed target variable.',
  },
};

function createKpiCard(label, value, sub) {
  const card = document.createElement('div');
  card.className = 'kpi-card';
  card.innerHTML = `
    <div class="kpi-label">${label}</div>
    <div class="kpi-value">${value}</div>
    <div class="kpi-sub">${sub}</div>
  `;
  return card;
}

function setupTabs() {
  const tabs = document.querySelectorAll('.tab');
  const img = document.getElementById('chart-image');
  const caption = document.getElementById('chart-caption');

  caption.textContent = CHART_INFO.benchmarks.caption;

  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');

      const key = tab.dataset.chart;
      const info = CHART_INFO[key];
      if (info) {
        img.src = info.src;
        img.alt = info.alt;
        caption.textContent = info.caption;
      }
    });
  });
}

async function init() {
  setupTabs();

  const response = await fetch('assets/metadata.json');
  const data = await response.json();

  document.getElementById('meta-bar').textContent =
    `Model: ${data.model_family} • Cutoff: ${data.temporal_split_protocol.cutoff_date} • Generated: ${data.timestamp}`;

  const kpiGrid = document.getElementById('kpi-grid');
  kpiGrid.append(
    createKpiCard(
      'Test MAE (YER)',
      data.test_metrics_summary.mae_yer.toLocaleString(),
      `RMSE: ${data.test_metrics_summary.rmse_yer.toLocaleString()} YER`
    ),
    createKpiCard(
      'Test Log R²',
      data.test_metrics_summary.log_r2_score,
      `Target: ${data.feature_schema.target_transformation}`
    ),
    createKpiCard(
      'Train / Test Split',
      `${data.temporal_split_protocol.train_samples.toLocaleString()} / ${data.temporal_split_protocol.test_samples.toLocaleString()}`,
      `${(data.temporal_split_protocol.train_proportion * 100).toFixed(1)}% / ${(data.temporal_split_protocol.test_proportion * 100).toFixed(1)}%`
    ),
    createKpiCard(
      'Anomalies Detected',
      data.anomaly_detection.detected_anomalies_count.toLocaleString(),
      `${data.anomaly_detection.algorithm} (${data.anomaly_detection.percentage}%)`
    )
  );

  const tbody = document.getElementById('benchmark-tbody');
  data.benchmark_comparison.forEach((row) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${row.Model}</td>
      <td>${row['MAE (YER)'].toLocaleString()}</td>
      <td>${row['RMSE (YER)'].toLocaleString()}</td>
      <td>${row['Log R² Score']}</td>
      <td>${row['Fit Time (s)']}</td>
    `;
    tbody.appendChild(tr);
  });

  const methodGrid = document.getElementById('methodology-grid');
  methodGrid.innerHTML = `
    <div class="method-card">
      <h3>Temporal Split</h3>
      <p>Train: ${data.temporal_split_protocol.train_date_range[0]} to ${data.temporal_split_protocol.train_date_range[1]}</p>
      <p>Test: ${data.temporal_split_protocol.test_date_range[0]} to ${data.temporal_split_protocol.test_date_range[1]}</p>
    </div>
    <div class="method-card">
      <h3>Feature Schema</h3>
      <p>Raw features: ${data.feature_schema.total_raw_features} (${data.feature_schema.numeric_features.length} numeric, ${data.feature_schema.categorical_features.length} categorical)</p>
      <p>Encoded dimensions: ${data.feature_schema.encoded_feature_dimensions}</p>
    </div>
    <div class="method-card">
      <h3>Unsupervised Clustering</h3>
      <p>${data.unsupervised_clustering.algorithm} (k=${data.unsupervised_clustering.optimal_k}), Silhouette: ${data.unsupervised_clustering.silhouette_score}</p>
      <p>PCA variance explained: ${(data.unsupervised_clustering.pca_variance_explained.total * 100).toFixed(2)}%</p>
    </div>
  `;

  document.getElementById('dataset-link').href = data.dataset_url;
  document.getElementById('runtime-info').textContent =
    `Python ${data.runtime_environment.python_version} • seed=${data.runtime_environment.random_state}`;
}

init().catch((err) => {
  document.getElementById('meta-bar').textContent = `Failed to load metadata: ${err.message}`;
});
