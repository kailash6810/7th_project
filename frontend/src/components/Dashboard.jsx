import { useState, useEffect } from 'react';

function Dashboard() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadMetrics();
  }, []);

  const loadMetrics = async () => {
    try {
      const response = await fetch('http://localhost:5000/api/metrics');
      if (!response.ok) {
        throw new Error('Failed to load metrics');
      }
      const data = await response.json();
      setMetrics(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="loading">Loading analytics...</div>;
  }

  if (error) {
    return <div className="error-message">Error loading metrics: {error}</div>;
  }

  if (!metrics) {
    return <div className="error-message">No metrics data available</div>;
  }

  return (
    <div className="dashboard-section">
      <h2>📊 System Analytics & Performance</h2>

      <div className="metric-cards">
        <div className="metric-card accuracy">
          <h2>{metrics.performance.accuracy.toFixed(1)}%</h2>
          <p>Overall Accuracy</p>
        </div>
        <div className="metric-card precision">
          <h2>{metrics.performance.precision.toFixed(1)}%</h2>
          <p>Precision</p>
        </div>
        <div className="metric-card recall">
          <h2>{metrics.performance.recall.toFixed(1)}%</h2>
          <p>Recall</p>
        </div>
        <div className="metric-card f1">
          <h2>{metrics.performance.f1_score.toFixed(1)}%</h2>
          <p>F1-Score</p>
        </div>
      </div>

      <div className="dashboard-section">
        <h3>🖼️ Full Analysis Report</h3>
        <img
          src="http://localhost:5000/static/analysis_visualizations.png"
          alt="Model analysis visualizations"
          className="dashboard-image"
        />
      </div>
    </div>
  );
}

export default Dashboard;
