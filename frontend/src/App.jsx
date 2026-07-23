import { useState, useEffect } from 'react';
import LoginForm from './components/LoginForm';
import RegisterForm from './components/RegisterForm';
import PredictionForm from './components/PredictionForm';
import PredictionList from './components/PredictionList';
import Dashboard from './components/Dashboard';
import { getPredictions } from './api/predictions';
import './App.css';

function App() {
  const [token, setToken] = useState(null);
  const [email, setEmail] = useState(null);
  const [showRegister, setShowRegister] = useState(false);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('predict');

  // Initialize from localStorage on mount
  useEffect(() => {
    const savedToken = localStorage.getItem('token');
    const savedEmail = localStorage.getItem('email');
    if (savedToken && savedEmail) {
      setToken(savedToken);
      setEmail(savedEmail);
    }
  }, []);

  // Load predictions when user is authenticated
  useEffect(() => {
    if (token) {
      loadPredictions();
    }
  }, [token]);

  const loadPredictions = async () => {
    setLoading(true);
    try {
      const data = await getPredictions();
      setPredictions(data);
    } catch (err) {
      console.error('Failed to load predictions:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleAuth = () => {
    const savedToken = localStorage.getItem('token');
    const savedEmail = localStorage.getItem('email');
    setToken(savedToken);
    setEmail(savedEmail);
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('email');
    setToken(null);
    setEmail(null);
    setPredictions([]);
  };

  // Not authenticated - show login/register
  if (!token) {
    return (
      <div className="app">
        <div className="app-container">
          <div className="main-header">
            <h1>🛡️ Cyberbullying Detection Dashboard</h1>
            <p>SafeNet Analytics — AI-Powered Content Moderation System</p>
          </div>
          {showRegister ? (
            <RegisterForm onAuth={handleAuth} onToggle={() => setShowRegister(false)} />
          ) : (
            <LoginForm onAuth={handleAuth} onToggle={() => setShowRegister(true)} />
          )}
        </div>
      </div>
    );
  }

  // Authenticated - show main app
  return (
    <div className="app">
      <div className="app-container">
        <div className="main-header">
          <h1>🛡️ Cyberbullying Detection Dashboard</h1>
          <p>SafeNet Analytics — AI-Powered Content Moderation System</p>
        </div>

        <div className="auth-header">
          <div>
            <span>Logged in as: <strong>{email}</strong></span>
          </div>
          <button onClick={handleLogout} className="secondary">
            Logout
          </button>
        </div>

        <div className="tab-nav">
          <button
            className={`tab-button ${activeTab === 'predict' ? 'active' : ''}`}
            onClick={() => setActiveTab('predict')}
          >
            🔍 Predict
          </button>
          <button
            className={`tab-button ${activeTab === 'dashboard' ? 'active' : ''}`}
            onClick={() => setActiveTab('dashboard')}
          >
            📊 Dashboard
          </button>
        </div>

        <main>
          {activeTab === 'predict' ? (
            <>
              <PredictionForm onCreated={loadPredictions} />
              {loading ? (
                <div className="loading">Loading predictions...</div>
              ) : (
                <PredictionList predictions={predictions} onUpdate={loadPredictions} />
              )}
            </>
          ) : (
            <Dashboard />
          )}
        </main>

        <footer>
          <p><strong>SafeNet Analytics Cyberbullying Detection System v1.0</strong></p>
          <p>Built with React | Powered by Machine Learning | Designed for Human Oversight</p>
          <p><em>This is an educational prototype. Always use human judgment for final decisions.</em></p>
        </footer>
      </div>
    </div>
  );
}

export default App;
