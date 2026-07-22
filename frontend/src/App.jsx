import { useState, useEffect } from 'react';
import LoginForm from './components/LoginForm';
import RegisterForm from './components/RegisterForm';
import PredictionForm from './components/PredictionForm';
import PredictionList from './components/PredictionList';
import { getPredictions } from './api/predictions';
import './App.css';

function App() {
  const [token, setToken] = useState(null);
  const [email, setEmail] = useState(null);
  const [showRegister, setShowRegister] = useState(false);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(false);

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
        <h1 style={{ textAlign: 'center', marginTop: '20px' }}>Cyberbullying Detection</h1>
        {showRegister ? (
          <RegisterForm onAuth={handleAuth} onToggle={() => setShowRegister(false)} />
        ) : (
          <LoginForm onAuth={handleAuth} onToggle={() => setShowRegister(true)} />
        )}
      </div>
    );
  }

  // Authenticated - show main app
  return (
    <div className="app">
      <header style={{ padding: '20px', borderBottom: '1px solid #ddd', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h1>Cyberbullying Detection</h1>
        <div>
          <span style={{ marginRight: '15px' }}>Logged in as: {email}</span>
          <button onClick={handleLogout} style={{ padding: '8px 16px', cursor: 'pointer' }}>
            Logout
          </button>
        </div>
      </header>

      <main>
        <PredictionForm onCreated={loadPredictions} />

        {loading ? (
          <div style={{ textAlign: 'center', padding: '20px' }}>Loading predictions...</div>
        ) : (
          <PredictionList predictions={predictions} onUpdate={loadPredictions} />
        )}
      </main>

      <footer style={{ textAlign: 'center', padding: '20px', marginTop: '40px', borderTop: '1px solid #ddd', color: '#666' }}>
        <p>SafeNet Analytics - Cyberbullying Detection System</p>
      </footer>
    </div>
  );
}

export default App;
