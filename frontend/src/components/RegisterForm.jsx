import { useState } from 'react';
import { register } from '../api/auth';

function RegisterForm({ onAuth, onToggle }) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [success, setSuccess] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    setSuccess(false);

    try {
      await register(email, password);
      // Don't store token or call onAuth - just show success and switch to login
      setSuccess(true);
      setTimeout(() => {
        onToggle(); // Switch to login form
      }, 1500);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="form-container">
      <h2>Register</h2>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label>Email:</label>
          <input
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
          />
        </div>
        <div className="form-group">
          <label>Password:</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
            minLength="6"
          />
        </div>
        {error && <div className="error-message">{error}</div>}
        {success && <div className="success-message">✓ Account created! Please log in.</div>}
        <button
          type="submit"
          disabled={loading}
          className="primary"
          style={{ width: '100%' }}
        >
          {loading ? 'Registering...' : 'Register'}
        </button>
      </form>
      <div className="form-toggle">
        <p>
          Already have an account?{' '}
          <button onClick={onToggle}>
            Login
          </button>
        </p>
      </div>
    </div>
  );
}

export default RegisterForm;
