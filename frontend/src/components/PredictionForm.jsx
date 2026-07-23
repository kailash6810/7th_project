import { useState } from 'react';
import { createPrediction } from '../api/predictions';

function PredictionForm({ onCreated }) {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError('');

    try {
      await createPrediction(text);
      setText('');
      onCreated();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="prediction-form">
      <h3>🔍 Check Text for Cyberbullying</h3>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter text to analyze..."
            required
            rows="4"
          />
        </div>
        {error && <div className="error-message">{error}</div>}
        <button
          type="submit"
          disabled={loading}
          className="primary"
        >
          {loading ? 'Analyzing...' : '🔍 Analyze Text'}
        </button>
      </form>
    </div>
  );
}

export default PredictionForm;
