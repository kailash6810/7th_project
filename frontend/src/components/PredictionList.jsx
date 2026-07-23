import { useState } from 'react';
import { updatePrediction, deletePrediction } from '../api/predictions';

function PredictionList({ predictions, onUpdate }) {
  const [editingId, setEditingId] = useState(null);
  const [editingNotes, setEditingNotes] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleEdit = (prediction) => {
    setEditingId(prediction._id);
    setEditingNotes(prediction.notes);
    setError(null);
  };

  const handleSave = async (id) => {
    setLoading(true);
    setError(null);
    try {
      await updatePrediction(id, editingNotes);
      setEditingId(null);
      onUpdate();
    } catch (err) {
      setError(`Failed to save: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (id) => {
    if (!window.confirm('Are you sure you want to delete this prediction?')) return;

    setLoading(true);
    try {
      await deletePrediction(id);
      onUpdate();
    } catch (err) {
      alert(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (predictions.length === 0) {
    return (
      <div className="empty-state">
        No predictions yet. Analyze some text above to get started!
      </div>
    );
  }

  return (
    <div className="prediction-list">
      <h3>📜 Your Prediction History</h3>
      {predictions.map((prediction) => {
        const isFlagged = prediction.label === 'cyberbullying';
        
        return (
          <div key={prediction._id} className="prediction-item">
            <div className={`result-card ${isFlagged ? 'flagged' : 'safe'}`}>
              <strong>
                {isFlagged ? '⚠️ Flagged: Possible Cyberbullying' : '✅ Safe Content'}
              </strong>
              <p>Confidence: {(prediction.confidence * 100).toFixed(1)}%</p>
            </div>

            <div className="field">
              <strong>Text:</strong> {prediction.text}
            </div>

            <div className="field">
              <strong>Notes:</strong>
              {editingId === prediction._id ? (
                <div style={{ marginTop: '5px' }}>
                  <input
                    type="text"
                    value={editingNotes}
                    onChange={(e) => setEditingNotes(e.target.value)}
                    style={{ width: '100%', padding: '8px', fontSize: '14px', border: '1px solid #e5e7eb', borderRadius: '5px' }}
                  />
                  {error && editingId === prediction._id && (
                    <div className="error-message" style={{ marginTop: '5px' }}>{error}</div>
                  )}
                </div>
              ) : (
                <span> {prediction.notes || '(no notes)'}</span>
              )}
            </div>

            <div className="actions">
              {editingId === prediction._id ? (
                <>
                  <button
                    onClick={() => handleSave(prediction._id)}
                    disabled={loading}
                    className="primary"
                  >
                    Save
                  </button>
                  <button
                    onClick={() => setEditingId(null)}
                    disabled={loading}
                    className="secondary"
                  >
                    Cancel
                  </button>
                </>
              ) : (
                <>
                  <button
                    onClick={() => handleEdit(prediction)}
                    disabled={loading}
                    className="secondary"
                  >
                    Edit Notes
                  </button>
                  <button
                    onClick={() => handleDelete(prediction._id)}
                    disabled={loading}
                    className="danger"
                  >
                    Delete
                  </button>
                </>
              )}
            </div>

            <div className="timestamp">
              Created: {new Date(prediction.createdAt).toLocaleString()}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export default PredictionList;
