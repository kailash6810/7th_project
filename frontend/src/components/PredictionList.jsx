import { useState } from 'react';
import { updatePrediction, deletePrediction } from '../api/predictions';

function PredictionList({ predictions, onUpdate }) {
  const [editingId, setEditingId] = useState(null);
  const [editingNotes, setEditingNotes] = useState('');
  const [loading, setLoading] = useState(false);

  const handleEdit = (prediction) => {
    setEditingId(prediction._id);
    setEditingNotes(prediction.notes);
  };

  const handleSave = async (id) => {
    setLoading(true);
    try {
      await updatePrediction(id, editingNotes);
      setEditingId(null);
      onUpdate();
    } catch (err) {
      alert(err.message);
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

  const getLabelStyle = (label) => {
    return {
      display: 'inline-block',
      padding: '4px 8px',
      borderRadius: '4px',
      fontSize: '12px',
      fontWeight: 'bold',
      backgroundColor: label === 'cyberbullying' ? '#ffebee' : '#e8f5e9',
      color: label === 'cyberbullying' ? '#c62828' : '#2e7d32',
    };
  };

  if (predictions.length === 0) {
    return (
      <div style={{ maxWidth: '800px', margin: '20px auto', padding: '20px', textAlign: 'center', color: '#666' }}>
        No predictions yet. Analyze some text above to get started!
      </div>
    );
  }

  return (
    <div style={{ maxWidth: '800px', margin: '20px auto', padding: '20px' }}>
      <h3>Your Prediction History</h3>
      {predictions.map((prediction) => (
        <div
          key={prediction._id}
          style={{
            border: '1px solid #ddd',
            borderRadius: '8px',
            padding: '15px',
            marginBottom: '15px',
            backgroundColor: '#f9f9f9',
          }}
        >
          <div style={{ marginBottom: '10px' }}>
            <strong>Text:</strong> {prediction.text}
          </div>
          <div style={{ marginBottom: '10px' }}>
            <strong>Label:</strong> <span style={getLabelStyle(prediction.label)}>{prediction.label}</span>
          </div>
          <div style={{ marginBottom: '10px' }}>
            <strong>Confidence:</strong> {(prediction.confidence * 100).toFixed(2)}%
          </div>
          <div style={{ marginBottom: '10px' }}>
            <strong>Notes:</strong>
            {editingId === prediction._id ? (
              <div style={{ marginTop: '5px' }}>
                <input
                  type="text"
                  value={editingNotes}
                  onChange={(e) => setEditingNotes(e.target.value)}
                  style={{ width: '100%', padding: '5px', fontSize: '14px' }}
                />
              </div>
            ) : (
              <span> {prediction.notes || '(no notes)'}</span>
            )}
          </div>
          <div style={{ marginTop: '10px' }}>
            {editingId === prediction._id ? (
              <>
                <button
                  onClick={() => handleSave(prediction._id)}
                  disabled={loading}
                  style={{ marginRight: '10px', padding: '5px 10px', cursor: loading ? 'not-allowed' : 'pointer' }}
                >
                  Save
                </button>
                <button
                  onClick={() => setEditingId(null)}
                  disabled={loading}
                  style={{ padding: '5px 10px', cursor: loading ? 'not-allowed' : 'pointer' }}
                >
                  Cancel
                </button>
              </>
            ) : (
              <>
                <button
                  onClick={() => handleEdit(prediction)}
                  disabled={loading}
                  style={{ marginRight: '10px', padding: '5px 10px', cursor: loading ? 'not-allowed' : 'pointer' }}
                >
                  Edit Notes
                </button>
                <button
                  onClick={() => handleDelete(prediction._id)}
                  disabled={loading}
                  style={{
                    padding: '5px 10px',
                    backgroundColor: '#f44336',
                    color: 'white',
                    border: 'none',
                    cursor: loading ? 'not-allowed' : 'pointer',
                  }}
                >
                  Delete
                </button>
              </>
            )}
          </div>
          <div style={{ marginTop: '10px', fontSize: '12px', color: '#666' }}>
            Created: {new Date(prediction.createdAt).toLocaleString()}
          </div>
        </div>
      ))}
    </div>
  );
}

export default PredictionList;
