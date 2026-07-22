const mongoose = require('mongoose');

const predictionSchema = new mongoose.Schema({
  text: {
    type: String,
    required: true
  },
  label: {
    type: String,
    required: true
  },
  confidence: {
    type: Number,
    required: true
  },
  notes: {
    type: String,
    default: ''
  },
  userId: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'User',
    required: true
  }
}, {
  timestamps: true
});

module.exports = mongoose.model('Prediction', predictionSchema);
