const express = require('express');
const axios = require('axios');
const Prediction = require('../models/Prediction');
const authMiddleware = require('../middleware/authMiddleware');

const router = express.Router();

// All routes require authentication
router.use(authMiddleware);

// Create new prediction
router.post('/', async (req, res) => {
  try {
    const { text } = req.body;
    
    if (!text || !text.trim()) {
      return res.status(400).json({ error: 'Text is required' });
    }
    
    // Call ML service
    let mlResponse;
    try {
      mlResponse = await axios.post(
        `${process.env.ML_SERVICE_URL}/predict`,
        { text }
      );
    } catch (mlError) {
      console.error('ML service error:', mlError.message);
      return res.status(502).json({ error: 'ML service unavailable' });
    }
    
    const { label, confidence } = mlResponse.data;
    
    // Save prediction to database
    const prediction = new Prediction({
      text,
      label,
      confidence,
      userId: req.userId,
      notes: ''
    });
    
    await prediction.save();
    
    res.status(201).json(prediction);
    
  } catch (error) {
    console.error('Prediction error:', error);
    res.status(500).json({ error: 'Failed to create prediction' });
  }
});

// Get all predictions for current user
router.get('/', async (req, res) => {
  try {
    const predictions = await Prediction.find({ userId: req.userId })
      .sort({ createdAt: -1 });
    
    res.json(predictions);
    
  } catch (error) {
    console.error('Get predictions error:', error);
    res.status(500).json({ error: 'Failed to fetch predictions' });
  }
});

// Get single prediction by ID
router.get('/:id', async (req, res) => {
  try {
    const prediction = await Prediction.findOne({
      _id: req.params.id,
      userId: req.userId
    });
    
    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }
    
    res.json(prediction);
    
  } catch (error) {
    console.error('Get prediction error:', error);
    res.status(500).json({ error: 'Failed to fetch prediction' });
  }
});

// Update prediction notes
router.put('/:id', async (req, res) => {
  try {
    const { notes } = req.body;
    
    const prediction = await Prediction.findOneAndUpdate(
      { _id: req.params.id, userId: req.userId },
      { notes: notes || '' },
      { new: true }
    );
    
    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }
    
    res.json(prediction);
    
  } catch (error) {
    console.error('Update prediction error:', error);
    res.status(500).json({ error: 'Failed to update prediction' });
  }
});

// Delete prediction
router.delete('/:id', async (req, res) => {
  try {
    const prediction = await Prediction.findOneAndDelete({
      _id: req.params.id,
      userId: req.userId
    });
    
    if (!prediction) {
      return res.status(404).json({ error: 'Prediction not found' });
    }
    
    res.status(204).send();
    
  } catch (error) {
    console.error('Delete prediction error:', error);
    res.status(500).json({ error: 'Failed to delete prediction' });
  }
});

module.exports = router;
