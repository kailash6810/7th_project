const express = require('express');
const fs = require('fs');
const path = require('path');

const router = express.Router();

router.get('/', (req, res) => {
  const metricsPath = path.join(__dirname, '../../../models/metrics.json');
  
  fs.readFile(metricsPath, 'utf-8', (err, data) => {
    if (err) {
      console.error('Error reading metrics.json:', err);
      return res.status(500).json({ error: 'Could not read metrics.json' });
    }
    
    try {
      const metrics = JSON.parse(data);
      res.json(metrics);
    } catch (parseErr) {
      console.error('Error parsing metrics.json:', parseErr);
      res.status(500).json({ error: 'Invalid JSON in metrics.json' });
    }
  });
});

module.exports = router;
