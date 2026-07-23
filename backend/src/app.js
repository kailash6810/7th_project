const express = require('express');
const cors = require('cors');
const path = require('path');
const authRouter = require('./routes/auth');
const predictionsRouter = require('./routes/predictions');
const metricsRouter = require('./routes/metrics');

const app = express();

// Middleware
app.use(cors());
app.use(express.json());

// Serve static files from models directory
app.use('/static', express.static(path.join(__dirname, '../../models')));

// Routes
app.use('/api/auth', authRouter);
app.use('/api/predictions', predictionsRouter);
app.use('/api/metrics', metricsRouter);

// Health check
app.get('/health', (req, res) => {
  res.json({ status: 'ok' });
});

module.exports = app;
