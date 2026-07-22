const express = require('express');
const cors = require('cors');
const authRouter = require('./routes/auth');
const predictionsRouter = require('./routes/predictions');

const app = express();

// Middleware
app.use(cors());
app.use(express.json());

// Routes
app.use('/api/auth', authRouter);
app.use('/api/predictions', predictionsRouter);

// Health check
app.get('/health', (req, res) => {
  res.json({ status: 'ok' });
});

module.exports = app;
