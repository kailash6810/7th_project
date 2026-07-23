# Build Task List (Part 2, merged) — Fixes & New Features

## Context

The app from `BUILD_TASKS.md` is already built and working (register/login, predict, list, delete). This file covers:

1. Fix — the "update notes" feature doesn't work.
2. Fix — after registering, the app skips the login page and goes straight into the app. It should NOT auto-login after register.
3. Restyle — the UI should visually match the existing `streamlit_dashboard.py` (gradient header, metric cards, color-coded result cards) instead of generic minimal styling.
4. Add — a new "Dashboard" tab showing the existing `models/analysis_visualizations.png` and the stats from `models/metrics.json`.

Do not rewrite working code from scratch. Locate the existing relevant files and fix/extend them in place. Ask before deleting or majorly restructuring anything not listed here.

Confirmed scope decisions:
- After register, redirect to the login page — do not auto-login.
- Prediction results stay simple: label + confidence only. **No** risk-level tiers (High/Moderate/Low/Safe) and **no** "triggered words" / flagged terms display.
- The Dashboard visualization stays as the static `analysis_visualizations.png` embed — do not rebuild it as interactive recharts/plotly-style charts.
- Reference `streamlit_dashboard.py` and `visualizations.py` directly for exact colors/wording/metrics.json structure if anything below is ambiguous. Do not modify either file.

---

## Task 1 — Debug the "update notes" feature

The `PUT /api/predictions/:id` route and the corresponding frontend "Save" button exist but don't work. Diagnose and fix.

1. Open `backend/src/routes/predictions.js` and check the `PUT /:id` handler:
   - Confirm it's actually registered with the correct HTTP method and path.
   - Confirm it reads `notes` from `req.body` (not `req.params` or `req.query`).
   - Confirm it filters by both `_id` AND `userId: req.userId` (a common bug: if the query only matches `_id` but the record's `userId` doesn't match due to an auth bug, `findByIdAndUpdate` may still silently fail to find it — log and check).
   - Confirm it calls `{ new: true }` in `findByIdAndUpdate` so the *updated* document is returned, not the pre-update one.

2. Open `frontend/src/api/predictions.js` and check `updatePrediction(id, notes)`:
   - Confirm the request method is `PUT`.
   - Confirm `Content-Type: application/json` header is set.
   - Confirm the body is `JSON.stringify({ notes })` — a common bug is sending the whole prediction object instead of just `{ notes }`, or sending `notes` as a bare string instead of wrapped in an object.
   - Confirm the `Authorization: Bearer <token>` header is included (if missing, the request 401s silently if errors aren't surfaced in the UI).

3. Open `frontend/src/components/PredictionList.jsx`:
   - Confirm the notes `<input>` is a **controlled** input with its own local state per row (not directly mutating the prop), and that typing in one row's input doesn't affect other rows.
   - Confirm the "Save" button's `onClick` actually calls `updatePrediction(id, currentNotesValue)` — a common bug is calling it with stale state or the wrong `id`.
   - After a successful save, either update local state with the response, or trigger a re-fetch of the list, so the UI reflects the saved value without a full page reload.

4. Add basic error visibility: if `updatePrediction` throws or the response isn't ok, show an inline error message near that row (e.g. "Failed to save") instead of failing silently. This will make future bugs easier to spot.

5. Test: edit notes on an existing prediction, click Save, refresh the page, confirm the note persisted.

---

## Task 2 — Register should NOT auto-login

Currently register stores the token immediately and drops the user into the app. Change this so:

1. Backend `POST /api/auth/register` — no change needed to the response shape (still fine to return a token), but the frontend should stop using it.

2. Frontend `components/RegisterForm.jsx`:
   - On successful register, do **not** store the token in `localStorage` and do **not** call the `onAuth` callback that logs the user in.
   - Instead, show a success message (e.g. "Account created. Please log in.") and switch the view to the `LoginForm`.

3. Frontend `App.jsx`:
   - Add a small piece of state, e.g. `authView: "login" | "register"`, defaulting to `"login"`.
   - `RegisterForm` on success sets `authView` back to `"login"` (instead of setting the token).
   - Only `LoginForm`'s successful submit should store the token and log the user in.

4. Test: register a new account → confirm you land on the login page, not the app → log in with the same credentials → confirm you now enter the app.

---

## Task 3 — Restyle the UI to match `streamlit_dashboard.py`

Keep this to plain CSS — do not add Tailwind/MUI/Bootstrap/styled-components. Create one `frontend/src/App.css` (or expand the existing one) with a design system and wording pulled directly from the existing Streamlit app, and apply it across all components (login, register, predict, dashboard).

### 3.1 — Global theme

```css
:root {
  --gradient-primary: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  --color-bg: #f5f5f7;
  --color-surface: #ffffff;
  --color-primary: #667eea;
  --color-primary-dark: #764ba2;
  --color-accent-pink: #f093fb;
  --color-accent-blue: #4facfe;
  --color-text: #1f2937;
  --color-text-muted: #6b7280;
  --color-border: #e5e7eb;
  --color-danger: #e53e3e;
  --color-safe: #48bb78;
  --radius: 10px;
  --spacing: 16px;
  --shadow-card: 0 2px 8px rgba(0, 0, 0, 0.1);
}

body {
  background: var(--color-bg);
  color: var(--color-text);
  font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
}
```

Apply `max-width: 900px; margin: 0 auto; padding: var(--spacing);` to the main app container (mirrors Streamlit's centered wide layout).

### 3.2 — Header banner

At the top of `App.jsx` (visible on every page, logged in or not), add:

```jsx
<div className="main-header">
  <h1>🛡️ Cyberbullying Detection Dashboard</h1>
  <p>SafeNet Analytics — AI-Powered Content Moderation System</p>
</div>
```

```css
.main-header {
  background: var(--gradient-primary);
  padding: 2rem;
  border-radius: var(--radius);
  color: white;
  text-align: center;
  margin-bottom: 1.5rem;
}
.main-header h1 { margin: 0 0 0.5rem; font-size: 1.75rem; }
.main-header p { margin: 0; opacity: 0.9; }
```

### 3.3 — Tab navigation styling

The Predict/Dashboard tabs (built in Task 4 below) stay as top tabs — no real sidebar needed. Style them as pill-style nav buttons:

```css
.tab-nav {
  display: flex;
  gap: 8px;
  margin-bottom: 1.5rem;
}
.tab-button {
  padding: 10px 20px;
  border-radius: var(--radius);
  border: 1px solid var(--color-border);
  background: var(--color-surface);
  color: var(--color-text-muted);
  cursor: pointer;
  font-weight: 600;
}
.tab-button.active {
  background: var(--gradient-primary);
  color: white;
  border-color: transparent;
}
```

### 3.4 — Metric cards (used on the Dashboard tab)

```css
.metric-card {
  background: var(--color-surface);
  padding: 1.5rem;
  border-radius: var(--radius);
  box-shadow: var(--shadow-card);
  text-align: center;
}
.metric-card h2 { margin: 0 0 0.25rem; font-size: 2rem; }
.metric-card p { margin: 0; color: var(--color-text-muted); }
```

Lay four of these out in a responsive row (`display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;`, wrapping to fewer columns on narrow screens). Color each metric's number to match Streamlit exactly:
- Accuracy → `#667eea`
- Precision → `#764ba2`
- Recall → `#f093fb`
- F1-Score → `#4facfe`

### 3.5 — Prediction result card

Keep the result simple (label + confidence only — no risk tiers, no triggered words) but style it as a colored accent card:

```css
.result-card {
  border-left: 4px solid var(--color-border);
  background: var(--color-surface);
  padding: 1rem 1.25rem;
  border-radius: 6px;
  margin: 1rem 0;
}
.result-card.flagged {
  border-left-color: var(--color-danger);
  background: #fff5f5;
}
.result-card.safe {
  border-left-color: var(--color-safe);
  background: #f0fff4;
}
```

In `PredictionList.jsx` (or wherever a result is rendered), apply `flagged` if the returned `label` indicates cyberbullying, `safe` if it's `"not_cyberbullying"` (check the exact label strings noted in Task 1 of `BUILD_TASKS.md`). Show:
```jsx
<div className={`result-card ${isFlagged ? "flagged" : "safe"}`}>
  <strong>{isFlagged ? "⚠️ Flagged: Possible Cyberbullying" : "✅ Safe Content"}</strong>
  <p>Confidence: {(confidence * 100).toFixed(1)}%</p>
</div>
```

Apply the same `result-card` styling to each row in the prediction history list, not just the newest result.

### 3.6 — Buttons

```css
button.primary {
  background: var(--gradient-primary);
  color: white;
  border: none;
  padding: 10px 20px;
  border-radius: var(--radius);
  font-weight: 600;
  cursor: pointer;
}
button.primary:hover { opacity: 0.9; }
button.primary:disabled { opacity: 0.5; cursor: not-allowed; }

button.danger {
  background: var(--color-danger);
  color: white;
  border: none;
  padding: 8px 14px;
  border-radius: var(--radius);
  cursor: pointer;
}
```

Apply `primary` to submit/analyze/save/login/register buttons, `danger` to delete buttons.

### 3.7 — Test

1. Confirm the gradient header renders on login/register screens and inside the app.
2. Confirm tab buttons visually switch between an active gradient state and inactive grey state.
3. Confirm metric cards on the Dashboard tab show the four colored numbers matching the Streamlit color scheme.
4. Submit a clearly bullying and a clearly safe text example, confirm the result card shows red/green accent correctly per label.
5. Confirm delete buttons are visually red, primary actions are visually gradient/purple.

---

## Task 4 — Add a "Dashboard" tab with the existing visualization + metrics

### Backend changes

1. In `backend/src/app.js`, serve the `models/` folder as static files:
   ```js
   const path = require("path");
   app.use("/static", express.static(path.join(__dirname, "../../models")));
   ```
   This makes `analysis_visualizations.png` available at `http://localhost:5000/static/analysis_visualizations.png`.

2. Add a new route to read and return the metrics file. Create `backend/src/routes/metrics.js`:
   ```js
   const express = require("express");
   const fs = require("fs");
   const path = require("path");
   const router = express.Router();

   router.get("/", (req, res) => {
     const metricsPath = path.join(__dirname, "../../../models/metrics.json");
     fs.readFile(metricsPath, "utf-8", (err, data) => {
       if (err) return res.status(500).json({ error: "Could not read metrics.json" });
       res.json(JSON.parse(data));
     });
   });

   module.exports = router;
   ```
   Mount it in `app.js` at `/api/metrics`. This route does not need auth middleware (static model stats, not user data).

### Frontend changes

3. Create `frontend/src/components/Dashboard.jsx`:
   - On mount, `fetch("http://localhost:5000/api/metrics")` and store the result in state.
   - Add a section header: `<h2>📊 System Analytics & Performance</h2>`.
   - Render the four metric cards from Task 3.4 above using `metrics.performance.accuracy`, `.precision`, `.recall`, `.f1_score` (inspect `metrics.json` first rather than guessing exact key names/nesting).
   - Add a second section header: `<h3>🖼️ Full Analysis Report</h3>`.
   - Below that, render the image: `<img src="http://localhost:5000/static/analysis_visualizations.png" alt="Model analysis" />`, styled to fit the page width (e.g. `max-width: 100%; border-radius: var(--radius); box-shadow: var(--shadow-card);`).

4. In `App.jsx`, add simple tab navigation (no router library needed):
   - State: `activeTab: "predict" | "dashboard"`, default `"predict"`.
   - Render a `.tab-nav` container (styled in Task 3.3) with two `.tab-button` elements: "Predict" and "Dashboard", toggling `activeTab` and getting the `active` class when selected.
   - Conditionally render `PredictionForm` + `PredictionList` when `activeTab === "predict"`, or `Dashboard` when `activeTab === "dashboard"`.

5. Test: log in, click the Dashboard tab, confirm the metric cards and image both load correctly with the values matching what `streamlit_dashboard.py`'s Analytics Dashboard page shows. Click back to Predict, confirm the prediction tool still works.

---

## Explicitly out of scope (do not build)

- Risk-level tiers (High/Moderate/Low/Safe) for predictions — label + confidence only
- "Triggered words" / flagged terms display
- Interactive recharts/plotly-style charts — dashboard visualization stays as the static PNG
- A real collapsible sidebar (tabs are fine)
- CSS frameworks (Tailwind, MUI, Bootstrap, styled-components)
- Routing library (React Router) — tab state is enough
- Editing the model, retraining, or regenerating `analysis_visualizations.png` / `metrics.json`
- Any change to `streamlit_dashboard.py`, `visualizations.py`, or other existing root files
- Email verification, password reset, OAuth
