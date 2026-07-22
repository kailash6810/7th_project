# Build Task List — Cyberbullying Detection Web App

## Context (read first)

Existing project structure:
```
7th_project/
├── models/
│   ├── logistic_regression_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── metrics.json
│   └── analysis_visualizations.png
├── cyberbullying_analysis.py
├── cyberbullying_tweets.csv
├── logistic_regression_scratch.py
├── streamlit_dashboard.py
├── text_preprocessing.py
└── visualizations.py
```

Target structure (add these, keep everything above unchanged):
```
7th_project/
├── frontend/       # React app
├── backend/        # Node + Express + MongoDB
├── ml-service/     # Python FastAPI
├── models/         # unchanged
└── ...             # unchanged existing files
```

Goal: a simple working app. User registers/logs in → types text in React UI → backend calls FastAPI ML service → model predicts label → result is saved to MongoDB tied to that user → result shown in UI → user can view their own history, edit a "notes" field, and delete entries.

No Docker. No fancy UI styling — plain functional components. Keep every file as short and simple as possible. Do not add features not listed below.

---

## Task 1 — Inspect existing model code

1. Open `text_preprocessing.py` and identify the exact function used to clean/preprocess text before vectorizing (e.g. lowercase, remove URLs/mentions, tokenize, etc.).
2. Open `cyberbullying_analysis.py` and confirm the order of operations used before calling `.predict()` (i.e. does it call the preprocessing function, then `tfidf_vectorizer.transform()`, then `logistic_regression_model.predict()`?).
3. Note the exact label values the model outputs (e.g. strings like `"not_cyberbullying"`, `"religion"`, etc., or integers) by checking `cyberbullying_analysis.py` / `metrics.json`.

**Do not skip this step.** The ML service must replicate preprocessing exactly or predictions will be wrong.

---

## Task 2 — Build `ml-service/` (FastAPI)

Create:
```
ml-service/
├── main.py
├── model_loader.py
├── requirements.txt
```

1. `requirements.txt`:
   ```
   fastapi
   uvicorn
   scikit-learn
   pandas
   joblib
   pydantic
   ```
   (Add any additional libraries `text_preprocessing.py` imports, e.g. `nltk`, `re`, etc.)

2. `model_loader.py`:
   - Load `../models/logistic_regression_model.pkl` and `../models/tfidf_vectorizer.pkl` once at module import time (not per request).
   - Import or copy the exact preprocessing function from `text_preprocessing.py`.
   - Define `predict(text: str) -> dict` that: preprocesses text → vectorizes with the loaded TF-IDF vectorizer → predicts label with the loaded model → gets confidence via `predict_proba().max()` → returns `{"label": ..., "confidence": ...}`.

3. `main.py`:
   - FastAPI app with CORS enabled for all origins (dev only).
   - `POST /predict` — body `{ "text": str }` → returns `{ "label": str, "confidence": float }`.
   - `GET /health` — returns `{ "status": "ok" }`.

4. Test it standalone before moving on:
   ```
   cd ml-service
   pip install -r requirements.txt
   uvicorn main:app --reload --port 8000
   ```
   Verify `POST http://localhost:8000/predict` with a sample tweet from `cyberbullying_tweets.csv` returns a sensible label. Use FastAPI's `/docs` page to test manually.

**Checkpoint: do not proceed to Task 3 until `/predict` returns correct, sensible results.**

---

## Task 3 — Build `backend/` (Node + Express + MongoDB)

Create:
```
backend/
├── src/
│   ├── db.js
│   ├── models/Prediction.js
│   ├── models/User.js
│   ├── routes/predictions.js
│   ├── routes/auth.js
│   ├── middleware/authMiddleware.js
│   ├── app.js
│   └── server.js
├── .env
├── package.json
```

1. Init project: `npm init -y` then `npm install express mongoose axios cors dotenv bcryptjs jsonwebtoken` and `npm install --save-dev nodemon`.

2. `.env`:
   ```
   MONGO_URI=mongodb://localhost:27017/cyberbullying_app
   ML_SERVICE_URL=http://localhost:8000
   PORT=5000
   JWT_SECRET=replace_with_a_long_random_string
   ```

3. `src/db.js` — connects to MongoDB using `MONGO_URI` via mongoose.

4. `src/models/User.js` — mongoose schema with fields:
   - `email` (String, required, unique)
   - `passwordHash` (String, required)
   - timestamps enabled

5. `src/models/Prediction.js` — mongoose schema with fields:
   - `text` (String, required)
   - `label` (String, required)
   - `confidence` (Number, required)
   - `notes` (String, default "")
   - `userId` (ObjectId, ref `"User"`, required)
   - timestamps enabled (`createdAt`, `updatedAt`)

6. `src/middleware/authMiddleware.js`:
   - Reads `Authorization: Bearer <token>` header.
   - Verifies the JWT using `JWT_SECRET`.
   - On success, sets `req.userId = decoded.userId` and calls `next()`.
   - On failure/missing token, returns 401.

7. `src/routes/auth.js` — Express router with:
   - `POST /register` — takes `{ email, password }`. Checks email isn't already taken (return 409 if so). Hashes password with `bcryptjs`. Creates the `User`. Returns a JWT (signed with `userId`, expires e.g. in 7 days) and the user's email.
   - `POST /login` — takes `{ email, password }`. Looks up user by email, compares password with `bcrypt.compare`. Returns 401 on mismatch. On success, returns a JWT + email, same shape as register.
   - Keep both handlers simple — no email verification, no password reset, no refresh tokens.

8. `src/routes/predictions.js` — Express router, all routes protected by `authMiddleware`:
   - `POST /` — takes `{ text }`, calls `POST {ML_SERVICE_URL}/predict`, saves the result + text + `userId: req.userId` to MongoDB, returns the saved document. Return 502 if ML service call fails.
   - `GET /` — returns predictions where `userId === req.userId`, sorted newest first.
   - `GET /:id` — returns one prediction by id, only if it belongs to `req.userId` (else 404).
   - `PUT /:id` — updates only the `notes` field, only if it belongs to `req.userId`, returns updated document.
   - `DELETE /:id` — deletes by id, only if it belongs to `req.userId`, returns 204.

9. `src/app.js` — Express app: `cors()`, `express.json()`, mount `authRouter` at `/api/auth` (no auth middleware here), mount `predictionsRouter` at `/api/predictions` (protected).

10. `src/server.js` — loads `.env`, connects to DB, then starts server on `PORT`.

11. Add to `package.json` scripts:
    ```json
    "scripts": {
      "start": "node src/server.js",
      "dev": "nodemon src/server.js"
    }
    ```

12. Test it standalone:
    - Start MongoDB locally (`mongod`) or use a MongoDB Atlas URI in `.env`.
    - Start the ML service (Task 2) on port 8000.
    - `npm run dev`
    - `POST http://localhost:5000/api/auth/register` with `{ "email": "a@b.com", "password": "test1234" }` → confirm a token is returned.
    - `POST http://localhost:5000/api/auth/login` with the same credentials → confirm a token is returned.
    - `POST http://localhost:5000/api/predictions` with `{ "text": "some tweet" }` and header `Authorization: Bearer <token>` → confirm a document is created.
    - Confirm the same request without the header returns 401.
    - Confirm `GET`, `PUT`, `DELETE` all work with the token and only return/affect that user's own data.

**Checkpoint: do not proceed to Task 4 until register, login, and full CRUD (with auth) work end-to-end against the running ML service.**

---

## Task 4 — Build `frontend/` (React)

Create with `npx create-react-app frontend` (or Vite if agent prefers — keep it plain either way) run from the project root.

Structure:
```
frontend/src/
├── api/auth.js
├── api/predictions.js
├── components/LoginForm.jsx
├── components/RegisterForm.jsx
├── components/PredictionForm.jsx
├── components/PredictionList.jsx
├── App.jsx
```

1. `api/auth.js` — plain `fetch` wrapper functions:
   - `register(email, password)` → `POST /api/auth/register`
   - `login(email, password)` → `POST /api/auth/login`
   - Base URL: `http://localhost:5000/api/auth`
   - Both return `{ token, email }` on success; throw/return an error message on failure.

2. `api/predictions.js` — plain `fetch` wrapper functions, each attaching `Authorization: Bearer <token>` (read token from `localStorage.getItem("token")`):
   - `createPrediction(text)` → `POST /api/predictions`
   - `getPredictions()` → `GET /api/predictions`
   - `updatePrediction(id, notes)` → `PUT /api/predictions/:id`
   - `deletePrediction(id)` → `DELETE /api/predictions/:id`
   - Base URL: `http://localhost:5000/api/predictions`
   - If any call returns 401, clear `localStorage` token and reload to force re-login (simple approach, no fancy interceptor logic needed).

3. `components/RegisterForm.jsx`:
   - Email + password inputs, submit button.
   - On submit: calls `register`, on success stores `token` and `email` in `localStorage`, calls a passed-in `onAuth` callback.
   - Show a simple error message on failure (e.g. email already taken).

4. `components/LoginForm.jsx`:
   - Same shape as `RegisterForm.jsx` but calls `login`.
   - Include a toggle/link between login and register views (simple state toggle in `App.jsx` is enough — no router needed).

5. `components/PredictionForm.jsx`:
   - A `<textarea>` for input text and a submit button.
   - On submit: calls `createPrediction`, then calls a passed-in callback (e.g. `onCreated`) to refresh the list.
   - Show a simple loading state while waiting for the response.

6. `components/PredictionList.jsx`:
   - Receives `predictions` array as a prop.
   - Renders each as: text, label, confidence (as %), an editable notes `<input>` with a "Save" button (calls `updatePrediction`), and a "Delete" button (calls `deletePrediction`).

7. `App.jsx`:
   - Holds `token`/`email` state, initialized from `localStorage` on load.
   - If no token: render `LoginForm` / `RegisterForm` (toggle between them).
   - If token exists: render the main app — `PredictionForm`, `PredictionList` (loaded on mount via `getPredictions`), and a simple "Logout" button that clears `localStorage` and resets state.
   - No routing library needed — plain conditional rendering based on whether `token` is set.

8. No CSS framework needed. Minimal inline styles or a single plain `App.css` are enough — do not spend time on visual design.

9. Test it:
   ```
   cd frontend
   npm start
   ```
   With backend (port 5000) and ml-service (port 8000) both running, confirm: registering creates an account and logs you in, logging out and back in works, submitting text shows a result, list populates, editing notes persists after refresh, delete removes the entry, and a second registered user does not see the first user's predictions.

---

## Task 5 — Final integration check

1. Start all three services in order: `ml-service` → `backend` → `frontend`.
2. Register a new account, confirm you land in the logged-in view.
3. From the browser, submit at least 3 different texts (include one obviously non-bullying and one obviously bullying example from `cyberbullying_tweets.csv`) and confirm labels look correct.
4. Confirm edit and delete work from the UI.
5. Confirm refreshing the browser still shows saved history (data persisted in MongoDB, not just React state) — token in `localStorage` should keep you logged in across refresh.
6. Log out, register a second account, confirm the second account sees an empty history (not the first account's predictions).
7. Log back in as the first account and confirm its history is still there.

---

## Task 6 — .gitignore

Add to the existing `.gitignore` at project root:
```
backend/node_modules/
backend/.env
frontend/node_modules/
frontend/build/
ml-service/__pycache__/
ml-service/venv/
```

---

## Explicitly out of scope (do not build)

- Email verification, password reset, or refresh tokens
- OAuth / social login (Google, GitHub, etc.)
- Role-based permissions (admin vs regular user)
- Docker / docker-compose
- Deployment configuration
- Styling frameworks (Tailwind, MUI, etc.)
- Pagination, filtering, search
- Any change to `streamlit_dashboard.py` or other existing root files
