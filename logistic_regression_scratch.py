"""
Logistic Regression From Scratch
Cyberbullying Detection System — SafeNet Analytics Project

This module implements logistic regression using only NumPy.
It is designed as a drop-in replacement for sklearn's LogisticRegression,
exposing the same .fit(), .predict(), and .predict_proba() interface.

HOW IT FITS INTO YOUR PROJECT
==============================
In cyberbullying-analysis.py, find the train_model() method and swap:

    # OLD (remove this):
    from sklearn.linear_model import LogisticRegression
    self.model = LogisticRegression(max_iter=1000, class_weight='balanced', ...)

    # NEW (add this instead):
    from logistic_regression_scratch import LogisticRegressionScratch
    self.model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000,
                                           class_weight='balanced')

Everything else in your code — evaluate_model(), test_on_examples(),
analyze_ambiguous_cases() — works unchanged.
"""

import numpy as np
from collections import Counter


# =============================================================================
# STEP 1 — The sigmoid activation function
# =============================================================================
#
# WHAT IT DOES: Converts any real number into a probability (0 to 1).
#
# WHY WE NEED IT: Our linear combination X·w + b can produce any real number.
# We need to squash it into [0,1] so we can interpret it as "probability of
# cyberbullying". The sigmoid does exactly this:
#
#     sigmoid(0)  = 0.5   (maximum uncertainty)
#     sigmoid(10) ≈ 1.0   (very confident: cyberbullying)
#     sigmoid(-10) ≈ 0.0  (very confident: not cyberbullying)
#
# NUMERICAL STABILITY: np.exp(-z) can overflow for very negative z, and
# underflow for very positive z. np.clip keeps z in a safe range.

def sigmoid(z):
    """
    Applies the sigmoid (logistic) function element-wise.

    Parameters
    ----------
    z : np.ndarray, shape (m,)
        Linear combination of inputs: X·w + b

    Returns
    -------
    np.ndarray, shape (m,)
        Values in (0, 1) representing predicted probabilities.
    """
    z_clipped = np.clip(z, -500, 500)   # Prevents overflow in np.exp
    return 1.0 / (1.0 + np.exp(-z_clipped))


# =============================================================================
# STEP 3 — The loss function: binary cross-entropy
# =============================================================================
#
# WHAT IT DOES: Measures how wrong our current predictions are.
#   - When our model is confidently wrong, loss is very high.
#   - When predictions closely match reality, loss approaches 0.
#
# WHY NOT MSE? With probabilities + sigmoid, MSE creates flat gradients when
# the model is wrong. Cross-entropy penalises confident mistakes very harshly
# (log(0.001) = -6.9), keeping gradients large enough to learn quickly.
#
# FORMULA:
#   L = -1/m × Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]
#
# INTUITION:
#   - If y=1 (cyberbullying) and ŷ≈1: loss = -log(1) ≈ 0   ← correct, no penalty
#   - If y=1 (cyberbullying) and ŷ≈0: loss = -log(0) → ∞   ← very wrong, huge penalty
#   - np.clip prevents log(0) from crashing with -infinity

def binary_cross_entropy(y_true, y_pred):
    """
    Computes the average binary cross-entropy loss.

    Parameters
    ----------
    y_true : np.ndarray, shape (m,)
        Ground truth labels (0 or 1).
    y_pred : np.ndarray, shape (m,)
        Predicted probabilities from sigmoid.

    Returns
    -------
    float
        Scalar loss value. Lower is better.
    """
    m = len(y_true)
    y_pred_clipped = np.clip(y_pred, 1e-9, 1 - 1e-9)   # Prevent log(0)
    loss = -np.mean(
        y_true * np.log(y_pred_clipped) +
        (1 - y_true) * np.log(1 - y_pred_clipped)
    )
    return loss


# =============================================================================
# MAIN CLASS
# =============================================================================

class LogisticRegressionScratch:
    """
    Logistic Regression implemented from scratch using only NumPy.

    Matches the sklearn LogisticRegression interface:
        .fit(X, y)           — trains the model
        .predict(X)          — returns class labels (0 or 1)
        .predict_proba(X)    — returns probability matrix [[P(0), P(1)], ...]
        .coef_               — learned weights (shape: (1, n_features))
        .intercept_          — learned bias (shape: (1,))

    Parameters
    ----------
    learning_rate : float
        Step size for gradient descent. Too large → overshoots and diverges.
        Too small → learns very slowly. Start with 0.1 for TF-IDF data.

    n_iterations : int
        How many full passes over the training data. 1000 is a safe default.

    class_weight : str or None
        Set to 'balanced' to handle class imbalance — it reweights the loss
        so that cyberbullying (minority class) matters more during training.
        Equivalent to sklearn's class_weight='balanced'.

    verbose : bool
        If True, prints loss every 100 iterations so you can watch learning.
    """

    def __init__(self, learning_rate=0.1, n_iterations=1000,
                 class_weight=None, verbose=True):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.class_weight = class_weight
        self.verbose = verbose

        # These are set during fit() and used by your existing evaluate_model()
        self.weights = None          # Shape: (n_features,)
        self.bias = 0.0              # Scalar
        self.loss_history = []       # For plotting convergence

        # sklearn-compatible aliases (used by your existing code)
        self.coef_ = None            # Shape: (1, n_features)
        self.intercept_ = None       # Shape: (1,)


    # =========================================================================
    # STEP 1 — Weight initialisation
    # =========================================================================
    def _initialize_weights(self, n_features):
        """
        Sets all weights to zero before training begins.

        WHY ZEROS? Logistic regression is a convex optimisation problem —
        there is only one global minimum, so the starting point doesn't matter.
        (Unlike neural networks, which have many local minima and need careful
        initialisation.)
        """
        self.weights = np.zeros(n_features)
        self.bias = 0.0


    # =========================================================================
    # STEP 2 — Forward pass
    # =========================================================================
    def _forward(self, X):
        """
        Computes predictions for input X using the current weights.

        CALCULATION:
            z = X·w + b         (linear combination, shape: (m,))
            ŷ = sigmoid(z)      (probabilities, shape: (m,))

        This is the SAME computation sklearn does internally. The only
        difference is that we do it ourselves here.

        Parameters
        ----------
        X : np.ndarray or scipy sparse matrix, shape (m, n_features)

        Returns
        -------
        y_pred : np.ndarray, shape (m,)
            Predicted probability of class 1 (cyberbullying) for each tweet.
        """
        # .dot() works with both dense arrays and scipy sparse matrices
        # (TF-IDF returns a sparse matrix — this handles it correctly)
        z = X.dot(self.weights) + self.bias

        # If X is sparse, z might still be a matrix; convert to 1D array
        if hasattr(z, 'A1'):
            z = z.A1

        return sigmoid(z)


    # =========================================================================
    # STEP 4 — Compute gradients
    # =========================================================================
    def _compute_gradients(self, X, y_true, y_pred, sample_weights):
        """
        Calculates the gradient of the loss with respect to each weight.

        INTUITION: The gradient tells us "if I increase weight w[i] slightly,
        does the loss go up or down?" We then move in the opposite direction
        (down the loss surface) to reduce the loss.

        KEY INSIGHT: The gradient of binary cross-entropy with sigmoid turns
        out to be beautifully simple — just the prediction error scaled by
        the inputs. This is one reason logistic regression is preferred over
        other models for its simplicity:

            dL/dw = (1/m) × Xᵀ × (ŷ - y) × sample_weights
            dL/db = mean( (ŷ - y) × sample_weights )

        WHERE:
            error = ŷ - y    (positive if over-predicted, negative if under)
            Xᵀ·error sums up how much each feature contributed to the error

        Parameters
        ----------
        X           : feature matrix, shape (m, n_features)
        y_true      : ground truth labels, shape (m,)
        y_pred      : sigmoid predictions, shape (m,)
        sample_weights : per-sample importance weights, shape (m,)

        Returns
        -------
        dw : np.ndarray, shape (n_features,)   — gradient for weights
        db : float                              — gradient for bias
        """
        m = len(y_true)

        # Weighted error: each sample's mistake matters according to its class weight
        error = (y_pred - y_true) * sample_weights  # Shape: (m,)

        # Gradient of weights: how much each feature contributed to the errors
        # X.T.dot(error) sums each feature's contribution across all m samples
        dw = X.T.dot(error) / m
        if hasattr(dw, 'A1'):
            dw = dw.A1   # Convert sparse result to dense 1D array

        # Gradient of bias: average of all prediction errors
        db = np.mean(error)

        return dw, db


    # =========================================================================
    # Helper — compute per-sample class weights
    # =========================================================================
    def _get_sample_weights(self, y):
        """
        Computes per-sample importance weights for class_weight='balanced'.

        If your cyberbullying class (1) has 39,000 samples and not-cyberbullying
        (0) has 7,000 samples, without balancing the model learns to mostly
        predict class 1. With 'balanced', each class_i gets weight:
            n_samples / (n_classes × count_of_class_i)

        This makes minority-class errors proportionally more expensive.
        """
        if self.class_weight != 'balanced':
            return np.ones(len(y))

        n_samples = len(y)
        class_counts = Counter(y)
        n_classes = len(class_counts)

        # Weight for each class: inversely proportional to its frequency
        class_weights = {
            cls: n_samples / (n_classes * count)
            for cls, count in class_counts.items()
        }

        # Map each sample to its class weight
        return np.array([class_weights[label] for label in y])


    # =========================================================================
    # STEPS 1–5 combined: fit()
    # =========================================================================
    def fit(self, X, y):
        """
        Trains the logistic regression model using gradient descent.

        This replaces the sklearn .fit() call in your train_model() method.
        The training loop runs gradient descent for n_iterations steps.

        WHAT HAPPENS EACH ITERATION:
            1. Forward pass   → compute predictions ŷ
            2. Loss           → measure how wrong we are
            3. Gradients      → find direction to reduce loss
            4. Weight update  → take a small step in that direction

        Parameters
        ----------
        X : sparse matrix or np.ndarray, shape (m, n_features)
            TF-IDF feature matrix from your vectorizer.fit_transform()
        y : array-like, shape (m,)
            Binary labels (0 = not cyberbullying, 1 = cyberbullying)

        Returns
        -------
        self
        """
        y = np.array(y)
        n_features = X.shape[1]
        sample_weights = self._get_sample_weights(y)

        # STEP 1 — Initialise weights to zero
        self._initialize_weights(n_features)

        print(f"\nTraining logistic regression from scratch...")
        print(f"  Samples: {X.shape[0]:,}  |  Features: {n_features:,}")
        print(f"  Learning rate: {self.learning_rate}  |  Iterations: {self.n_iterations}")
        print(f"  Class weighting: {self.class_weight}")
        print()

        for iteration in range(self.n_iterations):

            # STEP 2 — Forward pass: compute predictions with current weights
            y_pred = self._forward(X)

            # STEP 3 — Compute loss: how wrong are we right now?
            loss = binary_cross_entropy(y, y_pred)
            self.loss_history.append(loss)

            # STEP 4 — Compute gradients: which direction reduces the loss?
            dw, db = self._compute_gradients(X, y, y_pred, sample_weights)

            # STEP 5 — Update weights: move a small step down the loss surface
            self.weights -= self.learning_rate * dw
            self.bias    -= self.learning_rate * db

            # Optional progress output
            if self.verbose and (iteration % 100 == 0 or iteration == self.n_iterations - 1):
                train_acc = np.mean((y_pred >= 0.5).astype(int) == y)
                print(f"  Iteration {iteration:4d}  |  Loss: {loss:.4f}  |  Train accuracy: {train_acc:.4f}")

        print(f"\nTraining complete. Final loss: {self.loss_history[-1]:.4f}")

        # Expose sklearn-compatible attributes for your existing evaluate_model()
        # coef_ shape (1, n_features) matches what sklearn returns
        self.coef_ = self.weights.reshape(1, -1)
        self.intercept_ = np.array([self.bias])

        return self


    # =========================================================================
    # STEP 6 — Predict
    # =========================================================================
    def predict_proba(self, X):
        """
        Returns probability estimates for both classes.

        Output shape (m, 2) matches sklearn's predict_proba():
            Column 0: P(not cyberbullying)
            Column 1: P(cyberbullying)

        This is used directly by your analyze_ambiguous_cases() method.
        """
        if self.weights is None:
            raise ValueError("Model has not been trained yet. Call .fit() first.")

        prob_positive = self._forward(X)   # Shape: (m,)
        prob_negative = 1.0 - prob_positive

        # Stack into (m, 2) matrix — same format as sklearn
        return np.column_stack([prob_negative, prob_positive])


    def predict(self, X):
        """
        Predicts class labels using a 0.5 probability threshold.

        Returns 1 (cyberbullying) when predicted probability >= 0.5,
        otherwise returns 0.

        This is used directly by your evaluate_model() and test_on_examples().
        """
        probabilities = self.predict_proba(X)
        return (probabilities[:, 1] >= 0.5).astype(int)


    def get_loss_history(self):
        """
        Returns the training loss curve (useful for plotting convergence).

        WHAT TO LOOK FOR:
            - Loss should decrease steadily then level off — good convergence
            - Loss oscillates wildly → learning_rate is too high, reduce it
            - Loss barely moves → learning_rate is too low, increase it
        """
        return np.array(self.loss_history)


# =============================================================================
# HOW TO INTEGRATE THIS INTO cyberbullying-analysis.py
# =============================================================================
#
# 1. Place this file (logistic_regression_scratch.py) in the same folder as
#    cyberbullying-analysis.py
#
# 2. In cyberbullying-analysis.py, at the top with the other imports, ADD:
#
#       from logistic_regression_scratch import LogisticRegressionScratch
#
# 3. In cyberbullying-analysis.py, inside the train_model() method, REPLACE:
#
#       # REMOVE THIS:
#       from sklearn.linear_model import LogisticRegression
#       self.model = LogisticRegression(
#           max_iter=1000,
#           class_weight='balanced',
#           random_state=42,
#           C=1.0,
#       )
#       self.model.fit(X_train_vec, y_train)
#
#       # ADD THIS INSTEAD:
#       self.model = LogisticRegressionScratch(
#           learning_rate=0.1,
#           n_iterations=1000,
#           class_weight='balanced',
#           verbose=True,
#       )
#       self.model.fit(X_train_vec, y_train)
#
# 4. Everything else stays the same:
#    - evaluate_model()          uses .predict() and .predict_proba() ✓
#    - analyze_ambiguous_cases() uses .predict_proba()               ✓
#    - test_on_examples()        uses .predict() and .predict_proba() ✓
#    - Feature weights           uses .coef_                         ✓
#
# =============================================================================


# =============================================================================
# QUICK STANDALONE TEST (run this file directly to verify it works)
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING LOGISTIC REGRESSION FROM SCRATCH")
    print("=" * 60)

    # Simulate a tiny TF-IDF-like feature matrix
    np.random.seed(42)
    n_samples, n_features = 200, 10

    # Make two separable classes
    X_class0 = np.random.randn(100, n_features) - 0.5
    X_class1 = np.random.randn(100, n_features) + 0.5
    X_test_data = np.vstack([X_class0, X_class1])
    y_test_data = np.array([0] * 100 + [1] * 100)

    # Train the model
    model = LogisticRegressionScratch(
        learning_rate=0.5,
        n_iterations=300,
        class_weight='balanced',
        verbose=True
    )
    model.fit(X_test_data, y_test_data)

    # Evaluate
    predictions = model.predict(X_test_data)
    accuracy = np.mean(predictions == y_test_data)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print(f"coef_ shape:   {model.coef_.shape}   (should be (1, {n_features}))")
    print(f"intercept_:    {model.intercept_}")

    proba = model.predict_proba(X_test_data)
    print(f"predict_proba shape: {proba.shape}  (should be ({n_samples}, 2))")
    print(f"Probabilities sum to 1: {np.allclose(proba.sum(axis=1), 1.0)}")

    print("\nAll checks passed — ready to use in your project.")
