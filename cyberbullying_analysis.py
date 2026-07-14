"""
Cyberbullying Detection System - Complete Analysis
SafeNet Analytics Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder
import os
import json
from datetime import datetime
import joblib
from collections import Counter
import warnings

from text_preprocessing import (
    clean_text as _clean_text,
    advanced_preprocessing as _advanced_preprocessing,
)
from logistic_regression_scratch import LogisticRegressionScratch

warnings.filterwarnings("ignore")

# Directory where the trained model + vectorizer are persisted so the
# project doesn't need to retrain every time it's run.
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")


def standardize_dataset(df):
    """
    Normalizes any supported raw dataset into the common schema the rest
    of this pipeline expects:
        - 'tweet_text'         : the raw text to classify
        - 'cyberbullying_type' : 'not_cyberbullying' or a bullying category

    This lets you swap the CSV passed into CyberbullyingDetector without
    touching prepare_data(), create_binary_classifier(), train_model(),
    evaluate_model(), etc. -- they all just read 'tweet_text' and
    'cyberbullying_type' and don't care where the data came from.

    Returns:
        (standardized_df, dataset_info) where dataset_info is a dict with
        'name' and 'description' used to auto-populate the dashboard and
        visualizations, so swapping datasets never leaves stale text behind.

    Supported schemas:
      1. Twitter cyberbullying dataset:
             columns: 'tweet_text', 'cyberbullying_type'
             (6 categories: religion, age, gender, ethnicity,
              not_cyberbullying, other_cyberbullying)
             -> used as-is.

      2. Formspring dataset:
             columns: 'text', 'answer' (Yes/No)
             'text' contains a Q&A pair like "Q: ...<br>A: ..."
             'answer' = 'Yes' means the exchange contains bullying.
             -> renamed/remapped to the common schema. Since Formspring
                has no sub-category labels, 'Yes' becomes the single
                bullying category 'cyberbullying' and 'No' becomes
                'not_cyberbullying'.
    """
    columns = set(df.columns)

    if {"tweet_text", "cyberbullying_type"}.issubset(columns):
        # Already in the expected schema (original Twitter dataset)
        dataset_info = {
            "name": "Twitter/X Cyberbullying Dataset",
            "description": "Tweets labeled across 6 categories (religion, age, "
                            "gender, ethnicity, not_cyberbullying, other_cyberbullying)",
            "text_unit": "tweets",
        }
        return df, dataset_info

    if {"text", "answer"}.issubset(columns):
        # Formspring dataset
        standardized = df.rename(columns={"text": "tweet_text"}).copy()
        standardized["cyberbullying_type"] = standardized["answer"].map(
            {"Yes": "cyberbullying", "No": "not_cyberbullying"}
        )
        unmapped = standardized["cyberbullying_type"].isna().sum()
        if unmapped > 0:
            print(
                f"WARNING: {unmapped} rows had an 'answer' value other than "
                f"Yes/No and were dropped."
            )
            standardized = standardized.dropna(subset=["cyberbullying_type"])
        dataset_info = {
            "name": "Formspring Q&A Dataset",
            "description": "Question/answer exchanges labeled Yes/No for "
                            "containing cyberbullying",
            "text_unit": "message exchanges",
        }
        return standardized.drop(columns=["answer"]), dataset_info

    raise ValueError(
        "Unrecognized dataset schema. Expected either "
        "('tweet_text', 'cyberbullying_type') or ('text', 'answer') columns, "
        f"but got: {sorted(columns)}"
    )


# ============================================================================
# PART A: DATA PREPARATION AND MODEL CHOICE
# ============================================================================


class CyberbullyingDetector:
    """
    A responsible cyberbullying detection system with emphasis on
    transparency, fairness, and interpretability.
    """

    def __init__(self, dataset_path):
        raw_df = pd.read_csv(dataset_path)
        self.df, self.dataset_info = standardize_dataset(raw_df)
        self.model = None
        self.vectorizer = None
        self.label_encoder = None

    def explore_data(self):
        """Initial data exploration"""
        print("=" * 70)
        print("DATASET OVERVIEW")
        print("=" * 70)
        print(f"Total samples: {len(self.df)}")
        print(f"\nClass Distribution:")
        print(self.df["cyberbullying_type"].value_counts())
        print(f"\nClass Balance Analysis:")
        class_counts = self.df["cyberbullying_type"].value_counts()
        print(
            f"Min class: {class_counts.min()} ({(class_counts.min()/len(self.df)*100):.2f}%)"
        )
        print(
            f"Max class: {class_counts.max()} ({(class_counts.max()/len(self.df)*100):.2f}%)"
        )

        # Sample tweets from each category
        print("\n" + "=" * 70)
        print("SAMPLE TWEETS BY CATEGORY")
        print("=" * 70)
        for category in self.df["cyberbullying_type"].unique():
            print(f"\n{category.upper()}:")
            samples = self.df[self.df["cyberbullying_type"] == category].sample(2)
            for idx, tweet in enumerate(samples["tweet_text"].values, 1):
                print(f"  {idx}. {tweet[:100]}...")

    def clean_text(self, text):
        """
        Text preprocessing with careful consideration of context.
        Delegates to text_preprocessing.clean_text so training and the
        live dashboard always use the exact same cleaning logic.
        """
        return _clean_text(text)

    def advanced_preprocessing(self, text):
        """
        Advanced preprocessing with selective stop word removal.
        Delegates to text_preprocessing.advanced_preprocessing so training
        and the live dashboard always use the exact same logic.
        """
        return _advanced_preprocessing(text)

    def prepare_data(self):
        """
        Complete data preparation pipeline with bias mitigation
        """
        print("\n" + "=" * 70)
        print("DATA PREPARATION")
        print("=" * 70)

        # 1. Create a copy to preserve original data
        self.df_processed = self.df.copy()

        # 2. Check for duplicates
        duplicates = self.df_processed.duplicated().sum()
        print(f"Duplicate tweets found: {duplicates}")
        if duplicates > 0:
            self.df_processed = self.df_processed.drop_duplicates()
            print(f"Removed {duplicates} duplicates")

        # 3. Text cleaning
        print("\nApplying text preprocessing...")
        self.df_processed["cleaned_text"] = self.df_processed["tweet_text"].apply(
            self.clean_text
        )
        self.df_processed["processed_text"] = self.df_processed["cleaned_text"].apply(
            self.advanced_preprocessing
        )

        # 4. Remove very short tweets (likely not meaningful)
        min_length = 3
        before_filter = len(self.df_processed)
        self.df_processed = self.df_processed[
            self.df_processed["processed_text"].str.split().str.len() >= min_length
        ]
        print(
            f"Removed {before_filter - len(self.df_processed)} tweets with < {min_length} words"
        )

        # 5. Check class balance after preprocessing
        print("\nClass distribution after preprocessing:")
        print(self.df_processed["cyberbullying_type"].value_counts())

        # 6. Bias Analysis: Check for representative language distribution
        print("\nBias Check - Top words by category:")
        self.analyze_category_vocabulary()

        return self.df_processed

    def analyze_category_vocabulary(self):
        """
        Analyze vocabulary distribution to identify potential biases
        """
        for category in self.df_processed["cyberbullying_type"].unique()[
            :3
        ]:  # Show 3 categories
            category_text = " ".join(
                self.df_processed[self.df_processed["cyberbullying_type"] == category][
                    "processed_text"
                ].values
            )
            words = category_text.split()
            common_words = Counter(words).most_common(10)
            print(f"\n  {category}: {[word for word, _ in common_words]}")

    def create_binary_classifier(self):
        """
        Create binary classification (cyberbullying vs not)
        More interpretable for initial deployment
        """
        print("\n" + "=" * 70)
        print("BINARY CLASSIFICATION SETUP")
        print("=" * 70)

        # Create binary labels
        self.df_processed["is_cyberbullying"] = (
            self.df_processed["cyberbullying_type"] != "not_cyberbullying"
        ).astype(int)

        print("Binary distribution:")
        print(self.df_processed["is_cyberbullying"].value_counts())
        print(
            f"\nPercentage of cyberbullying: {self.df_processed['is_cyberbullying'].mean()*100:.2f}%"
        )

    def train_model(self, model_type="logistic", force_retrain=False):
        """
        Train model with justification for choice, OR load a previously
        trained model from disk if one already exists (so re-running this
        script doesn't retrain from scratch every time).

        Model Choice Justification:
        - Logistic Regression: Highly interpretable, fast, good baseline
        - Can examine feature weights to understand what the model learns
        - Suitable for ethical contexts where explainability is crucial

        Args:
            force_retrain: if True, ignore any saved model and retrain
                           (use this after changing preprocessing, features,
                           or the dataset itself).
        """
        print("\n" + "=" * 70)
        print(f"MODEL TRAINING - {model_type.upper()}")
        print("=" * 70)

        # Prepare features and labels
        X = self.df_processed["processed_text"]
        y = self.df_processed["is_cyberbullying"]

        # Split data (stratified to maintain class balance)
        # Same random_state every run -> same split, whether we train fresh
        # or load a saved model, so evaluation numbers stay comparable.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")

        have_saved_model = os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)

        if have_saved_model and not force_retrain:
            # ----------------------------------------------------------
            # LOAD existing model + vectorizer instead of retraining
            # ----------------------------------------------------------
            print(f"\n✓ Found saved model at '{MODEL_PATH}'")
            print("  Loading pretrained model + vectorizer instead of retraining...")

            self.vectorizer = joblib.load(VECTORIZER_PATH)
            self.model = joblib.load(MODEL_PATH)

            X_train_vec = self.vectorizer.transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)

            print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
            print("✓ Pretrained model loaded (no training performed)")
        else:
            # ----------------------------------------------------------
            # TRAIN a fresh model, then save it for next time
            # ----------------------------------------------------------
            # TF-IDF Vectorization
            # Using character and word n-grams to capture context
            print("\nVectorizing text with TF-IDF...")
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),  # Unigrams and bigrams for context
                min_df=5,  # Word must appear in at least 5 documents
                max_df=0.8,  # Ignore very common words
            )

            X_train_vec = self.vectorizer.fit_transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)

            print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")

            # Train Logistic Regression (implemented from scratch with NumPy,
            # not sklearn's LogisticRegression -- see logistic_regression_scratch.py)
            print("\nTraining Logistic Regression model (from-scratch implementation)...")
            self.model = LogisticRegressionScratch(
                learning_rate=5.0,
                n_iterations=3000,
                class_weight="balanced",  # Handle any remaining class imbalance
                verbose=True,
            )

            self.model.fit(X_train_vec, y_train)
            print("✓ Model training completed")

            # Persist the model + vectorizer so future runs can load them
            self.save_model()

        # Store test data for evaluation
        self.X_test = X_test
        self.y_test = y_test
        self.X_test_vec = X_test_vec

        return X_train_vec, X_test_vec, y_train, y_test

    def save_model(self, model_dir=MODEL_DIR):
        """
        Persist the trained model and TF-IDF vectorizer to disk with joblib,
        so the project can reload them later without retraining.
        """
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.vectorizer, VECTORIZER_PATH)
        print(f"\n✓ Model saved to '{MODEL_PATH}'")
        print(f"✓ Vectorizer saved to '{VECTORIZER_PATH}'")

    def load_model(self, model_dir=MODEL_DIR):
        """
        Load a previously trained model + vectorizer from disk.
        Returns True if successful, False if no saved model was found.
        """
        model_path = os.path.join(model_dir, "logistic_regression_model.pkl")
        vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")

        if not (os.path.exists(model_path) and os.path.exists(vectorizer_path)):
            return False

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        return True

    def evaluate_model(self):
        """
        Comprehensive model evaluation with ethical considerations
        """
        print("\n" + "=" * 70)
        print("MODEL EVALUATION")
        print("=" * 70)

        # Predictions
        y_pred = self.model.predict(self.X_test_vec)
        y_pred_proba = self.model.predict_proba(self.X_test_vec)

        # Overall metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average="binary"
        )

        print(f"\nOverall Performance:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(
            f"  Precision: {precision:.4f} (of flagged tweets, how many are actually bullying)"
        )
        print(f"  Recall:    {recall:.4f} (of actual bullying, how many we catch)")
        print(f"  F1-Score:  {f1:.4f} (harmonic mean of precision and recall)")

        # Detailed classification report
        print("\n" + "-" * 70)
        print("Detailed Classification Report:")
        print("-" * 70)
        print(
            classification_report(
                self.y_test,
                y_pred,
                target_names=["Not Cyberbullying", "Cyberbullying"],
                digits=4,
            )
        )

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)

        print("\nConfusion Matrix:")
        print("                  Predicted")
        print("                  Not CB  |  CB")
        print(f"Actual Not CB    {cm[0,0]:6d}  | {cm[0,1]:6d}")
        print(f"Actual CB        {cm[1,0]:6d}  | {cm[1,1]:6d}")

        # Ethical Analysis of Errors
        print("\n" + "=" * 70)
        print("ETHICAL IMPLICATIONS OF MISCLASSIFICATION")
        print("=" * 70)

        false_positives = cm[0, 1]
        false_negatives = cm[1, 0]

        print(f"\nFalse Positives (FP): {false_positives}")
        print("  → Harmless content flagged as bullying")
        print("  → Could lead to unfair content removal or user penalties")
        print("  → May suppress free speech or legitimate discourse")

        print(f"\nFalse Negatives (FN): {false_negatives}")
        print("  → Actual bullying not detected")
        print("  → Allows harmful content to remain visible")
        print("  → Victims continue to experience harm")

        print("\nRecommendation:")
        print("  Given the ethical trade-offs, this system should be used as a")
        print("  FLAGGING TOOL for human review, not for automated decisions.")

        # Feature importance (most predictive words)
        print("\n" + "=" * 70)
        print("MODEL INTERPRETABILITY - Top Predictive Features")
        print("=" * 70)

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        coef = self.model.coef_[0]

        # Top indicators of cyberbullying
        top_bullying_idx = np.argsort(coef)[-15:]
        print("\nTop 15 indicators of CYBERBULLYING:")
        for idx in reversed(top_bullying_idx):
            print(f"  {feature_names[idx]:20s} (weight: {coef[idx]:6.3f})")

        # Top indicators of non-bullying
        top_non_bullying_idx = np.argsort(coef)[:15]
        print("\nTop 15 indicators of NON-CYBERBULLYING:")
        for idx in top_non_bullying_idx:
            print(f"  {feature_names[idx]:20s} (weight: {coef[idx]:6.3f})")

        # Persist everything visualizations.py and the Streamlit dashboard
        # need, so they always reflect whichever dataset was actually
        # trained on instead of stale hardcoded numbers.
        self.save_metrics_json(accuracy, precision, recall, f1, cm)

        return cm, y_pred, y_pred_proba

    def save_metrics_json(self, accuracy, precision, recall, f1, cm, model_dir=MODEL_DIR, top_n=10):
        """
        Save evaluation results, dataset stats, and top predictive features
        to models/metrics.json. This is the single source of truth that
        visualizations.py and streamlit_dashboard.py read from, so swapping
        datasets never leaves stale numbers behind.
        """
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        coef = self.model.coef_[0]

        top_bullying_idx = np.argsort(coef)[-top_n:][::-1]
        top_safe_idx = np.argsort(coef)[:top_n]

        metrics = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": {
                "name": self.dataset_info["name"],
                "description": self.dataset_info["description"],
                "text_unit": self.dataset_info["text_unit"],
                "total_samples": int(len(self.df)),
                "processed_samples": int(len(self.df_processed)),
                "train_samples": int(len(self.df_processed) - len(self.X_test)),
                "test_samples": int(len(self.X_test)),
                "class_distribution": {
                    str(k): int(v)
                    for k, v in self.df_processed["cyberbullying_type"]
                    .value_counts()
                    .items()
                },
                "cyberbullying_percentage": float(
                    self.df_processed["is_cyberbullying"].mean() * 100
                ),
            },
            "model": {
                "algorithm": "Logistic Regression (from-scratch NumPy implementation)",
                "vocabulary_size": int(len(self.vectorizer.vocabulary_)),
            },
            "performance": {
                "accuracy": float(accuracy * 100),
                "precision": float(precision * 100),
                "recall": float(recall * 100),
                "f1_score": float(f1 * 100),
            },
            "confusion_matrix": {
                "true_negative": int(cm[0, 0]),
                "false_positive": int(cm[0, 1]),
                "false_negative": int(cm[1, 0]),
                "true_positive": int(cm[1, 1]),
            },
            "top_cyberbullying_indicators": [
                {"word": feature_names[i], "weight": float(coef[i])}
                for i in top_bullying_idx
            ],
            "top_safe_indicators": [
                {"word": feature_names[i], "weight": float(coef[i])}
                for i in top_safe_idx
            ],
        }

        os.makedirs(model_dir, exist_ok=True)
        metrics_path = os.path.join(model_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"\n✓ Metrics saved to '{metrics_path}' (used by visualizations.py and the dashboard)")

    def analyze_ambiguous_cases(self, num_cases=10):
        """
        Analyze cases where the model is uncertain
        These require human review
        """
        print("\n" + "=" * 70)
        print("AMBIGUOUS CASE ANALYSIS")
        print("=" * 70)

        y_pred_proba = self.model.predict_proba(self.X_test_vec)

        # Find cases with probability close to 0.5 (uncertain)
        uncertainty = np.abs(y_pred_proba[:, 1] - 0.5)
        uncertain_idx = np.argsort(uncertainty)[:num_cases]

        print(f"\nTop {num_cases} Most Ambiguous Cases:")
        print("(These require human review and context consideration)\n")

        for i, idx in enumerate(uncertain_idx, 1):
            tweet = self.X_test.iloc[idx]
            actual = (
                "CYBERBULLYING" if self.y_test.iloc[idx] == 1 else "NOT CYBERBULLYING"
            )
            prob = y_pred_proba[idx, 1]

            print(f"{i}. Probability: {prob:.3f} | Actual: {actual}")
            print(f"   Tweet: {tweet[:120]}...")
            print()

    def test_on_examples(self):
        """
        Test model on various example cases
        """
        print("\n" + "=" * 70)
        print("TESTING ON EXAMPLE CASES")
        print("=" * 70)

        test_cases = [
            "You're so stupid, nobody likes you",
            "Great job on the presentation today!",
            "lol you're such a loser haha",
            "I disagree with your political opinion",
            "Women belong in the kitchen",
            "That's an interesting perspective, thanks for sharing",
            "Go kill yourself nobody wants you here",
            "Your cooking skills need improvement",
        ]

        for i, text in enumerate(test_cases, 1):
            cleaned = self.advanced_preprocessing(self.clean_text(text))
            vectorized = self.vectorizer.transform([cleaned])
            prediction = self.model.predict(vectorized)[0]
            probability = self.model.predict_proba(vectorized)[0]

            result = "⚠️ CYBERBULLYING" if prediction == 1 else "✓ NOT CYBERBULLYING"
            confidence = probability[1] if prediction == 1 else probability[0]

            print(f'\n{i}. "{text}"')
            print(f"   → {result} (confidence: {confidence:.2%})")

    def generate_evaluation_report(self):
        """
        Generate comprehensive evaluation metrics for report
        """
        results = {
            "dataset_size": len(self.df),
            "processed_size": len(self.df_processed),
            "vocabulary_size": len(self.vectorizer.vocabulary_),
            "test_accuracy": accuracy_score(
                self.y_test, self.model.predict(self.X_test_vec)
            ),
        }

        return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================


def main():
    import sys

    # Pass --retrain on the command line to force a fresh training run
    # even if a saved model already exists, e.g.:
    #   python cyberbullying_analysis.py --retrain
    force_retrain = "--retrain" in sys.argv

    print("\n" + "=" * 70)
    print("CYBERBULLYING DETECTION SYSTEM - SafeNet Analytics")
    print("Responsible AI for Digital Safety")
    print("=" * 70)

    # Initialize detector
    # Using the Twitter/X cyberbullying dataset (6 categories: religion,
    # age, gender, ethnicity, not_cyberbullying, other_cyberbullying).
    # standardize_dataset() auto-detects the schema, so this would also work
    # unchanged if you ever pointed it back at the Formspring dataset.
    detector = CyberbullyingDetector("cyberbullying_tweets.csv")

    # Step 1: Explore data
    detector.explore_data()

    # Step 2: Prepare data
    detector.prepare_data()

    # Step 3: Create binary classification
    detector.create_binary_classifier()

    # Step 4: Train model (loads a saved model instead of retraining,
    # unless --retrain is passed or no saved model exists yet)
    detector.train_model(force_retrain=force_retrain)

    # Step 5: Evaluate model
    cm, y_pred, y_pred_proba = detector.evaluate_model()

    # Step 6: Analyze ambiguous cases
    detector.analyze_ambiguous_cases()

    # Step 7: Test on examples
    detector.test_on_examples()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nKey Recommendations:")
    print("1. Use this system as a FLAGGING tool, not automated decision-making")
    print("2. Always involve human moderators for final decisions")
    print("3. Regularly audit for bias and update with diverse training data")
    print("4. Provide transparency to users about automated detection")
    print("5. Allow users to appeal automated flags")


if __name__ == "__main__":
    main()
