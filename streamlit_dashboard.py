"""
CYBERBULLYING DETECTION DASHBOARD
SafeNet Analytics - Interactive Streamlit Application

Run this with: streamlit run streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import json
import joblib

from text_preprocessing import clean_text as preprocess_text, advanced_preprocessing

# Paths to artifacts saved by cyberbullying_analysis.py
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# Page configuration
st.set_page_config(
    page_title="Cyberbullying Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
    }
    .alert-high {
        background: #fff5f5;
        border-left: 4px solid #e53e3e;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .alert-medium {
        background: #fffaf0;
        border-left: 4px solid #ed8936;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .alert-low {
        background: #fffff0;
        border-left: 4px solid #ecc94b;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .safe-content {
        background: #f0fff4;
        border-left: 4px solid #48bb78;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    """
    Load the trained Logistic Regression model + TF-IDF vectorizer that
    cyberbullying_analysis.py saved to disk. Cached with st.cache_resource
    so the model is loaded from disk only once per app session, not on
    every rerun/interaction.
    """
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_model()
MODEL_LOADED = model is not None and vectorizer is not None


@st.cache_data(show_spinner=False)
def load_metrics():
    """
    Load the real evaluation metrics + dataset stats that
    cyberbullying_analysis.py saved after training. Everything shown in
    this dashboard's stat cards, confusion matrix, and indicator-word
    charts comes from here -- so it always matches whatever dataset was
    actually trained on.
    """
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


metrics = load_metrics()
METRICS_LOADED = metrics is not None


def predict_cyberbullying(text):
    """
    Real prediction using the trained Logistic Regression + TF-IDF model.

    Also surfaces which words in the input actually drove the prediction,
    based on the model's learned coefficients for those specific words
    (not a hardcoded keyword list) -- this keeps the "flagged terms"
    display honest about what the model is actually doing.
    """
    cleaned = preprocess_text(text)
    processed = advanced_preprocessing(cleaned)

    vectorized = vectorizer.transform([processed])
    prediction = int(model.predict(vectorized)[0])
    probability = model.predict_proba(vectorized)[0]
    confidence = probability[1] if prediction == 1 else probability[0]

    # Identify which n-grams from THIS input are present in the model's
    # vocabulary and pushed the prediction toward "cyberbullying" (i.e.
    # have a positive coefficient). Sorted by strength of contribution.
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    nonzero_indices = vectorized.nonzero()[1]

    contributing = [
        (feature_names[i], coefficients[i])
        for i in nonzero_indices
        if coefficients[i] > 0
    ]
    contributing.sort(key=lambda pair: pair[1], reverse=True)
    triggered_words = [word for word, _ in contributing[:10]]

    return prediction, confidence, triggered_words

# Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Cyberbullying Detection Dashboard</h1>
    <p>SafeNet Analytics - AI-Powered Content Moderation System</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error(
        "⚠️ No trained model found at `models/logistic_regression_model.pkl`. "
        "Run `python cyberbullying_analysis.py` first to train and save the model, "
        "then restart this dashboard."
    )
    st.stop()

if not METRICS_LOADED:
    st.error(
        "⚠️ No metrics file found at `models/metrics.json`. "
        "Run `python cyberbullying_analysis.py` (with the metrics-export "
        "step) to generate it, then restart this dashboard."
    )
    st.stop()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/100/000000/security-shield-green.png", width=100)
    st.title("Navigation")
    
    page = st.radio(
        "Select Page:",
        ["🏠 Live Detection", "📊 Analytics Dashboard", "⚙️ System Info", "📚 About"]
    )
    
    st.markdown("---")
    st.markdown("### Quick Stats")
    st.metric("Model Accuracy", f"{metrics['performance']['accuracy']:.1f}%")
    st.metric("Precision", f"{metrics['performance']['precision']:.1f}%")
    st.metric("Analyses Today", len(st.session_state.analysis_history))

# ==============================================================================
# PAGE 1: LIVE DETECTION
# ==============================================================================
if page == "🏠 Live Detection":
    st.header("🔍 Real-Time Cyberbullying Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Enter Text to Analyze")
        
        # Text input options
        input_method = st.radio("Input method:", ["Type text", "Try examples"])
        
        if input_method == "Type text":
            user_text = st.text_area(
                "Enter the text you want to analyze:",
                height=150,
                placeholder="Type or paste the text here..."
            )
        else:
            example_texts = {
                "Severe Cyberbullying": "you are dumb nigga.",
                "Moderate Harassment": "lol you're such a loser haha everyone thinks you're dumb",
                "Borderline": "I disagree with you, that's a terrible idea",
                "Safe Content": "Great job on the presentation today! Well done!",
                "Neutral Comment": "I think we should consider other options for this project"
            }
            
            selected_example = st.selectbox("Choose an example:", list(example_texts.keys()))
            user_text = example_texts[selected_example]
            st.text_area("Selected text:", user_text, height=100)
        
        analyze_button = st.button("🔍 Analyze Text", type="primary", use_container_width=True)
        
        if analyze_button and user_text:
            with st.spinner("Analyzing content..."):
                # Preprocess
                cleaned_text = preprocess_text(user_text)
                
                # Predict
                prediction, confidence, triggered_words = predict_cyberbullying(user_text)
                
                # Store in history
                st.session_state.analysis_history.append({
                    'timestamp': datetime.now(),
                    'text': user_text[:100],
                    'prediction': prediction,
                    'confidence': confidence
                })
                
                # Display results
                st.markdown("---")
                st.subheader("📋 Analysis Results")
                
                if prediction == 1:
                    if confidence >= 0.8:
                        st.markdown(f"""
                        <div class="alert-high">
                            <h3>⚠️ HIGH RISK - Likely Cyberbullying</h3>
                            <p><strong>Confidence: {confidence*100:.1f}%</strong></p>
                        </div>
                        """, unsafe_allow_html=True)
                        risk_color = "red"
                    elif confidence >= 0.6:
                        st.markdown(f"""
                        <div class="alert-medium">
                            <h3>⚠️ MODERATE RISK - Possible Cyberbullying</h3>
                            <p><strong>Confidence: {confidence*100:.1f}%</strong></p>
                        </div>
                        """, unsafe_allow_html=True)
                        risk_color = "orange"
                    else:
                        st.markdown(f"""
                        <div class="alert-low">
                            <h3>⚠️ LOW RISK - Review Recommended</h3>
                            <p><strong>Confidence: {confidence*100:.1f}%</strong></p>
                        </div>
                        """, unsafe_allow_html=True)
                        risk_color = "yellow"
                else:
                    st.markdown(f"""
                    <div class="safe-content">
                        <h3>✅ SAFE CONTENT - Not Cyberbullying</h3>
                        <p><strong>Confidence: {(1-confidence)*100:.1f}%</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                    risk_color = "green"
                
                # Confidence meter
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = confidence * 100 if prediction == 1 else (1-confidence) * 100,
                    title = {'text': "Confidence Level"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': risk_color},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 75], 'color': "lightyellow"},
                            {'range': [75, 100], 'color': "lightcoral"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 80
                        }
                    }
                ))
                fig.update_layout(height=250)
                st.plotly_chart(fig, use_container_width=True)
                
                # Triggered words
                if triggered_words:
                    st.markdown("### 🎯 Flagged Terms")
                    st.warning(f"Detected words: **{', '.join(triggered_words)}**")
                
                # Recommendation
                st.markdown("### 💡 Recommendation")
                if prediction == 1 and confidence >= 0.8:
                    st.error("**Action Required:** This content should be reviewed by a human moderator immediately. Consider removing content and warning the user.")
                elif prediction == 1 and confidence >= 0.6:
                    st.warning("**Manual Review:** This content requires human judgment. Consider the full context before taking action.")
                elif prediction == 1:
                    st.info("**Monitor:** Content is borderline. Keep an eye on this user's future posts.")
                else:
                    st.success("**No Action Needed:** Content appears safe. No moderation required.")
    
    with col2:
        st.subheader("📊 Analysis Metrics")
        
        # System performance metrics
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Value': [
                metrics['performance']['accuracy'],
                metrics['performance']['precision'],
                metrics['performance']['recall'],
                metrics['performance']['f1_score'],
            ]
        }
        metrics_df = pd.DataFrame(metrics_data)
        
        fig = px.bar(
            metrics_df, 
            x='Metric', 
            y='Value',
            color='Value',
            color_continuous_scale='RdYlGn',
            text='Value'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            showlegend=False,
            height=300,
            yaxis_range=[0, 100]
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Recent analysis history
        st.subheader("📜 Recent Analyses")
        if st.session_state.analysis_history:
            recent = st.session_state.analysis_history[-5:][::-1]
            for i, item in enumerate(recent, 1):
                status = "🔴" if item['prediction'] == 1 else "🟢"
                st.markdown(f"""
                **{status} {item['timestamp'].strftime('%H:%M:%S')}**  
                *{item['text'][:50]}...*  
                Confidence: {item['confidence']*100:.1f}%
                """)
                st.markdown("---")
        else:
            st.info("No analyses yet. Try analyzing some text!")

# ==============================================================================
# PAGE 2: ANALYTICS DASHBOARD
# ==============================================================================
elif page == "📊 Analytics Dashboard":
    st.header("📊 System Analytics & Performance")
    
    # Performance metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color: #667eea;">{metrics['performance']['accuracy']:.1f}%</h2>
            <p>Overall Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color: #764ba2;">{metrics['performance']['precision']:.1f}%</h2>
            <p>Precision</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color: #f093fb;">{metrics['performance']['recall']:.1f}%</h2>
            <p>Recall</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color: #4facfe;">{metrics['performance']['f1_score']:.1f}%</h2>
            <p>F1-Score</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Confusion Matrix
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔲 Confusion Matrix")
        
        cm = metrics['confusion_matrix']
        cm_data = pd.DataFrame({
            'Not CB (Predicted)': [cm['true_negative'], cm['false_negative']],
            'CB (Predicted)': [cm['false_positive'], cm['true_positive']]
        }, index=['Not CB (Actual)', 'CB (Actual)'])
        
        fig = px.imshow(
            cm_data,
            text_auto=True,
            color_continuous_scale='RdYlGn_r',
            labels=dict(x="Predicted", y="Actual", color="Count")
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        st.caption(f"**False Positives:** {cm['false_positive']:,} | **False Negatives:** {cm['false_negative']:,}")
    
    with col2:
        st.subheader("🥧 Dataset Distribution")
        
        class_dist = metrics['dataset']['class_distribution']
        class_data = pd.DataFrame({
            'Category': [c.replace('_', ' ').title() for c in class_dist.keys()],
            'Count': list(class_dist.values())
        })
        
        fig = px.pie(
            class_data,
            values='Count',
            names='Category',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Top indicators
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Top Cyberbullying Indicators")
        
        bullying_words = pd.DataFrame(metrics['top_cyberbullying_indicators'])
        bullying_words.columns = ['Word', 'Weight']
        
        fig = px.bar(
            bullying_words,
            y='Word',
            x='Weight',
            orientation='h',
            color='Weight',
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📉 Top Safe Content Indicators")
        
        safe_words = pd.DataFrame(metrics['top_safe_indicators'])
        safe_words.columns = ['Word', 'Weight']
        safe_words['Weight'] = safe_words['Weight'].abs()
        
        fig = px.bar(
            safe_words,
            y='Word',
            x='Weight',
            orientation='h',
            color='Weight',
            color_continuous_scale='Greens'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PAGE 3: SYSTEM INFO
# ==============================================================================
elif page == "⚙️ System Info":
    st.header("⚙️ System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🤖 Model Details")
        text_unit = metrics['dataset']['text_unit']
        st.markdown(f"""
        **Algorithm:** Logistic Regression (from-scratch NumPy implementation)  
        **Feature Extraction:** TF-IDF  
        **Vocabulary Size:** {metrics['model']['vocabulary_size']:,} features  
        **Training Samples:** {metrics['dataset']['train_samples']:,} {text_unit}  
        **Test Samples:** {metrics['dataset']['test_samples']:,} {text_unit}  
        **Inference Time:** <100ms per text
        """)
        
        st.markdown("---")
        
        st.subheader("📊 Dataset Information")
        cb_pct = metrics['dataset']['cyberbullying_percentage']
        balance_note = "highly imbalanced" if cb_pct < 25 or cb_pct > 75 else "moderately imbalanced"
        st.markdown(f"""
        **Total Samples:** {metrics['dataset']['total_samples']:,} {text_unit}  
        **Source:** {metrics['dataset']['name']}  
        **Format:** {metrics['dataset']['description']}  
        **Language:** English  
        **Class Balance:** {cb_pct:.1f}% labeled cyberbullying ({balance_note})  
        **Processing:** Cleaned, anonymized, HTML-decoded where applicable
        """)
    
    with col2:
        st.subheader("🎯 Performance Targets")
        
        cb_pct = metrics['dataset']['cyberbullying_percentage']
        is_skewed = cb_pct < 25 or cb_pct > 75
        # Lenient targets when one class is rare (harder to get high
        # precision/recall on the minority class); standard targets otherwise.
        target_values = [75, 40, 60, 45] if is_skewed else [75, 85, 75, 80]

        targets = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Target': target_values,
            'Achieved': [
                metrics['performance']['accuracy'],
                metrics['performance']['precision'],
                metrics['performance']['recall'],
                metrics['performance']['f1_score'],
            ]
        })
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Target',
            x=targets['Metric'],
            y=targets['Target'],
            marker_color='lightgray'
        ))
        fig.add_trace(go.Bar(
            name='Achieved',
            x=targets['Metric'],
            y=targets['Achieved'],
            marker_color='#667eea'
        ))
        fig.update_layout(height=300, barmode='group')
        st.plotly_chart(fig, use_container_width=True)
        
        if is_skewed:
            st.info(
                "ℹ️ Targets here are set lower for Precision/Recall/F1 than a "
                "typical balanced dataset because only "
                f"{cb_pct:.1f}% of this "
                "dataset is labeled cyberbullying -- catching the minority class "
                "reliably is inherently harder under this much class imbalance."
            )
        else:
            all_met = all(targets['Achieved'] >= targets['Target'])
            if all_met:
                st.success("✅ All performance targets met or exceeded!")
            else:
                st.info("ℹ️ See which metrics fell short of target above.")
        
        st.markdown("---")
        
        st.subheader("⚠️ Known Limitations")
        imbalance_note = (
            f"- Class imbalance (~{cb_pct:.1f}% positive) makes precision on the\n"
            "          bullying class harder to achieve than accuracy alone suggests\n"
            if is_skewed else
            "- Some category overlap (e.g. tweets can plausibly fit more than one\n"
            "          bullying category) adds label noise\n"
        )
        st.warning(f"""
        - Struggles with sarcasm and irony
        {imbalance_note}        - May miss subtle or coded harassment
        - Limited to English text only
        - Cannot process images or videos
        - Context-dependent cases need human review
        """)
    
    st.markdown("---")
    
    st.subheader("🔧 Model Configuration")
    
    config_col1, config_col2 = st.columns(2)
    
    with config_col1:
        st.code("""
# Logistic Regression Settings
# (from-scratch NumPy implementation, no sklearn)
learning_rate = 0.1
n_iterations = 1000
class_weight = 'balanced'
        """, language='python')
    
    with config_col2:
        st.code("""
# TF-IDF Vectorizer Settings
max_features = 5000
ngram_range = (1, 2)
min_df = 5
max_df = 0.8
analyzer = 'word'
        """, language='python')

# ==============================================================================
# PAGE 4: ABOUT
# ==============================================================================
else:  # About page
    st.header("📚 About This System")
    
    st.markdown("""
    ## 🛡️ Cyberbullying Detection System
    
    ### Overview
    This system uses **Artificial Intelligence** and **Natural Language Processing** to detect 
    potentially harmful content in social media posts. It was developed as part of the 
    **SafeNet Analytics** project to promote digital safety and responsible online behavior.
    
    ### How It Works
    1. **Text Input:** User submits text for analysis
    2. **Preprocessing:** Text is cleaned and standardized
    3. **Feature Extraction:** TF-IDF converts text to numerical features
    4. **Classification:** Logistic Regression model predicts cyberbullying
    5. **Results:** System provides prediction with confidence score
    
    ### Key Features
    - ✅ Real-time text analysis
    - ✅ Confidence scoring
    - ✅ Interpretable results (shows which words triggered the flag)
    - ✅ Human-in-the-loop design
    - ✅ Transparent decision-making
    
    ### Ethical Considerations
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.error("""
        **⚠️ Potential Harms:**
        - False positives silence legitimate speech
        - False negatives allow harm to continue
        - Bias against certain language patterns
        - Over-reliance on automation
        """)
    
    with col2:
        st.success("""
        **✅ Mitigation Strategies:**
        - Use as flagging tool, not enforcement
        - Require human review for decisions
        - Regular bias audits
        - Transparent explanations
        - User appeals process
        """)
    
    st.markdown("---")
    
    st.subheader("🎓 Academic Context")
    st.info(f"""
    This system was developed as part of an academic project exploring the intersection of:
    - **Data Science** - Machine learning and NLP techniques
    - **Human-Computer Interaction** - User-centered interface design
    - **Ethics** - Responsible AI deployment and bias mitigation
    
    **Institution:** SafeNet Analytics Research Project  
    **Model:** Logistic Regression with TF-IDF (from-scratch implementation)  
    **Dataset:** {metrics['dataset']['name']} ({metrics['dataset']['total_samples']:,} labeled {metrics['dataset']['text_unit']})
    """)
    
    st.markdown("---")
    
    st.subheader("📖 References & Resources")
    st.markdown("""
    - **Scikit-learn Documentation:** [scikit-learn.org](https://scikit-learn.org)
    - **Streamlit Documentation:** [streamlit.io](https://streamlit.io)
    - **Research Papers:** Van Hee et al. (2018), Davidson et al. (2017)
    - **Ethical AI Guidelines:** Partnership on AI, ACM Code of Ethics
    """)
    
    st.markdown("---")
    
    st.subheader("💬 Feedback & Contact")
    st.markdown("""
    This is an educational prototype. For questions or feedback about this system:
    - Report issues through your institution
    - Refer to the project documentation
    - Consult with the SafeNet Analytics team
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 2rem;'>
    <p><strong>SafeNet Analytics Cyberbullying Detection System v1.0</strong></p>
    <p>Built with Streamlit | Powered by Machine Learning | Designed for Human Oversight</p>
    <p><em>This is an educational prototype. Always use human judgment for final decisions.</em></p>
</div>
""", unsafe_allow_html=True)
