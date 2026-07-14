"""
SafeNet Social - Demo Social Feed with Live Moderation
SafeNet Analytics Project

A minimal social media feed where every post is scored by the trained
cyberbullying detection model at submission time. Demonstrates the model
as an actual moderation feature, not just a standalone classifier.

Design choices (see README / project writeup for the full reasoning):
  - "Soft intervention" flow: a flagged post isn't silently blocked. The
    author sees a warning + the specific words that triggered it, and
    chooses to edit or post anyway. This mirrors real interventions
    platforms like Instagram have tested, and keeps a human in the loop
    on the *posting* side, not just the moderation side.
  - A separate Moderator view shows everything the model flagged, with
    confidence scores and trigger words, so a human reviewer makes the
    final call -- consistent with the "flagging tool, not automated
    decision-making" recommendation from cyberbullying_analysis.py.
  - Posts persist to a local JSON file (data/posts.json) so the feed
    survives a page refresh -- still not a real database, but better
    than session-only state for a live demo.

Run with:
    streamlit run social_feed_app.py
"""

import streamlit as st
import pandas as pd
import os
import json
import joblib
from datetime import datetime

from text_preprocessing import clean_text as preprocess_text, advanced_preprocessing

# ============================================================================
# PATHS & CONFIG
# ============================================================================
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

DATA_DIR = "data"
POSTS_PATH = os.path.join(DATA_DIR, "posts.json")

FLAG_CONFIDENCE_THRESHOLD = 0.5  # model already predicts a class at 0.5;
                                  # kept as a named constant so it's easy to
                                  # tune to be more/less sensitive.

st.set_page_config(page_title="SafeNet Social", page_icon="🛡️", layout="wide")

# ============================================================================
# MODEL LOADING
# ============================================================================
@st.cache_resource(show_spinner="Loading moderation model...")
def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_model()
MODEL_LOADED = model is not None and vectorizer is not None


def classify_post(text):
    """
    Returns (is_flagged: bool, confidence: float, trigger_words: list[str])
    using the actual trained model + vectorizer -- same approach as
    streamlit_dashboard.py's predict_cyberbullying().
    """
    cleaned = preprocess_text(text)
    processed = advanced_preprocessing(cleaned)
    vectorized = vectorizer.transform([processed])

    prediction = int(model.predict(vectorized)[0])
    probability = model.predict_proba(vectorized)[0]
    confidence = probability[1] if prediction == 1 else probability[0]

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    nonzero_indices = vectorized.nonzero()[1]
    contributing = sorted(
        [(feature_names[i], coefficients[i]) for i in nonzero_indices if coefficients[i] > 0],
        key=lambda pair: pair[1],
        reverse=True,
    )
    trigger_words = [word for word, _ in contributing[:6]]

    return bool(prediction == 1), float(confidence), trigger_words


# ============================================================================
# PERSISTENCE (simple JSON file -- not a real database, but survives refresh)
# ============================================================================
def load_posts():
    if not os.path.exists(POSTS_PATH):
        return []
    try:
        with open(POSTS_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_posts(posts):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(POSTS_PATH, "w") as f:
        json.dump(posts, f, indent=2)


if "posts" not in st.session_state:
    st.session_state.posts = load_posts()

if "pending_post" not in st.session_state:
    st.session_state.pending_post = None  # holds a flagged post awaiting author decision


def add_post(username, text, is_flagged, confidence, trigger_words, status):
    post = {
        "id": (max([p["id"] for p in st.session_state.posts], default=0) + 1),
        "username": username,
        "text": text,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "is_flagged": is_flagged,
        "confidence": round(confidence * 100, 1),
        "trigger_words": trigger_words,
        "status": status,  # "public", "under_review", "removed"
    }
    st.session_state.posts.insert(0, post)
    save_posts(st.session_state.posts)


def update_post_status(post_id, new_status):
    for p in st.session_state.posts:
        if p["id"] == post_id:
            p["status"] = new_status
    save_posts(st.session_state.posts)


# ============================================================================
# GUARDS
# ============================================================================
if not MODEL_LOADED:
    st.error(
        "⚠️ No trained model found in `models/`. Run "
        "`python cyberbullying_analysis.py` first, then restart this app."
    )
    st.stop()

# ============================================================================
# STYLES
# ============================================================================
st.markdown("""
<style>
.post-card {
    background: white;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.post-flagged {
    border-left: 4px solid #ff6b6b;
}
.post-username {
    font-weight: 700;
    color: #333;
}
.post-timestamp {
    color: #999;
    font-size: 0.8em;
}
.post-text {
    margin-top: 6px;
    font-size: 1.05em;
}
.flag-badge {
    background: #ffe3e3;
    color: #c0392b;
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 0.78em;
    font-weight: 600;
}
.removed-badge {
    background: #eee;
    color: #888;
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 0.78em;
}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.title("🛡️ SafeNet Social")
    st.caption("A demo feed moderated by your trained model")

    page = st.radio("View", ["📱 Feed", "🛠️ Moderator Dashboard"])

    st.markdown("---")
    username = st.text_input("Posting as", value=st.session_state.get("username", "guest_user"))
    st.session_state.username = username

    st.markdown("---")
    total = len(st.session_state.posts)
    flagged = sum(1 for p in st.session_state.posts if p["is_flagged"])
    st.metric("Total Posts", total)
    st.metric("Flagged Posts", flagged)

    st.markdown("---")
    if st.button("🗑️ Clear all posts (reset demo)"):
        st.session_state.posts = []
        save_posts([])
        st.session_state.pending_post = None
        st.rerun()

# ============================================================================
# PAGE: FEED
# ============================================================================
if page == "📱 Feed":
    st.header("📱 Feed")

    # --- Compose box ---
    with st.container(border=True):
        st.subheader("Write a post")
        draft = st.text_area("What's happening?", key="draft_text", height=80,
                              placeholder="Share something with the community...")
        submit = st.button("Post", type="primary")

    if submit and draft.strip():
        is_flagged, confidence, trigger_words = classify_post(draft)

        if is_flagged:
            # Don't post immediately -- hold it and ask the author to confirm,
            # per the "soft intervention" design described at the top of this file.
            st.session_state.pending_post = {
                "text": draft,
                "confidence": confidence,
                "trigger_words": trigger_words,
            }
        else:
            add_post(username, draft, is_flagged=False, confidence=confidence,
                      trigger_words=[], status="public")
            st.success("Posted!")
            st.rerun()

    # --- Pending post confirmation (soft intervention) ---
    if st.session_state.pending_post:
        pending = st.session_state.pending_post
        st.warning(
            f"⚠️ This post looks like it may contain harmful content "
            f"(confidence: {pending['confidence']*100:.1f}%)."
        )
        if pending["trigger_words"]:
            st.caption("Flagged because of: " + ", ".join(f"`{w}`" for w in pending["trigger_words"]))
        st.write(f"> {pending['text']}")

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("✏️ Edit my post"):
                st.session_state.pending_post = None
                st.rerun()
        with col2:
            if st.button("🚫 Discard"):
                st.session_state.pending_post = None
                st.rerun()
        with col3:
            if st.button("➡️ Post anyway (sent for review)"):
                add_post(username, pending["text"], is_flagged=True,
                          confidence=pending["confidence"],
                          trigger_words=pending["trigger_words"],
                          status="under_review")
                st.session_state.pending_post = None
                st.rerun()

    st.markdown("---")

    # --- Feed display ---
    visible_posts = [p for p in st.session_state.posts if p["status"] != "removed"]

    if not visible_posts:
        st.info("No posts yet. Be the first to write something!")

    for post in visible_posts:
        card_class = "post-card post-flagged" if post["is_flagged"] else "post-card"
        badge = ""
        if post["status"] == "under_review":
            badge = '<span class="flag-badge">⚠️ Under review</span>'

        st.markdown(f"""
        <div class="{card_class}">
            <span class="post-username">@{post['username']}</span>
            <span class="post-timestamp"> · {post['timestamp']}</span>
            &nbsp;{badge}
            <div class="post-text">{post['text']}</div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# PAGE: MODERATOR DASHBOARD
# ============================================================================
else:
    st.header("🛠️ Moderator Dashboard")
    st.caption(
        "Every flagged post lands here for human review instead of being "
        "silently removed -- keeping a human in the loop on final decisions."
    )

    flagged_posts = [p for p in st.session_state.posts if p["is_flagged"]]

    if not flagged_posts:
        st.info("No flagged posts right now.")
    else:
        for post in flagged_posts:
            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**@{post['username']}** · {post['timestamp']}")
                    st.write(post["text"])
                    if post["trigger_words"]:
                        st.caption("Trigger words: " + ", ".join(f"`{w}`" for w in post["trigger_words"]))
                    st.progress(post["confidence"] / 100, text=f"Model confidence: {post['confidence']}%")

                    if post["status"] == "under_review":
                        st.markdown('<span class="flag-badge">⚠️ Pending review</span>', unsafe_allow_html=True)
                    elif post["status"] == "removed":
                        st.markdown('<span class="removed-badge">🚫 Removed</span>', unsafe_allow_html=True)
                    elif post["status"] == "public":
                        st.markdown("✅ Approved / visible in feed")

                with col2:
                    if post["status"] != "public":
                        if st.button("✅ Approve", key=f"approve_{post['id']}"):
                            update_post_status(post["id"], "public")
                            st.rerun()
                    if post["status"] != "removed":
                        if st.button("🚫 Remove", key=f"remove_{post['id']}"):
                            update_post_status(post["id"], "removed")
                            st.rerun()

    st.markdown("---")
    st.subheader("📊 Per-user flag rate")
    if st.session_state.posts:
        df = pd.DataFrame(st.session_state.posts)
        summary = (
            df.groupby("username")
            .agg(total_posts=("id", "count"), flagged_posts=("is_flagged", "sum"))
            .reset_index()
        )
        summary["flag_rate_%"] = (summary["flagged_posts"] / summary["total_posts"] * 100).round(1)
        st.dataframe(summary, use_container_width=True, hide_index=True)
    else:
        st.caption("No data yet.")
