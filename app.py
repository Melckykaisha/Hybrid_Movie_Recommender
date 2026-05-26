"""
🎬 Hybrid Movie Recommender — Streamlit UI
Run: streamlit run app.py
Requires: artefacts/ folder from the Colab notebook
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch · Hybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Font */
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700&family=Inter:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
    }

    /* Hide Streamlit default chrome */
    #MainMenu, footer, header { visibility: hidden; }

    /* Main background */
    .stApp { background-color: #0d0f14; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #131620;
        border-right: 1px solid #1e2130;
    }

    /* Cards */
    .movie-card {
        background: #131620;
        border: 1px solid #1e2130;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s;
    }
    .movie-card:hover { border-color: #e05c2a; }

    .rank-badge {
        background: #e05c2a;
        color: #fff;
        font-family: 'Syne', sans-serif;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
        margin-right: 8px;
    }

    .genre-pill {
        background: #1e2130;
        color: #8b95b0;
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 20px;
        margin-right: 4px;
        display: inline-block;
    }

    .score-bar-label {
        font-size: 12px;
        color: #8b95b0;
    }

    /* Metric cards */
    .metric-box {
        background: #131620;
        border: 1px solid #1e2130;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-box .num {
        font-family: 'Syne', sans-serif;
        font-size: 28px;
        font-weight: 700;
        color: #e05c2a;
    }
    .metric-box .lbl {
        font-size: 12px;
        color: #8b95b0;
        margin-top: 2px;
    }

    /* Header strip */
    .page-header {
        padding: 2rem 0 1.5rem;
        border-bottom: 1px solid #1e2130;
        margin-bottom: 2rem;
    }
    .page-header h1 {
        font-size: 2.2rem;
        color: #f0f2f8;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .page-header p {
        color: #8b95b0;
        margin: 4px 0 0;
        font-size: 14px;
    }

    /* Selectbox & slider labels */
    .stSelectbox label, .stSlider label { color: #8b95b0 !important; font-size: 13px; }

    /* Streamlit selectbox */
    .stSelectbox > div > div {
        background: #1a1d2a !important;
        border: 1px solid #1e2130 !important;
        color: #f0f2f8 !important;
    }

    /* Section headers */
    .section-title {
        font-family: 'Syne', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: #f0f2f8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 1.5rem 0 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD ARTEFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    with open("artefacts/svd_model.pkl", "rb") as f:
        svd = pickle.load(f)
    cosine_sim = np.load("artefacts/cosine_sim.npy")
    movies     = pd.read_csv("artefacts/movies.csv")
    ratings    = pd.read_csv("artefacts/ratings.csv")
    return svd, cosine_sim, movies, ratings

try:
    svd, cosine_sim, movies, ratings = load_artefacts()
    movie_idx = pd.Series(movies.index, index=movies["title"]).drop_duplicates()
    LOADED = True
except FileNotFoundError:
    LOADED = False


# ─────────────────────────────────────────────
# HYBRID RECOMMENDER (mirrors notebook)
# ─────────────────────────────────────────────
from sklearn.preprocessing import MinMaxScaler

def hybrid_recommend(user_id, title, top_n=10, alpha=0.4):
    idx = movie_idx[title]
    cb_scores = pd.DataFrame({
        "movie_id": movies["movie_id"].values,
        "cb_score": cosine_sim[idx],
    })
    cb_scores = cb_scores[cb_scores["movie_id"] != movies.iloc[idx]["movie_id"]]

    rated_movies  = set(ratings[ratings["user_id"] == user_id]["movie_id"])
    candidate_ids = set(movies["movie_id"]) - rated_movies

    cf_raw    = [(mid, svd.predict(user_id, mid).est) for mid in candidate_ids]
    cf_scores = pd.DataFrame(cf_raw, columns=["movie_id", "cf_score"])

    merged = cb_scores.merge(cf_scores, on="movie_id", how="inner")
    scaler = MinMaxScaler()
    merged[["cb_norm", "cf_norm"]] = scaler.fit_transform(
        merged[["cb_score", "cf_score"]]
    )
    merged["hybrid_score"] = alpha * merged["cb_norm"] + (1 - alpha) * merged["cf_norm"]
    merged = merged.merge(movies[["movie_id", "title", "genre_str"]], on="movie_id")
    return (
        merged.sort_values("hybrid_score", ascending=False)
        .head(top_n)
        [["movie_id", "title", "genre_str", "cb_norm", "cf_norm", "hybrid_score"]]
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎬 CineMatch")
    st.markdown("---")

    if not LOADED:
        st.error("⚠️ Artefacts not found.\nRun the Colab notebook first and place the `artefacts/` folder next to `app.py`.")
        st.stop()

    st.markdown("#### 👤 User")
    all_users = sorted(ratings["user_id"].unique().tolist())
    user_id   = st.selectbox("Select User ID", all_users, index=0)

    # Show user stats
    user_ratings = ratings[ratings["user_id"] == user_id]
    st.markdown(f"""
    <div class='metric-box' style='margin:0.75rem 0'>
        <div class='num'>{len(user_ratings)}</div>
        <div class='lbl'>movies rated</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🎥 Seed Movie")
    movie_titles = sorted(movies["title"].dropna().unique().tolist())
    seed_title   = st.selectbox("Pick a movie you like", movie_titles, index=0)

    st.markdown("#### ⚙️ Settings")
    top_n = st.slider("Recommendations", min_value=5, max_value=20, value=10, step=1)
    alpha = st.slider(
        "Content ↔ Collaborative",
        min_value=0.0, max_value=1.0, value=0.4, step=0.05,
        help="0 = pure Collaborative Filtering · 1 = pure Content-Based"
    )
    st.caption(f"α = {alpha:.2f}  |  CB weight: {alpha:.0%}  |  CF weight: {1-alpha:.0%}")

    st.markdown("---")
    run_btn = st.button("🔍  Get Recommendations", use_container_width=True)


# ─────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────
st.markdown("""
<div class='page-header'>
    <h1>CineMatch</h1>
    <p>Hybrid Movie Recommender · MovieLens 100K · Content-Based + Collaborative Filtering</p>
</div>
""", unsafe_allow_html=True)

# ── Dataset overview metrics ──────────────────
col1, col2, col3, col4 = st.columns(4)
for col, num, label in zip(
    [col1, col2, col3, col4],
    [f"{len(ratings):,}", f"{len(movies):,}", f"{ratings['user_id'].nunique():,}", f"{ratings['rating'].mean():.2f}"],
    ["total ratings", "movies", "users", "avg rating"],
):
    col.markdown(f"""
    <div class='metric-box'>
        <div class='num'>{num}</div>
        <div class='lbl'>{label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='margin-top:2rem'></div>", unsafe_allow_html=True)


# ── Results ───────────────────────────────────
if run_btn:
    with st.spinner("Computing hybrid recommendations..."):
        try:
            recs = hybrid_recommend(user_id, seed_title, top_n=top_n, alpha=alpha)
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    # Seed movie info
    seed_genres = movies[movies["title"] == seed_title]["genre_str"].values[0]
    st.markdown(f"""
    <div class='movie-card' style='border-color:#e05c2a; margin-bottom:1.5rem'>
        <div style='font-size:11px; color:#e05c2a; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px'>Seed Movie</div>
        <div style='font-size:1.1rem; font-weight:600; color:#f0f2f8'>{seed_title}</div>
        <div style='margin-top:6px'>
            {''.join(f"<span class='genre-pill'>{g}</span>" for g in seed_genres.split())}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Two-column layout: cards + chart
    left, right = st.columns([1.6, 1], gap="large")

    with left:
        st.markdown("<div class='section-title'>Top Recommendations</div>", unsafe_allow_html=True)
        for i, row in recs.iterrows():
            genres_html = "".join(
                f"<span class='genre-pill'>{g}</span>" for g in row["genre_str"].split()
            )
            hybrid_pct  = int(row["hybrid_score"] * 100)
            cb_pct      = int(row["cb_norm"] * 100)
            cf_pct      = int(row["cf_norm"] * 100)
            st.markdown(f"""
            <div class='movie-card'>
                <div style='display:flex; align-items:center; margin-bottom:6px'>
                    <span class='rank-badge'>#{i+1}</span>
                    <span style='color:#f0f2f8; font-weight:500; font-size:0.95rem'>{row['title']}</span>
                    <span style='margin-left:auto; font-size:12px; color:#e05c2a; font-weight:600'>
                        {hybrid_pct}%
                    </span>
                </div>
                <div style='margin-bottom:8px'>{genres_html}</div>
                <div style='display:grid; grid-template-columns:1fr 1fr; gap:8px'>
                    <div>
                        <div class='score-bar-label'>Content-Based</div>
                        <div style='background:#1e2130; border-radius:4px; height:4px; margin-top:3px'>
                            <div style='background:#378add; width:{cb_pct}%; height:4px; border-radius:4px'></div>
                        </div>
                    </div>
                    <div>
                        <div class='score-bar-label'>Collaborative</div>
                        <div style='background:#1e2130; border-radius:4px; height:4px; margin-top:3px'>
                            <div style='background:#1d9e75; width:{cf_pct}%; height:4px; border-radius:4px'></div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with right:
        st.markdown("<div class='section-title'>Score Breakdown</div>", unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(5, 5.8))
        fig.patch.set_facecolor("#131620")
        ax.set_facecolor("#131620")

        y     = np.arange(len(recs))
        h     = 0.26
        names = [t[:28] + "…" if len(t) > 28 else t for t in recs["title"]]

        ax.barh(y - h, recs["cb_norm"],      h, label="Content-Based", color="#378add", alpha=0.9)
        ax.barh(y,     recs["cf_norm"],      h, label="Collaborative",  color="#1d9e75", alpha=0.9)
        ax.barh(y + h, recs["hybrid_score"], h, label="Hybrid",         color="#e05c2a", alpha=0.95)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.5, color="#8b95b0")
        ax.set_xlim(0, 1.05)
        ax.invert_yaxis()
        ax.tick_params(colors="#8b95b0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#1e2130")
        ax.spines["left"].set_color("#1e2130")
        ax.xaxis.label.set_color("#8b95b0")
        ax.set_xlabel("Normalised Score", color="#8b95b0", fontsize=9)

        patches = [
            mpatches.Patch(color="#378add", label="Content-Based"),
            mpatches.Patch(color="#1d9e75", label="Collaborative"),
            mpatches.Patch(color="#e05c2a", label="Hybrid"),
        ]
        ax.legend(handles=patches, fontsize=8, facecolor="#1a1d2a",
                  edgecolor="#1e2130", labelcolor="#8b95b0",
                  loc="lower right")

        plt.tight_layout()
        st.pyplot(fig)

        # Alpha blend visual
        st.markdown("<div class='section-title' style='margin-top:1rem'>Blend Weight</div>", unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(5, 0.6))
        fig2.patch.set_facecolor("#131620")
        ax2.set_facecolor("#131620")
        ax2.barh([0], [alpha],       color="#378add", height=0.5)
        ax2.barh([0], [1 - alpha],   left=[alpha], color="#1d9e75", height=0.5)
        ax2.set_xlim(0, 1); ax2.set_yticks([]); ax2.set_xticks([])
        for sp in ax2.spines.values(): sp.set_visible(False)
        ax2.text(alpha / 2, 0, f"CB {alpha:.0%}", ha="center", va="center",
                 fontsize=9, color="white", fontweight="bold")
        ax2.text(alpha + (1 - alpha) / 2, 0, f"CF {1-alpha:.0%}", ha="center", va="center",
                 fontsize=9, color="white", fontweight="bold")
        plt.tight_layout(pad=0)
        st.pyplot(fig2)

else:
    # Landing state
    st.markdown("""
    <div style='text-align:center; padding:4rem 2rem; color:#8b95b0'>
        <div style='font-size:3rem; margin-bottom:1rem'>🎬</div>
        <div style='font-size:1.1rem; font-weight:500; color:#f0f2f8; margin-bottom:0.5rem'>
            Pick a user, choose a seed movie, then hit Get Recommendations
        </div>
        <div style='font-size:13px'>
            Hybrid engine · Content-Based (TF-IDF cosine) + Collaborative (SVD matrix factorization)
        </div>
    </div>
    """, unsafe_allow_html=True)
