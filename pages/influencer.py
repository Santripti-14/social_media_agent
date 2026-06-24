import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_data
from models.influence_model import rank

df = load_data()

st.title("⭐ Influencer Ranking")
st.markdown("Ranked by weighted score — **60% Likes + 40% Comments**")

req_cols = ["likes", "comments"]
if not all(c in df.columns for c in req_cols):
    st.error(f"Required columns missing: {req_cols}")
    st.stop()

top_n = st.slider("Show top N influencers", 5, min(50, len(df)), 20)

ranked = rank(df.copy())

col1, col2, col3 = st.columns(3)
col1.metric("Total Profiles", len(ranked))
col2.metric("Max Score", f"{ranked['score'].max():.0f}")
col3.metric("Avg Score", f"{ranked['score'].mean():.0f}")

st.divider()

display = ranked.head(top_n)[["score", "likes", "comments"]].copy()
if "caption" in ranked.columns:
    display.insert(0, "Caption", ranked.head(top_n)["caption"].str[:50].values)
if "impressions" in ranked.columns:
    display["impressions"] = ranked.head(top_n)["impressions"].values

display.index = range(1, top_n + 1)
display.index.name = "Rank"

st.subheader(f"🏆 Top {top_n} Influencers")
st.dataframe(display, use_container_width=True)

st.divider()
col4, col5 = st.columns(2)

with col4:
    st.subheader("Score Distribution")
    fig = px.bar(ranked.head(top_n), x=ranked.head(top_n).index, y="score",
                 title=f"Top {top_n} scores", template="plotly_dark",
                 color="score", color_continuous_scale="Viridis")
    fig.update_layout(xaxis_title="Profile", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with col5:
    st.subheader("Likes vs Comments")
    fig = px.scatter(ranked.head(top_n), x="likes", y="comments",
                     size="score", color="score",
                     title="Engagement comparison",
                     template="plotly_dark", color_continuous_scale="Viridis",
                     hover_data={"score": True})
    st.plotly_chart(fig, use_container_width=True)
