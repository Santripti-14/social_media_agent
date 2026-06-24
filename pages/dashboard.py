import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_data
from utils.charts import bar_chart, pie_chart

df = load_data()

st.title("📊 Dashboard")
st.markdown("Key metrics and insights from your Instagram data")

METRIC_CONFIG = [
    ("impressions", "Impressions", "Total reach"),
    ("likes", "Likes", "Total engagement"),
    ("saves", "Saves", "Bookmarked"),
    ("comments", "Comments", "Discussions"),
    ("shares", "Shares", "Viral reach"),
    ("follows", "Follows", "New followers"),
]

cols = st.columns(3)
for i, (col_name, label, _) in enumerate(METRIC_CONFIG):
    with cols[i % 3]:
        if col_name in df.columns:
            val = int(df[col_name].sum())
            avg = int(df[col_name].mean())
            st.metric(label, f"{val:,}", f"avg {avg:,}")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📡 Traffic Sources")
    source_cols = ["from home", "from hashtags", "from explore", "from other"]
    available = [c for c in source_cols if c in df.columns]
    if available:
        sources = df[available].sum().reset_index()
        sources.columns = ["source", "count"]
        fig = pie_chart(sources, names_col="source", values_col="count")
        fig.update_layout(title="Where traffic comes from")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Source columns not available")

with col2:
    st.subheader("😊 Emotion Breakdown")
    if "emotion" in df.columns:
        dist = df["emotion"].value_counts().reset_index()
        dist.columns = ["emotion", "count"]
        fig = bar_chart(dist, x="emotion", y="count", title="Posts by emotion")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No emotion data")

st.divider()
col3, col4 = st.columns(2)

with col3:
    st.subheader("📈 Engagement Trends")
    trend_cols = ["likes", "comments", "saves", "shares"]
    available_trend = [c for c in trend_cols if c in df.columns]
    if available_trend:
        fig = px.line(df.reset_index(), x=df.index, y=available_trend,
                      title="Engagement over posts", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("❤️ Top Performing Posts")
    if "likes" in df.columns:
        top = df.nlargest(5, "likes")[["likes", "comments", "saves"]].copy()
        if "caption" in df.columns:
            top.insert(0, "caption", df.loc[top.index, "caption"].str[:40])
        top.index = range(1, 6)
        top.index.name = "Rank"
        st.dataframe(top, use_container_width=True)

st.divider()
st.subheader("🗂️ Raw Data Preview")
st.dataframe(df.head(10), use_container_width=True)
