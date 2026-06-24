import streamlit as st
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

from utils.data_loader import load_data
from utils.charts import bar_chart
from models.hashtag_model import analyze

df = load_data()

st.title("#️⃣ Hashtag Analysis")

if "hashtags" not in df.columns:
    st.error("No 'hashtags' column in dataset")
    st.stop()

tags = df["hashtags"].dropna()
top_tags = analyze(tags)
tag_df = pd.DataFrame(top_tags, columns=["Hashtag", "Count"])

st.metric("Unique Hashtag Mentions", tag_df["Count"].sum())

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("🏆 Top 10 Hashtags")
    st.dataframe(tag_df, use_container_width=True, height=360)

with col2:
    st.subheader("Frequency Chart")
    fig = bar_chart(tag_df, x="Count", y="Hashtag")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=360)
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("☁️ Hashtag Word Cloud")

all_text = " ".join(
    t.replace("#", "").lower()
    for row in tags
    for t in str(row).split()
)

if all_text.strip():
    wc = WordCloud(
        width=900, height=450,
        background_color="#0e1117",
        colormap="plasma",
        max_words=60,
        contour_width=1,
        contour_color="#ff4b4b"
    ).generate(all_text)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

if "emotion" in df.columns and "hashtags" in df.columns:
    st.divider()
    st.subheader("Hashtags by Emotion")

    master = pd.DataFrame()
    for emotion in df["emotion"].dropna().unique():
        subset = df[df["emotion"] == emotion]["hashtags"].dropna()
        if len(subset) > 0:
            emo_tags = analyze(subset)
            if emo_tags:
                emo_df = pd.DataFrame(emo_tags[:5], columns=["tag", "count"])
                emo_df["emotion"] = emotion
                master = pd.concat([master, emo_df])

    if not master.empty:
        fig = bar_chart(master, x="count", y="tag", color="emotion",
                        title="Top hashtags per emotion")
        st.plotly_chart(fig, use_container_width=True)

st.divider()
st.info("💡 Tip: Use the Emotion Analysis page to explore the relationship between emotions and hashtags in detail.")
