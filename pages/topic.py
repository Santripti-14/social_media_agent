import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils.data_loader import load_data
from models.topic_model import topics
from utils.preprocessing import clean_text

df = load_data()

st.title("🧠 Topic Modeling")
st.markdown("Latent Dirichlet Allocation (LDA) — discovers themes across your Instagram captions")

possible = ["caption", "description", "text", "content", "post"]
text_col = None
for col in possible:
    if col in df.columns:
        text_col = col
        break

if text_col is None:
    st.error("No text column found")
    st.stop()

texts = df[text_col].dropna().astype(str).apply(clean_text).tolist()

if len(texts) < 5:
    st.warning("Need at least 5 text samples for topic modeling")
    st.stop()

n_topics = st.slider("Number of topics", 2, 8, 4)

if st.button("Run Topic Modeling", type="primary", use_container_width=True):
    with st.spinner(f"Discovering {n_topics} topics with LDA..."):
        vectorizer, lda, feature_names = topics(texts, n_topics=n_topics)

    st.success(f"Discovered {n_topics} topics from {len(texts)} captions")

    topic_data = []
    for topic_idx, topic in enumerate(lda.components_):
        top_idx = topic.argsort()[:-11:-1]
        for rank, i in enumerate(top_idx):
            topic_data.append({
                "topic": f"Topic {topic_idx + 1}",
                "word": feature_names[i],
                "weight": round(topic[i], 4),
                "rank": rank + 1
            })

    topic_df = pd.DataFrame(topic_data)

    pivot = topic_df.pivot_table(
        index="topic", columns="rank", values="word", aggfunc="first"
    )
    pivot.columns = [f"Top {c}" for c in pivot.columns]
    st.dataframe(pivot, use_container_width=True)

    st.divider()
    st.subheader("📊 Topic Word Weights")

    cols = st.columns(min(n_topics, 4))
    for topic_idx in range(n_topics):
        with cols[topic_idx % len(cols)]:
            tdf = topic_df[topic_df["topic"] == f"Topic {topic_idx + 1}"].head(10)
            fig = px.bar(tdf, x="weight", y="word", orientation="h",
                         title=f"Topic {topic_idx + 1}",
                         color="weight", color_continuous_scale="Viridis")
            fig.update_layout(showlegend=False, height=300,
                              yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📄 Document-Topic Distribution")

    X = vectorizer.transform(texts)
    doc_topics = lda.transform(X)
    doc_topic_df = pd.DataFrame(
        doc_topics,
        columns=[f"Topic {i+1}" for i in range(n_topics)]
    )
    doc_topic_df["dominant_topic"] = doc_topic_df.idxmax(axis=1)
    doc_topic_df["confidence"] = doc_topic_df.max(axis=1)
    doc_topic_df["text"] = [t[:50] for t in texts]

    dist = doc_topic_df["dominant_topic"].value_counts().reset_index()
    dist.columns = ["topic", "count"]
    fig = px.pie(dist, names="topic", values="count", title="Topic Distribution")
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 See document-topic assignments"):
        st.dataframe(
            doc_topic_df[["text", "dominant_topic", "confidence"]].head(20),
            use_container_width=True
        )

else:
    st.info("Adjust the number of topics and click **Run Topic Modeling**")
