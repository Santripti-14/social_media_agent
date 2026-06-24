import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.model_loader import predict_with_confidence
from utils.data_loader import load_data

st.title("😊 Emotion Analysis")
st.markdown("Powered by **4-model ensemble** — Logistic Regression, Naive Bayes, Random Forest, SVM")

EMOJIS = {
    "joy": "😊", "sadness": "😔", "anger": "😠",
    "fear": "😨", "neutral": "😐", "love": "❤️", "surprise": "😲"
}

COLORS = {
    "joy": "#FFD700", "sadness": "#5B9BD5", "anger": "#FF4444",
    "fear": "#9B59B6", "neutral": "#95A5A6", "love": "#FF69B4",
    "surprise": "#FFA500"
}

ALL_EMOTIONS = ["joy", "sadness", "anger", "fear", "neutral", "love", "surprise"]

tab1, tab2, tab3 = st.tabs(["🔍 Single Analysis", "📋 Batch Analysis", "📊 Dataset Stats"])

# ═══════════════════════════════════════════════════════════════
# TAB 1 — SINGLE ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab1:
    col_in, col_out = st.columns([1, 1])

    with col_in:
        text = st.text_area("Enter Instagram Caption", placeholder="Type something...", height=120)
        analyze_btn = st.button("Analyze", type="primary", use_container_width=True)

    with col_out:
        if analyze_btn and text:
            with st.spinner("Running ensemble..."):
                pred, confidence, top3 = predict_with_confidence(text)

            emoji = EMOJIS.get(pred, "✨")
            color = COLORS.get(pred, "#FFF")

            st.markdown(
                f"<div style='text-align:center; padding:1.5rem; background:#161b22; "
                f"border-radius:20px; border:2px solid {color};'>"
                f"<span style='font-size:4rem;'>{emoji}</span>"
                f"<h2 style='color:{color}; margin:0;'>{pred.upper()}</h2>"
                f"</div>",
                unsafe_allow_html=True
            )

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence * 100,
                number={"suffix": "%", "font": {"color": color, "size": 28}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": color, "thickness": 0.3},
                    "steps": [
                        {"range": [0, 33], "color": "#2d1b1b"},
                        {"range": [33, 66], "color": "#2d2b1b"},
                        {"range": [66, 100], "color": "#1b2d1b"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 4},
                        "thickness": 0.75,
                        "value": confidence * 100
                    }
                },
                title={"text": "Confidence", "font": {"size": 14}}
            ))
            fig.update_layout(height=220, margin=dict(l=30, r=30, t=40, b=10),
                              paper_bgcolor="#0e1117", font={"color": "white"})
            st.plotly_chart(fig, use_container_width=True)

        elif analyze_btn and not text:
            st.warning("Enter text first")

    if analyze_btn and text:
        st.divider()
        st.subheader("Top-3 Predictions")
        labels, scores = zip(*top3)
        bar_colors = [COLORS.get(l, "#FFF") for l in labels]
        fig = px.bar(
            x=scores, y=list(labels),
            orientation="h", color=list(labels),
            color_discrete_map=COLORS,
            text=[f"{s:.1%}" for s in scores]
        )
        fig.update_layout(
            xaxis_title="Confidence", yaxis_title="",
            showlegend=False, template="plotly_dark",
            height=250, xaxis_range=[0, 1]
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        with st.expander("ℹ️ How the ensemble voted"):
            st.markdown(
                "The **Voting Classifier** combines 4 models with soft voting: "
                "each model outputs probabilities for each class, and the ensemble averages them. "
                "This reduces overfitting and improves generalization on small data."
            )

# ═══════════════════════════════════════════════════════════════
# TAB 2 — BATCH ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("Analyze multiple captions at once (one per line)")

    batch_text = st.text_area(
        "Enter captions (one per line)",
        height=180,
        placeholder="I love this so much\nThis is terrible\nWhat a surprise\nJust another day"
    )

    if st.button("Analyze All", type="primary", use_container_width=True):
        if batch_text:
            lines = [l.strip() for l in batch_text.split("\n") if l.strip()]
            if len(lines) == 0:
                st.warning("No text found")
            else:
                results = []
                progress = st.progress(0)
                for i, line in enumerate(lines):
                    pred, conf, _ = predict_with_confidence(line)
                    results.append({"text": line[:60], "emotion": pred, "confidence": f"{conf:.1%}"})
                    progress.progress((i + 1) / len(lines))

                result_df = pd.DataFrame(results)
                st.dataframe(result_df, use_container_width=True)

                st.divider()
                dist = result_df["emotion"].value_counts().reset_index()
                dist.columns = ["emotion", "count"]
                fig = px.pie(dist, names="emotion", values="count",
                             color="emotion", color_discrete_map=COLORS,
                             title="Batch Distribution")
                fig.update_layout(template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)

                csv = result_df.to_csv(index=False)
                st.download_button("Download CSV", csv, "predictions.csv", "text/csv")
        else:
            st.warning("Enter at least one caption")

# ═══════════════════════════════════════════════════════════════
# TAB 3 — DATASET STATS
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("Emotion distribution across the full Instagram dataset")

    df = load_data()
    if "emotion" in df.columns and df["emotion"].notna().sum() > 0:
        dist = df["emotion"].value_counts().reset_index()
        dist.columns = ["emotion", "count"]

        col1, col2 = st.columns([1, 1])
        with col1:
            fig = px.pie(dist, names="emotion", values="count",
                         color="emotion", color_discrete_map=COLORS,
                         hole=0.4, title="Dataset Emotion Distribution")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(dist, x="emotion", y="count",
                         color="emotion", color_discrete_map=COLORS,
                         text="count", title="Emotion Counts")
            fig.update_layout(template="plotly_dark", showlegend=False)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        st.metric("Total labeled entries", int(dist["count"].sum()))

        if "likes" in df.columns and "emotion" in df.columns:
            st.divider()
            st.subheader("Avg Likes by Emotion")
            likes_by_emotion = df.groupby("emotion")["likes"].mean().reset_index()
            fig = px.bar(likes_by_emotion, x="emotion", y="likes",
                         color="emotion", color_discrete_map=COLORS,
                         title="Average Likes per Emotion")
            fig.update_layout(template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No emotion labels found in dataset. Run training first.")
