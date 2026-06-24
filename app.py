import streamlit as st

st.set_page_config(

page_title=
"Social Media Intelligence",

page_icon=
"📊",

layout=
"wide",

initial_sidebar_state=
"expanded"
)

# ----------------
# Global CSS
# ----------------

st.markdown(
"""
<style>

.main{

padding:1rem;

}

[data-testid="metric-container"]{

background:#161b22;

padding:20px;

border-radius:20px;

box-shadow:

0 0 20px rgba(
255,
75,
75,
0.2
);

}

.sidebar-content{

background:#0e1117;

}

</style>
""",

unsafe_allow_html=True
)

# ----------------
# Logo
# ----------------

st.sidebar.title(
    "📊 Social Media Intelligence"
)

page = st.sidebar.radio(

"Navigation",

[
"📊 Dashboard",

"😊 Emotion",

"#️⃣ Hashtag",

"⭐ Influencer",

"🧠 Topic"

]

)

if page=="📊 Dashboard":

    import pages.dashboard

elif page=="😊 Emotion":

    import pages.sentiment

elif page=="#️⃣ Hashtag":

    import pages.hashtag

elif page=="⭐ Influencer":

    import pages.influencer

elif page=="🧠 Topic":

    import pages.topic