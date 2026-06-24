import os
import pandas as pd
import streamlit as st

@st.cache_data(show_spinner="Loading data...")
def load_data():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "Instagramdata.csv")
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8")
    except:
        try:
            df = pd.read_csv(DATA_PATH, encoding="latin1")
        except:
            df = pd.read_csv(DATA_PATH, encoding="cp1252")
    df.columns = df.columns.str.strip().str.lower()
    return df
