import streamlit as st
import MySQLdb
import pandas as pd

st.set_page_config(page_title="Solar Power Prediction", layout="wide")

st.title("☀️ Solar Power Prediction Dashboard")

# Connect to MySQL
db = MySQLdb.connect(
    host="localhost",
    user="root",
    passwd="",
    db="prediction1"
)

query = "SELECT * FROM power_prediction ORDER BY time_updated DESC LIMIT 10"
df = pd.read_sql(query, db)

st.subheader("Latest Predictions")
st.dataframe(df)
