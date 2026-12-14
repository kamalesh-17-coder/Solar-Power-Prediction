import streamlit as st
import pandas as pd
import MySQLdb
import time

st.set_page_config(page_title="Solar Power Dashboard", layout="wide")

st.title("☀️ Solar Power Prediction Dashboard")

# =============================
# DATABASE CONNECTION
# =============================
def load_data():

    db = MySQLdb.connect(
        host="127.0.0.1",
        user="root",
        passwd="",
        db="prediction4",
        port=3306
    )

    query = "SELECT * FROM more_pred ORDER BY Time_updated DESC LIMIT 100"
    df = pd.read_sql(query, db)

    db.close()

    return df


# =============================
# AUTO REFRESH LOOP
# =============================
placeholder = st.empty()

while True:

    with placeholder.container():

        df = load_data()

        st.subheader("📊 Latest Solar Conditions")

        if not df.empty:

            latest = df.iloc[0]

            col1,col2,col3,col4 = st.columns(4)

            col1.metric("🌡 Temperature", f"{latest['Temperture']:.2f} °C")
            col2.metric("💨 Wind Speed", f"{latest['Windspeed']:.2f} m/s")
            col3.metric("💧 Humidity", f"{latest['Humidity']:.2f} %")
            col4.metric("☀ Irradiance", f"{latest['Irradiance']:.2f}")

            st.subheader("⚡ Power Prediction Trend")

            df_sorted = df.sort_values("Time_updated")

            st.line_chart(df_sorted["Power"])

            st.subheader("📈 Weather Parameters")

            st.line_chart(df_sorted[["Temperture","Windspeed","Humidity"]])

            st.subheader("📋 Prediction Data Table")

            st.dataframe(df)

        else:

            st.warning("No data available")

    time.sleep(10)
