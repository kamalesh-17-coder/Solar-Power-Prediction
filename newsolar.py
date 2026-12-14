import warnings
import datetime
import MySQLdb

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam


# =========================================================
# CONFIGURATION
# =========================================================

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Solar Power Prediction System",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* Overall page */

    .block-container {
        padding-top: 1.5rem;
        padding-left: 3rem;
        padding-right: 3rem;
        max-width: 1500px;
    }

    /* Main title */

    .dashboard-title {
        text-align: center;
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 25px;
    }

    /* Section headings */

    .section-heading {
        font-size: 22px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 12px;
    }

    /* Prediction card */

    .prediction-card {
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(120, 150, 200, 0.4);
        background: rgba(20, 35, 60, 0.55);
        min-height: 310px;
    }

    /* Big power */

    .power-number {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        margin-top: 15px;
    }

    .power-label {
        text-align: center;
        font-size: 20px;
        font-weight: 700;
    }

    /* Location */

    .location-value {
        font-size: 24px;
        font-weight: 700;
    }

    /* Metric card */

    .metric-card {
        padding: 18px;
        border-radius: 14px;
        border: 1px solid rgba(120, 150, 200, 0.35);
        min-height: 115px;
    }

    /* Footer */

    .footer {
        text-align: center;
        margin-top: 35px;
        opacity: 0.65;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="dashboard-title">☀️ SOLAR POWER PREDICTION SYSTEM</div>',
    unsafe_allow_html=True
)


# =========================================================
# LOCATION SELECTION
# =========================================================

locations = [
    "Bangalore",
    "Chennai",
    "Coimbatore",
    "Madurai",
    "Dindigul",
    "Hyderabad",
    "Mumbai",
    "Delhi"
]

location = st.selectbox(
    "📍 Location",
    locations,
    index=0
)


# =========================================================
# DATABASE CONNECTION
# =========================================================

@st.cache_resource
def get_database_connection():

    return MySQLdb.connect(
        host="127.0.0.1",
        user="root",
        passwd="",
        db="prediction4",
        port=3306
    )


try:

    db = get_database_connection()

    cur = db.cursor()

except Exception as e:

    st.error("❌ MySQL connection failed")
    st.error(str(e))
    st.stop()


# =========================================================
# LOAD CSV
# =========================================================

@st.cache_data
def load_dataset():

    data = pd.read_csv(
        "niteditedfinal.csv"
    )

    data = data.fillna(0)

    return data


try:

    df = load_dataset()

except Exception as e:

    st.error(
        "❌ Could not load niteditedfinal.csv"
    )

    st.error(str(e))

    st.stop()


# =========================================================
# CHECK CSV COLUMNS
# =========================================================

required_columns = [
    "Temperature",
    "GHI"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        "Missing CSV columns: "
        + ", ".join(missing_columns)
    )

    st.stop()


# =========================================================
# CREATE WEATHER PARAMETERS
# =========================================================

np.random.seed(42)

df["Windspeed"] = np.random.uniform(
    1,
    8,
    len(df)
)

df["Humidity"] = np.random.uniform(
    40,
    90,
    len(df)
)

df["Irradiance"] = df["GHI"]


# =========================================================
# CREATE POWER
# =========================================================

df["Power"] = (
    0.18
    * 7.4322
    * df["Irradiance"]
    * (
        1
        - 0.05
        * (df["Temperature"] - 25)
    )
)

df["Power"] = df["Power"].clip(
    lower=0
)


# =========================================================
# MODEL DATA
# =========================================================

X = df[
    [
        "Temperature",
        "Windspeed",
        "Humidity",
        "Irradiance"
    ]
].values

Y = df[
    "Power"
].values


# =========================================================
# SCALING
# =========================================================

scaler_X = MinMaxScaler()

scaler_Y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)

Y_scaled = scaler_Y.fit_transform(
    Y.reshape(-1, 1)
)


# =========================================================
# LSTM SHAPE
# =========================================================

X_scaled = X_scaled.reshape(
    (
        X_scaled.shape[0],
        1,
        4
    )
)


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

x_train, x_test, y_train, y_test = train_test_split(
    X_scaled,
    Y_scaled,
    test_size=0.2,
    random_state=42
)


# =========================================================
# TRAIN MODEL
# =========================================================

@st.cache_resource
def train_model(x_train, y_train):

    model = Sequential()

    model.add(
        LSTM(
            32,
            input_shape=(1, 4)
        )
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer=Adam(
            learning_rate=0.001
        ),
        loss="mse"
    )

    model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        verbose=0
    )

    return model


with st.spinner(
    "Training Solar Power Prediction Model..."
):

    model = train_model(
        x_train,
        y_train
    )


# =========================================================
# CURRENT WEATHER VALUES
# =========================================================

temp = float(
    df["Temperature"].iloc[-1]
)

wind = float(
    np.random.uniform(1, 8)
)

humidity = float(
    np.random.uniform(40, 90)
)

irradiance = float(
    df["GHI"].iloc[-1]
)


# =========================================================
# PREPARE INPUT
# =========================================================

input_data = np.array(
    [
        [
            temp,
            wind,
            humidity,
            irradiance
        ]
    ]
)

input_scaled = scaler_X.transform(
    input_data
)

input_scaled = input_scaled.reshape(
    (1, 1, 4)
)


# =========================================================
# PREDICTION
# =========================================================

power_scaled = model.predict(
    input_scaled,
    verbose=0
)

power = scaler_Y.inverse_transform(
    power_scaled
)[0][0]

power = max(
    0,
    float(power)
)


# =========================================================
# PREDICTION TIME
# =========================================================

future_time = (
    datetime.datetime.now()
    + datetime.timedelta(minutes=15)
)

formatted_time = future_time.strftime(
    "%Y-%m-%d %H:%M:%S"
)


# =========================================================
# MAIN PREDICTION SECTION
# =========================================================

st.markdown(
    '<div class="section-heading">☀️ Current Solar Prediction</div>',
    unsafe_allow_html=True
)


left, middle, right = st.columns(
    [1.15, 1.2, 1]
)


# =========================================================
# LEFT - INFORMATION
# =========================================================

with left:

    st.markdown(
        '<div class="prediction-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        "### 📍 Location"
    )

    st.markdown(
        f'<div class="location-value">{location}</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.write(
        f"🕐 **Prediction Time:**  "
        f"{formatted_time}"
    )

    st.write(
        f"🌡️ **Temperature:**  "
        f"{temp:.2f} °C"
    )

    st.write(
        f"💨 **Wind Speed:**  "
        f"{wind:.2f} m/s"
    )

    st.write(
        f"💧 **Humidity:**  "
        f"{humidity:.2f} %"
    )

    st.write(
        f"☀️ **Irradiance:**  "
        f"{irradiance:.2f} W/m²"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# =========================================================
# MIDDLE - POWER GAUGE
# =========================================================

with middle:

    st.markdown(
        '<div class="prediction-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        "### ⚡ Predicted Power"
    )

    st.markdown(
        f'<div class="power-number">{power:.2f} W</div>',
        unsafe_allow_html=True
    )

    # Gauge

    gauge_max = max(
        1000,
        power * 1.5
    )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=power,
            number={
                "suffix": " W",
                "font": {
                    "size": 28
                }
            },
            gauge={
                "axis": {
                    "range": [
                        0,
                        gauge_max
                    ]
                },
                "bar": {
                    "color": "#00D4AA"
                },
                "steps": [
                    {
                        "range": [
                            0,
                            gauge_max * 0.35
                        ],
                        "color": "#25344D"
                    },
                    {
                        "range": [
                            gauge_max * 0.35,
                            gauge_max * 0.7
                        ],
                        "color": "#314B6B"
                    },
                    {
                        "range": [
                            gauge_max * 0.7,
                            gauge_max
                        ],
                        "color": "#3D5D7E"
                    }
                ]
            }
        )
    )

    gauge.update_layout(
        height=220,
        margin=dict(
            l=20,
            r=20,
            t=10,
            b=10
        )
    )

    st.plotly_chart(
        gauge,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# =========================================================
# RIGHT - SOLAR POWER IMAGE / SUMMARY
# =========================================================

with right:

    st.markdown(
        '<div class="prediction-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        "### 🌞 Solar Status"
    )

    if irradiance > 600:

        status = "☀️ High Solar Irradiance"

    elif irradiance > 200:

        status = "🌤️ Moderate Solar Irradiance"

    elif irradiance > 0:

        status = "🌥️ Low Solar Irradiance"

    else:

        status = "🌙 Very Low / Night"

    st.success(status)

    st.metric(
        "Predicted Power",
        f"{power:.2f} W"
    )

    st.metric(
        "Irradiance",
        f"{irradiance:.2f} W/m²"
    )

    st.metric(
        "Temperature",
        f"{temp:.2f} °C"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# =========================================================
# WEATHER METRIC CARDS
# =========================================================

st.markdown(
    '<div class="section-heading">📊 Weather Parameters</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric(
        "🌡️ Temperature",
        f"{temp:.2f} °C"
    )


with c2:

    st.metric(
        "💨 Wind Speed",
        f"{wind:.2f} m/s"
    )


with c3:

    st.metric(
        "💧 Humidity",
        f"{humidity:.2f} %"
    )


with c4:

    st.metric(
        "☀️ Irradiance",
        f"{irradiance:.2f} W/m²"
    )


# =========================================================
# READ RECENT PREDICTIONS FROM MYSQL
# =========================================================

try:

    query = """
        SELECT
            Time_updated,
            Location,
            Temperture,
            Windspeed,
            Humidity,
            Irradiance,
            Power
        FROM more_pred
        ORDER BY Time_updated DESC
        LIMIT 30
    """

    cur.execute(query)

    rows = cur.fetchall()

    recent_df = pd.DataFrame(
        rows,
        columns=[
            "Time",
            "Location",
            "Temperature",
            "Wind Speed",
            "Humidity",
            "Irradiance",
            "Power"
        ]
    )

except Exception as e:

    recent_df = pd.DataFrame()

    st.warning(
        "Could not read recent predictions: "
        + str(e)
    )


# =========================================================
# GRAPH SECTION
# =========================================================

if not recent_df.empty:

    recent_df["Time"] = pd.to_datetime(
        recent_df["Time"]
    )

    recent_df = recent_df.sort_values(
        "Time"
    )

    # -----------------------------------------------------
    # POWER TREND
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-heading">📈 Power Prediction Trend</div>',
        unsafe_allow_html=True
    )

    power_chart = go.Figure()

    power_chart.add_trace(
        go.Scatter(
            x=recent_df["Time"],
            y=recent_df["Power"],
            mode="lines+markers",
            name="Predicted Power",
            line={
                "width": 3
            },
            marker={
                "size": 7
            }
        )
    )

    power_chart.update_layout(
        height=380,
        xaxis_title="Time",
        yaxis_title="Power (W)",
        hovermode="x unified",
        margin=dict(
            l=40,
            r=30,
            t=20,
            b=40
        )
    )

    st.plotly_chart(
        power_chart,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )


    # =====================================================
    # FOUR WEATHER GRAPHS
    # =====================================================

    st.markdown(
        '<div class="section-heading">🌦️ Weather Parameter Trends</div>',
        unsafe_allow_html=True
    )

    g1, g2 = st.columns(2)
    g3, g4 = st.columns(2)


    # -----------------------------------------------------
    # TEMPERATURE
    # -----------------------------------------------------

    with g1:

        temperature_chart = go.Figure()

        temperature_chart.add_trace(
            go.Scatter(
                x=recent_df["Time"],
                y=recent_df["Temperature"],
                mode="lines+markers",
                name="Temperature"
            )
        )

        temperature_chart.update_layout(
            title="🌡️ Temperature",
            xaxis_title="Time",
            yaxis_title="°C",
            height=300
        )

        st.plotly_chart(
            temperature_chart,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )


    # -----------------------------------------------------
    # WIND SPEED
    # -----------------------------------------------------

    with g2:

        wind_chart = go.Figure()

        wind_chart.add_trace(
            go.Scatter(
                x=recent_df["Time"],
                y=recent_df["Wind Speed"],
                mode="lines+markers",
                name="Wind Speed"
            )
        )

        wind_chart.update_layout(
            title="💨 Wind Speed",
            xaxis_title="Time",
            yaxis_title="m/s",
            height=300
        )

        st.plotly_chart(
            wind_chart,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )


    # -----------------------------------------------------
    # HUMIDITY
    # -----------------------------------------------------

    with g3:

        humidity_chart = go.Figure()

        humidity_chart.add_trace(
            go.Scatter(
                x=recent_df["Time"],
                y=recent_df["Humidity"],
                mode="lines+markers",
                name="Humidity"
            )
        )

        humidity_chart.update_layout(
            title="💧 Humidity",
            xaxis_title="Time",
            yaxis_title="%",
            height=300
        )

        st.plotly_chart(
            humidity_chart,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )


    # -----------------------------------------------------
    # IRRADIANCE
    # -----------------------------------------------------

    with g4:

        irradiance_chart = go.Figure()

        irradiance_chart.add_trace(
            go.Scatter(
                x=recent_df["Time"],
                y=recent_df["Irradiance"],
                mode="lines+markers",
                name="Irradiance"
            )
        )

        irradiance_chart.update_layout(
            title="☀️ Irradiance",
            xaxis_title="Time",
            yaxis_title="W/m²",
            height=300
        )

        st.plotly_chart(
            irradiance_chart,
            use_container_width=True,
            config={
                "displayModeBar": False
            }
        )


    # =====================================================
    # CURRENT WEATHER COMPARISON
    # =====================================================

    st.markdown(
        '<div class="section-heading">📊 Current Weather Parameters</div>',
        unsafe_allow_html=True
    )

    weather_data = pd.DataFrame(
        {
            "Parameter": [
                "Temperature",
                "Wind Speed",
                "Humidity",
                "Irradiance"
            ],
            "Value": [
                temp,
                wind,
                humidity,
                irradiance
            ]
        }
    )

    weather_bar = px.bar(
        weather_data,
        x="Parameter",
        y="Value",
        text="Value"
    )

    weather_bar.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    weather_bar.update_layout(
        height=350,
        yaxis_title="Value",
        xaxis_title=""
    )

    st.plotly_chart(
        weather_bar,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )


# =========================================================
# RECENT PREDICTIONS TABLE
# =========================================================

st.markdown(
    '<div class="section-heading">🗃️ Recent Predictions</div>',
    unsafe_allow_html=True
)


if not recent_df.empty:

    display_df = recent_df.copy()

    display_df["Time"] = (
        display_df["Time"]
        .dt.strftime("%H:%M:%S")
    )

    display_df["Temperature"] = (
        display_df["Temperature"]
        .astype(float)
        .round(2)
    )

    display_df["Wind Speed"] = (
        display_df["Wind Speed"]
        .astype(float)
        .round(2)
    )

    display_df["Humidity"] = (
        display_df["Humidity"]
        .astype(float)
        .round(2)
    )

    display_df["Irradiance"] = (
        display_df["Irradiance"]
        .astype(float)
        .round(2)
    )

    display_df["Power"] = (
        display_df["Power"]
        .astype(float)
        .round(2)
    )

    display_df = display_df[
        [
            "Time",
            "Location",
            "Temperature",
            "Wind Speed",
            "Humidity",
            "Irradiance",
            "Power"
        ]
    ]

    st.dataframe(
        display_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No prediction records available yet."
    )


# =========================================================
# GENERATE / SAVE CURRENT PREDICTION
# =========================================================

st.markdown("")

if st.button(
    "🔄 Generate New Prediction",
    use_container_width=True
):

    try:

        sql = """
            INSERT INTO more_pred
            (
                Time_updated,
                Location,
                Temperature,
                Windspeed,
                Humidity,
                Irradiance,
                Power
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s
            )
        """

        cur.execute(
            sql,
            (
                formatted_time,
                location,
                temp,
                wind,
                humidity,
                irradiance,
                power
            )
        )

        db.commit()

        st.success(
            "✅ Prediction saved successfully!"
        )

        st.rerun()

    except Exception as e:

        db.rollback()

        st.error(
            "❌ Database error: "
            + str(e)
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        Solar Power Prediction System |
        LSTM Deep Learning Model |
        MySQL + Streamlit
    </div>
    """,
    unsafe_allow_html=True
)