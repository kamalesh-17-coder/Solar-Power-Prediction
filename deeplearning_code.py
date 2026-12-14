import warnings
import pandas as pd
import numpy as np
import datetime
import MySQLdb
import time
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")

# ==============================
# DATABASE CONNECTION
# ==============================
try:
    db = MySQLdb.connect(
        host="127.0.0.1",     # safer than localhost
        user="root",
        passwd="",
        db="prediction3",
        port=3306
    )
    cur = db.cursor()
    print("✅ Database Connected Successfully")
except Exception as e:
    print("❌ Database Connection Failed:", e)
    exit()

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv("niteditedfinal.csv")
df = df.fillna(0)

X = df.iloc[:, 0:5].values
Y = df.iloc[:, 5:7].values  # Temperature + GHI

# ==============================
# SCALING
# ==============================
scaler_X = MinMaxScaler()
scaler_Y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
Y_scaled = scaler_Y.fit_transform(Y)

# Reshape for LSTM
X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# Train Test Split
x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, Y_scaled, test_size=0.2, random_state=42)

# ==============================
# MODEL
# ==============================
model = Sequential()
model.add(LSTM(16, input_shape=(1, 5)))
model.add(Dense(2))

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

print("Training Model...")
model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    verbose=1
)

print("✅ Training Completed Successfully")

# ==============================
# PREDICTION LOOP
# ==============================
while True:

    future_time = datetime.datetime.now() + datetime.timedelta(minutes=15)
    formatted_time = future_time.strftime("%Y-%m-%d %H:%M:%S")

    # Prepare input
    input_time = future_time.strftime("%Y,%m,%d,%H,%M")
    input_time = np.array(input_time.split(","), dtype=float)
    input_time = scaler_X.transform([input_time])
    input_time = input_time.reshape((1, 1, 5))

    # Prediction
    output_scaled = model.predict(input_time, verbose=0)
    output = scaler_Y.inverse_transform(output_scaled)

    temp = float(output[0][0])
    ghi = float(output[0][1])

    # Prevent negative values
    temp = max(0, temp)
    ghi = max(0, ghi)

    # ==============================
    # POWER CALCULATION
    # ==============================
    f = 0.18 * 7.4322 * ghi
    power = f * (1 - 0.05 * (temp - 25))
    power = max(0, power)

    print("\nTime:", formatted_time)
    print("Temperature:", temp)
    print("GHI:", ghi)
    print("Power:", power)

    # ==============================
    # DATABASE INSERT
    # ==============================
    sql = """INSERT INTO deep_powerprediction 
             (time_updated, Temperature, GHI, power) 
             VALUES (%s,%s,%s,%s)"""

    try:
        cur.execute(sql, (formatted_time, temp, ghi, power))
        db.commit()
        print("✅ Database Updated Successfully")
    except Exception as e:
        db.rollback()
        print("❌ Database Error:", e)

    time.sleep(60)
