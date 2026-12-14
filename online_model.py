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
db = MySQLdb.connect(
    host="127.0.0.1",
    user="root",
    passwd="",
    db="prediction4",
    port=3306
)
cur = db.cursor()

print("✅ Database Connected")

# ==============================
# LOAD CSV DATA
# ==============================
csv_file = "niteditedfinal.csv"

df = pd.read_csv(csv_file)
df = df.fillna(0)

# Add extra parameters if not present
np.random.seed(42)
df["Windspeed"] = np.random.uniform(1,8,len(df))
df["Humidity"] = np.random.uniform(40,90,len(df))
df["Irradiance"] = df["GHI"]

# Power formula
df["Power"] = 0.18 * 7.4322 * df["Irradiance"] * (1 - 0.05 * (df["Temperature"] - 25))
df["Power"] = df["Power"].clip(lower=0)

# ==============================
# FUNCTION TO TRAIN MODEL
# ==============================
def train_model(data):

    X = data[["Temperature","Windspeed","Humidity","Irradiance"]].values
    Y = data["Power"].values

    scaler_X = MinMaxScaler()
    scaler_Y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y.reshape(-1,1))

    X_scaled = X_scaled.reshape((X_scaled.shape[0],1,4))

    x_train,x_test,y_train,y_test = train_test_split(
        X_scaled,Y_scaled,test_size=0.2,random_state=42)

    model = Sequential()
    model.add(LSTM(32,input_shape=(1,4)))
    model.add(Dense(1))

    model.compile(optimizer=Adam(0.001),loss='mse')

    print("⚡ Training model...")
    model.fit(x_train,y_train,epochs=10,batch_size=32,verbose=0)

    print("✅ Model trained")

    return model,scaler_X,scaler_Y

# Initial training
model,scaler_X,scaler_Y = train_model(df)

iteration = 0

# ==============================
# ONLINE PREDICTION LOOP
# ==============================
while True:

    iteration += 1

    future_time = datetime.datetime.now()

    # Simulate live weather
    temp = df["Temperature"].iloc[-1]
    wind = np.random.uniform(1,8)
    humidity = np.random.uniform(40,90)
    irradiance = df["Irradiance"].iloc[-1]

    input_data = np.array([[temp,wind,humidity,irradiance]])

    input_scaled = scaler_X.transform(input_data)
    input_scaled = input_scaled.reshape((1,1,4))

    power_scaled = model.predict(input_scaled,verbose=0)

    power = scaler_Y.inverse_transform(power_scaled)[0][0]
    power = max(0,float(power))

    print("\n⏰ Time:",future_time)
    print("🌡 Temp:",temp)
    print("💨 Wind:",wind)
    print("💧 Humidity:",humidity)
    print("☀ Irradiance:",irradiance)
    print("⚡ Predicted Power:",power)

    # ==============================
    # STORE TO MYSQL
    # ==============================

    sql = """INSERT INTO more_pred
    (Time_updated,Temperture,Windspeed,Humidity,Irradiance,Power)
    VALUES (%s,%s,%s,%s,%s,%s)"""

    try:
        cur.execute(sql,(future_time,temp,wind,humidity,irradiance,power))
        db.commit()
        print("✅ MySQL Updated")
    except Exception as e:
        db.rollback()
        print("❌ Database Error:",e)

    # ==============================
    # STORE TO CSV (ONLINE DATA)
    # ==============================

    new_row = {
        "Temperature":temp,
        "Windspeed":wind,
        "Humidity":humidity,
        "Irradiance":irradiance,
        "Power":power
    }

    df = pd.concat([df,pd.DataFrame([new_row])],ignore_index=True)

    df.to_csv(csv_file,index=False)

    print("📁 CSV Updated")

    # ==============================
    # ONLINE LEARNING (RETRAIN)
    # ==============================

    if iteration % 20 == 0:

        print("🔁 Retraining model with new data...")
        model,scaler_X,scaler_Y = train_model(df)

    time.sleep(60)
