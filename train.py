
import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# Load Dataset
data = pd.read_csv("dataset/house_price_datasets.csv")

print("Dataset Loaded Successfully")
print(data.head())

# Remove Missing Values
data = data.dropna()

# Input and Output
X = data[['Area_sqft', 'Rooms', 'Location_Score']]
Y = data['Price_Lakhs']

# Train Test Split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

# Normalize Data
scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save Scaler
with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print("Scaler Saved Successfully")

# ANN Model
model = Sequential([
    Input(shape=(3,)),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1)
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)

# Early Stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True
)

# Train Model
history = model.fit(
    X_train,
    Y_train,
    validation_split=0.2,
    epochs=300,
    batch_size=8,
    callbacks=[early_stop],
    verbose=1
)

print("Training Completed")

# Model Evaluation
loss, mae = model.evaluate(X_test, Y_test, verbose=0)

print("Test Loss:", loss)
print("MAE:", mae)

# Predictions
Y_pred = model.predict(X_test, verbose=0).flatten()

# Evaluation Metrics
r2 = r2_score(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))

print("R2 Score:", r2)
print("R2 Percentage:", r2 * 100, "%")
print("RMSE:", rmse)

# Save Model
model.save("house_price_model.h5")

print("Model Saved Successfully")
