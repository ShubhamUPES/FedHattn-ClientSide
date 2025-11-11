import numpy as np
import pandas as pd
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
# ... (all other imports from client 1) ...
import tensorflow as tf
import flwr as fl
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import layers
from tensorflow.keras.layers import LSTM, GRU, Dropout, Dense, Multiply, Lambda, Add, LayerNormalization
import keras
from tensorflow.keras import backend as K

# Ignore warnings
warnings.filterwarnings('ignore')
tf.random.set_seed(3)

# Load the training and testing datasets
# --- DATASET FOR CLIENT 2 ---
train_data = pd.read_csv('Ahmedabad_train.csv')
test_data = pd.read_csv('Ahmedabad_test.csv')
# ---

# ... (all other code from client1_with_attn.py is identical) ...
# ... (scaling, to_supervised, model def, client class) ...
train_data['Datetime'] = pd.to_datetime(train_data['Datetime'])
test_data['Datetime'] = pd.to_datetime(test_data['Datetime'])
train_data['PM2.5'] = pd.to_numeric(train_data['PM2.5'], errors='coerce')
test_data['PM2.5'] = pd.to_numeric(test_data['PM2.5'], errors='coerce')
train_data.dropna(subset=['PM2.5'], inplace=True)
test_data.dropna(subset=['PM2.5'], inplace=True)

# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_train_data = scaler.fit_transform(train_data['PM2.5'].values.reshape(-1, 1))
scaled_test_data = scaler.transform(test_data['PM2.5'].values.reshape(-1, 1))

# Supervised learning function
def to_supervised(data):
    window_size = 11
    X, Y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i])
        Y.append(data[i])
    return np.array(X), np.array(Y)

X_train_pm2, Y_train_pm2 = to_supervised(scaled_train_data)
X_test_pm2, Y_test_pm2 = to_supervised(scaled_test_data)

# Transformer encoder (This will be USED in this model)
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention and Normalization
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs

    # Feed Forward
    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res

# Build the model (WITH Multi-Head Attention)
def Transformer_LSTM_model():
    # Input Layer
    input_layer = tf.keras.layers.Input(shape=(X_train_pm2.shape[1], X_train_pm2.shape[2]))

    # --- CLIENT-SIDE MULTI-HEAD ATTENTION ---
    # We now use the transformer_encoder function
    attn_output = transformer_encoder(input_layer, head_size=128, num_heads=4, ff_dim=128, dropout=0.1)
    # ---

    # LSTM Layer
    lstm_layer0 = LSTM(units=150, return_sequences=True)(attn_output)
    dropout_layer0 = Dropout(0.5)(lstm_layer0)
    lstm_layer = LSTM(units=150, return_sequences=True)(dropout_layer0)
    dropout_layer = Dropout(0.5)(lstm_layer)

    # Attention Mechanism
    seq_length = K.int_shape(lstm_layer)[1] 
    feature_size = K.int_shape(lstm_layer)[2] 

    attention = Dense(feature_size, activation='tanh')(dropout_layer) 
    attention = Dense(feature_size, activation='softmax')(attention) 
    attention = Multiply()([dropout_layer, attention]) 
    attention = Lambda(lambda x: tf.reduce_sum(x, axis=1))(attention) 

    # Fully Connected Layers
    dense_layer1 = Dense(units=16, activation='relu')(attention)
    dense_layer2 = Dense(units=8, activation='relu')(dense_layer1)
    output_layer = Dense(units=1, activation='linear')(dense_layer2)

    # Model Compilation
    model = tf.keras.Model(inputs=input_layer, outputs=output_layer)
    model.compile(optimizer='adam', loss='mean_squared_error')

    return model

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, X_train, Y_train, X_test, Y_test):
        self.model = model
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_test = X_test
        self.Y_test = Y_test

    def get_parameters(self, config=None):
        return self.model.get_weights()

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        print("Starting training...")
        self.model.fit(
            self.X_train, self.Y_train,
            epochs=1, batch_size=64,
            validation_split=0.1,
            callbacks=[early_stopping, reduce_lr],
            verbose=0,
        )
        print("Training complete.")
        updated_parameters = self.get_parameters()
        predictions = self.model.predict(self.X_train)
        mse = mean_squared_error(self.Y_train, predictions)
        mae = mean_absolute_error(self.Y_train, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.Y_train, predictions)
        return updated_parameters, len(self.X_train), {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        predictions = self.model.predict(self.X_test)
        mse = mean_squared_error(self.Y_test, predictions)
        mae = mean_absolute_error(self.Y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.Y_test, predictions)
        loss = self.model.evaluate(self.X_test, self.Y_test, verbose=0)
        print(f"Local Evaluation Results:\nMSE: {mse}\nMAE: {mae}\nRMSE: {rmse}\nR2: {r2}")
        return loss, len(self.X_test), {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}

# Initialize and start the client
model_pm2 = Transformer_LSTM_model()
client = FlowerClient(model=model_pm2, X_train=X_train_pm2, Y_train=Y_train_pm2, X_test=X_test_pm2, Y_test=Y_test_pm2)
fl.client.start_client(server_address="localhost:8081", client=client)