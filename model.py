from tensorflow.keras import Sequential, layers
from tensorflow.keras.models import Model


def build_model(input_shape: tuple[int, ...], class_count: int) -> Model:
    return Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(256, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(128),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(class_count, activation="softmax"),
    ])
