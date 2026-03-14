import numpy as np
from tensorflow.keras.callbacks import History
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from dataset import (
    LENGTH,
    chords_n_notes,
    reverse_mapping,
    symbol_count,
    x_seed,
    x_train,
    y_train,
)
from model import build_model
from visualization import show_train


def train() -> tuple[Model, History]:
    model = build_model(
        input_shape=x_train.shape[1:],
        class_count=y_train.shape[1],
    )
    model.compile(
        optimizer=Adam(),
        loss=CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    history = model.fit(
        x_train,
        y_train,
        epochs=100,
        batch_size=256,
    )
    return model, history


def music_generator(model: Model, seq_len: int):
    if seq_len <= 0:
        return []

    if len(x_seed) == 0:
        raise ValueError(
            "x_seed is empty, so generation cannot start from a seed."
        )

    seed = x_seed[np.random.randint(0, len(x_seed))]
    generated_indices = []

    for _ in range(seq_len):
        seed_batch = seed.reshape(1, LENGTH, 1)
        prediction = model.predict(seed_batch, verbose=0)[0]

        exp_preds = np.exp(prediction - np.max(prediction))
        prediction = exp_preds / np.sum(exp_preds)

        index = int(np.argmax(prediction))
        index_normalized = index / float(symbol_count)
        generated_indices.append(index)

        seed = np.append(seed[1:], [[index_normalized]], axis=0)

    music = [reverse_mapping[index] for index in generated_indices]
    return chords_n_notes(music)


if __name__ == "__main__":
    model, history = train()
    show_train(history)
    generated_music = music_generator(model, 200)
    print(generated_music)
