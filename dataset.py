import io
import os
import zipfile
from collections import Counter

import numpy as np
import requests
from music21 import chord, converter, instrument, note
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from constants import CLASS_LIST, LENGTH, MIN_TOKEN_FREQUENCY, PROJECT_DIR


URL = (
    "https://storage.yandexcloud.net/"
    "academy.ai/classical-music-midi.zip"
)

DATASET_ROOT = os.path.join(PROJECT_DIR, "classical-music-midi")


def ensure_dataset():
    """Download and extract the dataset if it is missing."""
    if os.path.isdir(DATASET_ROOT) and os.listdir(DATASET_ROOT):
        return

    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(PROJECT_DIR)


def get_composer_dir(composer):
    """Find the folder for a composer inside the extracted dataset."""
    direct_path = os.path.join(DATASET_ROOT, composer)
    if os.path.isdir(direct_path):
        return direct_path

    for root, dirs, _files in os.walk(DATASET_ROOT):
        if composer in dirs:
            return os.path.join(root, composer)

    raise FileNotFoundError(
        f"Could not find a MIDI folder for '{composer}' in '{DATASET_ROOT}'."
    )


def load_midis():
    all_midis = []

    for composer in CLASS_LIST:
        composer_dir = get_composer_dir(composer)
        for filename in os.listdir(composer_dir):
            if filename.endswith(".mid"):
                midi_path = os.path.join(composer_dir, filename)
                all_midis.append(converter.parse(midi_path))

    return all_midis


def get_notes(midi_files):
    notes = []

    for midi_file in midi_files:
        parts = instrument.partitionByInstrument(midi_file)
        notes_to_parse = (
            parts.parts if parts is not None else [midi_file.flatten()]
        )

        for part in notes_to_parse:
            for element in part.recurse():
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append(".".join(str(n) for n in element.normalOrder))

    return notes


def chords_n_notes(chunk):
    melody = []
    offset = 0

    for item in chunk:
        if "." in item or item.isdigit():
            chord_notes = item.split(".")
            notes = []
            for chord_note in chord_notes:
                note_chunk = note.Note(int(chord_note))
                notes.append(note_chunk)

            chord_chunk = chord.Chord(notes)
            chord_chunk.offset = offset
            melody.append(chord_chunk)
        else:
            note_chunk = note.Note(item)
            note_chunk.offset = offset
            melody.append(note_chunk)

        offset += 1

    return melody


def build_training_sequences(corpus, symbol_to_index):
    features = []
    targets = []

    for i in range(len(corpus) - LENGTH):
        feature = corpus[i: i + LENGTH]
        target = corpus[i + LENGTH]
        features.append([symbol_to_index[symbol] for symbol in feature])
        targets.append(symbol_to_index[target])

    return features, targets


def validate_corpus(corpus):
    if not corpus:
        raise ValueError(
            "The corpus is empty after preprocessing."""
        )

    if len(corpus) <= LENGTH:
        raise ValueError(
            "The corpus is too small to build training sequences. "
            f"Need more than LENGTH={LENGTH} tokens, got {len(corpus)}."
        )


ensure_dataset()

all_midis = load_midis()
corpus = get_notes(all_midis)

count_num = Counter(corpus)
frequent_notes = [
    symbol for symbol, count in count_num.items()
    if count >= MIN_TOKEN_FREQUENCY
]
corpus = [element for element in corpus if element in frequent_notes]

validate_corpus(corpus)

symbols = sorted(set(corpus))
symbol_count = len(symbols)
corpus_length = len(corpus)

if symbol_count == 0:
    raise ValueError(
        "No symbols remain after preprocessing, so the vocabulary is empty."
    )

mapping = {symbol: index for index, symbol in enumerate(symbols)}
reverse_mapping = {index: symbol for index, symbol in enumerate(symbols)}

features, targets = build_training_sequences(corpus, mapping)
data_point_count = len(features)

if data_point_count == 0:
    raise ValueError(
        "No training sequences were created."
    )

X = np.reshape(features, (data_point_count, LENGTH, 1)).astype("float32")
X /= float(symbol_count)
y = to_categorical(targets, num_classes=symbol_count)

x_train, x_seed, y_train, y_seed = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

if len(x_seed) == 0:
    raise ValueError(
        "The validation seed split is empty. Adjust the dataset or split."
    )
