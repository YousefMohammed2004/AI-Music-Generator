import os
import numpy as np
from music21 import converter, instrument, note, chord

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical


# =========================
# 1) Dataset path
# =========================

DATASET_PATH = "midi_dataset/chopin"


# =========================
# 2) Find MIDI files
# =========================

midi_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".mid") or file.endswith(".midi"):
            midi_files.append(os.path.join(root, file))

print("Number of MIDI files found:", len(midi_files))

if len(midi_files) == 0:
    print("No MIDI files found. Check your dataset folder.")
    exit()


# =========================
# 3) Extract notes from MIDI files
# =========================

notes = []

for file in midi_files:
    print("Reading:", file)

    try:
        midi = converter.parse(file)

        parts = instrument.partitionByInstrument(midi)

        if parts:
            elements = parts.parts[0].recurse()
        else:
            elements = midi.flat.notes

        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))

            elif isinstance(element, chord.Chord):
                chord_notes = ".".join(str(n) for n in element.normalOrder)
                notes.append(chord_notes)

    except Exception as e:
        print("Error reading file:", file)
        print(e)


print("Total notes/chords extracted:", len(notes))

if len(notes) == 0:
    print("No notes extracted. Try another composer folder.")
    exit()


# =========================
# 4) Create note vocabulary
# =========================

unique_notes = sorted(set(notes))

note_to_int = {}

for i, n in enumerate(unique_notes):
    note_to_int[n] = i

int_to_note = {}

for i, n in enumerate(unique_notes):
    int_to_note[i] = n

print("Number of unique notes/chords:", len(unique_notes))


# =========================
# 5) Prepare sequences
# =========================

SEQUENCE_LENGTH = 50

network_input = []
network_output = []

for i in range(0, len(notes) - SEQUENCE_LENGTH):
    input_sequence = notes[i:i + SEQUENCE_LENGTH]
    output_note = notes[i + SEQUENCE_LENGTH]

    input_numbers = []

    for n in input_sequence:
        input_numbers.append(note_to_int[n])

    network_input.append(input_numbers)
    network_output.append(note_to_int[output_note])


network_input = np.array(network_input)
network_output = np.array(network_output)

print("Input shape before reshape:", network_input.shape)
print("Output shape:", network_output.shape)


# =========================
# 6) Normalize input
# =========================

number_of_unique_notes = len(unique_notes)

network_input = network_input / float(number_of_unique_notes)

network_input = np.reshape(
    network_input,
    (network_input.shape[0], network_input.shape[1], 1)
)

print("Input shape after reshape:", network_input.shape)


# =========================
# 7) Save processed data
# =========================

os.makedirs("output", exist_ok=True)

np.save("output/network_input.npy", network_input)
np.save("output/network_output.npy", network_output)
np.save("output/unique_notes.npy", np.array(unique_notes))

print("Preprocessing finished successfully.")
print("Saved files inside output folder.")


# =========================
# 8) Convert output to categorical
# =========================

network_output = to_categorical(network_output, num_classes=number_of_unique_notes)

print("Output shape after categorical:", network_output.shape)


# =========================
# 9) Build LSTM model
# =========================

model = Sequential()

model.add(
    LSTM(
        256,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    )
)

model.add(Dropout(0.3))

model.add(LSTM(256))

model.add(Dropout(0.3))

model.add(Dense(256, activation="relu"))

model.add(Dense(number_of_unique_notes, activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()


# =========================
# 10) Train model
# =========================

checkpoint = ModelCheckpoint(
    "output/music_model.keras",
    monitor="loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stop = EarlyStopping(
    monitor="loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    network_input,
    network_output,
    epochs=50,
    batch_size=64,
    callbacks=[checkpoint, early_stop]
)


# =========================
# 11) Save final model
# =========================

model.save("output/music_model_final.keras")

print("Training finished successfully.")
print("Model saved inside output folder.")