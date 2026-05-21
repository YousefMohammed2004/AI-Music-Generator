import os
import numpy as np
from music21 import instrument, note, chord, stream
from tensorflow.keras.models import load_model


# =========================
# 1) Load saved files
# =========================

model = load_model("output/music_model.keras")

network_input = np.load("output/network_input.npy")
unique_notes = np.load("output/unique_notes.npy", allow_pickle=True)

number_of_unique_notes = len(unique_notes)

int_to_note = {}

for i, n in enumerate(unique_notes):
    int_to_note[i] = n

print("Model and notes loaded successfully.")
print("Number of unique notes/chords:", number_of_unique_notes)


# =========================
# 2) Choose random starting sequence
# =========================

start_index = np.random.randint(0, len(network_input) - 1)

pattern = network_input[start_index]

generated_notes = []

print("Generating music...")


# =========================
# 3) Generate new notes
# =========================

for i in range(200):
    prediction_input = np.reshape(pattern, (1, len(pattern), 1))

    prediction = model.predict(prediction_input, verbose=0)

    predicted_index = np.argmax(prediction)

    predicted_note = int_to_note[predicted_index]

    generated_notes.append(predicted_note)

    predicted_value = predicted_index / float(number_of_unique_notes)

    pattern = np.append(pattern[1:], [[predicted_value]], axis=0)


print("Generated notes:", len(generated_notes))


# =========================
# 4) Convert generated notes to MIDI
# =========================

output_notes = []

offset = 0

for item in generated_notes:

    # If item is a chord
    if "." in item or item.isdigit():
        chord_notes = item.split(".")
        notes_in_chord = []

        for current_note in chord_notes:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            notes_in_chord.append(new_note)

        new_chord = chord.Chord(notes_in_chord)
        new_chord.offset = offset
        output_notes.append(new_chord)

    # If item is a single note
    else:
        new_note = note.Note(item)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.5


# =========================
# 5) Save generated MIDI file
# =========================

os.makedirs("output", exist_ok=True)

midi_stream = stream.Stream(output_notes)

output_path = "output/generated_music.mid"

midi_stream.write("midi", fp=output_path)

print("Music generated successfully.")
print("Saved as:", output_path)