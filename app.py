import os
import numpy as np
import streamlit as st
from music21 import instrument, note, chord, stream
from tensorflow.keras.models import load_model


# =========================
# Page configuration
# =========================

st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎵",
    layout="wide"
)


# =========================
# Custom CSS
# =========================

st.markdown(
    """
    <style>
    .main {
        background-color: #f4f7fb;
    }

    .title-box {
        background: linear-gradient(135deg, #111827, #1e3a8a);
        padding: 35px;
        border-radius: 22px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }

    .title-box h1 {
        font-size: 46px;
        margin-bottom: 10px;
    }

    .title-box p {
        font-size: 18px;
        color: #dbeafe;
    }

    .info-card {
        background-color: white;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
        margin-bottom: 20px;
        border-left: 6px solid #1e3a8a;
    }

    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.08);
    }

    .success-box {
        background-color: #dcfce7;
        color: #166534;
        padding: 18px;
        border-radius: 14px;
        font-weight: bold;
        text-align: center;
        margin-top: 20px;
    }

    .error-box {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 18px;
        border-radius: 14px;
        font-weight: bold;
        text-align: center;
        margin-top: 20px;
    }

    div.stButton > button {
        background-color: #1e3a8a;
        color: white;
        border-radius: 14px;
        height: 55px;
        font-size: 18px;
        font-weight: bold;
        border: none;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #172554;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# File paths
# =========================

MODEL_PATH = "output/music_model.keras"
NETWORK_INPUT_PATH = "output/network_input.npy"
UNIQUE_NOTES_PATH = "output/unique_notes.npy"
OUTPUT_MIDI_PATH = "output/streamlit_generated_music.mid"


# =========================
# Load model and files
# =========================

@st.cache_resource
def load_ai_model():
    model = load_model(MODEL_PATH)
    return model


@st.cache_data
def load_music_data():
    network_input = np.load(NETWORK_INPUT_PATH)
    unique_notes = np.load(UNIQUE_NOTES_PATH, allow_pickle=True)
    return network_input, unique_notes


# =========================
# Generate music function
# =========================

def generate_music(number_of_notes, temperature):
    model = load_ai_model()
    network_input, unique_notes = load_music_data()

    number_of_unique_notes = len(unique_notes)

    int_to_note = {}

    for i, n in enumerate(unique_notes):
        int_to_note[i] = n

    start_index = np.random.randint(0, len(network_input) - 1)
    pattern = network_input[start_index]

    generated_notes = []

    progress_bar = st.progress(0)

    for i in range(number_of_notes):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))

        prediction = model.predict(prediction_input, verbose=0)
        prediction = np.asarray(prediction).astype("float64")[0]

        prediction = np.log(prediction + 1e-9) / temperature
        exp_prediction = np.exp(prediction)
        prediction = exp_prediction / np.sum(exp_prediction)

        predicted_index = np.random.choice(len(prediction), p=prediction)
        predicted_note = int_to_note[predicted_index]

        generated_notes.append(predicted_note)

        predicted_value = predicted_index / float(number_of_unique_notes)
        pattern = np.append(pattern[1:], [[predicted_value]], axis=0)

        progress_bar.progress((i + 1) / number_of_notes)

    output_notes = []
    offset = 0

    for item in generated_notes:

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

        else:
            new_note = note.Note(item)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    os.makedirs("output", exist_ok=True)

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=OUTPUT_MIDI_PATH)

    return OUTPUT_MIDI_PATH, generated_notes


# =========================
# Main interface
# =========================

st.markdown(
    """
    <div class="title-box">
        <h1>AI Music Generator</h1>
        <p>Generate new MIDI music using an LSTM deep learning model trained on classical music</p>
    </div>
    """,
    unsafe_allow_html=True
)


left_col, right_col = st.columns([1.2, 1])


with left_col:
    st.markdown(
        """
        <div class="info-card">
            <h3>Project Overview</h3>
            <p>
            This application uses a trained LSTM neural network to generate new music sequences.
            The model learns note and chord patterns from MIDI files, then creates a new MIDI file.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
            <h3>How it works</h3>
            <p><b>1.</b> Load trained LSTM model</p>
            <p><b>2.</b> Select a random starting note sequence</p>
            <p><b>3.</b> Predict new notes one by one</p>
            <p><b>4.</b> Convert generated notes into a MIDI file</p>
        </div>
        """,
        unsafe_allow_html=True
    )


with right_col:
    st.markdown("### Generation Settings")

    number_of_notes = st.slider(
        "Number of generated notes",
        min_value=50,
        max_value=500,
        value=200,
        step=50
    )

    temperature = st.slider(
        "Creativity level",
        min_value=0.3,
        max_value=1.5,
        value=0.8,
        step=0.1
    )

    st.info(
        "Lower creativity gives safer music. Higher creativity gives more random music."
    )

    generate_button = st.button("Generate Music")


st.markdown("---")


metric_col1, metric_col2, metric_col3 = st.columns(3)

with metric_col1:
    st.markdown(
        """
        <div class="metric-card">
            <h2>LSTM</h2>
            <p>Deep Learning Model</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with metric_col2:
    st.markdown(
        """
        <div class="metric-card">
            <h2>MIDI</h2>
            <p>Generated Output</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with metric_col3:
    st.markdown(
        """
        <div class="metric-card">
            <h2>music21</h2>
            <p>Music Processing</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if generate_button:
    try:
        with st.spinner("Generating music. Please wait..."):
            output_path, generated_notes = generate_music(number_of_notes, temperature)

        st.markdown(
            """
            <div class="success-box">
                Music generated successfully!
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("Saved file:", output_path)

        with open(output_path, "rb") as file:
            st.download_button(
                label="Download Generated MIDI",
                data=file,
                file_name="streamlit_generated_music.mid",
                mime="audio/midi"
            )

        st.markdown("### Sample Generated Notes")
        st.write(generated_notes[:30])

    except Exception as e:
        st.markdown(
            """
            <div class="error-box">
                Error while generating music.
            </div>
            """,
            unsafe_allow_html=True
        )
        st.error(e)


st.markdown("---")
st.caption("Music Generation with AI | LSTM + MIDI | Streamlit Interface")