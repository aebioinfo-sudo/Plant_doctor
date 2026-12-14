"""
The Plant Doctor: mango leaf disease classifier (CNN 2).
Run locally:  streamlit run app.py        (needs cnn2.keras in the same folder)
"""
import numpy as np
import streamlit as st
from PIL import Image

MODEL_PATH = "cnn2.keras"
IMG = 128                                    # same size used in training
CLASSES = ["Anthracnose", "Bacterial Canker", "Cutting Weevil", "Die Back",
           "Gall Midge", "Healthy", "Powdery Mildew", "Sooty Mould"]   # alphabetical, same order as training
CONFIDENCE_WARNING = 0.60

INFO = {
    "Anthracnose": "A fungal disease. It typically shows as dark, sunken spots or patches on leaves.",
    "Bacterial Canker": "A bacterial disease. It typically shows as angular, dark spots or lesions on leaves.",
    "Cutting Weevil": "An insect pest. The adult beetle cuts or notches the leaf and shoot tips.",
    "Die Back": "A condition where shoots and twigs dry out and die, starting from the tips.",
    "Gall Midge": "An insect pest. Larvae feeding makes small raised bumps (galls) on the leaves.",
    "Healthy": "No sign of the diseases this model knows about.",
    "Powdery Mildew": "A fungal disease. It shows as a white, powdery coating on the leaf surface.",
    "Sooty Mould": "A black, sooty fungal coating that grows on the sugary honeydew left by sap-sucking insects.",
}

st.set_page_config(page_title="The Plant Doctor", page_icon="🌿", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    import tensorflow as tf
    from tensorflow import keras
    return tf, keras.models.load_model(MODEL_PATH)


def predict(tf, model, pil_img):
    arr = np.array(pil_img.convert("RGB"), dtype="float32")
    arr = tf.image.resize(arr, (IMG, IMG)).numpy()
    probs = model.predict(arr[None, ...], verbose=0)[0]
    return probs


st.title("🌿 The Plant Doctor")
st.caption("What's wrong with my plant? Upload a photo of a mango leaf to get a likely diagnosis.")

try:
    tf, model = load_model()
except Exception as e:
    st.error(f"Could not load the model file '{MODEL_PATH}'. Make sure it is in the same folder as app.py.\n\n{e}")
    st.stop()

file = st.file_uploader("Upload a leaf photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Tip: take the photo in good light, with one leaf filling most of the frame.")
else:
    img = Image.open(file)
    probs = predict(tf, model, img)
    order = np.argsort(probs)[::-1]
    top = order[0]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(img, caption="Your photo", use_container_width=True)
    with col2:
        st.subheader(CLASSES[top])
        st.metric("Model confidence", f"{probs[top] * 100:.0f}%")
        st.write(INFO[CLASSES[top]])
        if probs[top] < CONFIDENCE_WARNING:
            st.warning("The model is not very sure about this photo. Try a clearer, closer picture of a single leaf.")

    st.markdown("**All possibilities**")
    chart = {CLASSES[i]: float(probs[i]) for i in order}
    st.bar_chart(chart, horizontal=True)

st.divider()
st.caption(
    "About this model: a small CNN trained on two public mango leaf datasets "
    "(8 classes). On held-out test images it reached 96.6% accuracy. "
    "It only knows mango leaves; a photo of another plant will still get an answer, but it will not be reliable. "
    "This is a student project and general information only, not expert advice: for a real problem, "
    "ask a local agricultural extension officer."
)
