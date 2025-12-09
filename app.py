import streamlit as st
import numpy as np
import cv2
from PIL import Image
import time
import tensorflow as tf

# ==============================
# Load TFLite Model
# ==============================
interpreter = tf.lite.Interpreter(model_path="mask_detector.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_height = input_details[0]["shape"][1]
input_width = input_details[0]["shape"][2]

# Label sesuai urutan training
labels = ["With Mask", "Without Mask"]


# ==============================
# Preprocess Function
# ==============================
def preprocess(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (input_width, input_height))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    return image


# ==============================
# Prediction Function
# ==============================
def predict_mask(image):
    img = preprocess(image)

    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])[0]

    # Karena mapping model = {'WITHOUT_MASK': 0, 'WITH_MASK': 1}
    labels = ["Without Mask", "With Mask"]

    idx = np.argmax(output)
    confidence = float(output[idx])

    return labels[idx], confidence



# ==============================
# Streamlit UI
# ==============================
st.title("😷 Mask Detector")
st.write("Deteksi orang memakai masker atau tidak (Upload / Webcam).")

option = st.radio("Pilih Mode:", ["Upload Image", "Webcam Real-Time"])


# ==============================
# MODE 1 — UPLOAD IMAGE
# ==============================
if option == "Upload Image":
    uploaded = st.file_uploader("Upload gambar wajah", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        image = Image.open(uploaded)
        img_np = np.array(image)

        st.image(img_np, caption="Gambar di-upload", use_column_width=True)

        label, conf = predict_mask(img_np)

        st.subheader(f"**Hasil: {label}**")
        st.write(f"Confidence: {conf:.2f}")


# ==============================
# MODE 2 — WEBCAM REAL-TIME
# ==============================
else:
    run = st.checkbox("Start Webcam")

    camera = cv2.VideoCapture(0)

    FRAME_WINDOW = st.image([])

    while run:
        ret, frame = camera.read()
        if not ret:
            st.write("Tidak bisa mengakses webcam.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # prediksi
        label, conf = predict_mask(frame)

        # tampilan teks pada frame
        cv2.putText(
            frame_rgb,
            f"{label} ({conf:.2f})",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0) if label == "With Mask" else (255, 0, 0),
            3
        )

        FRAME_WINDOW.image(frame_rgb)

        time.sleep(0.05)

    camera.release()
