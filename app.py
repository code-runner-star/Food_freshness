import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------------------------
# Page configuration
# ---------------------------------

st.set_page_config(
    page_title="Food Freshness Detector",
    page_icon="🥦",
    layout="centered"
)

# ---------------------------------
# Load trained model
# ---------------------------------

MODEL_PATH = "Food_Freshness_Best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# The model was trained only for freshness
class_names = ["Fresh", "Semi Fresh", "Rotten"]

# Foods present in the dataset
supported_foods = [
    "Banana",
    "Cucumber",
    "Eggplant",
    "Tomato",
    "Pineapple",
    "Papaya",
    "Orange",
    "Bittermelon"
]

# ---------------------------------
# Title
# ---------------------------------

st.title("🥦 Food Freshness Detector")

st.write(
    "Upload an image of one of the supported foods "
    "to predict its freshness."
)

# ---------------------------------
# Supported foods
# ---------------------------------

st.info(
    "Supported foods: Banana, Cucumber, Eggplant, Tomato, "
    "Pineapple, Papaya, Orange, and Bittermelon."
)

# ---------------------------------
# Upload image
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------
# Prediction
# ---------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        st.warning(
            "Please make sure the uploaded image is one of "
            "the supported foods listed above."
        )

        if st.button("🔍 Predict Freshness"):

            # Resize image
            image_resized = image.resize((224, 224))

            # Convert image to NumPy array
            image_array = np.array(
                image_resized,
                dtype=np.float32
            ) / 255.0

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            prediction = model.predict(
                image_array,
                verbose=0
            )

            # Predicted freshness
            predicted_class = class_names[
                np.argmax(prediction)
            ]

            # Confidence
            confidence = float(
                np.max(prediction) * 100
            )

            # ---------------------------------
            # Display result
            # ---------------------------------

            st.subheader("Prediction")

            if predicted_class == "Fresh":

                st.success(
                    f"🟢 Fresh — {confidence:.2f}% confidence"
                )

            elif predicted_class == "Semi Fresh":

                st.warning(
                    f"🟡 Semi Fresh — {confidence:.2f}% confidence"
                )

            else:

                st.error(
                    f"🔴 Rotten — {confidence:.2f}% confidence"
                )

            # ---------------------------------
            # Explanation
            # ---------------------------------

            st.caption(
                "Note: This model was trained only on the "
                "supported foods listed above. Results for "
                "other foods may be unreliable."
            )

    except Exception as e:

        st.error(
            "Unable to process this image."
        )

        st.write(
            "Please upload a valid JPG, JPEG, or PNG image."
        )

