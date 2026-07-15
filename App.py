import gradio as gr
import tensorflow as tf
import numpy as np

from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================================
# Load Model
# ==========================================================

model = tf.keras.models.load_model("efficientnetb0.keras")

# ==========================================================
# Classes
# ==========================================================

class_names = [
    "Calculus",
    "Data caries",
    "Gingivitis",
    "Mouth Ulcer",
    "Tooth Discoloration",
    "Hypodontia"
]

# ==========================================================
# Disease Information
# ==========================================================

disease_info = {

    "Calculus":
"""
Dental calculus is hardened plaque deposited on the teeth.

Recommendation:
Professional scaling and good oral hygiene are recommended.
""",

    "Data caries":
"""
Dental caries is tooth decay caused by bacteria.

Recommendation:
Consult a dentist for restoration and reduce sugar intake.
""",

    "Gingivitis":
"""
Gingivitis is inflammation of the gums caused by plaque accumulation.

Recommendation:
Brush twice daily and seek professional cleaning.
""",

    "Mouth Ulcer":
"""
Mouth ulcers are painful sores inside the mouth.

Recommendation:
Avoid spicy food and consult a dentist if the ulcer persists.
""",

    "Tooth Discoloration":
"""
Tooth discoloration is an abnormal change in tooth color.

Recommendation:
Professional whitening or treatment depending on the cause.
""",

    "Hypodontia":
"""
Hypodontia is the congenital absence of one or more teeth.

Recommendation:
Consult an orthodontist for appropriate treatment.
"""

}

# ==========================================================
# Prediction Function
# ==========================================================

def predict(image):

    image = image.resize((224,224))

    image = np.array(image)

    image = np.expand_dims(image,axis=0)

    image = preprocess_input(
        image.astype(np.float32)
    )

    prediction = model.predict(
        image,
        verbose=0
    )[0]

    index = np.argmax(prediction)

    disease = class_names[index]

    confidence = prediction[index]*100

    probabilities = {

        class_names[i]:float(prediction[i])

        for i in range(len(class_names))

    }

    result = f"""

🏆 Diagnosis Result

Disease

🟢 {disease}

----------------------------------------

Confidence

{confidence:.2f} %

"""

    return (
        result,
        probabilities,
        disease_info[disease]
    )

# ==========================================================
# CSS
# ==========================================================

css = """

footer{
visibility:hidden;
}

h1{
text-align:center;
}

h2{
text-align:center;
}

h3{
text-align:center;
}

.gr-button-primary{

font-size:20px;

}

"""

# ==========================================================
# Interface
# ==========================================================

with gr.Blocks(

title="Oral Disease Detection System",

css=css

) as demo:

    gr.Markdown("""

# 🦷 Oral Disease Detection System

## Deep Learning Based Oral Disease Classification

### Department of Communications and Electronics Engineering

""")

    gr.Markdown("""

## 📊 Model Information

| Item | Value |
|------|-------|
| Model | EfficientNetB0 |
| Test Accuracy | **89.00 %** |

""")

    gr.Markdown("> Upload an oral image then press Predict Disease.")
    with gr.Row():

        with gr.Column(scale=1):

            input_image = gr.Image(
                type="pil",
                label="Upload Oral Image"
            )

            predict_button = gr.Button(
                "🔍 Predict Disease",
                variant="primary"
            )

            clear_button = gr.ClearButton(
                components=[input_image],
                value="🗑 Clear"
            )

        with gr.Column(scale=1):

            prediction_result = gr.Textbox(
                label="🏆 Diagnosis Result",
                lines=7
            )

            probabilities = gr.Label(
                label="📊 Disease Probabilities",
                num_top_classes=6
            )

            description = gr.Textbox(
                label="📖 Disease Description & Recommendation",
                lines=8
            )

    predict_button.click(

        fn=predict,

        inputs=input_image,

        outputs=[
            prediction_result,
            probabilities,
            description
        ],

        show_progress="full"
    )

    gr.Markdown("""

---

## ℹ️ About This Application

This system uses **EfficientNetB0**, a state-of-the-art Deep Learning model,
to classify oral diseases from intraoral images.

### Supported Diseases

- Calculus
- Data caries
- Gingivitis
- Mouth Ulcer
- Tooth Discoloration
- Hypodontia

""")
    
    gr.Markdown("""

### 💡 How to Use

1. Upload an oral cavity image.
2. Click **Predict Disease**.
3. View the predicted disease.
4. Review the confidence scores.
5. Read the disease description and recommendation.

""")

    gr.Markdown("""

---

### 🧠 Model Performance

| Metric | Value |
|--------|--------|
| Test Accuracy | **89.00 %** |
| Model | EfficientNetB0 |
| Input Size | 224 × 224 |
| Number of Classes | 6 |

""")

    gr.Markdown("""

---

### ⚠️ Disclaimer

This application is intended for educational and research purposes only.

It should not replace diagnosis by a qualified dental professional.

""")

    gr.Markdown("""

---

<div align="center">

## 🦷 Oral Disease Detection System

Deep Learning Based Oral Disease Classification

TensorFlow • EfficientNetB0 • Gradio

Department of Communications and Electronics Engineering

</div>

""")

demo.launch(
    inbrowser=True
)