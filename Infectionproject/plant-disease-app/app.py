from flask import Flask, request, render_template
import tensorflow as tf
# from tensorflow.keras.models import load_model
from keras.utils import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

# Load trained model
MODEL_PATH = "model/plant_model.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Get input & output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Your class labels (order must match training dataset)
class_names = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

def predict_disease(img_path):
    img = load_img(img_path, target_size=(256, 256))  # same IMAGE_SIZE as training
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    # img_array = img_array / 255.0  # normalize
    
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], img_array)
    
    # Run inference
    interpreter.invoke()
    
    
    # Get predictions
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    
    
    
    # predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    # np.argmax(predictions, axis=1)
    confidence = round(100 * np.max(predictions), 2)
    return predicted_class, confidence

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded"
        file = request.files["file"]
        if file.filename == "":
            return "No file selected"
        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        prediction, confidence = predict_disease(filepath)
        return render_template("index.html", 
                               prediction=prediction, 
                               confidence=confidence, 
                               image_path=filepath)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
