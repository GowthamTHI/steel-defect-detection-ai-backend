from flask import Flask, request, jsonify
import base64
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("steel_defect_model.h5")

class_names = ['crazing', 'inclusion', 'patches', 
               'pitted_surface', 'rolled_in_scale', 'scratches']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['image']
    img_bytes = base64.b64decode(data)
    
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
    
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    
    return jsonify({
        "prediction": class_names[class_index],
        "confidence": float(np.max(prediction))
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)