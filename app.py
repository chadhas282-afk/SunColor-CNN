import os
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
from model import build_model, preprocess_image, postprocess_image
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
print("Loading OpenCV DNN Colorization model...")
net = build_model()
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file:
        filename = secure_filename(file.filename)
        input_filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_filepath)
        img_pil = Image.open(input_filepath).convert('RGB')
        img_pil.thumbnail((500, 500)) # Prevent Out of Memory (OOM) on free servers
        img_np = np.array(img_pil)
        L_channel = preprocess_image(img_np)
        rgb_result = postprocess_image(net, L_channel, img_np)
        result_pil = Image.fromarray(rgb_result)
        result_filename = f"colorized_{filename}"
        result_filepath = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        result_pil.save(result_filepath)
        return jsonify({
            'original_image': f"/{UPLOAD_FOLDER}/{filename}",
            'colorized_image': f"/{RESULT_FOLDER}/{result_filename}"
        })
if __name__ == '__main__':
    app.run(debug=True, port=5000)