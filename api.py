from flask import Flask, request, render_template, redirect, url_for
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import uuid
from flask import Response
import cv2
from tensorflow.keras.models import load_model
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
import joblib

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# 8 label aktivitas
labels = ['Menelpon', 'Minum', 'Makan', 'Berkelahi', 'Berpelukan', 'Berlari', 'Duduk', 'Tidur']

# Model klasifikasi 8 kelas
class CustomResNet18(nn.Module):
    def __init__(self):
        super(CustomResNet18, self).__init__()
        self.cnn = models.resnet18(weights=None)
        num_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Linear(num_features, 8)

    def forward(self, x):
        return self.cnn(x)

# Load model
model = CustomResNet18()
model.load_state_dict(torch.load('kelompok10.pth', map_location=torch.device('cpu')))
model.eval()

# Preprocessing gambar
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ✅ Default route membuka halaman dashboard
@app.route('/')
def default():
    return render_template('dashboard.html')

@app.route('/video')
def video():
    return render_template('video.html')

@app.route('/dashbard', methods=['GET', 'POST'])
def dashboard():
    return render_template('dashboard.html')

# ✅ Route untuk deteksi gambar
@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if request.method == 'POST':
        if 'image' not in request.files or request.files['image'].filename == '':
            return 'No image uploaded', 400

        file = request.files['image']
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocessing dan prediksi
        image = Image.open(filepath).convert('RGB')
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(image_tensor)
            predicted_idx = torch.argmax(output, dim=1).item()
            predicted_label = labels[predicted_idx]

        return render_template('result.html', prediction=predicted_label, filename=filename)

    return render_template('index.html')

def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Flip horizontal (mirror)
        frame = cv2.flip(frame, 1)

        # Konversi ke PIL untuk preprocessing
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert('RGB')
        image_tensor = transform(img_pil).unsqueeze(0)

        with torch.no_grad():
            output = model(image_tensor)
            predicted_idx = torch.argmax(output, dim=1).item()
            predicted_label = labels[predicted_idx]

        # Tentukan posisi kotak di tengah frame
        h, w, _ = frame.shape
        box_width, box_height = 350, 300
        x1 = w // 2 - box_width // 2
        y1 = h // 2 - box_height // 2
        x2 = x1 + box_width
        y2 = y1 + box_height

        # Gambar kotak hijau
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Tampilkan label di atas kotak
        cv2.putText(frame, predicted_label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Encode frame ke JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')




if __name__ == '__main__':
    app.run(debug=True)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(host='0.0.0.0', port=5000)
