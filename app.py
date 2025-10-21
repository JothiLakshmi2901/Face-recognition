from flask import Flask, request, render_template, send_from_directory
import os
import face_recognition
import zipfile
from werkzeug.utils import secure_filename
import shutil
from PIL import Image

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    upload_type = request.form.get('upload_type')
    input_image = request.files['input_image']
    input_path = os.path.join(UPLOAD_FOLDER, 'input.jpg')
    input_image.save(input_path)

    dataset_folder = os.path.join(UPLOAD_FOLDER, 'dataset')
    if os.path.exists(dataset_folder):
        shutil.rmtree(dataset_folder)
    os.makedirs(dataset_folder, exist_ok=True)

    if upload_type == 'zip':
        zip_file = request.files['dataset_file']
        zip_path = os.path.join(UPLOAD_FOLDER, 'dataset.zip')
        zip_file.save(zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dataset_folder)

    elif upload_type == 'multiple':
        image_files = request.files.getlist("dataset_file")
        for image in image_files:
            image.save(os.path.join(dataset_folder, secure_filename(image.filename)))

    known_encodings = []
    known_names = []

    for img_name in os.listdir(dataset_folder):
        img_path = os.path.join(dataset_folder, img_name)
        try:
            img = face_recognition.load_image_file(img_path)
            encoding = face_recognition.face_encodings(img)
            if encoding:
                known_encodings.append(encoding[0])
                known_names.append(img_name)
        except Exception as e:
            print(f"[Skipped] {img_name}: {str(e)}")

    input_img = face_recognition.load_image_file(input_path)
    input_enc = face_recognition.face_encodings(input_img)
    if not input_enc:
        return "No face found in input image"

    input_enc = input_enc[0]

    matched = []
    for i, enc in enumerate(known_encodings):
        result = face_recognition.compare_faces([enc], input_enc, tolerance=0.6)
        if result[0]:
            matched.append(known_names[i])

    # Save matched images to result folder
    shutil.rmtree(RESULT_FOLDER)
    os.makedirs(RESULT_FOLDER, exist_ok=True)
    for match_name in matched:
        src_path = os.path.join(dataset_folder, match_name)
        dst_path = os.path.join(RESULT_FOLDER, match_name)
        shutil.copyfile(src_path, dst_path)

    return render_template('results.html', matched_images=matched)

@app.route('/static/results/<filename>')
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)