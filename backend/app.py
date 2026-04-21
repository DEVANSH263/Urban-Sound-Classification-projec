"""
Flask Backend for Sound Recognition System
REST API endpoints for audio processing and classification
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
import numpy as np
from datetime import datetime
import traceback

import pickle

from feature_extraction import FeatureExtractor
from fuzzy_logic import FuzzyLogicClassifier
from genetic_algorithm import GeneticAlgorithm

# Initialize Flask app
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend')
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app)  # Enable CORS for frontend communication

@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'webm', 'ogg'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Initialize system components
feature_extractor = FeatureExtractor(sr=22050, n_mfcc=13)
fuzzy_classifier = FuzzyLogicClassifier()
genetic_algorithm = None

# Load GA-optimized SVM model if available
ML_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'trained_params.pkl')
_ml_model = None
if os.path.exists(ML_MODEL_PATH):
    with open(ML_MODEL_PATH, 'rb') as _f:
        _ml_model = pickle.load(_f)
    print(f"✅ Loaded trained SVM model from {ML_MODEL_PATH}")
else:
    print("⚠️  No trained model found. Run train.py first for best accuracy.")

# Prediction log
prediction_log = []


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'message': 'Sound Recognition System is running'})


@app.route('/classify', methods=['POST'])
def classify():
    """
    Classify uploaded audio file
    
    Request: multipart/form-data with 'audio' file
    Response: JSON with classification result and confidence
    """
    try:
        # Check if file is in request
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file format. Only .wav, .mp3, .webm and .ogg are supported'}), 400
        
        # Check file size
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > MAX_FILE_SIZE:
            return jsonify({'error': 'File too large. Maximum size is 10 MB'}), 400
        
        # Save uploaded file — preserve extension so librosa picks right decoder
        orig_ext = os.path.splitext(file.filename)[1] or '.wav'
        filename = f"audio_{datetime.now().timestamp()}{orig_ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Extract features
        fuzzy_features = feature_extractor.extract_fuzzy_features(filepath)
        all_features   = feature_extractor.extract_all_features(filepath)

        # Build ML feature vector (42 features)
        MFCC_COLS   = [f'mfcc_mean_{i}' for i in range(13)] + [f'mfcc_std_{i}' for i in range(13)]
        CHROMA_COLS = [f'chroma_{i}' for i in range(12)]
        ml_vec = (
            list(all_features['mfcc_mean'])
            + list(all_features['mfcc_std'])
            + list(all_features['chroma_mean'])
            + [all_features['zcr_mean'], all_features['spectral_centroid'],
               all_features['spectral_rolloff'], all_features['rms_mean']]
        )

        if _ml_model is not None:
            # GA-optimized SVM classification (primary)
            clf    = _ml_model['clf']
            scaler = _ml_model['scaler']
            X = np.array(ml_vec, dtype=np.float32).reshape(1, -1)
            X_scaled = scaler.transform(X)
            svm_pred   = clf.predict(X_scaled)[0]
            svm_proba  = clf.predict_proba(X_scaled)[0]

            # Fuzzy confidence calibration (secondary)
            # Only blend when fuzzy has genuine spread across classes (entropy > threshold)
            # Avoids fuzzy single-class dominance overriding a confident SVM prediction
            _, _, fuzzy_confs = fuzzy_classifier.classify(fuzzy_features)
            fz_vals = np.array([fuzzy_confs.get(cls, 0.0) for cls in clf.classes_])
            fz_nonzero = np.count_nonzero(fz_vals > 0.05)
            fuzzy_weight = 0.15 if fz_nonzero >= 3 else 0.0  # only blend if 3+ classes have signal

            blended = {}
            for cls, svm_p in zip(clf.classes_, svm_proba):
                fz_p = fuzzy_confs.get(cls, 0.0)
                blended[cls] = (1 - fuzzy_weight) * float(svm_p) + fuzzy_weight * float(fz_p)

            predicted_class   = max(blended, key=blended.get)
            confidence        = blended[predicted_class]
            class_confidences = blended
            method = 'GA-SVM + Fuzzy'
        else:
            # Fallback: pure fuzzy logic
            predicted_class, confidence, class_confidences = fuzzy_classifier.classify(fuzzy_features)
            method = 'Fuzzy Logic only'

        # Prepare response
        response = {
            'predicted_sound': predicted_class,
            'confidence': float(confidence),
            'class_confidences': {cls: float(conf) for cls, conf in class_confidences.items()},
            'method': method,
            'features': {
                'pitch': float(fuzzy_features['pitch']),
                'energy': float(fuzzy_features['energy']),
                'noisiness': float(fuzzy_features['noisiness']),
                'spectral_feature': float(fuzzy_features['spectral_feature'])
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Log prediction
        prediction_log.append({
            'timestamp': datetime.now().isoformat(),
            'file': filename,
            'prediction': predicted_class,
            'confidence': float(confidence)
        })
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"Error in classify: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'Error processing audio: {str(e)}'}), 500


@app.route('/train', methods=['POST'])
def train():
    """
    Train fuzzy logic system using genetic algorithm
    
    Request: JSON with training data
    Response: JSON with optimization progress
    """
    try:
        data = request.get_json()
        
        if 'training_samples' not in data:
            return jsonify({'error': 'No training samples provided'}), 400
        
        training_samples = data['training_samples']
        
        if not training_samples:
            return jsonify({'error': 'Training samples cannot be empty'}), 400
        
        # Prepare training data
        training_data = []
        for sample in training_samples:
            features = {
                'pitch': sample['pitch'],
                'energy': sample['energy'],
                'noisiness': sample['noisiness'],
                'spectral_feature': sample['spectral_feature']
            }
            true_label = sample['true_label']
            training_data.append((features, true_label))
        
        # Initialize and run genetic algorithm
        global genetic_algorithm
        genetic_algorithm = GeneticAlgorithm(
            fuzzy_classifier=fuzzy_classifier,
            population_size=20,
            generations=50,
            mutation_rate=0.15,
            crossover_rate=0.8
        )
        
        optimization_result = genetic_algorithm.evolve(training_data)
        genetic_algorithm.apply_best_solution()
        
        # Get optimization progress
        progress = genetic_algorithm.get_optimization_progress()
        
        response = {
            'best_fitness': float(optimization_result['best_fitness']),
            'fitness_history': [float(f) for f in progress['best_fitness']],
            'avg_fitness_history': [float(f) for f in progress['avg_fitness_history']],
            'message': 'Training completed successfully',
            'generations': len(progress['best_fitness'])
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"Error in train: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'Error during training: {str(e)}'}), 500


@app.route('/predictions', methods=['GET'])
def get_predictions():
    """Get all predictions from log"""
    try:
        limit = request.args.get('limit', default=100, type=int)
        recent_predictions = prediction_log[-limit:]
        return jsonify({
            'total': len(prediction_log),
            'predictions': recent_predictions
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/config', methods=['GET'])
def get_config():
    """Get system configuration"""
    try:
        config = {
            'sound_classes': FuzzyLogicClassifier.SOUND_CLASSES,
            'sample_rate': feature_extractor.sr,
            'n_mfcc': feature_extractor.n_mfcc,
            'max_file_size_mb': MAX_FILE_SIZE / (1024 * 1024),
            'supported_formats': list(ALLOWED_EXTENSIONS)
        }
        return jsonify(config), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/clear_log', methods=['POST'])
def clear_log():
    """Clear prediction log"""
    try:
        global prediction_log
        prediction_log = []
        return jsonify({'message': 'Prediction log cleared'}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Sound Recognition System - Backend")
    print("=" * 50)
    print("Starting Flask server...")
    print("Available endpoints:")
    print("  POST /classify - Classify audio")
    print("  POST /train - Train with GA")
    print("  GET  /predictions - Get prediction log")
    print("  GET  /config - Get configuration")
    print("  GET  /health - Health check")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
