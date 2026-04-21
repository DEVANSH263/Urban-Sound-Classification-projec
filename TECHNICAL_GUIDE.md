# Technical Architecture & Developer Guide

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND (Browser)                       │
│  HTML/CSS/JS - Vanilla (no frameworks)                      │
│  - Audio upload & microphone recording                      │
│  - Real-time UI updates                                     │
│  - Fetch API for backend communication                      │
└────────────────┬────────────────────────────────────────────┘
                 │ HTTP REST API (CORS enabled)
                 │ Port 5000
┌────────────────▼────────────────────────────────────────────┐
│                 BACKEND (Flask Server)                      │
│  /classify   → Audio → Features → Fuzzy → Results          │
│  /train      → Training Data → GA → Optimized Params       │
│  /predictions → Logs                                       │
└─────────────────────────────────────────────────────────────┘
         │              │                 │
         ▼              ▼                 ▼
    ┌────────┐  ┌──────────┐   ┌─────────────┐
    │Feature │  │  Fuzzy   │   │  Genetic    │
    │Extract │  │  Logic   │   │ Algorithm   │
    │(MFCC)  │  │          │   │             │
    └────────┘  └──────────┘   └─────────────┘
```

---

## Module Breakdown

### 1. feature_extraction.py

**Classes**:
```python
class FeatureExtractor:
    __init__(sr=22050, n_mfcc=13)
    extract_mfcc(audio_path) → np.ndarray
    extract_all_features(audio_path) → Dict
    create_feature_vector(features) → np.ndarray
    extract_fuzzy_features(audio_path) → Dict
```

**Key Functions**:

#### `extract_mfcc(audio_path)`
- Loads audio using Librosa
- Computes MFCC using Mel filterbank
- Returns shape: (n_mfcc, time_frames)
- Time complexity: O(n log n) for FFT

#### `extract_fuzzy_features(audio_path)`
- Extracts 4 normalized features: pitch, energy, noisiness, spectral
- All values clipped to [0, 1] range
- Returns: Dict with keys {'pitch', 'energy', 'noisiness', 'spectral_feature', 'mfcc_vector'}

**Audio Processing Pipeline**:
```
Audio File (.wav)
    ↓
Load with Librosa (sr=22050 Hz)
    ↓
Compute MFCC (13 coefficients)
    ↓
Compute Spectral Features (Centroid, Rolloff, etc.)
    ↓
Normalize to [0, 1]
    ↓
Return feature vector
```

**Dependencies**: librosa, numpy

---

### 2. fuzzy_logic.py

**Classes**:
```python
@dataclass
class FuzzyMembership:
    low_center: float
    low_width: float
    medium_center: float
    medium_width: float
    high_center: float
    high_width: float

class FuzzyLogicClassifier:
    __init__()
    triangular_membership(x, center, width) → float
    get_membership(value, feature, level) → float
    evaluate_rule(features, rule) → float
    classify(features) → Tuple[str, float, Dict]
```

**Membership Function**:
```python
def triangular_membership(x, center, width):
    distance = abs(x - center)
    if distance >= width:
        return 0.0
    return 1.0 - (distance / width)
```

**Rule Structure**:
```python
{
    'conditions': [('feature_name', 'linguistic_level'), ...],
    'class': 'sound_class_name',
    'weight': 0.0-1.0  # Rule confidence
}
```

**Classification Algorithm**:
```
For each rule:
    1. For each condition:
        - Get membership degree from fuzzy function
        - Apply AND operation (MIN)
    2. Multiply by rule weight
    3. Store result for sound class

Aggregate: Take MAX membership for each class
Normalize: Divide by max to get [0, 1] confidences
Output: Class with highest confidence
```

**Key Methods**:

#### `classify(features)`
- Input: Dict with keys ['pitch', 'energy', 'noisiness', 'spectral_feature']
- Process: Evaluate all rules, aggregate results
- Output: (predicted_class, confidence, class_confidences)
- Time complexity: O(n_rules × n_conditions) ≈ O(1) for fixed rules

---

### 3. genetic_algorithm.py

**Classes**:
```python
class Individual:
    genes: np.ndarray (size=24)
    fitness: float
    mutate(mutation_rate, mutation_std)
    copy() → Individual

class GeneticAlgorithm:
    __init__(fuzzy_classifier, population_size=20, generations=50)
    genes_to_fuzzy_params(genes) → Dict
    evaluate_fitness(individual, training_data) → float
    selection() → Tuple[Individual, Individual]
    crossover(parent1, parent2) → Tuple[Individual, Individual]
    evolve(training_data) → Dict
```

**Chromosome Encoding**:
```
genes = [
    pitch_center, pitch_width_low, pitch_center_med, pitch_width_med, pitch_center_high, pitch_width_high,
    energy_center, energy_width_low, ...,
    noisiness_center, ...,
    spectral_center, ...
]

Total: 4 features × 6 parameters = 24 genes
```

**Genetic Operations**:

#### Selection (Tournament)
```python
def selection():
    # Pick 3 random individuals
    # Return the best one (repeat twice)
    # Preserves good solutions
```

#### Crossover (Uniform)
```python
def crossover(parent1, parent2):
    # For each gene:
    #   50% chance from parent1
    #   50% chance from parent2
    # Combines good genes from both parents
```

#### Mutation (Gaussian)
```python
def mutate(mutation_rate=0.1, mutation_std=0.05):
    # For each gene:
    #   10% chance to mutate
    #   Add Gaussian noise (μ=0, σ=0.05)
    #   Clip to [0.01, 0.99]
    # Explores nearby parameter space
```

**Evolution Loop**:
```
Generation 1:
  ├─ Evaluate fitness: Test all individuals
  ├─ Selection: Tournament picks parents
  ├─ Crossover: Create offspring
  ├─ Mutation: Add diversity
  └─ Elitism: Keep top 10% → Next generation

Generation 2-50:
  └─ Repeat with better population
```

**Fitness Function**:
```python
Fitness = (Correct Predictions / Total Samples) × 100

Example:
- Training data: 30 samples
- Correct: 28
- Fitness = 28/30 × 100 = 93.33%
```

---

### 4. app.py (Flask Backend)

**Endpoints**:

```python
@app.route('/health', methods=['GET'])
# Simple health check
# Response: {"status": "ok", ...}

@app.route('/classify', methods=['POST'])
# Input: multipart/form-data with 'audio' file
# Processing: Extract features → Fuzzy classify
# Output: {predicted_sound, confidence, class_confidences, features, timestamp}

@app.route('/train', methods=['POST'])
# Input: JSON with training_samples
# Processing: Initialize GA → Evolve population
# Output: {best_fitness, fitness_history, generations}

@app.route('/predictions', methods=['GET'])
# Query params: ?limit=100
# Output: {total, predictions: []}

@app.route('/config', methods=['GET'])
# Output: System configuration

@app.route('/clear_log', methods=['POST'])
# Clears prediction log
```

**Request/Response Flow**:

```javascript
// Frontend
POST /classify with FormData
    ↓
[Flask receives multipart data]
    ↓
Save file to /uploads
    ↓
Extract features using FeatureExtractor
    ↓
Classify using FuzzyLogicClassifier
    ↓
Log prediction
    ↓
Delete temp file
    ↓
Return JSON response
    ↓
Frontend displays results
```

**Error Handling**:
```python
- File not provided: 400 Bad Request
- Invalid format: 400 Bad Request
- File too large: 400 Bad Request
- Processing error: 500 Internal Server Error
```

---

## Frontend Architecture

### File Structure

```
index.html
├─ <header> - Title & branding
├─ <nav> - Tab buttons
└─ <main>
    ├─ #predict-tab
    │  ├─ Upload area
    │  ├─ Microphone controls
    │  ├─ Classify button
    │  └─ Results section
    ├─ #train-tab
    │  ├─ CSV upload
    │  ├─ GA parameters
    │  ├─ Train button
    │  └─ Fitness chart
    └─ #logs-tab
       ├─ Refresh button
       ├─ Clear button
       └─ Predictions table
```

### JavaScript Modules

**Configuration**:
```javascript
const API_BASE_URL = 'http://localhost:5000';
let mediaRecorder = null;
let recordedChunks = [];
let selectedAudioFile = null;
```

**Audio Input Handling**:
```javascript
// File input
audioFileInput.addEventListener('change', handleFileSelect)

// Drag and drop
uploadArea.addEventListener('dragover', handleDragOver)
uploadArea.addEventListener('drop', handleDrop)

// Microphone recording
navigator.mediaDevices.getUserMedia({audio: true})
    .then(stream => {
        mediaRecorder = new MediaRecorder(stream)
        mediaRecorder.start()
    })
```

**API Communication**:
```javascript
async function classify(audioFile) {
    const formData = new FormData()
    formData.append('audio', audioFile)
    
    const response = await fetch(`${API_BASE_URL}/classify`, {
        method: 'POST',
        body: formData
    })
    
    const result = await response.json()
    displayResults(result)
}
```

**CSV Parsing**:
```javascript
async function parseCSV(file) {
    const text = await file.text()
    const lines = text.trim().split('\n')
    
    // Parse each line into feature objects
    return lines.slice(1).map(line => {
        const [pitch, energy, noisiness, spectral, label] = line.split(',')
        return {pitch, energy, noisiness, spectral_feature: spectral, true_label: label}
    })
}
```

**Chart Drawing** (Canvas):
```javascript
function plotFitnessHistory(bestFitness, avgFitness) {
    const canvas = document.getElementById('fitnessChart')
    const ctx = canvas.getContext('2d')
    
    // Set canvas size, draw axes, plot lines
    // Best fitness: blue line (#6366f1)
    // Average fitness: purple dashed line (#8b5cf6)
}
```

### CSS Architecture

**Design System**:
```css
:root {
    --primary-color: #6366f1
    --secondary-color: #8b5cf6
    --success-color: #10b981
    --danger-color: #ef4444
}
```

**Layout Pattern**:
- Flexbox for 1D layouts (navigation, buttons)
- CSS Grid for 2D layouts (features grid, tables)
- Responsive breakpoints: 1200px, 768px, 480px

**Animations**:
- Fade-in: 0.3s ease
- Spin (loader): 1s linear infinite
- Slide-in (alerts): 0.3s ease

---

## Data Flow Examples

### Classification Flow

```
User Action: Upload audio.wav
             ↓
JavaScript:  Create FormData with file
             ↓
Fetch API:   POST /classify
             ↓
Flask:       Receive multipart data
             ↓
Backend:     1. Save to /uploads/audio_12345.wav
                ↓
             2. FeatureExtractor.extract_fuzzy_features()
                - Load with librosa
                - Compute MFCC, ZCR, Spectral, Energy
                - Normalize to [0,1]
                ↓
                Returns: {pitch, energy, noisiness, spectral_feature}
                ↓
             3. FuzzyLogicClassifier.classify(features)
                - Fuzzify input
                - Evaluate 6 rules
                - Aggregate results
                ↓
                Returns: (class, confidence, confidences)
                ↓
             4. Log prediction
             5. Delete temporary file
             ↓
             6. Return JSON response
             ↓
Frontend:    Receive response
             ↓
JavaScript:  displayResults()
             - Update predicted label
             - Animate confidence gauge
             - Display feature values
             - Show class confidences
             ↓
User:        See results!
```

### Training Flow

```
User Action: Upload training.csv + Click "Start GA Training"
             ↓
JavaScript:  1. parseCSV() → Array of feature samples
             ↓
Fetch API:   POST /train with JSON
             ↓
Flask:       1. Validate training data
             ↓
             2. GeneticAlgorithm.evolve(training_data)
             
                Loop 50 times:
                  ├─ evaluate_fitness() for each individual
                  ├─ selection() → pick parents
                  ├─ crossover() → create offspring
                  ├─ mutate() → add variation
                  ├─ elitism() → keep best 10%
                  └─ Track best_fitness history
             ↓
             3. apply_best_solution()
                - Convert best genes to fuzzy params
                - Update FuzzyLogicClassifier
             ↓
             4. Return results JSON
             ↓
Frontend:    1. Receive results
             2. Plot fitness history chart
             3. Display best fitness & generations
             ↓
User:        See GA progress!
```

---

## Performance Considerations

### Bottlenecks

1. **Feature Extraction** (~100-500ms)
   - Bottleneck: STFT computation in Librosa
   - Optimization: Precompute on longer audio files

2. **GA Training** (~30-60s for 50 gen × 20 pop)
   - Bottleneck: Evaluating fitness on all individuals
   - Optimization: Parallel evaluation with multiprocessing

3. **UI Responsiveness**
   - Bottleneck: Loading spinner animation
   - Solution: Already handled with CSS animations

### Memory Usage

- Feature vector: ~100 bytes
- Audio file (1 min @ 22kHz): ~2.5 MB
- Population of 20: ~10 KB (just genes)
- Backend process: ~150-200 MB

---

## Extension Points

### 1. Add ML Model Ensemble
```python
# In app.py
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)

# In /classify endpoint
ml_prediction = rf_model.predict(feature_vector)
fuzzy_prediction = fuzzy_classifier.classify(features)

# Ensemble prediction
final_prediction = voting_classifier([ml_prediction, fuzzy_prediction])
```

### 2. Add Database for Predictions
```python
# Use SQLAlchemy for ORM
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy(app)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.now)
    audio_hash = db.Column(db.String(64))
    predicted_class = db.Column(db.String(20))
    confidence = db.Column(db.Float)
```

### 3. Add Model Persistence
```python
import joblib

# Save trained fuzzy classifier
joblib.dump(fuzzy_classifier, 'models/fuzzy_model.pkl')

# Load on startup
fuzzy_classifier = joblib.load('models/fuzzy_model.pkl')
```

### 4. Add Real-time Web Socket
```python
from flask_socketio import SocketIO

socketio = SocketIO(app, cors_allowed_origins="*")

@socketio.on('classify')
def handle_classify(data):
    # Real-time prediction updates
    emit('result', result)
```

---

## Testing

### Unit Test Example
```python
import unittest
from feature_extraction import FeatureExtractor

class TestFeatureExtraction(unittest.TestCase):
    def setUp(self):
        self.extractor = FeatureExtractor()
    
    def test_extract_fuzzy_features(self):
        features = self.extractor.extract_fuzzy_features('test_audio.wav')
        self.assertIn('pitch', features)
        self.assertTrue(0 <= features['pitch'] <= 1)

if __name__ == '__main__':
    unittest.main()
```

---

## Deployment

### Local Deployment (Development)
```bash
cd backend
python app.py
# OR with Gunicorn (production)
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY backend/ .
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

---

**End of Technical Guide**

