# Sound Recognition System using Soft Computing

## Overview

A complete end-to-end **mini project** demonstrating the integration of **Machine Learning**, **Fuzzy Logic**, and **Genetic Algorithm** for sound recognition and classification. This system is designed as a practical learning tool for final-year Soft Computing courses.

### Key Features
- 🎤 **Audio Input**: Upload .wav/.mp3 files or record via microphone
- 🧠 **MFCC Feature Extraction**: Mel-Frequency Cepstral Coefficients for audio analysis
- 🎵 **Fuzzy Logic Classification**: Uncertainty-aware sound classification (**10 UrbanSound8K classes**)
- 🧬 **Genetic Algorithm Optimization**: Auto-optimize fuzzy parameters for better accuracy
- 📊 **Web UI**: Clean, responsive interface using vanilla HTML/CSS/JavaScript
- 📈 **Visualization**: Real-time fitness history charts and confidence gauges
- 📚 **UrbanSound8K Integration**: Full support for comprehensive urban sound dataset (~8,732 files)

---

## Project Structure

```
project/
├── backend/
│   ├── app.py                    # Flask REST API server
│   ├── feature_extraction.py     # MFCC & audio feature extraction
│   ├── fuzzy_logic.py            # Fuzzy inference system
│   ├── genetic_algorithm.py      # GA for parameter optimization
│   └── uploads/                  # Temporary audio storage
│
├── frontend/
│   ├── index.html                # Main UI
│   ├── style.css                 # Responsive styling
│   └── script.js                 # Client-side logic & API calls
│
├── models/                       # Trained model storage (optional)
├── data/                         # Training data samples
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Technical Architecture

### 1. Machine Learning Layer

**Purpose**: Extract meaningful features from raw audio

**Components**:
- **MFCC (Mel-Frequency Cepstral Coefficients)**
  - Mimics human hearing perception
  - Non-linear mel-scale frequency mapping
  - Extract 13 MFCC coefficients per frame
  
- **Additional Features**:
  - Zero Crossing Rate (ZCR) - measure of noisiness
  - Spectral Centroid - frequency center of mass
  - Spectral Rolloff - bandwidth indicator
  - RMS Energy - loudness measure
  - Chroma STFT - pitch-based features

**Libraries**: Librosa, NumPy, Scikit-learn

```python
# Feature extraction example
from feature_extraction import FeatureExtractor

extractor = FeatureExtractor(sr=22050, n_mfcc=13)
features = extractor.extract_fuzzy_features('audio.wav')
# Output: pitch, energy, noisiness, spectral_feature (all normalized to [0,1])
```

---

### 2. Fuzzy Logic Layer

**Purpose**: Handle uncertainty in sound classification

**Concept**:
- Instead of hard classification (100% dog_bark), fuzzy logic assigns **degrees of membership**
- Each feature (pitch, energy, noisiness, spectral) has membership functions for linguistic terms
- Membership functions: LOW, MEDIUM, HIGH

**Membership Function** (Triangular):
```
μ(x) = {
    0,                          if |x - c| ≥ w
    1 - |x - c| / w,           otherwise
}
where c = center, w = width
```

**Classification Process**:
1. **Fuzzification**: Convert crisp input to fuzzy membership degrees
2. **Rule Engine**: Apply fuzzy rules (e.g., "IF energy IS high AND pitch IS high THEN dog_bark")
3. **Aggregation**: Combine rule outputs using MAX operator
4. **Output**: Confidence scores for each sound class

**Example Rule**:
```
IF energy = HIGH AND pitch = HIGH
THEN dog_bark (weight = 0.9)
```

**Advantages**:
- ✅ Handles uncertainty and vagueness
- ✅ Intuitive rule design
- ✅ Interpretable results
- ✅ No need for large labeled datasets

**Implementation** (`fuzzy_logic.py`):
```python
classifier = FuzzyLogicClassifier()
predicted_class, confidence, all_confidences = classifier.classify(features)
```

---

### 3. Genetic Algorithm Layer

**Purpose**: Optimize fuzzy membership function parameters

**Problem**: How to choose optimal membership function centers and widths?

**GA Solution**:
1. **Representation**: Each chromosome = fuzzy parameters (24 genes for 4 features × 6 params)
   ```
   Genes: [pitch_params (6), energy_params (6), noisiness_params (6), spectral_params (6)]
   ```

2. **Fitness Function**:
   ```
   F = (Correct Predictions / Total Samples) × 100
   ```

3. **Genetic Operators**:
   - **Selection**: Tournament selection (best 3 compete)
   - **Crossover**: Uniform crossover (each gene from random parent)
   - **Mutation**: Gaussian noise addition (~5% per gene)
   - **Elitism**: Top 10% individuals survive to next generation

4. **Evolution Loop**:
   ```
   For each generation:
     - Evaluate fitness of all individuals
     - Select top performers
     - Create offspring via crossover & mutation
     - Replace weakest individuals
     - Track best fitness
   ```

**Fitness Evolution Example**:
```
Generation 1:  Best Fitness = 65%
Generation 10: Best Fitness = 78%
Generation 50: Best Fitness = 92%
```

**Implementation** (`genetic_algorithm.py`):
```python
ga = GeneticAlgorithm(fuzzy_classifier, population_size=20, generations=50)
result = ga.evolve(training_data)
best_fitness = result['best_fitness']
```

---

### 4. Backend REST API (Flask)

**Endpoints**:

#### `POST /classify`
Classify uploaded audio file
```bash
curl -X POST -F "audio=@sound.wav" http://localhost:5000/classify
```

**Response**:
```json
{
  "predicted_sound": "dog_bark",
  "confidence": 0.92,
  "class_confidences": {
    "dog_bark": 0.92,
    "siren": 0.05,
    "rain": 0.02,
    "speech": 0.01,
    "music": 0.00,
    "traffic": 0.00
  },
  "features": {
    "pitch": 0.65,
    "energy": 0.78,
    "noisiness": 0.34,
    "spectral_feature": 0.56
  },
  "timestamp": "2026-04-20T10:30:45.123456"
}
```

#### `POST /train`
Train fuzzy parameters using genetic algorithm
```bash
curl -X POST -H "Content-Type: application/json" \
  -d @training_data.json \
  http://localhost:5000/train
```

**Input Format**:
```json
{
  "training_samples": [
    {"pitch": 0.7, "energy": 0.8, "noisiness": 0.3, "spectral_feature": 0.6, "true_label": "dog_bark"},
    ...
  ]
}
```

**Response**:
```json
{
  "best_fitness": 92.5,
  "fitness_history": [65.0, 72.3, 81.5, ..., 92.5],
  "avg_fitness_history": [60.2, 70.1, 79.3, ..., 88.4],
  "generations": 50,
  "message": "Training completed successfully"
}
```

#### `GET /predictions`
Get prediction log
```bash
curl http://localhost:5000/predictions?limit=10
```

#### `GET /config`
Get system configuration

#### `POST /clear_log`
Clear prediction log

---

### 5. Frontend UI

**Technology**: Vanilla HTML/CSS/JavaScript (NO frameworks)

**Features**:
1. **Predict Tab**
   - Audio upload with drag-and-drop
   - Microphone recording
   - Real-time classification results
   - Confidence visualization
   - Feature value display

2. **Train Tab**
   - CSV file upload for training data
   - GA parameter configuration
   - Fitness history chart (canvas-based)
   - Training progress indicator

3. **Logs Tab**
   - Prediction history table
   - Refresh and clear logs

4. **Responsive Design**
   - CSS Grid & Flexbox
   - Mobile-friendly (480px - 1200px+)
   - Smooth animations

---

## 🎵 UrbanSound8K Dataset Integration

The system is **fully integrated** with the **UrbanSound8K dataset** - a comprehensive urban sound classification dataset with 8,732 audio files.

### Supported Sound Classes (10)

✅ **All UrbanSound8K classes supported:**
- 🐕 Dog Bark
- 🚨 Siren  
- 🚗 Car Horn
- 🔨 Drilling
- 💥 Gunshot
- 🔧 Engine Idling
- 👶 Children Playing
- ❄️ Air Conditioner
- 🎶 Street Music
- 🔩 Jackhammer

**See [URBANSOUND8K_GUIDE.md](URBANSOUND8K_GUIDE.md) for complete dataset documentation & integration instructions**

---

## Sound Classification Categories (Legacy - 6 Classes)

The system originally classified 6 sound types (still supported):

| Sound | Characteristics | Rules |
|-------|-----------------|-------|
| 🐕 **Dog Bark** | High energy, high pitch | IF energy=HIGH AND pitch=HIGH |
| 🚨 **Siren** | High energy, high pitch, med noise | IF energy=HIGH AND pitch=HIGH AND noise=MED |
| 🌧️ **Rain** | Low-med energy, low pitch, high noise | IF energy=LOW AND noise=HIGH |
| 🗣️ **Speech** | Medium energy, med pitch, low noise | IF energy=MED AND pitch=MED AND noise=LOW |
| 🎵 **Music** | High energy, varied pitch, low noise | IF energy=HIGH AND noise=LOW |
| 🚗 **Traffic** | High energy, low pitch, high noise | IF energy=HIGH AND pitch=LOW AND noise=HIGH |

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Modern web browser (Chrome, Firefox, Edge, Safari)

### Step 1: Install Python Dependencies

```bash
# Navigate to project directory
cd SC

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Start Backend Server

```bash
# Navigate to backend directory
cd backend

# Run Flask app
python app.py
```

**Output**:
```
==================================================
Sound Recognition System - Backend
==================================================
Starting Flask server...
Available endpoints:
  POST /classify - Classify audio
  POST /train - Train with GA
  GET  /predictions - Get prediction log
  GET  /config - Get configuration
  GET  /health - Health check
==================================================
 * Running on http://0.0.0.0:5000
```

### Step 3: Open Frontend in Browser

Open `frontend/index.html` in your web browser:
```bash
# Option 1: Direct file open
open frontend/index.html

# Option 2: Use Python simple server (better for CORS)
cd frontend
python -m http.server 8000
# Then visit http://localhost:8000
```

### Step 4: Test the System

1. **Classification Test**:
   - Upload a .wav file or record audio
   - Click "Predict Sound"
   - View results and confidence scores

2. **Training Test** (optional):
   - Prepare CSV file: `pitch,energy,noisiness,spectral_feature,true_label`
   - Upload to Train tab
   - Monitor GA progress
   - Watch fitness improve over generations

---

## Sample Training Data Format

**CSV File Example** (`data/training_samples.csv`):
```csv
pitch,energy,noisiness,spectral_feature,true_label
0.75,0.85,0.25,0.65,dog_bark
0.68,0.88,0.30,0.58,dog_bark
0.70,0.82,0.22,0.61,dog_bark
0.35,0.15,0.92,0.42,rain
0.32,0.12,0.88,0.38,rain
0.38,0.18,0.95,0.45,rain
0.55,0.60,0.15,0.52,speech
0.52,0.58,0.12,0.50,speech
```

---

## Understanding the System Workflow

```
┌─────────────────────────────────────────────────────┐
│                 USER UPLOADS AUDIO                   │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│           1. FEATURE EXTRACTION (ML)                │
│   - Load audio with Librosa                         │
│   - Compute MFCC (13 coefficients)                  │
│   - Extract: ZCR, Spectral Centroid, Energy, etc.   │
│   - Normalize to [0, 1] range                       │
└────────────────────┬────────────────────────────────┘
                     ↓
        ┌────────────────────────────┐
        │  Extracted Features:       │
        │  pitch: 0.72               │
        │  energy: 0.85              │
        │  noisiness: 0.28           │
        │  spectral: 0.64            │
        └────────────────┬───────────┘
                         ↓
┌─────────────────────────────────────────────────────┐
│      2. FUZZIFICATION (Fuzzy Logic)                 │
│   Apply triangular membership functions:            │
│   μ_low(0.72) = 0.0                                 │
│   μ_medium(0.72) = 0.45                             │
│   μ_high(0.72) = 0.95                               │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│      3. RULE EVALUATION (Fuzzy Rules)               │
│   Rule1: IF energy=HIGH AND pitch=HIGH → dog_bark   │
│           Firing strength: min(0.85, 0.95) = 0.85   │
│   Rule2: IF energy=HIGH AND pitch=LOW → traffic     │
│           Firing strength: min(0.85, 0.05) = 0.05   │
│   ... (evaluate all 6 rules)                        │
└────────────────────┬────────────────────────────────┘
                     ↓
        ┌─────────────────────────────┐
        │ Aggregated Confidences:     │
        │ dog_bark: 0.92              │
        │ siren: 0.15                 │
        │ rain: 0.05                  │
        │ speech: 0.02                │
        │ music: 0.01                 │
        │ traffic: 0.08               │
        └────────────┬────────────────┘
                     ↓
        ┌──────────────────────────┐
        │  PREDICTION RESULT:      │
        │  Class: DOG_BARK         │
        │  Confidence: 92%         │
        └──────────────────────────┘
```

---

## Genetic Algorithm Training Workflow

```
┌─────────────────────────────────────────────────────┐
│           USER UPLOADS TRAINING DATA                │
│     (labeled audio features with sound labels)      │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│    1. INITIALIZE POPULATION (GA Generation 0)       │
│    - Create 20 random individuals (fuzzy params)    │
│    - Each has 24 genes (6 params × 4 features)      │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│    2. EVALUATE FITNESS                              │
│    - Set fuzzy params from genes                    │
│    - Test on training samples                       │
│    - Count correct predictions                      │
│    - Fitness = (Correct/Total) × 100                │
│                                                     │
│    Example: 18/20 correct = 90% fitness             │
└────────────────────┬────────────────────────────────┘
                     ↓
        ┌──────────────────────────────┐
        │ Generation 1:                │
        │ Best Fitness: 78%            │
        │ Avg Fitness: 72%             │
        └────────────┬─────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│    3. GENETIC OPERATIONS                            │
│    - Selection: Tournament (best 3)                 │
│    - Crossover: Uniform (genes from parents)        │
│    - Mutation: Gaussian noise (+/- 5%)              │
│    - Elitism: Top 10% survive                       │
│    - Create new population of 20                    │
└────────────────────┬────────────────────────────────┘
                     ↓
        ┌──────────────────────────────┐
        │ Generation 2:                │
        │ Best Fitness: 82% ↑          │
        │ Avg Fitness: 76% ↑           │
        └────────────┬─────────────────┘
                     ↓
                  ... iterations ...
                     ↓
        ┌──────────────────────────────┐
        │ Generation 50:               │
        │ Best Fitness: 94% ↑↑↑        │
        │ Avg Fitness: 91% ↑↑↑         │
        └────────────┬─────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│    4. APPLY BEST SOLUTION                           │
│    - Extract best individual's genes                │
│    - Convert to fuzzy parameters                    │
│    - Update fuzzy classifier                        │
│    - Ready for inference!                           │
└─────────────────────────────────────────────────────┘
```

---

## How Fuzzy Logic Works (Example)

### Input
Audio features extracted: `pitch=0.72, energy=0.85, noisiness=0.28, spectral=0.64`

### Membership Functions
```
For feature "pitch":
  μ_LOW(x) = triangular with center=0.2, width=0.1
  μ_MED(x) = triangular with center=0.5, width=0.15
  μ_HIGH(x) = triangular with center=0.8, width=0.1

For x=0.72:
  μ_LOW(0.72) = 0.0 (too far from 0.2)
  μ_MED(0.72) = 0.47 (somewhat close to 0.5)
  μ_HIGH(0.72) = 0.80 (close to 0.8)
```

### Rule Firing
```
Rule: IF energy=HIGH AND pitch=HIGH THEN dog_bark (weight=0.9)

Membership degrees:
  energy=0.85 → μ_HIGH(0.85) = 0.95
  pitch=0.72 → μ_HIGH(0.72) = 0.80

Rule firing = min(0.95, 0.80) × 0.9 = 0.72
Confidence for dog_bark += 0.72
```

### Why Fuzzy Logic?
- 🎯 **Handles ambiguity**: A sound can partially belong to multiple classes
- 🧠 **Interpretable**: Rules are readable ("IF energy is HIGH AND pitch is HIGH")
- 📊 **Confidence scores**: See degrees of membership, not just yes/no
- ⚡ **Fast inference**: No need for training on large datasets

---

## Key Implementation Details

### Feature Normalization
Features are normalized to [0, 1] to work with fuzzy membership functions:
```python
pitch = spectral_centroid / sample_rate  # Normalized frequency ratio
energy = rms_power × 10  # Scaled energy
noisiness = zero_crossing_rate × 2  # Scaled ZCR
spectral = mean_mfcc / 100  # Scaled MFCC average
```

### Membership Function Optimization
GA optimizes 6 parameters per feature:
```python
[low_center, low_width, medium_center, medium_width, high_center, high_width]
```

Valid ranges:
- Centers: [0.1, 0.9]
- Widths: [0.01, 0.3]

### API Communication
Frontend uses `fetch()` API with CORS to communicate with Flask backend:
```javascript
const response = await fetch('http://localhost:5000/classify', {
    method: 'POST',
    body: formData
});
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'librosa'"
**Solution**:
```bash
pip install librosa
```

### Issue: CORS error in browser console
**Solution**:
Flask CORS is enabled in `app.py`. Ensure backend runs on `http://localhost:5000`

### Issue: "Address already in use" error
**Solution**:
```bash
# Find process using port 5000
lsof -i :5000  # macOS/Linux
netstat -ano | findstr :5000  # Windows

# Kill process or use different port
python app.py --port 5001
```

### Issue: Audio file not recognized
**Solution**:
- Ensure file is .wav or .mp3 format
- Maximum file size: 10 MB
- Try re-encoding with: `ffmpeg -i input.mp3 -acodec pcm_s16le -ar 22050 output.wav`

---

## Performance Metrics

### Classification Speed
- Feature extraction: ~100-500ms (depends on audio length)
- Fuzzy inference: ~1-5ms
- Total latency: <1 second for typical audio files

### GA Training Speed
- 50 generations × 20 population: ~30-60 seconds
- Depends on training data size
- Intel i5 / 8GB RAM: baseline estimate

### Memory Usage
- Backend process: ~150-200 MB
- Frontend: <50 MB
- Per audio file: ~2-5 MB (temporary)

---

## Extending the System

### Add New Sound Classes
1. **Update `FuzzyLogicClassifier.SOUND_CLASSES`** in `fuzzy_logic.py`
2. **Add new fuzzy rules** in `_initialize_rules()`
3. **Collect training data** for new class
4. **Retrain GA** with expanded dataset

### Improve Classification Accuracy
1. **Increase training samples**: Collect more labeled audio
2. **Add features**: Implement MFCCs derivatives (delta MFCC)
3. **Tune GA parameters**: Increase generations, population size
4. **Optimize membership functions**: Manually or through GA

### Integration with ML Models
Add baseline Random Forest/SVM for comparison:
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Train alongside fuzzy classifier
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# Compare predictions
fuzzy_pred = fuzzy_classifier.classify(features)
ml_pred = rf_model.predict(features_vector)
```

---

## Educational Value

This project demonstrates:

✅ **Machine Learning**: Feature extraction, pattern recognition
✅ **Fuzzy Logic**: Handling uncertainty, membership functions, rule-based systems
✅ **Genetic Algorithms**: Evolutionary optimization, fitness functions
✅ **Web Development**: REST APIs, client-server architecture, UI/UX
✅ **Signal Processing**: Audio features, spectral analysis
✅ **Software Engineering**: Modular design, error handling, documentation

---

## References & Further Reading

- **MFCC**: Huang et al., "Spoken Language Processing" (2001)
- **Fuzzy Logic**: Klir & Yuan, "Fuzzy Sets and Fuzzy Logic" (1995)
- **GA**: Goldberg, "Genetic Algorithms in Search, Optimization & ML" (1989)
- **Librosa Docs**: https://librosa.org/
- **Flask Docs**: https://flask.palletsprojects.com/

---

## License

This project is provided as-is for educational purposes.

---

## Support

For issues or questions:
1. Check troubleshooting section above
2. Verify all dependencies installed: `pip list`
3. Test backend: `curl http://localhost:5000/health`
4. Check browser console for errors (F12 → Console)

---

**Happy Learning! 🎵🧠🧬**

