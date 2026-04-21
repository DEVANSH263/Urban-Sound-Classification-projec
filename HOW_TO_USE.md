# How to Use the Sound Recognition System

## After Installation & Startup

### ✅ Prerequisites Met:
- ✅ Python dependencies installed (see README)
- ✅ Backend running on http://localhost:5000
- ✅ Frontend opened in web browser

---

## 🎤 Using the Predict Tab

### Method 1: Upload Audio File

1. **Click the upload area** or **drag-and-drop** a .wav/.mp3 file
2. File info appears below
3. Click **"🔍 Predict Sound"** button
4. Wait for processing (1-3 seconds)
5. **View Results**:
   - Predicted sound label
   - Confidence gauge (visual progress bar)
   - Exact confidence percentage
   - 4 feature values extracted
   - Breakdown of all sound class probabilities
   - Prediction timestamp

### Method 2: Record from Microphone

1. Click **"🎙️ Start Recording"** button
2. Browser will request microphone permission (click Allow)
3. Speak or make the sound you want to classify (3-10 seconds)
4. Click **"⏹️ Stop Recording"** button
5. Click **"▶️ Play Recording"** to preview (optional)
6. Click **"🔍 Predict Sound"** button
7. Results appear below

---

## 🧬 Using the Train Tab

### What is Training?

The Genetic Algorithm optimizes the fuzzy logic parameters to improve classification accuracy.

### How to Train:

1. **Prepare Training Data**:
   - Format: CSV file with columns: `pitch, energy, noisiness, spectral_feature, true_label`
   - Example provided: `data/sample_training_data.csv`
   - Need at least 20 samples (5+ per sound class recommended)

2. **Upload CSV File**:
   - Click the upload area
   - Select your training CSV file
   - File info appears

3. **Configure GA Parameters** (optional):
   - Population Size: How many fuzzy parameter sets to evolve (default: 20)
   - Generations: How many iterations (default: 50)
   - Mutation Rate: How much randomness (default: 0.15)
   
   **Recommendation**: Use defaults for first run

4. **Start Training**:
   - Click **"🧬 Start GA Training"** button
   - Watch the progress indicator spin
   - Takes 30-60 seconds typically

5. **View Results**:
   - Best Fitness: Final accuracy achieved
   - Fitness Chart: Shows improvement over generations
   - Higher is better (100% = perfect)

### Understanding the Chart:

```
Fitness (%)
100 │                            ╱╲
 90 │                       ╱────╱  ╲
 80 │                  ╱───╱
 70 │           ╱─────╱
 60 │    ╱──────╱
 50 │───╱
 40 └─────────────────────────
    1   10   20   30   40   50
         Generations
    
    Blue line = Best fitness (improving)
    Purple dashed = Average fitness
```

---

## 📊 Using the Logs Tab

### View Prediction History

1. Click **"📊 Logs"** tab
2. Table shows all predictions made:
   - Timestamp (when prediction was made)
   - Sound class (predicted label)
   - Confidence (accuracy percentage)

### Log Management

- **🔄 Refresh**: Update table with latest predictions
- **🗑️ Clear Logs**: Delete all prediction history (⚠️ irreversible)

---

## 🎯 Understanding Results

### Classification Result Example

```
Predicted Sound:        DOG_BARK
Confidence:             92.3%

Extracted Features:
├─ Pitch:               0.725
├─ Energy:             0.856
├─ Noisiness:          0.284
└─ Spectral:           0.641

Confidence for Each Class:
├─ DOG_BARK:    92.3% ████████████████████░░
├─ SIREN:       5.2%  █░░░░░░░░░░░░░░░░░░░░
├─ RAIN:        1.1%  ░░░░░░░░░░░░░░░░░░░░░
├─ SPEECH:      0.8%  ░░░░░░░░░░░░░░░░░░░░░
├─ MUSIC:       0.3%  ░░░░░░░░░░░░░░░░░░░░░
└─ TRAFFIC:     0.3%  ░░░░░░░░░░░░░░░░░░░░░
```

### What Each Feature Means

| Feature | Range | Meaning |
|---------|-------|---------|
| **Pitch** | 0.0 - 1.0 | Higher = higher frequency content |
| **Energy** | 0.0 - 1.0 | Higher = louder/more intense |
| **Noisiness** | 0.0 - 1.0 | Higher = more random/noisy |
| **Spectral** | 0.0 - 1.0 | Frequency distribution indicator |

---

## 💡 Tips for Best Results

### Audio Recording Tips
- ✅ Use clean audio (minimize background noise)
- ✅ Record 3-10 seconds of sound
- ✅ Position microphone 6-12 inches away
- ✅ Avoid echo (don't record in empty rooms)
- ✅ Use .wav format for best quality

### Training Tips
- ✅ Collect balanced samples (equal for each class)
- ✅ Use variety in recordings (different speakers, volumes)
- ✅ At least 20 samples per class recommended
- ✅ Run training multiple times (GA has randomness)
- ✅ Higher generation count = better optimization (but slower)

### Classification Tips
- ✅ Use similar audio quality as training data
- ✅ Sounds with clear characteristics classify better
- ✅ Confidence < 70% might be uncertain
- ✅ Check featured values match expected patterns

---

## ⚠️ Common Issues & Solutions

### Issue: "No audio file provided"
**Solution**: Make sure you upload or record audio before clicking Predict

### Issue: Low confidence results
**Solution**: 
- The sound might be unclear or mixed
- Try re-recording with better quality
- Train the model with more samples

### Issue: "Connection refused" error
**Solution**: 
- Make sure backend is running (`python app.py`)
- Check backend is on http://localhost:5000
- Refresh browser page

### Issue: Microphone not working
**Solution**:
- Allow browser microphone permission
- Use HTTPS or localhost (security requirement)
- Try different browser (Chrome/Firefox usually best)

### Issue: CSV upload fails
**Solution**:
- Ensure CSV format: `pitch,energy,noisiness,spectral_feature,true_label`
- No empty lines or invalid characters
- Use comma separator (not semicolon)

---

## 📈 Typical Workflow

### Day 1: Explore the System
```
1. Start backend server
2. Open frontend
3. Record a dog bark sound
4. Click Predict → See results
5. Explore Logs tab
6. Review this guide
```

### Day 2: Try Training
```
1. Use sample_training_data.csv
2. Start GA training (default params)
3. Monitor fitness improvement
4. View final chart
5. Make new predictions
6. Compare to before training
```

### Day 3+: Custom Training
```
1. Record your own audio samples
2. Convert to feature CSV format
3. Upload & train
4. Improve accuracy over iterations
5. Analyze which features matter most
6. Extend with new sound classes
```

---

## 🔬 Explaining the Science to Others

### How Fuzzy Logic Works
"Instead of saying 'this is definitely a dog' (yes/no), fuzzy logic says 'this is 92% a dog and 5% a siren' (degrees). This mimics how humans actually classify sounds - rarely perfectly certain!"

### How MFCC Works
"MFCC measures the sound like our ears do. Instead of all frequencies equally, we emphasize frequencies humans hear best (mid-range). 13 numbers summarize the whole sound spectrum."

### How Genetic Algorithm Works
"We start with random guesses for the best classification settings. Then, like evolution, we keep the best performers and mix their traits. Over 50 generations, we evolve better and better classifiers!"

---

## 🎓 Learning Outcomes

After using this system, you'll understand:

✅ **Machine Learning**: How features represent data
✅ **Fuzzy Logic**: How to handle uncertainty mathematically
✅ **Genetic Algorithms**: How evolutionary optimization works
✅ **Audio Processing**: How computers analyze sound
✅ **Web APIs**: How frontend and backend communicate
✅ **User Interface Design**: Responsive, user-friendly design

---

## 🚀 Next Challenges

1. **Extend Sound Classes**: Add 3+ new sound types
2. **Improve Accuracy**: Get > 95% on test set
3. **Add ML Model**: Implement ensemble with SVM
4. **Deploy Online**: Use Docker + AWS
5. **Mobile App**: Convert to React Native

---

## 📖 Where to Learn More

- **README.md**: Complete documentation
- **TECHNICAL_GUIDE.md**: Deep implementation details
- **Code Comments**: Each module has extensive documentation

---

**Happy Exploring! 🎵🧠🧬**

For technical details, see README.md
For setup help, see QUICKSTART.md
For code details, see TECHNICAL_GUIDE.md

