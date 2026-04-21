# QUICK START GUIDE

## 3-Minute Setup

### Step 1: Install Dependencies (2 min)
```bash
cd backend
pip install -r ../requirements.txt
```

### Step 2: Start Backend (30 sec)
```bash
python app.py
```
You should see:
```
Running on http://0.0.0.0:5000
```

### Step 3: Open Frontend (30 sec)
- Option A: Double-click `frontend/index.html`
- Option B: Open in browser: `file:///path/to/SC/frontend/index.html`

---

## Testing Without Audio Files

### Quick Test 1: Health Check
```bash
curl http://localhost:5000/health
```
Expected: `{"status": "ok", "message": "Sound Recognition System is running"}`

### Quick Test 2: View Configuration
```bash
curl http://localhost:5000/config
```

---

## Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: librosa` | `pip install librosa` |
| `Port 5000 already in use` | `python app.py --port 5001` |
| CORS error in browser | Ensure backend runs on `localhost:5000` |
| Microphone not working | Browser needs HTTPS or localhost access |

---

## Next Steps

1. **Try Recording**: Click "Start Recording" button → speak → Click "Predict Sound"
2. **Try Training**: Use sample data in `data/sample_training_data.csv`
3. **Create Test Data**: Record 5+ samples per sound class
4. **Optimize**: Run GA training to improve accuracy

---

## Project Summary

- **Backend**: Flask REST API (Python)
- **Frontend**: Vanilla HTML/CSS/JS (no frameworks)
- **ML**: MFCC feature extraction
- **AI**: Fuzzy Logic + Genetic Algorithm
- **Status**: Ready to use! ✅

Good luck! 🎵
