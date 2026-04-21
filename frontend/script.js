/**
 * Sound Recognition System - Frontend JavaScript
 * Handles UI interactions and API communication
 */

// ============================================
// CONFIGURATION
// ============================================

const API_BASE_URL = 'http://localhost:5000';
let mediaRecorder = null;
let recordedChunks = [];
let recordedAudioBlob = null;
let selectedAudioFile = null;

// ============================================
// DOM ELEMENTS
// ============================================

// Audio input
const audioFileInput = document.getElementById('audioFile');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');

// Recording
const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const playBtn = document.getElementById('playBtn');

// Buttons
const classifyBtn = document.getElementById('classifyBtn');
const trainBtn = document.getElementById('trainBtn');

// Tabs
const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

// Loading and results
const loading = document.getElementById('loading');
const resultsSection = document.getElementById('resultsSection');
const trainingLoading = document.getElementById('trainingLoading');
const trainingResults = document.getElementById('trainingResults');

// Results display
const predictedLabel = document.getElementById('predictedLabel');
const confidenceGauge = document.getElementById('confidenceGauge');
const confidenceText = document.getElementById('confidenceText');
const predictionTimestamp = document.getElementById('predictionTimestamp');

// Feature display
const featurePitch = document.getElementById('featurePitch');
const featureEnergy = document.getElementById('featureEnergy');
const featureNoisiness = document.getElementById('featureNoisiness');
const featureSpectral = document.getElementById('featureSpectral');
const classConfidencesContainer = document.getElementById('classConfidencesContainer');

// Training
const trainingFile = document.getElementById('trainingFile');
const populationSize = document.getElementById('populationSize');
const generations = document.getElementById('generations');
const mutationRate = document.getElementById('mutationRate');

// Logs
const refreshLogsBtn = document.getElementById('refreshLogsBtn');
const clearLogsBtn = document.getElementById('clearLogsBtn');
const logsTable = document.getElementById('logsTable');

// Alerts
const errorAlert = document.getElementById('errorAlert');
const successAlert = document.getElementById('successAlert');
const errorMessage = document.getElementById('errorMessage');
const successMessage = document.getElementById('successMessage');

// ============================================
// EVENT LISTENERS - INITIALIZATION
// ============================================

document.addEventListener('DOMContentLoaded', () => {
    setupAudioInput();
    setupRecording();
    setupTabs();
    setupButtons();
    setupAlerts();
    initializeUI();
});

// ============================================
// AUDIO FILE INPUT
// ============================================

function setupAudioInput() {
    // File selection
    audioFileInput.addEventListener('change', (e) => {
        selectedAudioFile = e.target.files[0];
        if (selectedAudioFile) {
            displayFileInfo(selectedAudioFile.name);
            classifyBtn.disabled = false;
            recordedAudioBlob = null;
        }
    });

    // Drag and drop
    const uploadArea = audioFileInput.parentElement;
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--primary-color)';
        uploadArea.style.background = 'rgba(99, 102, 241, 0.1)';
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.borderColor = 'var(--border-color)';
        uploadArea.style.background = 'var(--light-bg)';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--border-color)';
        uploadArea.style.background = 'var(--light-bg)';

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            selectedAudioFile = files[0];
            if (selectedAudioFile.type.includes('audio')) {
                displayFileInfo(selectedAudioFile.name);
                classifyBtn.disabled = false;
                recordedAudioBlob = null;
            } else {
                showError('Please select an audio file');
            }
        }
    });
}

function displayFileInfo(name) {
    fileName.textContent = name;
    fileInfo.style.display = 'block';
}

// ============================================
// MICROPHONE RECORDING
// ============================================

function setupRecording() {
    recordBtn.addEventListener('click', startRecording);
    stopBtn.addEventListener('click', stopRecording);
    playBtn.addEventListener('click', playRecording);
}

// Convert any audio blob to 16-bit PCM WAV using the Web Audio API
async function convertToWav(blob) {
    const arrayBuffer = await blob.arrayBuffer();
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
    audioCtx.close();

    const numChannels = 1; // mono
    const sampleRate = audioBuffer.sampleRate;
    const samples = audioBuffer.getChannelData(0); // use channel 0
    const pcm = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }

    // Build WAV file
    const dataLen = pcm.length * 2;
    const buffer = new ArrayBuffer(44 + dataLen);
    const view = new DataView(buffer);
    const write = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
    write(0,  'RIFF');
    view.setUint32(4,  36 + dataLen, true);
    write(8,  'WAVE');
    write(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1,  true);           // PCM
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true);            // block align
    view.setUint16(34, 16, true);           // bits per sample
    write(36, 'data');
    view.setUint32(40, dataLen, true);
    new Int16Array(buffer, 44).set(pcm);

    return new Blob([buffer], { type: 'audio/wav' });
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        recordedChunks = [];

        mediaRecorder.addEventListener('dataavailable', (e) => {
            recordedChunks.push(e.data);
        });

        mediaRecorder.addEventListener('stop', async () => {
            // MediaRecorder produces webm/ogg — convert to real WAV for librosa
            const rawBlob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
            try {
                recordedAudioBlob = await convertToWav(rawBlob);
            } catch (e) {
                // Fallback: send raw and hope backend can handle it
                recordedAudioBlob = rawBlob;
            }
            selectedAudioFile = null;
            displayFileInfo('Microphone Recording');
            classifyBtn.disabled = false;
            playBtn.disabled = false;
        });

        mediaRecorder.start();
        recordBtn.disabled = true;
        stopBtn.disabled = false;
        showSuccess('Recording started...');
    } catch (error) {
        showError('Microphone access denied: ' + error.message);
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
        recordBtn.disabled = false;
        stopBtn.disabled = true;
        showSuccess('Recording stopped');
    }
}

function playRecording() {
    if (recordedAudioBlob) {
        const audioURL = URL.createObjectURL(recordedAudioBlob);
        const audio = new Audio(audioURL);
        audio.play();
    }
}

// ============================================
// CLASSIFICATION
// ============================================

classifyBtn.addEventListener('click', async () => {
    if (!selectedAudioFile && !recordedAudioBlob) {
        showError('Please select or record an audio file');
        return;
    }

    const audioFile = recordedAudioBlob ? 
        new File([recordedAudioBlob], 'recording.wav', { type: 'audio/wav' }) : 
        selectedAudioFile;

    await classify(audioFile);
});

async function classify(audioFile) {
    try {
        loading.style.display = 'flex';
        resultsSection.style.display = 'none';
        classifyBtn.disabled = true;

        const formData = new FormData();
        formData.append('audio', audioFile);

        const response = await fetch(`${API_BASE_URL}/classify`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Classification failed');
        }

        const result = await response.json();
        displayResults(result);
        showSuccess('Classification completed!');
    } catch (error) {
        showError('Error during classification: ' + error.message);
    } finally {
        loading.style.display = 'none';
        classifyBtn.disabled = false;
    }
}

function displayResults(result) {
    // Predicted label
    const soundLabel = result.predicted_sound
        .replace(/_/g, ' ')
        .toUpperCase()
        .split(' ')
        .map(word => word.charAt(0) + word.slice(1).toLowerCase())
        .join(' ');
    
    predictedLabel.textContent = soundLabel;

    // Confidence gauge
    const confidence = result.confidence * 100;
    confidenceGauge.style.width = confidence + '%';
    confidenceText.textContent = confidence.toFixed(1) + '%';

    // Features
    featurePitch.textContent = result.features.pitch.toFixed(3);
    featureEnergy.textContent = result.features.energy.toFixed(3);
    featureNoisiness.textContent = result.features.noisiness.toFixed(3);
    featureSpectral.textContent = result.features.spectral_feature.toFixed(3);

    // Class confidences
    displayClassConfidences(result.class_confidences);

    // Timestamp
    const date = new Date(result.timestamp);
    predictionTimestamp.textContent = `Prediction at: ${date.toLocaleString()}`;

    resultsSection.style.display = 'block';
}

function displayClassConfidences(confidences) {
    classConfidencesContainer.innerHTML = '';

    const sorted = Object.entries(confidences)
        .sort((a, b) => b[1] - a[1]);

    sorted.forEach(([soundClass, confidence]) => {
        const item = document.createElement('div');
        item.className = 'confidence-item';

        const label = soundClass.replace(/_/g, ' ').toUpperCase();
        const percentage = (confidence * 100).toFixed(1);

        item.innerHTML = `
            <span class="confidence-label">${label}</span>
            <div class="confidence-bar-container">
                <div class="confidence-bar" style="width: ${percentage}%"></div>
            </div>
            <span class="confidence-score">${percentage}%</span>
        `;

        classConfidencesContainer.appendChild(item);
    });
}

// ============================================
// TRAINING WITH GENETIC ALGORITHM
// ============================================

trainBtn.addEventListener('click', async () => {
    if (!trainingFile.files[0]) {
        showError('Please select a training CSV file');
        return;
    }

    await trainModel(trainingFile.files[0]);
});

async function trainModel(csvFile) {
    try {
        // Parse CSV file
        const trainingData = await parseCSV(csvFile);
        
        if (trainingData.length === 0) {
            showError('No valid training data in CSV');
            return;
        }

        trainingLoading.style.display = 'flex';
        trainingResults.style.display = 'none';
        trainBtn.disabled = true;

        // Send to backend
        const response = await fetch(`${API_BASE_URL}/train`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                training_samples: trainingData
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Training failed');
        }

        const result = await response.json();
        displayTrainingResults(result);
        showSuccess('GA Training completed!');
    } catch (error) {
        showError('Error during training: ' + error.message);
    } finally {
        trainingLoading.style.display = 'none';
        trainBtn.disabled = false;
    }
}

async function parseCSV(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        reader.onload = (e) => {
            try {
                const csv = e.target.result;
                const lines = csv.trim().split('\n');
                const data = [];

                // Skip header if present
                const startRow = lines[0].includes('pitch') ? 1 : 0;

                for (let i = startRow; i < lines.length; i++) {
                    const values = lines[i].split(',').map(v => v.trim());
                    if (values.length >= 5) {
                        data.push({
                            pitch: parseFloat(values[0]),
                            energy: parseFloat(values[1]),
                            noisiness: parseFloat(values[2]),
                            spectral_feature: parseFloat(values[3]),
                            true_label: values[4]
                        });
                    }
                }

                resolve(data);
            } catch (error) {
                reject(new Error('CSV parsing error: ' + error.message));
            }
        };

        reader.onerror = () => reject(new Error('File read error'));
        reader.readAsText(file);
    });
}

function displayTrainingResults(result) {
    document.getElementById('bestFitness').textContent = result.best_fitness.toFixed(2);
    document.getElementById('generationsCompleted').textContent = result.generations;

    // Simple chart using HTML bars
    plotFitnessHistory(result.fitness_history, result.avg_fitness_history);

    trainingResults.style.display = 'block';
}

function plotFitnessHistory(bestFitness, avgFitness) {
    const canvas = document.getElementById('fitnessChart');
    const ctx = canvas.getContext('2d');

    // Set canvas size
    canvas.width = canvas.offsetWidth;
    canvas.height = 300;

    // Draw chart
    const padding = 40;
    const chartWidth = canvas.width - 2 * padding;
    const chartHeight = canvas.height - 2 * padding;

    // Clear canvas
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw axes
    ctx.strokeStyle = '#d1d5db';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(padding, canvas.height - padding);
    ctx.lineTo(canvas.width - padding, canvas.height - padding);
    ctx.stroke();

    // Normalize data
    const maxFitness = 100;
    const minFitness = 0;

    // Draw best fitness line
    ctx.strokeStyle = '#6366f1';
    ctx.lineWidth = 2;
    ctx.beginPath();

    for (let i = 0; i < bestFitness.length; i++) {
        const x = padding + (i / (bestFitness.length - 1)) * chartWidth;
        const y = canvas.height - padding - 
                  ((bestFitness[i] - minFitness) / (maxFitness - minFitness)) * chartHeight;

        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    ctx.stroke();

    // Draw average fitness line
    ctx.strokeStyle = '#8b5cf6';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();

    for (let i = 0; i < avgFitness.length; i++) {
        const x = padding + (i / (avgFitness.length - 1)) * chartWidth;
        const y = canvas.height - padding - 
                  ((avgFitness[i] - minFitness) / (maxFitness - minFitness)) * chartHeight;

        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw legend
    ctx.fillStyle = '#6366f1';
    ctx.fillRect(canvas.width - 200, 10, 15, 15);
    ctx.fillStyle = '#111827';
    ctx.font = '12px sans-serif';
    ctx.fillText('Best Fitness', canvas.width - 180, 22);

    ctx.strokeStyle = '#8b5cf6';
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(canvas.width - 200, 40);
    ctx.lineTo(canvas.width - 185, 40);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#111827';
    ctx.fillText('Avg Fitness', canvas.width - 180, 45);
}

// ============================================
// LOGS
// ============================================

refreshLogsBtn.addEventListener('click', loadLogs);
clearLogsBtn.addEventListener('click', clearLogs);

async function loadLogs() {
    try {
        const response = await fetch(`${API_BASE_URL}/predictions?limit=50`);
        
        if (!response.ok) {
            throw new Error('Failed to load logs');
        }

        const data = await response.json();
        displayLogs(data.predictions);
    } catch (error) {
        showError('Error loading logs: ' + error.message);
    }
}

function displayLogs(predictions) {
    const tbody = logsTable.querySelector('tbody');
    
    if (predictions.length === 0) {
        tbody.innerHTML = '<tr><td colspan="3">No predictions yet</td></tr>';
        return;
    }

    tbody.innerHTML = predictions.map(pred => `
        <tr>
            <td>${new Date(pred.timestamp).toLocaleString()}</td>
            <td>${pred.prediction.replace(/_/g, ' ').toUpperCase()}</td>
            <td>${(pred.confidence * 100).toFixed(1)}%</td>
        </tr>
    `).join('');
}

async function clearLogs() {
    if (!confirm('Are you sure you want to clear all logs?')) {
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/clear_log`, {
            method: 'POST'
        });

        if (response.ok) {
            displayLogs([]);
            showSuccess('Logs cleared');
        }
    } catch (error) {
        showError('Error clearing logs: ' + error.message);
    }
}

// ============================================
// TABS
// ============================================

function setupTabs() {
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabName = btn.getAttribute('data-tab');
            switchTab(tabName);
        });
    });
}

function switchTab(tabName) {
    // Update buttons
    tabBtns.forEach(btn => {
        btn.classList.remove('active');
        if (btn.getAttribute('data-tab') === tabName) {
            btn.classList.add('active');
        }
    });

    // Update content
    tabContents.forEach(content => {
        content.classList.remove('active');
        if (content.id === `${tabName}-tab`) {
            content.classList.add('active');
            if (tabName === 'logs') {
                loadLogs();
            }
        }
    });
}

// ============================================
// BUTTONS
// ============================================

function setupButtons() {
    // Close alerts
    document.querySelectorAll('.alert-close').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.target.closest('.alert').style.display = 'none';
        });
    });
}

// ============================================
// ALERTS
// ============================================

function setupAlerts() {
    // Auto-hide alerts after 5 seconds
    const style = document.createElement('style');
    style.textContent = `
        .alert {
            animation: slideOut 0.3s ease 5s forwards;
        }
        @keyframes slideOut {
            to {
                opacity: 0;
                transform: translateY(-10px);
                display: none;
            }
        }
    `;
    document.head.appendChild(style);
}

function showError(message) {
    errorMessage.textContent = message;
    errorAlert.style.display = 'flex';
    errorAlert.style.animation = 'slideIn 0.3s ease';
}

function showSuccess(message) {
    successMessage.textContent = message;
    successAlert.style.display = 'flex';
    successAlert.style.animation = 'slideIn 0.3s ease';
}

// ============================================
// INITIALIZATION
// ============================================

async function initializeUI() {
    try {
        const response = await fetch(`${API_BASE_URL}/config`);
        if (response.ok) {
            const config = await response.json();
            console.log('Backend config loaded:', config);
        }
    } catch (error) {
        console.warn('Backend not available yet:', error.message);
    }
}
