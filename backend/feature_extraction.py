"""
Feature Extraction Module for Sound Recognition System
Extracts MFCC (Mel-Frequency Cepstral Coefficients) and other acoustic features
"""

import numpy as np
import librosa
from typing import Tuple, Dict, Any


class FeatureExtractor:
    """Extracts audio features for classification"""
    
    def __init__(self, sr: int = 22050, n_mfcc: int = 13):
        """
        Initialize feature extractor
        
        Args:
            sr: Sample rate (Hz)
            n_mfcc: Number of MFCC coefficients
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
    
    def extract_mfcc(self, audio_path: str) -> np.ndarray:
        """
        Extract MFCC features from audio file
        
        MFCC (Mel-Frequency Cepstral Coefficients) captures the way humans
        perceive frequencies by using mel-scale (non-linear frequency scale)
        
        Args:
            audio_path: Path to .wav file
            
        Returns:
            MFCC array of shape (n_mfcc, time_frames)
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # Extract MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            
            return mfcc
        except Exception as e:
            raise ValueError(f"Error loading audio: {str(e)}")
    
    def extract_all_features(self, audio_path: str) -> Dict[str, Any]:
        """
        Extract all relevant features from audio
        
        Args:
            audio_path: Path to .wav file
            
        Returns:
            Dictionary containing multiple features
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Zero Crossing Rate (measure of noisiness)
            zcr = librosa.feature.zero_crossing_rate(y)
            zcr_mean = np.mean(zcr)
            
            # Spectral Centroid (center of mass of spectrum)
            spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
            spec_cent_mean = np.mean(spec_cent)
            
            # Spectral Rolloff (frequency below which 85% of energy exists)
            spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            spec_rolloff_mean = np.mean(spec_rolloff)
            
            # Energy (RMS - Root Mean Square)
            rms = librosa.feature.rms(y=y)
            rms_mean = np.mean(rms)
            
            # Chroma STFT (pitch-based features)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            
            return {
                'mfcc_mean': mfcc_mean,
                'mfcc_std': mfcc_std,
                'zcr_mean': zcr_mean,
                'spectral_centroid': spec_cent_mean,
                'spectral_rolloff': spec_rolloff_mean,
                'rms_mean': rms_mean,
                'chroma_mean': chroma_mean,
                'mfcc': mfcc  # Full MFCC for visualization
            }
        except Exception as e:
            raise ValueError(f"Error extracting features: {str(e)}")
    
    def create_feature_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """
        Create a single feature vector from multiple features
        
        Args:
            features: Dictionary from extract_all_features()
            
        Returns:
            1D feature vector
        """
        vector = np.concatenate([
            features['mfcc_mean'],
            features['mfcc_std'],
            [features['zcr_mean']],
            [features['spectral_centroid']],
            [features['spectral_rolloff']],
            [features['rms_mean']],
            features['chroma_mean']
        ])
        return vector
    
    def extract_fuzzy_features(self, audio_path: str) -> Dict[str, float]:
        """
        Extract features specifically for fuzzy logic classification
        These are normalized to [0, 1] range for fuzzy membership functions
        
        Args:
            audio_path: Path to .wav file
            
        Returns:
            Dictionary of normalized features for fuzzy logic
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # Extract raw features
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            
            zcr = librosa.feature.zero_crossing_rate(y)
            zcr_mean = float(np.mean(zcr))
            
            spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
            spec_cent_mean = float(np.mean(spec_cent))
            
            rms = librosa.feature.rms(y=y)
            rms_mean = float(np.mean(rms))
            
            # Normalize to [0, 1] range
            # These ranges are chosen based on typical audio characteristics
            pitch = float(np.clip(spec_cent_mean / sr, 0, 1))  # Normalized spectral centroid
            energy = float(np.clip(rms_mean * 10, 0, 1))       # Normalized energy
            noisiness = float(np.clip(zcr_mean * 2, 0, 1))     # Normalized zero crossing rate
            
            # Spectral rolloff as spectral feature (normalized by Nyquist frequency)
            spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            spectral_feature = float(np.clip(np.mean(spec_rolloff) / (sr / 2), 0, 1))
            
            return {
                'pitch': pitch,
                'energy': energy,
                'noisiness': noisiness,
                'spectral_feature': spectral_feature,
                'mfcc_vector': mfcc_mean.tolist()
            }
        except Exception as e:
            raise ValueError(f"Error extracting fuzzy features: {str(e)}")
