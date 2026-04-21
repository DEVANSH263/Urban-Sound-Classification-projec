"""
UrbanSound8K Preprocessing Script
Converts UrbanSound8K audio files to feature CSV for GA training
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from feature_extraction import FeatureExtractor


def preprocess_urbansound8k(audio_dir: str, metadata_file: str, output_csv: str):
    """
    Process UrbanSound8K dataset and extract features
    
    Args:
        audio_dir: Path to UrbanSound8K/audio/ directory
        metadata_file: Path to UrbanSound8K/metadata/UrbanSound8K.csv
        output_csv: Output CSV file path
    """
    # Initialize feature extractor
    extractor = FeatureExtractor(sr=22050, n_mfcc=13)
    
    # Class mapping
    class_mapping = {
        0: 'air_conditioner',
        1: 'car_horn',
        2: 'children_playing',
        3: 'dog_bark',
        4: 'drilling',
        5: 'engine_idling',
        6: 'gun_shot',
        7: 'jackhammer',
        8: 'siren',
        9: 'street_music'
    }
    
    # Read metadata
    print(f"Reading metadata from {metadata_file}...")
    try:
        metadata = pd.read_csv(metadata_file)
    except Exception as e:
        print(f"Error reading metadata: {e}")
        return
    
    print(f"Found {len(metadata)} audio files")
    
    # Extract features
    data = []
    errors = []
    
    for idx, row in metadata.iterrows():
        fold = row['fold']
        filename = row['slice_file_name']
        class_name = row['class']
        
        audio_path = os.path.join(audio_dir, f'fold{fold}', filename)
        
        try:
            # Single audio load — compute everything at once
            all_feats = extractor.extract_all_features(audio_path)

            row_data = {}
            # 13 MFCC means
            for i, v in enumerate(all_feats['mfcc_mean']):
                row_data[f'mfcc_mean_{i}'] = float(v)
            # 13 MFCC stds
            for i, v in enumerate(all_feats['mfcc_std']):
                row_data[f'mfcc_std_{i}'] = float(v)
            # 12 chroma means
            for i, v in enumerate(all_feats['chroma_mean']):
                row_data[f'chroma_{i}'] = float(v)
            # scalar spectral features
            sr = extractor.sr
            row_data['zcr']               = float(all_feats['zcr_mean'])
            row_data['spectral_centroid'] = float(all_feats['spectral_centroid'])
            row_data['spectral_rolloff']  = float(all_feats['spectral_rolloff'])
            row_data['rms']               = float(all_feats['rms_mean'])
            # fuzzy 4-feature summary (derived from all_feats — no second load)
            row_data['pitch']            = float(min(all_feats['spectral_centroid'] / sr, 1.0))
            row_data['energy']           = float(min(all_feats['rms_mean'] * 10, 1.0))
            row_data['noisiness']        = float(min(all_feats['zcr_mean'] * 2, 1.0))
            row_data['spectral_feature'] = float(min(all_feats['spectral_rolloff'] / (sr / 2), 1.0))
            # metadata
            row_data['true_label'] = class_name
            row_data['fold']       = fold
            row_data['filename']   = filename

            data.append(row_data)
            
            if (idx + 1) % 500 == 0:
                print(f"Processed: {idx+1}/{len(metadata)}")
        
        except Exception as e:
            errors.append((audio_path, str(e)))
            print(f"Error processing {filename}: {e}")
    
    # Save to CSV
    if data:
        df = pd.DataFrame(data)
        df.to_csv(output_csv, index=False)
        print(f"\n✅ Successfully processed {len(df)} samples")
        print(f"💾 Saved to: {output_csv}")
        
        # Print statistics
        print(f"\nDataset Statistics:")
        print(f"├─ Total samples: {len(df)}")
        print(f"├─ Classes: {df['true_label'].nunique()}")
        print(f"└─ Samples per class:")
        for class_name, count in df['true_label'].value_counts().sort_index().items():
            print(f"   ├─ {class_name}: {count}")
    
    if errors:
        print(f"\n⚠️  Encountered {len(errors)} errors:")
        for path, error in errors[:10]:  # Show first 10
            print(f"   ├─ {path}: {error}")
        if len(errors) > 10:
            print(f"   └─ ... and {len(errors) - 10} more")


def create_fold_splits(csv_path: str, output_dir: str = 'fold_data'):
    """
    Create separate training/test CSVs for each fold
    
    Args:
        csv_path: Path to processed CSV
        output_dir: Output directory for fold CSVs
    """
    df = pd.read_csv(csv_path)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nCreating {len(df['fold'].unique())} fold splits...")
    
    for fold in sorted(df['fold'].unique()):
        test_df = df[df['fold'] == fold].drop('fold', axis=1)
        train_df = df[df['fold'] != fold].drop('fold', axis=1)
        
        test_path = os.path.join(output_dir, f'fold{fold}_test.csv')
        train_path = os.path.join(output_dir, f'fold{fold}_train.csv')
        
        test_df.to_csv(test_path, index=False)
        train_df.to_csv(train_path, index=False)
        
        print(f"├─ Fold {fold}: Train={len(train_df)}, Test={len(test_df)}")
    
    print(f"✅ Fold splits saved to {output_dir}/")


if __name__ == '__main__':
    # Configuration
    AUDIO_DIR = 'UrbanSound8K/UrbanSound8K/audio'
    METADATA_FILE = 'UrbanSound8K/UrbanSound8K/metadata/UrbanSound8K.csv'
    OUTPUT_CSV = 'data/urbansound_training_data.csv'
    
    print("=" * 60)
    print("UrbanSound8K Preprocessing")
    print("=" * 60)
    
    # Check if paths exist
    if not os.path.exists(AUDIO_DIR):
        print(f"\n❌ Error: Audio directory not found: {AUDIO_DIR}")
        print("\nDownload UrbanSound8K from: https://zenodo.org/record/400516")
        print("Extract and place in project root directory")
        sys.exit(1)
    
    if not os.path.exists(METADATA_FILE):
        print(f"\n❌ Error: Metadata file not found: {METADATA_FILE}")
        sys.exit(1)
    
    # Process dataset
    preprocess_urbansound8k(AUDIO_DIR, METADATA_FILE, OUTPUT_CSV)
    
    # Create fold splits
    create_fold_splits(OUTPUT_CSV)
    
    print("\n" + "=" * 60)
    print("✅ Preprocessing Complete!")
    print("=" * 60)
    print(f"\n📊 Generated Files:")
    print(f"├─ {OUTPUT_CSV}")
    print(f"└─ fold_data/fold*_*.csv (train/test splits)")
    print(f"\n🚀 Ready to use for GA training!")
