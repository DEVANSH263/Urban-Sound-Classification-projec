"""
Standalone CLI Training Script
Architecture (Soft Computing):
  - ML:     SVM trained on 42-feature MFCC+spectral vector
  - GA:     Optimizes SVM hyperparameters (C, gamma)
  - Fuzzy:  Calibrates confidence scores post-classification

Usage:
    python train.py                  # proper 10-fold CV (UrbanSound8K standard)
    python train.py --fold 1         # single fold (train on 2-10, test on 1)
    python train.py --quick          # 80/20 split for fast iteration only
"""

import sys
import os
import argparse
import json
import time
import random
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.utils import shuffle as sk_shuffle

from fuzzy_logic import FuzzyLogicClassifier


# ── Feature config ──────────────────────────────────────────────────────────
MFCC_COLS    = [f'mfcc_mean_{i}' for i in range(13)] + [f'mfcc_std_{i}' for i in range(13)]
CHROMA_COLS  = [f'chroma_{i}'    for i in range(12)]
SCALAR_COLS  = ['zcr', 'spectral_centroid', 'spectral_rolloff', 'rms']
FUZZY_COLS   = ['pitch', 'energy', 'noisiness', 'spectral_feature']
ALL_FEATURES = MFCC_COLS + CHROMA_COLS + SCALAR_COLS  # 42 features for ML
FUZZY_FEATURES = FUZZY_COLS                            # 4 features for fuzzy

GENE_SIZE = 3   # [log10(C), log10(gamma), feature_weight_blend]

SOUND_CLASSES = FuzzyLogicClassifier.SOUND_CLASSES


# ── Data loading ────────────────────────────────────────────────────────────
def load_df(filepath):
    import pandas as pd
    df = pd.read_csv(filepath)
    if 'mfcc_mean_0' not in df.columns:
        print("❌ CSV missing MFCC features. Re-run: python preprocess_urbansound8k.py")
        sys.exit(1)
    return df


def split_fold(df, fold_test):
    """Split dataframe by fold number — the correct UrbanSound8K protocol."""
    train_df = df[df['fold'] != fold_test]
    test_df  = df[df['fold'] == fold_test]
    X_train = train_df[ALL_FEATURES].values.astype(np.float32)
    y_train = train_df['true_label'].values
    X_test  = test_df[ALL_FEATURES].values.astype(np.float32)
    y_test  = test_df['true_label'].values
    fz_test = test_df[FUZZY_COLS].values.astype(np.float32)
    return X_train, y_train, X_test, y_test, fz_test


def split_random(df):
    """80/20 random split — for quick iteration only, NOT for publication."""
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    X_train = train_df[ALL_FEATURES].values.astype(np.float32)
    y_train = train_df['true_label'].values
    X_test  = test_df[ALL_FEATURES].values.astype(np.float32)
    y_test  = test_df['true_label'].values
    fz_test = test_df[FUZZY_COLS].values.astype(np.float32)
    return X_train, y_train, X_test, y_test, fz_test


def build_and_evaluate(X_train, y_train, X_test, y_test, C, gamma):
    """Train SVM with given hyperparameters, return test accuracy and fitted model."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    clf = SVC(C=C, gamma=gamma, kernel='rbf', probability=True, random_state=42)
    clf.fit(Xtr, y_train)
    acc = accuracy_score(y_test, clf.predict(Xte)) * 100
    return acc, clf, scaler


# ── GA ───────────────────────────────────────────────────────────────────────
def random_individual():
    # genes = [log10(C), log10(gamma)]  C in [1,1000], gamma in [0.0001,1]
    return np.array([
        random.uniform(0, 3),     # log10(C): C in [1, 1000]
        random.uniform(-4, 0),    # log10(gamma): gamma in [0.0001, 1]
    ])


def decode(genes):
    C     = 10 ** genes[0]
    gamma = 10 ** genes[1]
    return C, gamma


def crossover(p1, p2):
    mask = np.array([random.random() < 0.5 for _ in range(len(p1))])
    c1 = np.where(mask, p1, p2)
    c2 = np.where(mask, p2, p1)
    return c1, c2


def mutate(genes, rate=0.3, std=0.5):
    g = genes.copy()
    for i in range(len(g)):
        if random.random() < rate:
            g[i] += random.gauss(0, std)
    # Clamp to valid ranges
    g[0] = np.clip(g[0], 0, 3)   # C in [1, 1000]
    g[1] = np.clip(g[1], -4, 0)  # gamma in [0.0001, 1]
    return g


def tournament(pop, fits, k=3):
    idx = random.sample(range(len(pop)), k)
    best = max(idx, key=lambda i: fits[i])
    return pop[best]


def run_ga(X_tr, y_tr, X_val, y_val, generations, pop_size, mutation_rate):
    """GA fitness evaluated on a proper fold-based validation set (no recording leakage)."""
    population = [random_individual() for _ in range(pop_size)]
    fitnesses  = [0.0] * pop_size

    best_genes   = None
    best_fitness = -1
    history = []

    print(f"\n{'─'*60}")
    print(f"  {'Gen':>4}  {'Best':>8}  {'Avg':>8}  C         gamma")
    print(f"{'─'*60}")

    for gen in range(generations):
        # Evaluate fitness on internal validation split (not the test fold)
        for i, genes in enumerate(population):
            C, gamma = decode(genes)
            acc, _, _ = build_and_evaluate(X_tr, y_tr, X_val, y_val, C, gamma)
            fitnesses[i] = acc
            if acc > best_fitness:
                best_fitness = acc
                best_genes   = genes.copy()

        avg = np.mean(fitnesses)
        history.append({'gen': gen + 1, 'best': best_fitness, 'avg': avg})
        C_best, g_best = decode(best_genes)
        print(f"  {gen+1:>4}  {best_fitness:>7.2f}%  {avg:>7.2f}%  {C_best:<9.4f} {g_best:.6f}")

        # Evolve
        new_pop = [best_genes.copy()]  # elitism
        while len(new_pop) < pop_size:
            p1 = tournament(population, fitnesses)
            p2 = tournament(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)
            new_pop.extend([c1, c2])
        population = new_pop[:pop_size]

    return best_genes, best_fitness, history


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='GA-optimized SVM + Fuzzy Sound Classifier')
    parser.add_argument('--data',        default='data/urbansound_training_data.csv')
    parser.add_argument('--fold',        type=int, default=None,
                        help='Single test fold (1-10). Omit for full 10-fold CV.')
    parser.add_argument('--quick',       action='store_true',
                        help='80/20 random split for fast iteration (not for evaluation).')
    parser.add_argument('--generations', type=int,   default=20)
    parser.add_argument('--population',  type=int,   default=15)
    parser.add_argument('--mutation',    type=float, default=0.3)
    parser.add_argument('--out',         default='models/trained_params.json')
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("  Sound Recognition — GA-Optimized SVM + Fuzzy Logic")
    print(f"{'='*60}")
    print(f"  Data        : {args.data}")
    print(f"  Generations : {args.generations}  |  Population: {args.population}")

    if not os.path.exists(args.data):
        print(f"\n❌ File not found: {args.data}")
        sys.exit(1)

    import pickle
    df = load_df(args.data)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # ════════════════════════════════════════════════════════
    # QUICK MODE — 80/20 random split (NOT for publication)
    # ════════════════════════════════════════════════════════
    if args.quick or args.fold is not None:
        if args.quick:
            print("  ⚠️  Quick mode: 80/20 random split (not comparable to literature)")
            X_train, y_train, X_test, y_test, fz_test = split_random(df)
        else:
            print(f"  Mode        : single fold {args.fold} (train on remaining 9)")
            X_train, y_train, X_test, y_test, fz_test = split_fold(df, args.fold)

        print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}  |  Features: {X_train.shape[1]}")

        base_acc, _, _ = build_and_evaluate(X_train, y_train, X_test, y_test, C=1.0, gamma='scale')
        print(f"\n  Baseline SVM (C=1, gamma=scale): {base_acc:.2f}%")

        # For GA validation: use a nested fold from the training set (not the test fold)
        val_fold = (args.fold % 10) + 1 if args.fold else 10
        if args.fold and 'fold' in df.columns:
            ga_tr_df  = df[~df['fold'].isin([args.fold, val_fold])]
            ga_val_df = df[df['fold'] == val_fold]
        else:
            ga_tr_df  = df.sample(frac=0.7, random_state=42)
            ga_val_df = df.drop(ga_tr_df.index)
        X_ga_tr  = ga_tr_df[ALL_FEATURES].values.astype(np.float32)
        y_ga_tr  = ga_tr_df['true_label'].values
        X_ga_val = ga_val_df[ALL_FEATURES].values.astype(np.float32)
        y_ga_val = ga_val_df['true_label'].values

        start = time.time()
        best_genes, best_fitness, history = run_ga(
            X_ga_tr, y_ga_tr, X_ga_val, y_ga_val,
            generations=args.generations, pop_size=args.population, mutation_rate=args.mutation,
        )
        elapsed = time.time() - start
        C_opt, gamma_opt = decode(best_genes)
        final_acc, clf, scaler = build_and_evaluate(X_train, y_train, X_test, y_test, C_opt, gamma_opt)

        print(f"\n{'='*60}")
        print(f"  ✅ Done ({elapsed:.1f}s)")
        print(f"  Baseline : {base_acc:.2f}%  →  GA-optimized : {final_acc:.2f}%  (+{final_acc-base_acc:.2f}%)")
        print(f"  Best params: C={C_opt:.4f}, gamma={gamma_opt:.6f}")

        Xte = scaler.transform(X_test)
        preds = clf.predict(Xte)
        print(f"\n  Per-class accuracy:")
        for cls in sorted(set(y_test)):
            mask = y_test == cls
            print(f"    {cls:<25} {accuracy_score(y_test[mask], preds[mask])*100:5.1f}%")

        model_path = args.out.replace('.json', '.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump({'clf': clf, 'scaler': scaler, 'classes': clf.classes_.tolist()}, f)
        with open(args.out, 'w') as f:
            json.dump({'C': C_opt, 'gamma': gamma_opt, 'final_accuracy': final_acc,
                       'baseline_accuracy': base_acc, 'ga_history': history,
                       'classes': clf.classes_.tolist()}, f, indent=2)
        print(f"\n  💾 Model saved: {model_path}")
        print(f"{'='*60}\n")
        return

    # ════════════════════════════════════════════════════════
    # FULL 10-FOLD CROSS-VALIDATION (UrbanSound8K standard)
    # ════════════════════════════════════════════════════════
    print("  Mode        : 10-fold cross-validation (UrbanSound8K standard)")
    print(f"  GA trains on folds 3-10, validates on fold 2, tests each fold independently.")
    print(f"  (Use --fold N or --quick for single-split faster runs)\n")

    # GA hyperparameter search: train on folds 3-10, validate on fold 2
    # This uses NO data from fold 1 — fold 1 will be a fully unseen test fold
    print(f"  Step 1/2 — GA search (train folds 3-10, validate fold 2)...")
    # Build GA train set: all folds except 1 and 2
    ga_train_df = df[~df['fold'].isin([1, 2])]
    ga_val_df   = df[df['fold'] == 2]
    X_ga_tr  = ga_train_df[ALL_FEATURES].values.astype(np.float32)
    y_ga_tr  = ga_train_df['true_label'].values
    X_ga_val = ga_val_df[ALL_FEATURES].values.astype(np.float32)
    y_ga_val = ga_val_df['true_label'].values

    base_acc_ga, _, _ = build_and_evaluate(X_ga_tr, y_ga_tr, X_ga_val, y_ga_val, C=1.0, gamma='scale')
    print(f"  Baseline SVM (val fold 2): {base_acc_ga:.2f}%")

    start = time.time()
    best_genes, _, history = run_ga(
        X_ga_tr, y_ga_tr, X_ga_val, y_ga_val,
        generations=args.generations, pop_size=args.population, mutation_rate=args.mutation,
    )
    ga_elapsed = time.time() - start
    C_opt, gamma_opt = decode(best_genes)
    print(f"  GA done ({ga_elapsed:.1f}s). Best params: C={C_opt:.4f}, gamma={gamma_opt:.6f}\n")

    # Step 2: Evaluate all 10 folds with the found params, train final model on all data
    print(f"  Step 2/2 — 10-fold evaluation with C={C_opt:.4f}, gamma={gamma_opt:.6f}")
    print(f"  {'Fold':>4}  {'Accuracy':>9}  {'Train':>6}  {'Test':>6}")
    print(f"  {'─'*35}")

    fold_accs = []
    all_true, all_pred = [], []
    for fold in range(1, 11):
        X_tr, y_tr, X_te, y_te, _ = split_fold(df, fold_test=fold)
        acc, clf_f, scaler_f = build_and_evaluate(X_tr, y_tr, X_te, y_te, C_opt, gamma_opt)
        fold_accs.append(acc)
        preds_f = clf_f.predict(scaler_f.transform(X_te))
        all_true.extend(y_te)
        all_pred.extend(preds_f)
        print(f"  {fold:>4}  {acc:>8.2f}%  {len(X_tr):>6}  {len(X_te):>6}")

    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)

    print(f"\n  {'─'*35}")
    print(f"  Mean accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"  Baseline (C=1): {base_acc:.2f}%  →  GA-optimized: {mean_acc:.2f}%")

    # Per-class accuracy across all folds
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    print(f"\n  Per-class accuracy (pooled across all folds):")
    for cls in sorted(set(all_true)):
        mask = all_true == cls
        print(f"    {cls:<25} {accuracy_score(all_true[mask], all_pred[mask])*100:5.1f}%")

    # Train final production model on ALL data with optimal params
    print(f"\n  Training final model on all 8732 samples...")
    X_all = df[ALL_FEATURES].values.astype(np.float32)
    y_all = df['true_label'].values
    _, clf_final, scaler_final = build_and_evaluate(X_all, y_all, X_all, y_all, C_opt, gamma_opt)

    total_elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  ✅ 10-Fold CV Complete  ({total_elapsed:.1f}s)")
    print(f"{'='*60}")
    print(f"  Mean accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"  Best GA params: C={C_opt:.4f}, gamma={gamma_opt:.6f}")

    model_path = args.out.replace('.json', '.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'clf': clf_final, 'scaler': scaler_final,
                     'classes': clf_final.classes_.tolist()}, f)
    with open(args.out, 'w') as f:
        json.dump({
            'C': C_opt, 'gamma': gamma_opt,
            'mean_accuracy': mean_acc, 'std_accuracy': std_acc,
            'fold_accuracies': fold_accs,
            'baseline_accuracy': base_acc,
            'ga_history': history,
            'classes': clf_final.classes_.tolist(),
        }, f, indent=2)

    print(f"  💾 Model saved: {model_path}")
    print(f"  💾 Params saved: {args.out}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

