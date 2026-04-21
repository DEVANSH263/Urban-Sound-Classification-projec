# 🔬 UrbanSound8K Validation Methodology

## ⚠️ CRITICAL: Official Requirements

**DO NOT IGNORE THESE GUIDELINES** - Following them is essential for publication and comparison with literature.

---

## 🚫 Common Pitfall #1: Reshuffling Data

### ❌ WRONG - Do NOT do this:
```python
# INCORRECT: Reshuffling the data
from sklearn.model_selection import train_test_split

# Combining all folds and random splitting
X_train, X_test, y_train, y_test = train_test_split(
    all_data, all_labels, test_size=0.2, random_state=42
)
```

### ✅ CORRECT - Use predefined folds:
```python
# CORRECT: Use the predefined 10 folds

# Option 1: Manual 10-fold cross-validation
for fold_id in range(1, 11):
    # Load fold_id for testing
    test_data = load_fold(fold_id)
    
    # Load other 9 folds for training
    train_data = load_folds(exclude=fold_id)
    
    # Train and evaluate
    accuracy = train_and_evaluate(train_data, test_data)
    accuracies.append(accuracy)

# Average across all 10 folds
mean_accuracy = np.mean(accuracies)
std_accuracy = np.std(accuracies)
```

### Why This Matters:
- **Related samples**: Files from the same original recording might end up in both train and test
- **Inflated scores**: Your model will report better performance than it actually has
- **Unpublishable results**: Reviewers will reject papers using wrong methodology
- **Invalid comparisons**: Results won't match literature benchmarks

---

## 🚫 Common Pitfall #2: Evaluating on Single Split

### ❌ WRONG - Do NOT report single split:
```python
# INCORRECT: Only training on folds 1-9, testing on fold 10
train_data = load_folds([1, 2, 3, 4, 5, 6, 7, 8, 9])
test_data = load_fold(10)

accuracy = evaluate(train_data, test_data)
print(f"Accuracy: {accuracy}")  # ❌ Single score only
```

### ✅ CORRECT - Report all 10 folds:
```python
# CORRECT: Evaluate all 10 different splits

accuracies = []
fold_results = {}

for test_fold in range(1, 11):
    # Prepare data: test on fold N, train on all others
    test_data = load_fold(test_fold)
    train_data = load_folds(exclude=test_fold)
    
    # Evaluate
    accuracy = evaluate(train_data, test_data)
    accuracies.append(accuracy)
    fold_results[f'fold_{test_fold}'] = accuracy
    
    print(f"Fold {test_fold}: {accuracy:.2%}")

# Report statistics
mean_accuracy = np.mean(accuracies)
std_accuracy = np.std(accuracies)

print(f"\n📊 10-Fold Cross-Validation Results:")
print(f"├─ Mean Accuracy: {mean_accuracy:.2%} ± {std_accuracy:.2%}")
print(f"├─ Min Accuracy:  {np.min(accuracies):.2%}")
print(f"├─ Max Accuracy:  {np.max(accuracies):.2%}")
print(f"└─ All folds:     {fold_results}")
```

### Why This Matters:
- **Fold difficulty varies**: Some folds are "easier" than others
- **Random luck**: Single split might get lucky or unlucky
- **Literature comparison**: All published UrbanSound8K papers use 10-fold reporting
- **Statistical rigor**: Averages are more meaningful than single scores
- **Reproducibility**: Reviewers need to know performance across all splits

---

## ✅ Recommended Reporting Format

### Minimum (Publication-Ready):
```
Mean Accuracy: 87.5% ± 3.2%
(10-fold cross-validation using predefined folds)
```

### Better (Publication-Recommended):
```
10-Fold Cross-Validation Results:
├─ Fold 1:  89.2%
├─ Fold 2:  86.1%
├─ Fold 3:  87.8%
├─ Fold 4:  85.5%
├─ Fold 5:  88.9%
├─ Fold 6:  89.1%
├─ Fold 7:  84.3%
├─ Fold 8:  88.2%
├─ Fold 9:  87.6%
├─ Fold 10: 86.9%
└─ Mean:    87.56% ± 1.67%
```

### Best (Publication-Best):
Include boxplot visualization showing fold distribution

---

## 📋 Fold Structure

The dataset comes pre-organized into 10 folds:
```
UrbanSound8K/
├── audio/
│   ├── fold1/
│   │   ├── 100032-3-0-0.wav
│   │   ├── 100263-2-0-0.wav
│   │   └── ...
│   ├── fold2/
│   │   └── ...
│   ├── fold3/
│   │   └── ...
│   └── ... (fold4 through fold10)
│
└── metadata/
    └── UrbanSound8K.csv  (contains fold assignment)
```

**Important**: Each fold has ~873 samples with balanced class distribution

---

## 📊 Implementation Checklist

For academically sound results:

- ✅ Use predefined fold assignments (1-10)
- ✅ Perform 10 separate train/test evaluations
- ✅ Average results across all 10 evaluations
- ✅ Report mean accuracy ± standard deviation
- ✅ Report per-fold results in appendix
- ✅ Never reshuffle or create random splits
- ✅ Never evaluate on just one fold
- ✅ Document your validation methodology clearly
- ✅ Compare against published baselines

---

## 🔗 Published Baselines

Reference accuracies from official UrbanSound8K paper (using proper 10-fold CV):

| Method | Accuracy | Notes |
|--------|----------|-------|
| SVM (Mel spectrogram) | 73.7% | Baseline |
| CNN (raw audio) | 73.0% | Deep learning baseline |
| CNN+transfer | 75.2% | Transfer learning |
| Ensemble (SVM+CNN) | 77.6% | Combination approach |

**Your system goal**: Target 80-90% accuracy with fuzzy logic + GA combination

---

## 💻 Updated preprocess_urbansound8k.py

The preprocessing script has been updated to:
1. ✅ Load fold assignments from metadata
2. ✅ Generate separate train/test CSVs for each fold
3. ✅ Preserve fold information in output
4. ✅ Support 10-fold cross-validation workflow

### Usage:
```bash
python preprocess_urbansound8k.py
# Generates:
# - urbansound_training_data.csv (all data with fold info)
# - fold_data/fold_1_train.csv, fold_1_test.csv
# - fold_data/fold_2_train.csv, fold_2_test.csv
# ... and so on for all 10 folds
```

---

## 🎓 Educational Exercises

### Exercise 1: Fold Analysis
**Question**: "Which fold is hardest for your model?"

```python
# Calculate per-fold accuracy
accuracies = {}
for fold in range(1, 11):
    train_data = load_fold_training(fold)
    test_data = load_fold_testing(fold)
    acc = evaluate(train_data, test_data)
    accuracies[fold] = acc

hardest_fold = min(accuracies, key=accuracies.get)
print(f"Hardest fold: {hardest_fold} ({accuracies[hardest_fold]:.2%})")
```

### Exercise 2: Statistical Significance
**Question**: "Is your model significantly better than the baseline?"

```python
from scipy import stats

your_results = [0.892, 0.861, 0.878, 0.855, 0.889, 0.891, 0.843, 0.882, 0.876, 0.869]
baseline = [0.837, 0.801, 0.828, 0.815, 0.839, 0.841, 0.793, 0.832, 0.826, 0.819]

t_stat, p_value = stats.ttest_rel(your_results, baseline)
if p_value < 0.05:
    print("✅ Statistically significant improvement (p < 0.05)")
else:
    print("❌ Not statistically significant (p ≥ 0.05)")
```

### Exercise 3: Confusion Matrix per Fold
**Question**: "Which classes are hardest to distinguish?"

```python
# Generate confusion matrix for each fold
for fold in range(1, 11):
    test_data = load_fold_testing(fold)
    predictions = predict(test_data)
    cm = confusion_matrix(test_data.labels, predictions)
    
    # Visualize which classes get confused
    plot_confusion_matrix(cm, fold_number=fold)
```

---

## 🚀 Getting Started with Proper Validation

### Step 1: Verify Fold Structure
```bash
# Count files per fold
for fold in fold1 fold2 fold3 fold4 fold5 fold6 fold7 fold8 fold9 fold10; do
    echo -n "$fold: "
    ls UrbanSound8K/audio/$fold/*.wav | wc -l
done
```

### Step 2: Run Preprocessing with Fold Support
```bash
python preprocess_urbansound8k.py
# Creates fold_data/ with separate CSVs for each fold
```

### Step 3: Implement 10-Fold CV Loop
```python
results = []
for fold in range(1, 11):
    # Load fold-specific data
    train_csv = f'fold_data/fold_{fold}_train.csv'
    test_csv = f'fold_data/fold_{fold}_test.csv'
    
    # Train GA
    ga = GeneticAlgorithm(...)
    ga.train(pd.read_csv(train_csv))
    
    # Evaluate
    accuracy = ga.evaluate(pd.read_csv(test_csv))
    results.append(accuracy)

# Report
print(f"Mean: {np.mean(results):.2%} ± {np.std(results):.2%}")
```

### Step 4: Report Results
Document your 10-fold results and compare to baselines

---

## 📚 References

- **Official Dataset**: https://urbansounddataset.zenodo.org/
- **Original Paper**: Salamon et al., "A Dataset and Taxonomy for Urban Sound Research", ICML 2014
- **Zenodo Link**: https://zenodo.org/record/400516
- **Critical**: Read the "BEFORE YOU DOWNLOAD" section on the official website

---

## ⚡ TL;DR - The Rules

| Rule | Correct | Incorrect |
|------|---------|-----------|
| Reshuffling | ❌ Never | ✅ Use predefined folds |
| Splits | 10-fold | ❌ Random 80/20 |
| Evaluation | Report all 10 | ❌ Report just one |
| Format | mean ± std | ❌ Single accuracy |
| Comparison | Vs published | ❌ Vs random baseline |

**Violating these rules = Unpublishable results**

---

*Last Updated: April 20, 2026*

