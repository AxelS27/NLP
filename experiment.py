import os
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, VotingClassifier, StackingClassifier
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

RANDOM_STATE = 42
DATA_PATH = 'dataset/comment_data.csv'
OUTPUT_DIR = 'outputs'


# ─── PREPROCESSING ────────────────────────────────────────────────────────────

TIER3 = {'vv': 'w', '|3': 'b', 'ph': 'f', 'ck': 'k'}
TIER1 = {'1': 'i', '3': 'e', '4': 'a', '5': 's',
         '0': 'o', '7': 't', '6': 'b', '9': 'g'}
TIER2 = {'@': 'a', '|': 'l', '!': 'i', '$': 's', '+': 't'}


def apply_leet_normalization(text):
    for _ in range(3):
        for old, new in TIER3.items():
            text = text.replace(old, new)
        for old, new in TIER1.items():
            text = text.replace(old, new)
        for old, new in TIER2.items():
            text = text.replace(old, new)
    return text


def preprocess_level1(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_level2(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = apply_leet_normalization(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_level3(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = apply_leet_normalization(text)

    # (1) Repeated character reduction: 3+ identical chars -> 2
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)

    # (2) Unicode homoglyph normalization
    text = unicodedata.normalize('NFKD', text)
    text = text.encode('ascii', 'ignore').decode('ascii')

    # (3) Fragmentation normalization: s.i.t.u.s -> situs
    text = re.sub(r'\b(\w\.){2,}\w\b',
                  lambda m: m.group().replace('.', ''), text)
    text = re.sub(r'\b(\w-){2,}\w\b',
                  lambda m: m.group().replace('-', ''), text)

    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


PREPROCESSORS = {1: preprocess_level1, 2: preprocess_level2, 3: preprocess_level3}


# ─── MODEL FACTORIES ──────────────────────────────────────────────────────────

def build_svm_cv():
    return GridSearchCV(
        LinearSVC(random_state=RANDOM_STATE),
        param_grid={'C': [0.1, 1, 10]},
        cv=5, scoring='f1', n_jobs=-1
    )


def build_lr_cv():
    return GridSearchCV(
        LogisticRegression(penalty='l2', random_state=RANDOM_STATE, max_iter=1000),
        param_grid={'C': [0.1, 1, 10]},
        cv=5, scoring='f1', n_jobs=-1
    )


def build_rf_cv():
    return GridSearchCV(
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid={'max_depth': [None, 10, 20, 30]},
        cv=5, scoring='f1', n_jobs=-1
    )


def build_nb():
    return MultinomialNB(alpha=1.0)


def build_voting():
    svm_prob = SVC(kernel='linear', probability=True, random_state=RANDOM_STATE, C=1)
    lr_final = LogisticRegression(penalty='l2', C=1, random_state=RANDOM_STATE, max_iter=1000)
    nb_final = MultinomialNB(alpha=1.0)
    return VotingClassifier(
        estimators=[('svm', svm_prob), ('lr', lr_final), ('nb', nb_final)],
        voting='soft'
    )


def build_stacking():
    rf_base = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    lr_base = LogisticRegression(penalty='l2', C=1, random_state=RANDOM_STATE, max_iter=1000)
    svm_meta = LinearSVC(C=1, random_state=RANDOM_STATE)
    return StackingClassifier(
        estimators=[('rf', rf_base), ('lr', lr_base)],
        final_estimator=svm_meta,
        cv=5, n_jobs=-1
    )


EXPERIMENTS = [
    ('SVM',           1, build_svm_cv),
    ('SVM',           2, build_svm_cv),
    ('SVM',           3, build_svm_cv),
    ('LogReg',        1, build_lr_cv),
    ('LogReg',        2, build_lr_cv),
    ('LogReg',        3, build_lr_cv),
    ('NaiveBayes',    1, build_nb),
    ('NaiveBayes',    2, build_nb),
    ('NaiveBayes',    3, build_nb),
    ('RandomForest',  1, build_rf_cv),
    ('RandomForest',  2, build_rf_cv),
    ('RandomForest',  3, build_rf_cv),
    # 2 ensembles at the best preprocessing level
    ('Voting',        3, build_voting),
    ('Stacking',      3, build_stacking),
]


# ─── EVALUATION ───────────────────────────────────────────────────────────────

def evaluate_model(model, X_test_vec, y_test, model_name):
    y_pred = model.predict(X_test_vec)
    return {
        'model': model_name,
        'y_pred': y_pred,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(
            y_test, y_pred, target_names=['NP', 'P'], zero_division=0
        ),
    }


def gap_verdict(gap):
    if gap < 0.01:
        return 'well generalized'
    if gap < 0.03:
        return 'mild overfit (normal)'
    if gap < 0.05:
        return 'moderate overfit'
    return 'OVERFIT — investigate'


# ─── PLOTS ────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(results, out_path):
    n = len(results)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    for i, r in enumerate(results):
        sns.heatmap(r['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['NP', 'P'], yticklabels=['NP', 'P'],
                    ax=axes[i], cbar=False)
        axes[i].set_title(f"{r['model']} (L{r['level']})")
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')

    for j in range(n, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_f1_comparison(results, out_path):
    base_models_order = ['SVM', 'LogReg', 'NaiveBayes', 'RandomForest']
    ensembles_order = ['Voting', 'Stacking']
    level_colors = {1: '#93c5fd', 2: '#3b82f6', 3: '#1e3a8a'}
    ensemble_color = '#f59e0b'

    fig, ax = plt.subplots(figsize=(13, 6))

    bar_width = 0.25
    group_gap = 1.2
    positions, heights, colors = [], [], []
    group_centers, group_labels = [], []

    x_cursor = 0.0
    for m in base_models_order:
        rs = sorted([r for r in results if r['model'] == m], key=lambda x: x['level'])
        if not rs:
            continue
        centers = []
        for j, r in enumerate(rs):
            p = x_cursor + j * bar_width
            positions.append(p)
            heights.append(r['f1'])
            colors.append(level_colors[r['level']])
            centers.append(p)
        group_centers.append(np.mean(centers))
        group_labels.append(m)
        x_cursor += len(rs) * bar_width + group_gap * bar_width

    x_cursor += group_gap * bar_width

    for m in ensembles_order:
        rs = [r for r in results if r['model'] == m]
        for r in rs:
            positions.append(x_cursor)
            heights.append(r['f1'])
            colors.append(ensemble_color)
            group_centers.append(x_cursor)
            group_labels.append(m)
            x_cursor += bar_width + group_gap * bar_width

    ax.bar(positions, heights, bar_width, color=colors, edgecolor='black', linewidth=0.4)
    for p, h in zip(positions, heights):
        ax.text(p, h + 0.0008, f'{h:.4f}', ha='center', fontsize=7)

    y_min = max(0.0, min(heights) - 0.015)
    y_max = min(1.0, max(heights) + 0.012)

    ax.set_xticks(group_centers)
    ax.set_xticklabels(group_labels, rotation=0)
    ax.set_ylabel('F1-Score (weighted)')
    ax.set_title('F1-Score Across 14 Model Configurations (zoomed)')
    ax.set_ylim(y_min, y_max)
    ax.grid(axis='y', alpha=0.3)

    legend_elems = [
        Patch(facecolor=level_colors[1], label='Level 1 (baseline)'),
        Patch(facecolor=level_colors[2], label='Level 2 (+ leet norm)'),
        Patch(facecolor=level_colors[3], label='Level 3 (+ advanced norm)'),
        Patch(facecolor=ensemble_color, label='Ensemble (Level 3)'),
    ]
    ax.legend(handles=legend_elems, loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_preprocessing_ablation(results, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    by_model = {}
    for r in results:
        by_model.setdefault(r['model'], []).append((r['level'], r['f1']))

    base_markers = {'SVM': 'o', 'LogReg': 's',
                    'RandomForest': '^', 'NaiveBayes': 'D'}
    base_colors = {'SVM': '#1f77b4', 'LogReg': '#ff7f0e',
                   'RandomForest': '#2ca02c', 'NaiveBayes': '#d62728'}
    base_models = ['SVM', 'LogReg', 'RandomForest', 'NaiveBayes']

    ensemble_markers = {'Voting': '*', 'Stacking': 'P'}
    ensemble_colors = {'Voting': '#9467bd', 'Stacking': '#8c564b'}
    ensembles = ['Voting', 'Stacking']

    all_f1s = [r['f1'] for r in results]
    y_min = max(0.0, min(all_f1s) - 0.01)
    y_max = min(1.0, max(all_f1s) + 0.012)

    # Base models: line plot across all 3 levels.
    for m in base_models:
        if m not in by_model:
            continue
        pts = sorted(by_model[m])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=base_markers[m], markersize=11,
                linewidth=2.2, label=m, color=base_colors[m])
        for x, y in zip(xs, ys):
            ax.annotate(f'{y:.4f}', xy=(x, y), xytext=(0, 10),
                        textcoords='offset points', ha='center',
                        fontsize=9, color=base_colors[m], fontweight='bold')

    ensemble_x_offset = {'Voting': 3.18, 'Stacking': 3.36}
    for m in ensembles:
        if m not in by_model:
            continue
        for _orig_x, y in by_model[m]:
            x_pos = ensemble_x_offset[m]
            ax.scatter(x_pos, y, marker=ensemble_markers[m], s=260,
                       color=ensemble_colors[m],
                       edgecolors='black', linewidths=0.8,
                       label=f'{m} (L3 only)', zorder=5)
            ax.annotate(f'{y:.4f}', xy=(x_pos, y), xytext=(0, 12),
                        textcoords='offset points', ha='center',
                        fontsize=9, color=ensemble_colors[m],
                        fontweight='bold')

    ax.axvline(x=3.08, linestyle='--', color='gray', alpha=0.5, linewidth=1)
    ax.text(3.27, y_min + (y_max - y_min) * 0.04,
            'Ensembles\n(L3 only)', ha='center', va='bottom',
            fontsize=8.5, color='gray', style='italic')

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['Level 1\n(baseline)',
                        'Level 2\n(+ leet norm)',
                        'Level 3\n(+ advanced norm)'])
    ax.set_xlim(0.7, 3.55)
    ax.set_xlabel('Preprocessing Level')
    ax.set_ylabel('F1-Score (weighted)')
    ax.set_title('Effect of Preprocessing Level on F1-Score (zoomed)')
    ax.set_ylim(y_min, y_max)
    ax.grid(alpha=0.3, which='major')
    ax.grid(alpha=0.15, which='minor', linestyle=':')
    ax.minorticks_on()
    ax.legend(loc='lower right', framealpha=0.95, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_overfitting_diagnostic(results, out_path):
    fig, ax = plt.subplots(figsize=(16, 6))

    labels = [f"{r['model']} L{r['level']}" for r in results]
    positions = np.arange(len(results))
    width = 0.27

    train_f1s = [r['train_f1'] for r in results]
    test_f1s = [r['f1'] for r in results]
    cv_f1s = [r['cv_f1'] if r['cv_f1'] is not None else np.nan for r in results]

    ax.bar(positions - width, train_f1s, width, label='Train F1', color='#3b82f6')
    ax.bar(positions, cv_f1s, width, label='CV F1 (5-fold)', color='#10b981')
    ax.bar(positions + width, test_f1s, width, label='Test F1', color='#f59e0b')

    for p, v in zip(positions - width, train_f1s):
        ax.text(p, v + 0.003, f'{v:.3f}', ha='center', fontsize=6)
    for p, v in zip(positions, cv_f1s):
        if not np.isnan(v):
            ax.text(p, v + 0.003, f'{v:.3f}', ha='center', fontsize=6)
    for p, v in zip(positions + width, test_f1s):
        ax.text(p, v + 0.003, f'{v:.3f}', ha='center', fontsize=6)

    all_vals = train_f1s + test_f1s + [v for v in cv_f1s if not np.isnan(v)]
    y_min = max(0.0, min(all_vals) - 0.015)
    y_max = min(1.0, max(all_vals) + 0.012)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel('F1-Score (weighted)')
    ax.set_title('Overfitting Diagnostic: Train vs CV vs Test F1')
    ax.set_ylim(y_min, y_max)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


# ─── ERROR ANALYSIS ───────────────────────────────────────────────────────────

def write_error_analysis(results, X_test_per_level, y_test, out_path):
    lines = []
    for r in results:
        lvl = r['level']
        cm = r['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        n = tn + fp + fn + tp

        y_pred = r['y_pred']
        raw_texts = X_test_per_level[lvl]
        fp_texts = [raw_texts[i] for i in range(len(y_test))
                    if y_test[i] == 0 and y_pred[i] == 1][:5]
        fn_texts = [raw_texts[i] for i in range(len(y_test))
                    if y_test[i] == 1 and y_pred[i] == 0][:5]

        lines.append(f"=== {r['model']} (Level {lvl}) ===")
        lines.append('Confusion Matrix:')
        lines.append(f'[[{tn}, {fp}],')
        lines.append(f' [{fn}, {tp}]]')
        lines.append('')
        lines.append(f'False Positives (NP predicted as P): {fp} samples')
        lines.append(f'False Negatives (P predicted as NP): {fn} samples')
        lines.append('')
        lines.append('Sample False Positives (first 5):')
        for t in fp_texts:
            lines.append(f'- "{t}"')
        lines.append('')
        lines.append('Sample False Negatives (first 5):')
        for t in fn_texts:
            lines.append(f'- "{t}"')
        lines.append('')
        lines.append('Analysis notes:')
        lines.append(f'- FP rate: {fp / n * 100:.2f}%')
        lines.append(f'- FN rate: {fn / n * 100:.2f}%')
        lines.append('')
        lines.append('')

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def write_best_model_report(results, out_path):
    best = max(results, key=lambda r: r['f1'])
    cm = best['confusion_matrix']
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"Best Model: {best['model']} (Level {best['level']})\n")
        f.write('=' * 60 + '\n\n')
        f.write(f"Accuracy:  {best['accuracy']:.4f}\n")
        f.write(f"Precision: {best['precision']:.4f}\n")
        f.write(f"Recall:    {best['recall']:.4f}\n")
        f.write(f"F1-Score:  {best['f1']:.4f}\n")
        f.write(f"Train F1:  {best['train_f1']:.4f}\n")
        if best['cv_f1'] is not None:
            f.write(f"CV F1:     {best['cv_f1']:.4f}\n")
        f.write(f"Train-Test Gap: {best['train_f1'] - best['f1']:+.4f} "
                f"({gap_verdict(best['train_f1'] - best['f1'])})\n\n")
        f.write('Confusion Matrix:\n')
        f.write(str(cm) + '\n\n')
        f.write('Classification Report:\n')
        f.write(best['classification_report'])


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('Loading dataset...')
    print('=' * 60)
    df = pd.read_csv(DATA_PATH)
    print(f'Shape: {df.shape}')
    print(f'Columns: {df.columns.tolist()}')

    # X = komentar (raw, with leet/unicode/emoji obfuscation still present)
    # y = label (1 = P/promo, 0 = NP/non-promo)
    X = df['komentar'].fillna('').astype(str)
    y = pd.to_numeric(df['label'], errors='coerce')
    mask = y.isin([0, 1]) & (X.str.strip() != '')
    X = X[mask].tolist()
    y = y[mask].astype(int).tolist()

    print(f'After cleaning: {len(X)} samples')
    print('Class distribution:', dict(pd.Series(y).value_counts()))
    print()

    # Stratified train/test split.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    print(f'Train: {len(X_train_raw)} | Test: {len(X_test_raw)}\n')

    # Pre-compute preprocessed versions for each level.
    print('Preprocessing...')
    X_train_per_level = {}
    X_test_per_level = {}
    for lvl, fn in PREPROCESSORS.items():
        X_train_per_level[lvl] = [fn(t) for t in X_train_raw]
        X_test_per_level[lvl] = [fn(t) for t in X_test_raw]
    print('Preprocessing done.\n')

    # Vectorize once per level + oversample.
    print('Vectorizing (TF-IDF) + Random Oversampling...')
    Xtr_vec_per_level = {}
    Xte_vec_per_level = {}
    Xtr_resampled_per_level = {}
    ytr_resampled_per_level = {}

    for lvl in PREPROCESSORS:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
        Xtr = vec.fit_transform(X_train_per_level[lvl])
        Xte = vec.transform(X_test_per_level[lvl])

        ros = RandomOverSampler(random_state=RANDOM_STATE)
        Xtr_res, ytr_res = ros.fit_resample(Xtr, y_train)

        Xtr_vec_per_level[lvl] = Xtr
        Xte_vec_per_level[lvl] = Xte
        Xtr_resampled_per_level[lvl] = Xtr_res
        ytr_resampled_per_level[lvl] = ytr_res

        print(f'  Level {lvl}: vocab={len(vec.vocabulary_):>6} | '
              f'train={Xtr.shape[0]} -> resampled={Xtr_res.shape[0]}')
    print()

    # Run all 14 experiments.
    results = []
    for i, (model_name, lvl, builder) in enumerate(EXPERIMENTS, 1):
        print('=' * 60)
        print(f'[{i}/{len(EXPERIMENTS)}] {model_name} - Level {lvl}')
        print('=' * 60)

        model = builder()
        Xtr_res = Xtr_resampled_per_level[lvl]
        ytr_res = ytr_resampled_per_level[lvl]
        Xtr_orig = Xtr_vec_per_level[lvl]
        Xte = Xte_vec_per_level[lvl]

        model.fit(Xtr_res, ytr_res)
        if hasattr(model, 'best_params_'):
            print(f'  Best params: {model.best_params_}')

        r = evaluate_model(model, Xte, y_test, model_name)
        r['level'] = lvl
        r['train_f1'] = f1_score(
            y_train, model.predict(Xtr_orig), average='weighted', zero_division=0
        )
        r['cv_f1'] = float(model.best_score_) if hasattr(model, 'best_score_') else None
        results.append(r)

        print(f"  Accuracy:  {r['accuracy']:.4f}")
        print(f"  Precision: {r['precision']:.4f}")
        print(f"  Recall:    {r['recall']:.4f}")
        print(f"  Test F1:   {r['f1']:.4f}")
        print(f"  Train F1:  {r['train_f1']:.4f}", end='')
        if r['cv_f1'] is not None:
            print(f"  | CV F1: {r['cv_f1']:.4f}", end='')
        print('\n')

    # Save outputs.
    print('=' * 60)
    print('Saving outputs...')
    print('=' * 60)

    summary_df = pd.DataFrame([{
        'model_name': r['model'],
        'preprocessing_level': f"Level {r['level']}",
        'accuracy': round(r['accuracy'], 4),
        'precision': round(r['precision'], 4),
        'recall': round(r['recall'], 4),
        'f1_score': round(r['f1'], 4),
    } for r in results])
    p = os.path.join(OUTPUT_DIR, 'results_summary.csv')
    summary_df.to_csv(p, index=False)
    print(f'  -> {p}')

    diag_df = pd.DataFrame([{
        'model': r['model'],
        'level': f"L{r['level']}",
        'train_f1': round(r['train_f1'], 4),
        'cv_f1': round(r['cv_f1'], 4) if r['cv_f1'] is not None else None,
        'test_f1': round(r['f1'], 4),
        'train_test_gap': round(r['train_f1'] - r['f1'], 4),
        'verdict': gap_verdict(r['train_f1'] - r['f1']),
    } for r in results])
    p = os.path.join(OUTPUT_DIR, 'overfitting_diagnostic.csv')
    diag_df.to_csv(p, index=False)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'confusion_matrices.png')
    plot_confusion_matrices(results, p)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'f1_comparison_chart.png')
    plot_f1_comparison(results, p)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'preprocessing_ablation_chart.png')
    plot_preprocessing_ablation(results, p)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'overfitting_diagnostic.png')
    plot_overfitting_diagnostic(results, p)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'error_analysis.txt')
    write_error_analysis(results, X_test_per_level, y_test, p)
    print(f'  -> {p}')

    p = os.path.join(OUTPUT_DIR, 'best_model_report.txt')
    write_best_model_report(results, p)
    print(f'  -> {p}')

    # Print overfitting verdict table at the end for quick scan.
    print()
    print('=' * 85)
    print('Overfitting verdict')
    print('=' * 85)
    print(f"{'Model':<20} {'Train F1':>9} {'CV F1':>9} {'Test F1':>9} {'Gap':>9}  Verdict")
    print('-' * 85)
    for r in results:
        cv_str = f"{r['cv_f1']:.4f}" if r['cv_f1'] is not None else '   n/a '
        gap = r['train_f1'] - r['f1']
        name = f"{r['model']} L{r['level']}"
        print(f"{name:<20} {r['train_f1']:>9.4f} {cv_str:>9} "
              f"{r['f1']:>9.4f} {gap:>+9.4f}  {gap_verdict(gap)}")

    print('\nAll outputs saved!')


if __name__ == '__main__':
    main()
