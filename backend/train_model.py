"""
backend/train_model.py
======================
Run this ONCE locally in VS Code terminal before pushing to GitHub.
It trains the heart-risk model and saves it to backend/model/.
Render will use these pkl files automatically when it starts the app.

Usage:
    cd backend
    python train_model.py

Output files (commit these to GitHub):
    model/heart_risk_model.pkl
    model/scaler.pkl
    model/metrics.json
"""

import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              precision_score, recall_score, f1_score)
import joblib

# ── 1. Dataset ────────────────────────────────────────────────────────────
# To use the real UCI Heart Disease CSV, replace with:
#   df = pd.read_csv('data/heart.csv')

def make_data(n=1000, seed=42):
    np.random.seed(seed)
    d = {
        'age':                np.random.randint(29, 77, n),
        'sex':                np.random.randint(0, 2, n),
        'chest_pain':         np.random.randint(0, 4, n),
        'blood_pressure':     np.random.randint(94, 200, n),
        'cholesterol':        np.random.randint(126, 564, n),
        'fasting_blood_sugar':np.random.randint(0, 2, n),
        'resting_ecg':        np.random.randint(0, 3, n),
        'max_heart_rate':     np.random.randint(71, 202, n),
        'exercise_angina':    np.random.randint(0, 2, n),
        'st_depression':      np.round(np.random.uniform(0, 6.2, n), 1),
        'st_slope':           np.random.randint(0, 3, n),
        'vessels':            np.random.randint(0, 4, n),
        'thal':               np.random.randint(0, 3, n),
    }
    df = pd.DataFrame(d)
    risk = (
        (df['age'] > 55).astype(int)          * 0.20 +
        (df['cholesterol'] > 240).astype(int) * 0.15 +
        (df['blood_pressure'] > 140).astype(int)*0.15 +
        (df['chest_pain'] >= 2).astype(int)   * 0.15 +
        (df['exercise_angina']==1).astype(int) * 0.15 +
        (df['st_depression'] > 2).astype(int) * 0.10 +
        np.random.uniform(0, 0.10, n)
    )
    df['target'] = (risk > 0.45).astype(int)
    return df

df = make_data()
print(f"Dataset: {df.shape[0]} rows\n{df['target'].value_counts().to_string()}\n")

# ── 2. Preprocess ─────────────────────────────────────────────────────────
FEATURES = ['age','sex','chest_pain','blood_pressure','cholesterol',
            'fasting_blood_sugar','resting_ecg','max_heart_rate',
            'exercise_angina','st_depression','st_slope','vessels','thal']

X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df['target'], test_size=0.2, random_state=42, stratify=df['target'])

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

# ── 3. Train & compare ────────────────────────────────────────────────────
candidates = {
    'RandomForest':       RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    'GradientBoosting':   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
}

results = {}; best_name = None; best_auc = 0; best_clf = None
print("=" * 55); print("MODEL COMPARISON"); print("=" * 55)

for name, clf in candidates.items():
    clf.fit(X_train_sc, y_train)
    yp = clf.predict(X_test_sc)
    yb = clf.predict_proba(X_test_sc)[:,1]
    m  = {'accuracy': round(accuracy_score(y_test,yp)*100,2),
          'auc':       round(roc_auc_score(y_test,yb),4),
          'precision': round(precision_score(y_test,yp)*100,2),
          'recall':    round(recall_score(y_test,yp)*100,2),
          'f1':        round(f1_score(y_test,yp)*100,2)}
    results[name] = m
    print(f"\n{name}:")
    for k,v in m.items(): print(f"  {k:12s}: {v}")
    if m['auc'] > best_auc:
        best_auc=m['auc']; best_name=name; best_clf=clf

print(f"\n✅ Best: {best_name} (AUC={best_auc})")

# ── 4. Feature importance ─────────────────────────────────────────────────
importance = {}
if hasattr(best_clf, 'feature_importances_'):
    importance = dict(zip(FEATURES, best_clf.feature_importances_.round(4)))
    print("\nFeature Importance:")
    for feat, imp in sorted(importance.items(), key=lambda x:-x[1]):
        print(f"  {feat:22s} {'█'*int(imp*50)} {imp:.4f}")

# ── 5. Save ───────────────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(best_clf, 'model/heart_risk_model.pkl')
joblib.dump(scaler,   'model/scaler.pkl')
with open('model/metrics.json', 'w') as f:
    json.dump({'best_model':best_name,'all_results':results,
               'feature_importance':importance,'features':FEATURES}, f, indent=2)

print("\n✅ Saved: model/heart_risk_model.pkl")
print("✅ Saved: model/scaler.pkl")
print("✅ Saved: model/metrics.json")
print("\nNext: commit everything to GitHub → Render auto-deploys.")
