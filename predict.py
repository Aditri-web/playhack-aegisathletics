import os
import sys
import pickle
import numpy as np
import pandas as pd
from improved_pipeline import extract_all_features

def run_inference(data_dir, output_csv="submission.csv"):
    print("Loading serialized models & metadata...")
    model_dir = "models"
    with open(os.path.join(model_dir, 'metadata.pkl'), 'rb') as f:
        meta = pickle.load(f)
    with open(os.path.join(model_dir, 'classifiers.pkl'), 'rb') as f:
        classifiers = pickle.load(f)
    with open(os.path.join(model_dir, 'onset_regressors.pkl'), 'rb') as f:
        onset_regs = pickle.load(f)
    with open(os.path.join(model_dir, 'rec_regressors.pkl'), 'rb') as f:
        rec_regs = pickle.load(f)

    feat_cols = meta['feat_cols']
    obj_cols = meta['obj_cols']
    label_encoders = meta['label_encoders']
    sport_rc_map = meta['sport_rc_map']
    global_mean_rc = meta['global_mean_rc']
    opt_thresh = meta['optimal_threshold']

    print("Extracting features from target directory...")
    te_feats, _ = extract_all_features(data_dir, 'athlete_metadata.csv',
                                        'dailyActivity_merged copy.csv', is_train=False)
    te_athlete_ids = te_feats['athlete_id'].copy()

    # Apply label encoders
    for col in obj_cols:
        le = label_encoders[col]
        te_feats[col + '_enc'] = le.transform(te_feats[col].fillna('unknown').astype(str))

    # Coerce numerics
    NUMERIC_FORCE = ['age', 'height_cm', 'weight_kg_baseline', 'years_playing',
                     'prior_season_injury_count']
    for col in NUMERIC_FORCE:
        if col in te_feats.columns:
            te_feats[col] = pd.to_numeric(te_feats[col], errors='coerce')

    te_num = te_feats.select_dtypes(include=[np.number])
    X_te = te_num[feat_cols].values.astype(np.float64)

    # 1. Run Classifier Ensemble
    print("Evaluating Stage-1 Classifier Ensemble...")
    test_probs = np.zeros(len(X_te))
    for clf in classifiers:
        test_probs += clf.predict_proba(X_te)[:, 1] / len(classifiers)

    # 2. Build stacked features
    X_te_reg = np.column_stack([X_te, test_probs])
    
    sport_idx = feat_cols.index('sport_enc')
    sports_te = X_te[:, sport_idx]
    sport_mean_te = np.array([sport_rc_map.get(s, global_mean_rc) for s in sports_te])
    X_te_reg = np.column_stack([X_te_reg, sport_mean_te])

    # 3. Run Timing Regressors Ensemble
    print("Evaluating Stage-2 Regressors...")
    test_onset = np.zeros(len(X_te))
    test_rec   = np.zeros(len(X_te))
    
    for r_on in onset_regs:
        test_onset += r_on.predict(X_te_reg) / len(onset_regs)
    for r_rc in rec_regs:
        test_rec += r_rc.predict(X_te_reg) / len(rec_regs)

    # 4. Post-processing & formatting guards
    test_preds   = (test_probs >= opt_thresh).astype(int)
    test_onset_r = np.clip(np.round(test_onset), 1, 30).astype(int)
    test_rec_r   = np.clip(np.round(test_rec),   1, 60).astype(int)

    submission = pd.DataFrame({
        'athlete_id':             te_athlete_ids.astype(int),
        'injured_in_risk_window': test_preds,
        'onset_day_offset':       test_onset_r,
        'recovery_duration':      test_rec_r
    })

    submission.to_csv(output_csv, index=False)
    print(f"✅ Submission saved to {output_csv}")
    print(f"   Predicted injured: {test_preds.sum()} / {len(test_preds)}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_test_data_directory> [<output_csv>]")
        sys.exit(1)
    data_path = sys.argv[1]
    out_file = sys.argv[2] if len(sys.argv) > 2 else "submission.csv"
    run_inference(data_path, out_file)
