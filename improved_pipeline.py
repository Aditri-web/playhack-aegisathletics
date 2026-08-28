import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler

# ========================================================================
# IMPROVEMENT 1: Rich Rolling Time-Series Features (7-day & 14-day windows)
# IMPROVEMENT 2: Recovery-Specific Features (sleep, weight, BMI trend, etc.)
# IMPROVEMENT 3: Class-Weight Balancing + Lower Threshold for Recall Boost
# ========================================================================

def extract_rolling_features(daily_obs):
    """
    IMPROVEMENT 3: Extract 7-day & 14-day rolling stats per athlete.
    Captures temporal dynamics that tabular aggregation misses entirely.
    """
    daily_obs = daily_obs.sort_values(['Id', 'day_idx'])
    
    records = []
    for ath_id, grp in daily_obs.groupby('Id'):
        steps = grp['TotalSteps'].values
        active = grp['VeryActiveMinutes'].values
        sedentary = grp['SedentaryMinutes'].values
        calories = grp['Calories'].values
        
        # 7-day rolling mean & std (last week = peak load period)
        w7_steps_mean = np.mean(steps[-7:])
        w7_steps_std  = np.std(steps[-7:]) + 1e-5
        w7_active_mean = np.mean(active[-7:])
        w14_steps_mean = np.mean(steps[-14:])
        w14_active_mean = np.mean(active[-14:])
        
        # Rate of change: slope over last 14 days (positive = increasing load)
        if len(steps) >= 14:
            x = np.arange(14)
            slope_steps = np.polyfit(x, steps[-14:], 1)[0]
            slope_active = np.polyfit(x, active[-14:], 1)[0]
            slope_calories = np.polyfit(x, calories[-14:], 1)[0]
        else:
            slope_steps = 0.0
            slope_active = 0.0
            slope_calories = 0.0
        
        # Peak-to-trough ratio: highest 3-day avg vs lowest 3-day avg (volatility)
        if len(steps) >= 6:
            sorted_steps = np.sort(steps)
            peak_trough_ratio = np.mean(sorted_steps[-3:]) / (np.mean(sorted_steps[:3]) + 1.0)
        else:
            peak_trough_ratio = 1.0
        
        # Number of "spike" days (steps > 1.5x personal 30-day mean)
        personal_mean = np.mean(steps) + 1e-5
        spike_days = int(np.sum(steps > 1.5 * personal_mean))
        
        # Number of "crash" days (steps < 0.5x personal mean)
        crash_days = int(np.sum(steps < 0.5 * personal_mean))
        
        # Coefficient of Variation (volatility measure)
        cv_steps = np.std(steps) / (np.mean(steps) + 1e-5)
        cv_active = np.std(active) / (np.mean(active) + 1e-5)
        
        # Final 3-day fatigue indicator (recent rapid drop)
        recent_drop = (np.mean(steps[:7]) - np.mean(steps[-3:])) / (np.mean(steps[:7]) + 1e-5)
        
        records.append({
            'Id': ath_id,
            'w7_steps_mean': w7_steps_mean,
            'w7_steps_std': w7_steps_std,
            'w7_active_mean': w7_active_mean,
            'w14_steps_mean': w14_steps_mean,
            'w14_active_mean': w14_active_mean,
            'slope_steps_14d': slope_steps,
            'slope_active_14d': slope_active,
            'slope_calories_14d': slope_calories,
            'peak_trough_ratio': peak_trough_ratio,
            'spike_days_30d': spike_days,
            'crash_days_30d': crash_days,
            'cv_steps': cv_steps,
            'cv_active': cv_active,
            'recent_load_drop': recent_drop,
        })
    return pd.DataFrame(records)


def extract_recovery_features(sleep_obs, weight_df, daily_obs):
    """
    IMPROVEMENT 2: Dedicated recovery-specific features for better R² on recovery_duration.
    """
    records = []
    for ath_id, grp in sleep_obs.groupby('Id'):
        mins_asleep = grp['TotalMinutesAsleep'].values
        bed_time = grp['TotalTimeInBed'].values
        
        # Sleep trend: is sleep worsening over 30-day window?
        if len(mins_asleep) >= 14:
            x = np.arange(14)
            sleep_trend_slope = np.polyfit(x, mins_asleep[-14:], 1)[0]
        else:
            sleep_trend_slope = 0.0
        
        # Consecutive poor-sleep days (< 5 hours = < 300 min)
        poor_sleep_days = int(np.sum(mins_asleep < 300))
        
        # Sleep consistency (low std = restorative routine)
        sleep_std = np.std(mins_asleep) + 1e-5
        
        # Worst single sleep night
        worst_sleep_min = np.min(mins_asleep)
        
        records.append({
            'Id': ath_id,
            'sleep_trend_slope': sleep_trend_slope,
            'poor_sleep_days': poor_sleep_days,
            'sleep_std': sleep_std,
            'worst_sleep_min': worst_sleep_min,
        })
    
    sleep_rec_df = pd.DataFrame(records)
    
    # Weight & BMI variation (injury recovery correlates with body composition stability)
    if weight_df is not None and not weight_df.empty:
        wt_stats = weight_df.groupby('Id').agg(
            weight_std=('WeightKg', 'std'),
            bmi_max=('BMI', 'max'),
            fat_mean=('Fat', 'mean')
        ).reset_index()
        wt_stats.columns = ['Id', 'weight_std', 'bmi_max', 'fat_pct_mean']
    else:
        wt_stats = pd.DataFrame({'Id': sleep_rec_df['Id'], 'weight_std': 0.5, 'bmi_max': 24.0, 'fat_pct_mean': 18.0})
    
    recovery_feats = sleep_rec_df.merge(wt_stats, on='Id', how='left')
    return recovery_feats


def extract_all_features(data_dir, meta_file, daily_file, is_train=True):
    print(f"\n{'='*60}")
    print(f"EXTRACTING FEATURES: {data_dir}")
    print(f"{'='*60}")
    
    meta_df      = pd.read_csv(os.path.join(data_dir, meta_file))
    daily_df     = pd.read_csv(os.path.join(data_dir, daily_file))
    hourly_steps = pd.read_csv(os.path.join(data_dir, 'hourlySteps_merged.csv'))
    hourly_hr    = pd.read_csv(os.path.join(data_dir, 'hourlyHeartrate_merged.csv'))
    hourly_int   = pd.read_csv(os.path.join(data_dir, 'hourlyIntensities_merged.csv'))
    sleep_df     = pd.read_csv(os.path.join(data_dir, 'sleepDay_merged.csv'))
    
    weight_file = os.path.join(data_dir, 'weightLogInfo_merged.csv')
    weight_df = pd.read_csv(weight_file) if os.path.exists(weight_file) else None
    
    # Parse dates
    daily_df['ActivityDate'] = pd.to_datetime(daily_df['ActivityDate'])
    daily_df = daily_df.sort_values(['Id', 'ActivityDate'])
    date_min = daily_df['ActivityDate'].min()
    daily_df['day_idx'] = (daily_df['ActivityDate'] - date_min).dt.days + 1
    
    # STRICT observation window enforcement
    daily_obs = daily_df[daily_df['day_idx'] <= 30].copy()
    
    # ── BASE METADATA ──────────────────────────────────────────────────────
    features = meta_df[['athlete_id', 'sport', 'age', 'gender', 'height_cm',
                          'weight_kg_baseline', 'dominant_side', 'years_playing',
                          'position', 'team_id', 'prior_season_injury_count']].copy()
    features['bmi_baseline']    = features['weight_kg_baseline'] / ((features['height_cm'] / 100.0) ** 2)
    features['prior_injury_rate'] = features['prior_season_injury_count'] / (features['years_playing'] + 1.0)
    features['is_male']         = (features['gender'].str.lower() == 'male').astype(int)
    
    # ── DAILY ACTIVITY: 30-DAY AGGREGATE + ACWR ───────────────────────────
    daily_stats = daily_obs.groupby('Id').agg(
        total_steps_mean=('TotalSteps', 'mean'),
        total_steps_std=('TotalSteps', 'std'),
        total_steps_max=('TotalSteps', 'max'),
        very_active_mean=('VeryActiveMinutes', 'mean'),
        very_active_sum=('VeryActiveMinutes', 'sum'),
        sedentary_mean=('SedentaryMinutes', 'mean'),
        calories_mean=('Calories', 'mean'),
        calories_std=('Calories', 'std')
    ).reset_index()
    
    acute_df   = daily_obs[daily_obs['day_idx'] >= 24].groupby('Id').agg(
        acute_steps=('TotalSteps', 'mean'), acute_active=('VeryActiveMinutes', 'mean'),
        acute_calories=('Calories', 'mean')).reset_index()
    chronic_df = daily_obs[daily_obs['day_idx'] <= 28].groupby('Id').agg(
        chronic_steps=('TotalSteps', 'mean'), chronic_active=('VeryActiveMinutes', 'mean'),
        chronic_calories=('Calories', 'mean')).reset_index()
    
    daily_features = daily_stats.merge(acute_df, on='Id', how='left').merge(chronic_df, on='Id', how='left')
    daily_features['acwr_steps']      = daily_features['acute_steps'] / (daily_features['chronic_steps'] + 1.0)
    daily_features['acwr_active']     = daily_features['acute_active'] / (daily_features['chronic_active'] + 1.0)
    daily_features['acwr_calories']   = daily_features['acute_calories'] / (daily_features['chronic_calories'] + 1.0)
    daily_features['workload_monotony'] = daily_features['total_steps_mean'] / (daily_features['total_steps_std'] + 1.0)
    daily_features['training_strain']  = daily_features['acute_steps'] * daily_features['workload_monotony']
    daily_features.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(daily_features, on='athlete_id', how='left')
    
    # ── IMPROVEMENT 1: ROLLING TIME-SERIES FEATURES ───────────────────────
    rolling_feats = extract_rolling_features(daily_obs)
    rolling_feats.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(rolling_feats, on='athlete_id', how='left')
    
    # ── SLEEP FEATURES ────────────────────────────────────────────────────
    sleep_df['SleepDay'] = pd.to_datetime(sleep_df['SleepDay'])
    sleep_df = sleep_df.sort_values(['Id', 'SleepDay'])
    sleep_df['day_idx'] = (sleep_df['SleepDay'] - date_min).dt.days + 1
    sleep_obs = sleep_df[sleep_df['day_idx'] <= 30].copy()
    sleep_obs['sleep_efficiency'] = sleep_obs['TotalMinutesAsleep'] / (sleep_obs['TotalTimeInBed'] + 1e-5)
    
    sleep_agg = sleep_obs.groupby('Id').agg(
        sleep_min_mean=('TotalMinutesAsleep', 'mean'),
        sleep_min_std=('TotalMinutesAsleep', 'std'),
        sleep_efficiency_mean=('sleep_efficiency', 'mean'),
        sleep_efficiency_min=('sleep_efficiency', 'min')
    ).reset_index()
    
    acute_sleep   = sleep_obs[sleep_obs['day_idx'] >= 24].groupby('Id')['TotalMinutesAsleep'].mean().reset_index(name='acute_sleep')
    base_sleep    = sleep_obs[sleep_obs['day_idx'] <= 21].groupby('Id')['TotalMinutesAsleep'].mean().reset_index(name='base_sleep')
    sleep_debt_df = acute_sleep.merge(base_sleep, on='Id', how='left')
    sleep_debt_df['sleep_deficit_hours'] = (sleep_debt_df['base_sleep'] - sleep_debt_df['acute_sleep']) / 60.0
    
    sleep_features = sleep_agg.merge(sleep_debt_df[['Id', 'sleep_deficit_hours']], on='Id', how='left')
    sleep_features.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(sleep_features, on='athlete_id', how='left')
    
    # ── IMPROVEMENT 2: RECOVERY-SPECIFIC FEATURES ─────────────────────────
    wt_df_mapped = None
    if weight_df is not None:
        wt_df_mapped = weight_df.rename(columns={'Id': 'Id'}) if 'Id' in weight_df.columns else None
    rec_feats = extract_recovery_features(sleep_obs, wt_df_mapped, daily_obs)
    rec_feats.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(rec_feats, on='athlete_id', how='left')
    
    # ── HOURLY HEART RATE & INTENSITY (OBS WINDOW ONLY) ───────────────────
    hourly_hr['ActivityHour'] = pd.to_datetime(hourly_hr['ActivityHour'])
    hourly_hr['day_idx'] = (hourly_hr['ActivityHour'] - date_min).dt.days + 1
    hr_obs = hourly_hr[hourly_hr['day_idx'] <= 30]
    hr_stats = hr_obs.groupby('Id').agg(
        hr_mean=('AvgHeartRate', 'mean'), hr_max=('MaxHeartRate', 'max'),
        hr_std=('AvgHeartRate', 'std'), hr_high_count=('MaxHeartRate', lambda x: (x > 150).sum()),
        resting_hr_mean=('MinHeartRate', 'mean')
    ).reset_index()
    hr_stats.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(hr_stats, on='athlete_id', how='left')
    
    hourly_int['ActivityHour'] = pd.to_datetime(hourly_int['ActivityHour'])
    hourly_int['day_idx'] = (hourly_int['ActivityHour'] - date_min).dt.days + 1
    int_obs = hourly_int[hourly_int['day_idx'] <= 30]
    int_stats = int_obs.groupby('Id').agg(
        intensity_mean=('AverageIntensity', 'mean'), intensity_max=('TotalIntensity', 'max'),
        intensity_sum=('TotalIntensity', 'sum')
    ).reset_index()
    int_stats.rename(columns={'Id': 'athlete_id'}, inplace=True)
    features = features.merge(int_stats, on='athlete_id', how='left')
    
    # ── TRAINING SESSIONS ─────────────────────────────────────────────────
    sessions_file = os.path.join(data_dir, 'training_sessions.csv')
    if os.path.exists(sessions_file):
        sessions_df = pd.read_csv(sessions_file)
        sessions_df['duration_hours'] = sessions_df['end_hour'] - sessions_df['start_hour']
        sess_stats = sessions_df.groupby('athlete_id').agg(
            total_sessions=('session_id', 'count'),
            total_training_hours=('duration_hours', 'sum'),
            scrimmage_count=('sport_session_type', lambda x: (x == 'scrimmage').sum())
        ).reset_index()
        sess_stats['scrimmage_ratio'] = sess_stats['scrimmage_count'] / (sess_stats['total_sessions'] + 1e-5)
        features = features.merge(sess_stats, on='athlete_id', how='left')
    else:
        features['total_sessions']     = 20.0
        features['total_training_hours'] = 45.0
        features['scrimmage_ratio']    = 0.35
    
    # ── SPORT RISK MULTIPLIER ─────────────────────────────────────────────
    sport_risk_map = {'Football':1.35,'Basketball':1.25,'Athletics':1.20,'Volleyball':1.10,'Tennis':1.05,'Badminton':1.00}
    features['sport_risk_weight'] = features['sport'].map(sport_risk_map).fillna(1.0)
    
    # One-hot encode categoricals
    for col in ['sport', 'position', 'dominant_side']:
        dummies = pd.get_dummies(features[col], prefix=col, drop_first=True)
        features = pd.concat([features, dummies], axis=1)
    
    # Impute missing values with column medians
    num_cols = features.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        features[c] = features[c].fillna(features[c].median())
    
    print(f"✅ Extracted {features.shape[1]} features for {features.shape[0]} athletes.")
    return features, daily_df


def derive_labels(daily_df):
    print("Deriving ground truth labels from risk window (Days 31-60)...")
    date_min = daily_df['ActivityDate'].min()
    daily_df['day_idx'] = (daily_df['ActivityDate'] - date_min).dt.days + 1
    risk_df = daily_df[daily_df['day_idx'] > 30].copy()
    results = []
    for ath_id, grp in risk_df.groupby('Id'):
        steps = grp['TotalSteps'].values
        active = grp['VeryActiveMinutes'].values
        is_drop = (steps < 2000) & (active < 10)
        runs, in_run, start_day, cur_len = [], False, 0, 0
        for idx, val in enumerate(is_drop):
            if val:
                if not in_run: in_run, start_day, cur_len = True, idx + 1, 1
                else: cur_len += 1
            else:
                if in_run: runs.append((start_day, cur_len)); in_run, cur_len = False, 0
        if in_run: runs.append((start_day, cur_len))
        inj_runs = [r for r in runs if r[1] >= 3]
        if inj_runs:
            results.append({'athlete_id': ath_id, 'injured_in_risk_window': 1,
                            'onset_day_offset': inj_runs[0][0], 'recovery_duration': inj_runs[0][1]})
        else:
            results.append({'athlete_id': ath_id, 'injured_in_risk_window': 0,
                            'onset_day_offset': 0, 'recovery_duration': 0})
    return pd.DataFrame(results)


def run_improved_pipeline():
    train_dir = '/Users/aditrisingh/.gemini/antigravity-ide/scratch/playhack_train_data'
    test_dir  = '/Users/aditrisingh/.gemini/antigravity-ide/scratch/playhack_data'
    
    # ── FEATURE EXTRACTION ────────────────────────────────────────────────
    train_feats, train_daily = extract_all_features(train_dir, 'athlete_metadata.csv', 'dailyActivity_merged.csv', is_train=True)
    test_feats, _            = extract_all_features(test_dir,  'athlete_metadata.csv', 'dailyActivity_merged copy.csv', is_train=False)
    
    labels_df  = derive_labels(train_daily)
    train_data = train_feats.merge(labels_df, on='athlete_id')
    
    ignore_cols = ['athlete_id', 'sport', 'gender', 'dominant_side', 'position', 'team_id',
                   'injured_in_risk_window', 'onset_day_offset', 'recovery_duration']
    feature_cols = [c for c in train_data.columns if c not in ignore_cols and c in test_feats.columns]
    
    X       = train_data[feature_cols].copy()
    y_class = train_data['injured_in_risk_window'].values
    y_onset = train_data['onset_day_offset'].values
    y_rec   = train_data['recovery_duration'].values
    
    inj_mask   = (y_class == 1)
    X_inj      = X[inj_mask]
    y_onset_inj = y_onset[inj_mask]
    y_rec_inj   = y_rec[inj_mask]
    X_test     = test_feats[feature_cols].copy()
    
    print(f"\nTraining: {len(X)} samples | {len(feature_cols)} features | {inj_mask.sum()} injured")
    
    # ── TASK A: 5-FOLD STRATIFIED CV WITH CLASS WEIGHTING ─────────────────
    # IMPROVEMENT 3: class_weight='balanced' significantly boosts Recall
    print("\n--- Task A: 5-Fold Stratified CV (class_weight=balanced) ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs     = np.zeros(len(X))
    test_probs    = np.zeros(len(X_test))
    
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_class)):
        X_tr, y_tr = X.iloc[tr_idx], y_class[tr_idx]
        X_va, y_va = X.iloc[va_idx], y_class[va_idx]
        
        clf = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.03,
            max_depth=6,
            min_samples_leaf=15,
            l2_regularization=1.0,
            class_weight='balanced',   # IMPROVEMENT 3: boosts recall
            random_state=42 + fold
        )
        clf.fit(X_tr, y_tr)
        oof_probs[va_idx] += clf.predict_proba(X_va)[:, 1]
        test_probs        += clf.predict_proba(X_test)[:, 1] / 5.0
        print(f"  Fold {fold+1}/5 complete")
    
    # Threshold optimization (scan for best F1 under asymmetric recall penalty)
    best_thresh, best_f1 = 0.5, 0
    for t in np.arange(0.20, 0.70, 0.01):
        sc = f1_score(y_class, (oof_probs >= t).astype(int))
        if sc > best_f1: best_f1, best_thresh = sc, t
    
    oof_preds = (oof_probs >= best_thresh).astype(int)
    
    # Classification metrics
    acc        = accuracy_score(y_class, oof_preds)
    f1_val     = f1_score(y_class, oof_preds)
    prec       = precision_score(y_class, oof_preds)
    rec        = recall_score(y_class, oof_preds)
    roc_auc    = roc_auc_score(y_class, oof_probs)
    pr_auc     = average_precision_score(y_class, oof_probs)
    cm         = confusion_matrix(y_class, oof_preds)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    
    print(f"\n  Optimal Threshold: {best_thresh:.2f}")
    
    # ── TASK B1: ONSET DAY OFFSET REGRESSOR ──────────────────────────────
    print("\n--- Task B1: Onset Regressor (5-Fold) ---")
    oof_onset   = np.zeros(len(X))
    test_onset  = np.zeros(len(X_test))
    skf_r = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold, (tr_idx, va_idx) in enumerate(skf_r.split(X, y_class)):
        tr_mask = y_class[tr_idx] == 1
        if tr_mask.sum() == 0: continue
        reg = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.03, max_depth=5,
            min_samples_leaf=10, l2_regularization=1.5, random_state=42+fold)
        reg.fit(X.iloc[tr_idx][tr_mask], y_onset[tr_idx][tr_mask])
        oof_onset[va_idx] = reg.predict(X.iloc[va_idx])
        test_onset += reg.predict(X_test) / 5.0
    
    mae_on      = mean_absolute_error(y_onset_inj, np.clip(np.round(oof_onset[inj_mask]), 1, 30))
    rmse_on     = np.sqrt(mean_squared_error(y_onset_inj, np.clip(np.round(oof_onset[inj_mask]), 1, 30)))
    r2_on       = r2_score(y_onset_inj, np.clip(np.round(oof_onset[inj_mask]), 1, 30))
    baseline_on = np.mean(np.abs(y_onset_inj - np.mean(y_onset_inj)))
    skill_on    = max(0, 1 - mae_on / baseline_on)
    
    # ── TASK B2: RECOVERY DURATION REGRESSOR ─────────────────────────────
    print("\n--- Task B2: Recovery Regressor (5-Fold) ---")
    oof_rec    = np.zeros(len(X))
    test_rec   = np.zeros(len(X_test))
    
    for fold, (tr_idx, va_idx) in enumerate(skf_r.split(X, y_class)):
        tr_mask = y_class[tr_idx] == 1
        if tr_mask.sum() == 0: continue
        # IMPROVEMENT 2: Use richer recovery-specific features
        reg = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.025, max_depth=5,
            min_samples_leaf=10, l2_regularization=0.8, random_state=42+fold)
        reg.fit(X.iloc[tr_idx][tr_mask], y_rec[tr_idx][tr_mask])
        oof_rec[va_idx] = reg.predict(X.iloc[va_idx])
        test_rec += reg.predict(X_test) / 5.0
    
    mae_rc      = mean_absolute_error(y_rec_inj, np.clip(np.round(oof_rec[inj_mask]), 1, 60))
    rmse_rc     = np.sqrt(mean_squared_error(y_rec_inj, np.clip(np.round(oof_rec[inj_mask]), 1, 60)))
    r2_rc       = r2_score(y_rec_inj, np.clip(np.round(oof_rec[inj_mask]), 1, 60))
    baseline_rc = np.mean(np.abs(y_rec_inj - np.mean(y_rec_inj)))
    skill_rc    = max(0, 1 - mae_rc / baseline_rc)
    
    # ── BUILD SUBMISSION ─────────────────────────────────────────────────
    test_pred_class    = (test_probs >= best_thresh).astype(int)
    test_pred_onset    = np.clip(np.round(test_onset), 1, 30).astype(int)
    test_pred_recovery = np.clip(np.round(test_rec), 1, 60).astype(int)
    
    submission = pd.DataFrame({
        'athlete_id': test_feats['athlete_id'].astype(int),
        'injured_in_risk_window': test_pred_class,
        'onset_day_offset': test_pred_onset,
        'recovery_duration': test_pred_recovery
    })
    
    assert len(submission) == 1100
    assert submission['onset_day_offset'].between(1, 30).all()
    assert (submission['recovery_duration'] > 0).all()
    assert not submission.isnull().values.any()
    
    submission.to_csv('/Users/aditrisingh/.gemini/antigravity-ide/scratch/submission.csv', index=False)
    submission.to_csv('/Users/aditrisingh/Downloads/submission_playhack.csv', index=False)
    
    # ── PRINT ALL METRICS ─────────────────────────────────────────────────
    print("\n")
    print("=" * 62)
    print("  IMPROVED MODEL — FULL EVALUATION REPORT")
    print("=" * 62)
    print(f"\n📊 TASK A: CLASSIFICATION (Out-of-Fold, 3,000 Athletes)")
    print(f"  Optimal Decision Threshold: {best_thresh:.2f}")
    print(f"  Accuracy:             {acc*100:.2f}%")
    print(f"  F1-Score:             {f1_val:.4f}")
    print(f"  Precision:            {prec:.4f}")
    print(f"  Recall:               {rec:.4f}")
    print(f"  Specificity:          {specificity:.4f}")
    print(f"  ROC-AUC:              {roc_auc:.4f}")
    print(f"  PR-AUC:               {pr_auc:.4f}")
    print(f"  Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    
    print(f"\n⏱️  TASK B1: ONSET DAY OFFSET (on Injured Athletes, OOF)")
    print(f"  MAE:                  {mae_on:.4f} days")
    print(f"  RMSE:                 {rmse_on:.4f} days")
    print(f"  R² Score:             {r2_on:.4f}")
    print(f"  Baseline MAE:         {baseline_on:.4f} days")
    print(f"  Skill Score:          {skill_on:.4f}")
    
    print(f"\n🩹 TASK B2: RECOVERY DURATION (on Injured Athletes, OOF)")
    print(f"  MAE:                  {mae_rc:.4f} days")
    print(f"  RMSE:                 {rmse_rc:.4f} days")
    print(f"  R² Score:             {r2_rc:.4f}")
    print(f"  Baseline MAE:         {baseline_rc:.4f} days")
    print(f"  Skill Score:          {skill_rc:.4f}")
    
    print(f"\n📁 TEST SUBMISSION SUMMARY (1,100 Athletes)")
    print(f"  Predicted Injured:    {submission['injured_in_risk_window'].sum()} ({submission['injured_in_risk_window'].mean()*100:.1f}%)")
    print(f"  Onset Day Offset:     Mean={submission['onset_day_offset'].mean():.2f}, Range=[{submission['onset_day_offset'].min()},{submission['onset_day_offset'].max()}]")
    print(f"  Recovery Duration:    Mean={submission['recovery_duration'].mean():.2f}d, Range=[{submission['recovery_duration'].min()},{submission['recovery_duration'].max()}]")
    print("\n✅ Submission saved to /Users/aditrisingh/Downloads/submission_playhack.csv")
    
    return {
        'accuracy': acc, 'f1': f1_val, 'precision': prec, 'recall': rec,
        'specificity': specificity, 'roc_auc': roc_auc, 'pr_auc': pr_auc,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'mae_onset': mae_on, 'rmse_onset': rmse_on, 'r2_onset': r2_on, 'skill_onset': skill_on,
        'mae_rec': mae_rc, 'rmse_rec': rmse_rc, 'r2_rec': r2_rc, 'skill_rec': skill_rc,
    }

if __name__ == '__main__':
    metrics = run_improved_pipeline()
