import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

# ============================================================
# 1. ЗАГРУЗКА
# ============================================================
events_train = pd.read_csv('event_data_train.csv')
submissions_train = pd.read_csv('submissions_data_train.csv')
events_test = pd.read_csv('events_data_test.csv')
submissions_test = pd.read_csv('submission_data_test.csv')

# ============================================================
# 2. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
# ============================================================
target = submissions_train.groupby('user_id')['submission_status'].apply(
    lambda x: (x == 'correct').sum()
).reset_index()
target.columns = ['user_id', 'correct_total']
target['target'] = (target['correct_total'] > 40).astype(int)
print("Target:", target['target'].value_counts().to_dict())

# ============================================================
# 3. ВРЕМЯ
# ============================================================
for df in [events_train, submissions_train, events_test, submissions_test]:
    df['timestamp'] = pd.to_numeric(df['timestamp'])

def add_delta(events, submissions):
    start = events.groupby('user_id')['timestamp'].min().rename('start_time')
    events = events.merge(start, on='user_id')
    submissions = submissions.merge(start, on='user_id')
    events['delta'] = events['timestamp'] - events['start_time']
    submissions['delta'] = submissions['timestamp'] - submissions['start_time']
    return events, submissions

events_train, submissions_train = add_delta(events_train, submissions_train)
events_test, submissions_test = add_delta(events_test, submissions_test)

# ============================================================
# 4. ПРИЗНАКИ
# ============================================================
def make_features(events, submissions):
    rows = []

    # Разные временные окна
    for days in [1, 3, 7, 14, 30]:
        cutoff = days * 86400
        ev = events[events['delta'] <= cutoff].groupby('user_id')
        sb = submissions[submissions['delta'] <= cutoff].groupby('user_id')

        pref = f'd{days}_'
        tmp = pd.DataFrame()
        tmp[f'{pref}events']     = ev['action'].count()
        tmp[f'{pref}viewed']     = ev['action'].apply(lambda x: (x=='viewed').sum())
        tmp[f'{pref}passed']     = ev['action'].apply(lambda x: (x=='passed').sum())
        tmp[f'{pref}attempt']    = ev['action'].apply(lambda x: (x=='started_attempt').sum())
        tmp[f'{pref}steps']      = ev['step_id'].nunique()
        tmp[f'{pref}correct']    = sb['submission_status'].apply(lambda x: (x=='correct').sum())
        tmp[f'{pref}wrong']      = sb['submission_status'].apply(lambda x: (x=='wrong').sum())
        tmp[f'{pref}total_sub']  = sb['submission_status'].count()
        tmp[f'{pref}steps_sub']  = sb['step_id'].nunique()
        tmp[f'{pref}correct_rate'] = tmp[f'{pref}correct'] / (tmp[f'{pref}total_sub'] + 1)

        rows.append(tmp)

    features = pd.concat(rows, axis=1).reset_index()
    features.columns = ['user_id'] + [c for c in features.columns if c != 'user_id']

    # Динамика (рост от периода к периоду)
    for col in ['events', 'passed', 'correct']:
        features[f'growth_1_7_{col}']  = features[f'd7_{col}']  / (features[f'd1_{col}']  + 1)
        features[f'growth_7_14_{col}'] = features[f'd14_{col}'] / (features[f'd7_{col}']  + 1)
        features[f'growth_14_30_{col}']= features[f'd30_{col}'] / (features[f'd14_{col}'] + 1)

    features = features.fillna(0)
    return features

print("Считаю признаки для train...")
train_features = make_features(events_train, submissions_train)
print("Считаю признаки для test...")
test_features  = make_features(events_test, submissions_test)

# ============================================================
# 5. ОБУЧЕНИЕ
# ============================================================
train = train_features.merge(target[['user_id', 'target']], on='user_id', how='left')
train['target'] = train['target'].fillna(0).astype(int)

feature_cols = [c for c in train_features.columns if c != 'user_id']
X_train = train[feature_cols].fillna(0)
y_train = train['target']
X_test  = test_features[feature_cols].fillna(0)

model = XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=4,
    random_state=42,
    eval_metric='auc',
    verbosity=0
)

scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"CV ROC AUC: {scores.mean():.4f} ± {scores.std():.4f}")

model.fit(X_train, y_train)

# ============================================================
# 6. СОХРАНЕНИЕ
# ============================================================
test_features['is_gone'] = model.predict_proba(X_test)[:, 1]
submission = test_features[['user_id', 'is_gone']]
submission.to_csv('submission.csv', index=False)
print(f"Строк: {len(submission)}")
print(submission.head())