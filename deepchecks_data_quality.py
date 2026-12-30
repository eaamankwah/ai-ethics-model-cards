"""Deepchecks DATA-QUALITY suite for the IDOOU budget data (Standout 7, data side).
Run after the notebook (or on its own):  python deepchecks_data_quality.py
Writes: outputs/deepchecks/deepchecks_data_quality_suite.html (static, offline), outputs/deepchecks_data_quality_summary.csv,
        outputs/deepchecks_feature_label_pps.csv, outputs/deepchecks_feature_label_correlation.png"""
import warnings, logging, re, time, tempfile
from pathlib import Path
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import DataDuplicates, ConflictingLabels, FeatureLabelCorrelation, TrainTestLabelDrift, TrainTestFeatureDrift, IsSingleValue
SEED = 42; OUT = Path('outputs'); (OUT / 'deepchecks').mkdir(parents=True, exist_ok=True)

# --- same preprocessing and split as the notebook
d = pd.read_csv('ai_ethics_data.csv').dropna()
d['Age'] = pd.cut(d.Age, [17, 24, 44, 65, 92], labels=['18-24', '25-44', '45-65', '66-92'])
d['Budget (in dollars)'] = np.where(d['Budget (in dollars)'] >= 300, '>=300', '<300')
d = pd.get_dummies(d, columns=['Age', 'Gender', 'Education_Level', 'Budget (in dollars)', 'Recommended_Activity'], dtype=int)
d = d[(d['Education_Level_Did Not Graduate HS'] == 0) & (d['Education_Level_Other'] == 0)]
d = d.drop(columns=['Education_Level_Did Not Graduate HS', 'Education_Level_Other', 'Budget (in dollars)_<300', 'With children?'])
L, P = 'Budget (in dollars)_>=300', 'Education_Level_High School Grad'
strat = d[P].astype(str) + d[L].astype(str); idx = np.arange(len(d))
tr, rest = train_test_split(idx, test_size=.5, random_state=SEED, stratify=strat)
va, te = train_test_split(rest, test_size=.4, random_state=SEED, stratify=strat.iloc[rest])
cols = [c for c in d.columns if c != L]
dtr = d.iloc[tr].rename(columns={L: 'budget_ge_300'}).reset_index(drop=True); dte = d.iloc[te].rename(columns={L: 'budget_ge_300'}).reset_index(drop=True)
Dtr = Dataset(dtr, label='budget_ge_300', cat_features=cols); Dte = Dataset(dte, label='budget_ge_300', cat_features=cols)

suite = Suite('IDOOU data quality suite', DataDuplicates(), ConflictingLabels(), FeatureLabelCorrelation(random_state=SEED), TrainTestLabelDrift(), TrainTestFeatureDrift(), IsSingleValue())
t0 = time.time(); res = suite.run(train_dataset=Dtr, test_dataset=Dte); print(f'suite ran in {time.time() - t0:.0f} s')
v = {r.header: r.value for r in res.results}

def save_static_report(suite_result, path):
    """Static offline HTML: widget export is blank outside Jupyter; raw static export repeats plotly.js per chart, so keep one copy."""
    with tempfile.TemporaryDirectory() as tmp:                        # Deepchecks never overwrites (it writes 'name (1).html'), so save to a fresh temp folder
        suite_result.save_as_html(str(Path(tmp) / 'report.html'), as_widget=False, requirejs=False, connected=False)
        t = (Path(tmp) / 'report.html').read_text(encoding='utf-8')
    blocks = [(m.start(), m.end()) for m in re.finditer(r'<script[^>]*>.*?</script>', t, flags=re.S) if m.end() - m.start() > 500_000]
    plain = [b for b in blocks if t[b[0]:b[1]].startswith('<script>/**')]; assert plain
    for a, b in sorted([b for b in blocks if b not in plain] + plain[1:], reverse=True): t = t[:a] + t[b:]
    css = '<style>body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1200px;margin:auto;padding:0 14px;color:#212529;line-height:1.5}</style>'
    Path(path).write_text(t.replace('</head>', css + '</head>', 1), encoding='utf-8'); return len(t) / 1e6
print(f"saved static report ({save_static_report(res, OUT / 'deepchecks' / 'deepchecks_data_quality_suite.html'):.1f} MB)")

tr_pps, te_pps = pd.Series(v['Feature Label Correlation - Train Dataset']), pd.Series(v['Feature Label Correlation - Test Dataset'])
pps = pd.DataFrame({'train': tr_pps, 'test': te_pps}).sort_values('train', ascending=False); pps.to_csv(OUT / 'deepchecks_feature_label_pps.csv')
max_drift = max(x['Drift score'] for x in v['Feature Drift'].values()); label_drift = float(v['Label Drift']['Drift score'])
dq = pd.DataFrame([
 {'check': 'Data Duplicates (share of rows with duplicate feature vectors)', 'train': v['Data Duplicates - Train Dataset'], 'test': v['Data Duplicates - Test Dataset']},
 {'check': 'Conflicting Labels (share of samples)', 'train': v['Conflicting Labels - Train Dataset']['percent_of_conflicting_samples'], 'test': v['Conflicting Labels - Test Dataset']['percent_of_conflicting_samples']},
 {'check': 'Max feature-label predictive power score', 'train': pps.train.max(), 'test': pps.test.max()},
 {'check': 'Max feature drift (Cramer V), train vs test', 'train': max_drift, 'test': max_drift},
 {'check': 'Label drift (Cramer V), train vs test', 'train': label_drift, 'test': label_drift}])
dq.to_csv(OUT / 'deepchecks_data_quality_summary.csv', index=False); print(dq.round(4).to_string(index=False))
top = pps.head(8)[::-1]; fig, ax = plt.subplots(figsize=(9, 4.8)); y = np.arange(len(top))
ax.barh(y - .2, top.train, .4, label='Train'); ax.barh(y + .2, top.test, .4, label='Test'); ax.set_yticks(y); ax.set_yticklabels(top.index)
ax.set_xlabel('Predictive power score for the budget label (0 = none, 1 = perfect)'); ax.set_title('Deepchecks Feature Label Correlation: top features'); ax.legend()
fig.tight_layout(); fig.savefig(OUT / 'deepchecks_feature_label_correlation.png', dpi=140); print('done')
