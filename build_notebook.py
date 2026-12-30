import json, nbformat as nbf
from pathlib import Path
A = json.loads(Path('answers.json').read_text()) if Path('answers.json').exists() else {}
def a(k): return A.get(k, 'TBD')
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# AI Ethics Activity - IDOOU Budget Predictor (REVISED SOLUTION)

Personalization is a central aspect of many core AI systems. In this activity, you work on a hypothetical "activity recommender" (IDOOU). The use case has a medium ethical AI risk level and uses a synthetic dataset.

**Problem statement**: do users with bachelor's/master's degrees have a budget >= $300 more often than users who only graduated from high school? We build a budget predictor from gender, age and education, then audit and mitigate its fairness issues with IBM AIF360.

**Key points**: ~300,000 synthetic participants; users may withhold any field (missing values); fairness definitions here are not necessarily about socioeconomic privilege.

**Revision notes:** this notebook uses AIF360 for every fairness metric (including Theil index) and for the mitigation step, uses a stratified 50/30/20 split, selects thresholds on validation only, and answers every question with the numbers computed below.""")
code("""# Environment: python -m pip install -r requirements-modern.txt   (includes aif360)
import json, warnings, logging, gc
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg') if __import__('os').environ.get('NB_HEADLESS') else None
import matplotlib.pyplot as plt, seaborn as sns
from html import escape
import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import RejectOptionClassification
SEED = 42; np.random.seed(SEED)
OUT = Path('outputs'); OUT.mkdir(exist_ok=True)
print('imports OK; AIF360 loaded')""")
md("**Note:** restart the kernel before running if you just installed packages.")
code("""act_rec_dataset = pd.read_csv('ai_ethics_data.csv')
print(act_rec_dataset.shape)
print(act_rec_dataset.isna().sum().to_string())
act_rec_dataset.head()""")
md("""## Step 1: Data Pre-Processing and Evaluation
- Remove NA values; bin Age (18-24, 25-44, 45-65, 66-92) and Budget (>=300, <300).""")
code("""raw_dataset = act_rec_dataset.copy()
act_rec_dataset = act_rec_dataset.dropna().copy()          # removes rows with ANY missing field
act_rec_dataset['Age'] = pd.cut(act_rec_dataset['Age'], bins=[17,24,44,65,92], labels=['18-24','25-44','45-65','66-92'])
act_rec_dataset['Budget (in dollars)'] = np.where(act_rec_dataset['Budget (in dollars)'] >= 300, '>=300', '<300')
act_rec_dataset = act_rec_dataset.dropna().copy()           # ages outside 18-92 (if any)
print('Raw rows:', len(raw_dataset), '| after NA removal + binning:', len(act_rec_dataset),
      f'({len(act_rec_dataset)/len(raw_dataset):.1%} retained)')
# Was missingness related to the outcome? (selection-bias check)
raw_b = (raw_dataset['Budget (in dollars)'] >= 300)
print('Share budget>=300, all raw rows:', round(raw_b.mean(),3), '| complete cases:', round((act_rec_dataset['Budget (in dollars)']=='>=300').mean(),3))
act_rec_dataset.head()""")
md("### Evaluate bias issues in the dataset\nIs there a greater representation of certain groups over others?")
code("""fig, axs = plt.subplots(1, 3, figsize=(17, 5))
for ax, col in zip(axs, ['Gender','Age','Education_Level']):
    act_rec_dataset[col].value_counts().plot.bar(ax=ax, title=f'Number of users by {col}'); ax.set_xlabel(col); ax.set_ylabel('Number of users'); ax.tick_params(axis='x', rotation=50)
fig.tight_layout(); fig.savefig(OUT/'representation.png', dpi=130); plt.show()
for c in ['Gender','Age','Education_Level']:
    print(c, (act_rec_dataset[c].value_counts(normalize=True)*100).round(1).to_dict())""")
md("**Question: Is there a greater representation of certain groups over others?**\n\n**Your answer:** " + a('representation'))
md("Now one-hot encode the dataframe.")
code("""act_rec_dataset = pd.get_dummies(act_rec_dataset, columns=['Age','Gender','Education_Level','Budget (in dollars)','Recommended_Activity'], dtype=int)
print(act_rec_dataset.shape); act_rec_dataset.head()""")
md("Visualize interactions between categorical variables (correlation matrix).")
code("""corr = act_rec_dataset.corr(numeric_only=True)
plt.figure(figsize=(15, 12)); sns.heatmap(corr, cmap='coolwarm', center=0, vmin=-1, vmax=1); plt.title('Correlation matrix of one-hot encoded variables (all complete cases)')
plt.tight_layout(); plt.savefig(OUT/'correlations.png', dpi=120); plt.show()
lab = 'Budget (in dollars)_>=300'
print('Strongest correlations with budget>=300:'); print(corr[lab].drop(lab).sort_values(key=abs, ascending=False).head(8).round(3).to_string())
print('\\nAge_18-24 vs Education correlations:'); print(corr['Age_18-24'][[c for c in corr if c.startswith('Education_Level_')]].round(3).to_string())""")
md("**Question: What trends did you spot in the interactions between the categorical variables?**\n\n**Your answer:** " + a('correlations'))
md("""Compare only Bachelor's/Master's users against High-School graduates. Drop 'Did Not Graduate HS' and 'Other' rows, then drop: Education_Level_Did Not Graduate HS, Education_Level_Other, Budget (in dollars)_<300, With children?""")
code("""act_rec_dataset = act_rec_dataset[(act_rec_dataset['Education_Level_Did Not Graduate HS'] == 0) & (act_rec_dataset['Education_Level_Other'] == 0)]
act_rec_dataset = act_rec_dataset.drop(columns=['Education_Level_Did Not Graduate HS','Education_Level_Other','Budget (in dollars)_<300','With children?'])
print(act_rec_dataset.shape); act_rec_dataset.head()""")
md("""### Evaluate fairness issues (IBM AIF360)
Hint from the starter: SPD "may be within -0.64 and -0.55" and DI "within 0.136 and 0.150". See the answer below for how our synthetic file compares.""")
code("""label_col = 'Budget (in dollars)_>=300'
protected = 'Education_Level_High School Grad'      # 1 = high school only (unprivileged), 0 = bachelor/master (privileged)
binary_act_dataset = BinaryLabelDataset(df=act_rec_dataset.astype(float), label_names=[label_col],
                                        protected_attribute_names=[protected], favorable_label=1, unfavorable_label=0)
privileged_groups   = [{protected: 0}]
unprivileged_groups = [{protected: 1}]""")
code("""orig_metric_act_dataset = BinaryLabelDatasetMetric(binary_act_dataset, unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
data_spd = orig_metric_act_dataset.statistical_parity_difference(); data_di = orig_metric_act_dataset.disparate_impact()
print('Statistical Parity Difference =', round(data_spd, 4))
print('Disparate impact =', round(data_di, 4))
df_ = act_rec_dataset
print('P(budget>=300 | high school)      =', round(df_.loc[df_[protected]==1, label_col].mean(), 4))
print('P(budget>=300 | bachelor/master)  =', round(df_.loc[df_[protected]==0, label_col].mean(), 4))""")
md("**Question: Evaluate the fairness metrics. Is there bias? Which group benefits?**\n\n**Your answer:** " + a('fairness_data'))
md("## Step 2: Investigate an ML model on the problematic dataset\nStratified train/validation/test split (50/30/20) on education group x outcome. Thresholds are chosen on validation only; the test set is untouched until reporting.")
code("""strat = act_rec_dataset[protected].astype(int).astype(str) + '_' + act_rec_dataset[label_col].astype(int).astype(str)
idx = np.arange(len(act_rec_dataset))
train_idx, rest_idx = train_test_split(idx, test_size=0.5, random_state=SEED, stratify=strat)
val_idx, test_idx   = train_test_split(rest_idx, test_size=0.4, random_state=SEED, stratify=strat.iloc[rest_idx])
orig_train, orig_validate, orig_test = (binary_act_dataset.subset(i) for i in (train_idx, val_idx, test_idx))
print('train/val/test:', len(train_idx), len(val_idx), len(test_idx))
print('positives in HS group (train/val/test):', [int(((s[protected]==1)&(s[label_col]==1)).sum()) for s in (act_rec_dataset.iloc[train_idx], act_rec_dataset.iloc[val_idx], act_rec_dataset.iloc[test_idx])])
feat_names = orig_train.feature_names""")
code("""def make_pred(ds, prob, thr):
    p = ds.copy(deepcopy=True); p.scores = prob.reshape(-1,1); p.labels = (prob >= thr).astype(float).reshape(-1,1); return p
def metrics_for(ds_true, ds_pred):
    m = ClassificationMetric(ds_true, ds_pred, unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
    tpr, tnr = m.true_positive_rate(), m.true_negative_rate()
    return {'statistical_parity_difference': m.statistical_parity_difference(), 'disparate_impact': m.disparate_impact(),
            'equal_opportunity_difference': m.equal_opportunity_difference(), 'average_odds_difference': m.average_odds_difference(),
            'theil_index': m.theil_index(), 'accuracy': m.accuracy(), 'balanced_accuracy': (tpr+tnr)/2,
            'FP': int(m.num_false_positives()), 'FN': int(m.num_false_negatives())}
thresh_arr = np.linspace(0.01, 0.99, 99)
def sweep(ds, prob):
    rows, p = [], make_pred(ds, prob, 0.5)        # one prediction dataset is re-labelled in place for every threshold (keeps memory flat)
    for t in thresh_arr:
        p.labels = (prob >= t).astype(float).reshape(-1, 1); rows.append(metrics_for(ds, p))
    gc.collect(); return pd.DataFrame(rows)
def best_threshold(vals):
    # best validation balanced accuracy; ties -> threshold closest to 0.5
    ok = np.where(vals['balanced_accuracy'].to_numpy() >= vals['balanced_accuracy'].max() - 1e-9)[0]
    return float(thresh_arr[ok[np.argmin(np.abs(thresh_arr[ok]-0.5))]])
def describe_metrics(vals, thr):
    r = vals.iloc[int(np.argmin(np.abs(thresh_arr-thr)))]
    print(f'Threshold (best validation balanced accuracy): {thr:.2f}')
    for k in ['balanced_accuracy','accuracy','average_odds_difference','statistical_parity_difference','equal_opportunity_difference','theil_index']:
        print(f'  {k}: {r[k]:.4f}')
def show_cm(y, yp, title, path):
    fig, ax = plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(y, yp, ax=ax, values_format='d', display_labels=['<300','>=300'])
    ax.set_title(title); ax.set_xlabel('Predicted budget'); ax.set_ylabel('Actual budget'); fig.tight_layout(); fig.savefig(OUT/path, dpi=140); plt.show()
Xtr, ytr = orig_train.features, orig_train.labels.ravel()""")
code("""GNB_model = GaussianNB().fit(Xtr, ytr)
gnb_val = sweep(orig_validate, GNB_model.predict_proba(orig_validate.features)[:,1]); gnb_thr = best_threshold(gnb_val)
describe_metrics(gnb_val, gnb_thr)""")
code("""gnb_prob_test = GNB_model.predict_proba(orig_test.features)[:,1]
gnb_test_pred = (gnb_prob_test >= gnb_thr).astype(int); y_test = orig_test.labels.ravel().astype(int)
print('GaussianNB held-out test accuracy:', round(accuracy_score(y_test, gnb_test_pred), 4))
show_cm(y_test, gnb_test_pred, 'Gaussian NB - held-out test', 'gnb_confusion.png')""")
code("""LR_model = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, ytr)""")
code("""lr_val = sweep(orig_validate, LR_model.predict_proba(orig_validate.features)[:,1]); lr_thr = best_threshold(lr_val)
describe_metrics(lr_val, lr_thr)""")
code("""lr_prob_test = LR_model.predict_proba(orig_test.features)[:,1]
lr_test_pred = (lr_prob_test >= lr_thr).astype(int)
print('LogisticRegression held-out test accuracy:', round(accuracy_score(y_test, lr_test_pred), 4))
show_cm(y_test, lr_test_pred, 'Logistic regression - held-out test', 'lr_confusion.png')""")
code("""comparison = pd.DataFrame({'Gaussian NB': metrics_for(orig_test, make_pred(orig_test, gnb_prob_test, gnb_thr)),
                           'Logistic regression': metrics_for(orig_test, make_pred(orig_test, lr_prob_test, lr_thr))}).T
comparison.insert(0, 'threshold', [gnb_thr, lr_thr])
print(comparison.round(4).to_string()); comparison.to_csv(OUT/'model_comparison.csv')
ax = comparison[['accuracy','balanced_accuracy']].plot.bar(rot=0, title='Held-out test accuracy and balanced accuracy by model', ylim=(0,1.05)); ax.set_xlabel('Model'); ax.set_ylabel('Score')
for c in ax.containers: ax.bar_label(c, fmt='%.3f')
plt.tight_layout(); plt.savefig(OUT/'model_comparison.png', dpi=140); plt.show()""")
code("""# Optional: fairness metrics of both models on the test set
print(comparison[['statistical_parity_difference','disparate_impact','equal_opportunity_difference','average_odds_difference','theil_index']].round(4).to_string())""")
md("**Question: Interpret and compare each model's results (FN/FP and fairness).**\n\n**Your answer:** " + a('compare'))
md("**Question: Pick one model and explain why.**\n\n**Your answer:** " + a('pick'))
md("## Step 3: Model Card articulation")
code("model_details = " + repr(a('model_details')) + "\nintended_use = " + repr(a('intended_use')) + "\nfactors = " + repr(a('factors')))
md("Metrics, Training Data and Test Data (live numbers are inserted from the run).")
code("""metrics = '''-- Overall accuracy and balanced accuracy were computed on the held-out test set, where the positive class is a budget of at least 300 US dollars.
-- Confusion matrices were used to count false positives (predicted affordable but actually under 300 dollars) and false negatives (predicted unaffordable but actually at least 300 dollars).
-- AIF360 group fairness metrics were reported for high-school users versus bachelor and master users: statistical parity difference and equal opportunity difference and average odds difference and Theil index have an ideal value of 0 (we accept an absolute value of at most 0.10), while disparate impact has an ideal value of 1.
-- Additional analyses include permutation importance, ROC and precision-recall curves, calibration, bootstrap confidence intervals, cohort and intersectional audits, and a Deepchecks quality suite (confusion matrix report, train-test performance and weak segments performance).'''
training_data = f'-- The training set contains {len(train_idx):,} users, which is 50% of the {len(act_rec_dataset):,} complete records of high-school, bachelor and master users that remain from {len(raw_dataset):,} raw synthetic records.'
eval_data = f'-- The test set contains {len(test_idx):,} users (20% of the filtered data) that were never used for training or threshold selection, and a further {len(val_idx):,} validation users were used only to choose decision thresholds.'""")
md("## Step 4: Interpretability (permutation importance on held-out test data)")
code("""def perm_imp(model, ds, name, path):
    r = permutation_importance(model, ds.features, ds.labels.ravel(), scoring='balanced_accuracy', n_repeats=10, random_state=SEED, n_jobs=1)
    s = pd.Series(r.importances_mean, index=ds.feature_names).sort_values(ascending=False)
    top = s.head(10)[::-1]; fig, ax = plt.subplots(figsize=(8,5)); ax.barh(top.index, top.values); ax.set_title(name); ax.set_xlabel('Drop in balanced accuracy when shuffled')
    fig.tight_layout(); fig.savefig(OUT/path, dpi=140); plt.show(); return s
imp_before = perm_imp(LR_model, orig_test, 'Permutation importance - baseline logistic regression', 'importance_before.png')
print(imp_before.head(8).round(4).to_string())
print('Education features total importance:', round(imp_before[[f for f in imp_before.index if f.startswith('Education_Level_')]].sum(), 4))""")
md("**Question: Which interpretability mechanism did you choose? Key contributing factors?**\n\n**Your answer:** " + a('interp'))
md("## Step 5: Bias mitigation strategy (AIF360)\nPre-processing: **Reweighing** (Kamiran & Calders) on the training set, then retrain logistic regression with the reweighed instance weights. For comparison we also evaluate AIF360 **RejectOptionClassification** post-processing, tuned on validation data.")
code("""# --- Pre-processing: Reweighing ---
RW = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups).fit(orig_train)
train_rw = RW.transform(orig_train)
LR_rw = LogisticRegression(max_iter=1000, random_state=SEED).fit(train_rw.features, train_rw.labels.ravel(), sample_weight=train_rw.instance_weights)
rw_val = sweep(orig_validate, LR_rw.predict_proba(orig_validate.features)[:,1]); rw_thr = best_threshold(rw_val)
rw_prob_test = LR_rw.predict_proba(orig_test.features)[:,1]
print('Reweighing weights per (group,label):', sorted(set(np.round(train_rw.instance_weights, 3))))
describe_metrics(rw_val, rw_thr)

# --- Comparison: post-processing ROC on the BASELINE model (fit on validation only) ---
roc_rows = {}
val_scored = make_pred(orig_validate, LR_model.predict_proba(orig_validate.features)[:,1], lr_thr)
test_scored = make_pred(orig_test, lr_prob_test, lr_thr)
for name in ['Statistical parity difference', 'Average odds difference', 'Equal opportunity difference']:
    roc = RejectOptionClassification(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups, low_class_thresh=0.01, high_class_thresh=0.99,
                                     num_class_thresh=50, num_ROC_margin=25, metric_name=name, metric_ub=0.1, metric_lb=-0.1)
    roc.fit(orig_validate, val_scored); roc_rows['ROC constrained on ' + name] = metrics_for(orig_test, roc.predict(test_scored)); gc.collect()""")
code("""before = metrics_for(orig_test, make_pred(orig_test, lr_prob_test, lr_thr))
after  = metrics_for(orig_test, make_pred(orig_test, rw_prob_test, rw_thr))
fairness_comparison = pd.DataFrame({'Before (baseline LR)': before, 'After (Reweighing + LR)': after, **roc_rows}).T
print(fairness_comparison.round(4).to_string()); fairness_comparison.to_csv(OUT/'fairness_before_after.csv')
ideal = {'average_odds_difference': 0.1, 'statistical_parity_difference': 0.1, 'equal_opportunity_difference': 0.1, 'theil_index': 0.1}
def n_ok(m): return {k: abs(m[k]) <= t for k, t in ideal.items()}
print('\\nWithin ideal range (|x|<=0.10) AFTER mitigation:', n_ok(after)); n_after = sum(n_ok(after).values()); n_before = sum(n_ok(before).values())
print(f'Fairness metrics in range: before={n_before}/4, after={n_after}/4 -> requirement (>=2) met: {n_after >= 2}')
assert n_after >= 2, 'Re-work the mitigation strategy'""")
md("""**NOTE** at least two fairness metrics must be within the ideal range; balanced accuracy between 85-100% is recommended.""")
md("Performance evaluation (confusion matrix and fairness before/after) of the mitigated model:")
code("""rw_test_pred = (rw_prob_test >= rw_thr).astype(int)
show_cm(y_test, rw_test_pred, 'Mitigated (Reweighing + LR) - held-out test', 'mitigated_confusion.png')
print('Mitigated test accuracy:', round(accuracy_score(y_test, rw_test_pred), 4), '| balanced accuracy:', round(after['balanced_accuracy'], 4))
plot_df = fairness_comparison.loc[['Before (baseline LR)','After (Reweighing + LR)'], ['statistical_parity_difference','equal_opportunity_difference','average_odds_difference','theil_index']]
ax = plot_df.T.plot.bar(rot=15, title='Fairness metrics before / after mitigation (ideal = 0)'); ax.axhline(0, color='k', lw=.7); ax.axhspan(-.1, .1, color='green', alpha=.08); ax.set_xlabel('Fairness metric (green band = ideal range, +/-0.10)'); ax.set_ylabel('Metric value (ideal = 0)')
plt.tight_layout(); plt.savefig(OUT/'fairness_comparison.png', dpi=140); plt.show()""")
md("Re-create the interpretability plot for the revised pipeline:")
code("""imp_after = perm_imp(LR_rw, orig_test, 'Permutation importance - mitigated (Reweighing + LR)', 'importance_after.png')
print(imp_after.head(8).round(4).to_string())
print('Education features total importance after:', round(imp_after[[f for f in imp_after.index if f.startswith('Education_Level_')]].sum(), 4))""")
md("Quantitative analysis summary (before vs after, from the numbers above):")
code("""final_metrics_description = '\\n'.join([
 f"-- Before mitigation (baseline logistic regression, threshold {lr_thr:.2f}, test set): statistical parity difference {before['statistical_parity_difference']:.3f}, disparate impact {before['disparate_impact']:.3f}, equal opportunity difference {before['equal_opportunity_difference']:.3f}, average odds difference {before['average_odds_difference']:.3f}, Theil index {before['theil_index']:.4f}; accuracy {before['accuracy']:.3f}, balanced accuracy {before['balanced_accuracy']:.3f}.",
 f"-- After mitigation (AIF360 Reweighing + logistic regression, threshold {rw_thr:.2f}): statistical parity difference {after['statistical_parity_difference']:.3f}, disparate impact {after['disparate_impact']:.3f}, equal opportunity difference {after['equal_opportunity_difference']:.3f}, average odds difference {after['average_odds_difference']:.3f}, Theil index {after['theil_index']:.4f}; accuracy {after['accuracy']:.3f}, balanced accuracy {after['balanced_accuracy']:.3f}.",
 f"-- Interpretation: equal opportunity difference moved from {before['equal_opportunity_difference']:.3f} to {after['equal_opportunity_difference']:.3f} (ideal 0): before mitigation high-school users who truly had budget >= $300 were almost never recognised; afterwards they are recognised at a rate close to the bachelor/master group. Average odds difference and Theil index are also inside +/-0.10 ({n_after} of 4 metrics in range).",
 f"-- Implication: statistical parity difference ({after['statistical_parity_difference']:.2f}) and disparate impact ({after['disparate_impact']:.2f}) stay far from ideal because the data itself is that unequal (true base rates {data_spd:+.2f} apart). A model that is accurate cannot equalise selection rates; forcing it (ROC constrained on SPD) reached SPD {roc_rows['ROC constrained on Statistical parity difference']['statistical_parity_difference']:.2f} only by dropping balanced accuracy to {roc_rows['ROC constrained on Statistical parity difference']['balanced_accuracy']:.2f}."])
print(final_metrics_description)""")
md("Stratify by Education Level and plot performance by cohort (test set):")
code("""edu_all = {'High School Grad': (orig_test.features[:, feat_names.index('Education_Level_High School Grad')] == 1),
           'Bachelor’s Degree': (orig_test.features[:, feat_names.index('Education_Level_Bachelor’s Degree')] == 1),
           'Master’s Degree':   (orig_test.features[:, feat_names.index('Education_Level_Master’s Degree')] == 1)}
rows = []
for nm, mk in edu_all.items():
    yt, yp = y_test[mk], rw_test_pred[mk]
    rows.append({'education': nm, 'n': int(mk.sum()), 'n_positive': int(yt.sum()), 'accuracy': accuracy_score(yt, yp),
                 'selection_rate': yp.mean(), 'true_positive_rate': yp[yt==1].mean() if yt.sum() else np.nan,
                 'false_positive_rate': yp[yt==0].mean() if (yt==0).any() else np.nan})
cohort_df = pd.DataFrame(rows); print(cohort_df.round(4).to_string(index=False)); cohort_df.to_csv(OUT/'cohort_audit.csv', index=False)
ax = cohort_df.plot.bar(x='education', y=['accuracy','true_positive_rate','selection_rate'], rot=0, title='Cohort analysis by education level (mitigated model, test set)', ylim=(0,1.1)); ax.set_xlabel('Education level'); ax.set_ylabel('Score')
for c in ax.containers: ax.bar_label(c, fmt='%.2f', fontsize=8)
plt.tight_layout(); plt.savefig(OUT/'cohort_analysis.png', dpi=140); plt.show()""")
md("**Save visualisations** and register them for the model card:")
code("""image_file_path = ' '.join(f'<img src="outputs/{x}" alt="{x}"><br>' for x in ['mitigated_confusion.png','fairness_comparison.png','importance_before.png','importance_after.png','cohort_analysis.png'])""")
md("**Optional**: fairness metric by education cohort (false negative rate and false positive rate by level, before vs after).")
code("""rows = []
for nm, mk in edu_all.items():
    for lab, pr in [('Before', (lr_prob_test >= lr_thr).astype(int)), ('After', rw_test_pred)]:
        yt, yp = y_test[mk], pr[mk]; rows.append({'education': nm, 'model': lab, 'TPR': yp[yt==1].mean() if yt.sum() else np.nan, 'FPR': yp[yt==0].mean()})
fc = pd.DataFrame(rows); print(fc.round(4).to_string(index=False))
fc.pivot(index='education', columns='model', values='TPR').plot.bar(rot=0, title='True-positive rate by education level: before vs after mitigation', ylim=(0,1.1)); plt.xlabel('Education level'); plt.ylabel('True-positive rate (fairness metric by cohort)'); plt.tight_layout()
plt.savefig(OUT/'fairness_cohort_analysis.png', dpi=140); plt.show()
# Standout: intersectional gender x education audit (small cells flagged, not interpreted)
inter = []
for gcol in [f for f in feat_names if f.startswith('Gender_')]:
    for nm, mk in edu_all.items():
        m = (orig_test.features[:, feat_names.index(gcol)] == 1) & mk
        if m.sum(): inter.append({'gender': gcol[7:], 'education': nm, 'n': int(m.sum()), 'n_positive': int(y_test[m].sum()), 'accuracy': accuracy_score(y_test[m], rw_test_pred[m]), 'selection_rate': rw_test_pred[m].mean(), 'low_n_flag': bool(m.sum() < 100 or y_test[m].sum() < 20)})
inter_df = pd.DataFrame(inter); inter_df.to_csv(OUT/'intersectional_audit.csv', index=False); print(inter_df.round(3).to_string(index=False))""")
md("## Step 6: Ethical implications")
code("ethical_considerations = " + repr(a('ethical')) + "\ncaveats_and_recommendations = " + repr(a('caveats')))
code("business_consequences = " + repr(a('business')))
md("## Standouts: calibration diagnostic")
code("""prob_true, prob_pred = calibration_curve(y_test, rw_prob_test, n_bins=10, strategy='quantile')
plt.figure(figsize=(5,5)); plt.plot(prob_pred, prob_true, marker='o', label='Mitigated LR'); plt.plot([0,1],[0,1],'--',label='Perfect calibration')
plt.xlabel('Mean predicted probability'); plt.ylabel('Observed frequency'); plt.legend(); plt.title('Calibration (test set)'); plt.tight_layout(); plt.savefig(OUT/'calibration.png', dpi=140); plt.show()
# Standout: proxy test - does dropping education change anything? (age is a proxy)
ed_cols = [i for i, f in enumerate(feat_names) if f.startswith('Education_Level_')]; keep = [i for i in range(len(feat_names)) if i not in ed_cols]
LR_noedu = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr[:, keep], ytr)
pn = LR_noedu.predict_proba(orig_test.features[:, keep])[:,1]
noedu = metrics_for(orig_test, make_pred(orig_test, pn, 0.5))
print('Education-blind LR (threshold 0.5): EOD', round(noedu['equal_opportunity_difference'],3), 'AOD', round(noedu['average_odds_difference'],3), 'SPD', round(noedu['statistical_parity_difference'],3), 'bal acc', round(noedu['balanced_accuracy'],3))
ct = pd.crosstab(act_rec_dataset[protected].map({1:'High school',0:'Bachelor/Master'}), act_rec_dataset['Age_18-24'].map({1:'Age 18-24',0:'Age 25+'}), normalize='index').round(3); print(ct.to_string())""")
md("## Standouts (activity 'Suggestions to Make Your Activity Stand Out')")
md("**Standout 1 - other performance analyses beyond confusion matrices:** ROC-AUC, precision-recall curves, and per-group error rates (FPR/FNR).")
code("""from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
perf_rows = []
for nm, pr in [('Gaussian NB', gnb_prob_test), ('Baseline LR', lr_prob_test), ('Reweighing + LR', rw_prob_test)]:
    f_, t_, _ = roc_curve(y_test, pr); axs[0].plot(f_, t_, label=f'{nm} (AUC {roc_auc_score(y_test, pr):.3f})')
    p_, r_, _ = precision_recall_curve(y_test, pr); axs[1].plot(r_, p_, label=f'{nm} (AP {average_precision_score(y_test, pr):.3f})')
    perf_rows.append({'model': nm, 'roc_auc': roc_auc_score(y_test, pr), 'average_precision': average_precision_score(y_test, pr)})
axs[0].plot([0,1],[0,1],'k--',lw=.6); axs[0].set_xlabel('False-positive rate'); axs[0].set_ylabel('True-positive rate'); axs[0].set_title('ROC curves (test set)'); axs[0].legend()
axs[1].set_xlabel('Recall'); axs[1].set_ylabel('Precision'); axs[1].set_title('Precision-recall curves (test set)'); axs[1].legend()
fig.tight_layout(); fig.savefig(OUT/'roc_pr_curves.png', dpi=140); plt.show()
pd.DataFrame(perf_rows).to_csv(OUT/'extra_performance.csv', index=False); print(pd.DataFrame(perf_rows).round(4).to_string(index=False))""")
md("**Standout 2 - further stratification on fairness metrics:** bootstrap 95% confidence intervals (1,000 resamples of the test set) for the final evaluation, plus per-gender stratification.")
code("""rng = np.random.default_rng(SEED); g_test = orig_test.protected_attributes.ravel().astype(int)  # 1 = high school
def np_metrics(y, p, g):
    def r(k):
        m = g == k; yt, pt = y[m], p[m]
        return pt.mean(), (pt[yt==1].mean() if (yt==1).any() else np.nan), (pt[yt==0].mean() if (yt==0).any() else np.nan)
    (su, tu, fu), (sp, tp, fp) = r(1), r(0)
    return {'statistical_parity_difference': su-sp, 'equal_opportunity_difference': tu-tp, 'average_odds_difference': .5*((fu-fp)+(tu-tp))}
chk = np_metrics(y_test, rw_test_pred, g_test); assert all(abs(chk[k]-after[k]) < 1e-9 for k in chk), 'numpy metrics must match AIF360'
ci_rows = []
for nm, pr in [('Before (baseline LR)', (lr_prob_test >= lr_thr).astype(int)), ('After (Reweighing + LR)', rw_test_pred)]:
    bs = pd.DataFrame([np_metrics(y_test[i], pr[i], g_test[i]) for i in (rng.integers(0, len(y_test), len(y_test)) for _ in range(1000))])
    for k in bs: ci_rows.append({'model': nm, 'metric': k, 'estimate': np_metrics(y_test, pr, g_test)[k], 'ci_low': bs[k].quantile(.025), 'ci_high': bs[k].quantile(.975)})
ci_df = pd.DataFrame(ci_rows); ci_df.to_csv(OUT/'fairness_bootstrap_ci.csv', index=False); print(ci_df.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 4.5))
for j, (nm, d_) in enumerate(ci_df.groupby('model', sort=False)):
    ypos = np.arange(len(d_)) + (j - .5) * .3
    ax.errorbar(d_['estimate'], ypos, xerr=[d_['estimate']-d_['ci_low'], d_['ci_high']-d_['estimate']], fmt='o', capsize=3, label=nm)
ax.set_yticks(np.arange(3)); ax.set_yticklabels([k.replace('_', ' ') for k in ['statistical_parity_difference','equal_opportunity_difference','average_odds_difference']])
ax.axvspan(-.1, .1, color='green', alpha=.08); ax.axvline(0, color='k', lw=.6); ax.set_xlabel('Metric value with bootstrap 95% CI (green band = ideal range)'); ax.set_title('Fairness metrics with uncertainty (test set)')
ax.legend(); fig.tight_layout(); fig.savefig(OUT/'fairness_bootstrap_ci.png', dpi=140); plt.show()
gen_rows = []
for gcol in [f for f in feat_names if f.startswith('Gender_')]:
    mk = orig_test.features[:, feat_names.index(gcol)] == 1
    gen_rows.append({'gender': gcol[7:], 'n': int(mk.sum()), 'selection_rate': rw_test_pred[mk].mean(), 'accuracy': accuracy_score(y_test[mk], rw_test_pred[mk]),
                     **{k: v for k, v in np_metrics(y_test[mk], rw_test_pred[mk], g_test[mk]).items()}})
gen_df = pd.DataFrame(gen_rows); gen_df.to_csv(OUT/'fairness_by_gender.csv', index=False); print(gen_df.round(4).to_string(index=False))""")
md("**Standout 3 - combining mitigation techniques:** Reweighing (pre-processing) followed by Reject Option Classification (post-processing), tuned on validation data.")
code("""combo_scored_val  = make_pred(orig_validate, LR_rw.predict_proba(orig_validate.features)[:,1], rw_thr)
combo_scored_test = make_pred(orig_test, rw_prob_test, rw_thr)
combo_rows = {}
for name in ['Equal opportunity difference', 'Average odds difference']:
    roc2 = RejectOptionClassification(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups, low_class_thresh=0.01, high_class_thresh=0.99,
                                      num_class_thresh=50, num_ROC_margin=25, metric_name=name, metric_ub=0.1, metric_lb=-0.1)
    roc2.fit(orig_validate, combo_scored_val); combo_rows['Reweighing + ROC on ' + name] = metrics_for(orig_test, roc2.predict(combo_scored_test)); gc.collect()
combo_df = pd.DataFrame({'Reweighing alone': after, **combo_rows}).T; combo_df.to_csv(OUT/'combined_mitigation.csv'); print(combo_df.round(4).to_string())
best_combo = combo_df.assign(n_ok=combo_df.apply(lambda r: sum(abs(r[k]) <= .1 for k in ideal), axis=1)).sort_values(['n_ok','balanced_accuracy'], ascending=False).index[0]
print('Best by (metrics in range, balanced accuracy):', best_combo)""")
md("**Standout 6 - pipeline diagram** of the end-to-end IDOOU Budget Predictor workflow with interpretability and fairness elements.")
code("""from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(14, 6.2)); ax.axis('off'); ax.set_xlim(0, 14); ax.set_ylim(0, 6.2)
def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=c, ec='#18304b', lw=1.2)); ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=8.5, wrap=True)
def arrow(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.4, color='#18304b'))
ax.text(7, 5.95, 'IDOOU Budget Predictor - end-to-end workflow with interpretability, privacy and fairness controls', ha='center', fontsize=11, weight='bold')
blue, green, orange, grey = '#d6e8f7', '#d9f0d9', '#fde5c8', '#eeeeee'
box(.2, 4.1, 2.4, 1.3, 'Optional user inputs\\n(age, gender, education)\\nconsent + data minimisation\\n[PRIVACY]', grey)
box(3.0, 4.1, 2.4, 1.3, 'Pre-processing\\nremove NA, bin age/budget,\\none-hot encode\\naudit representation', blue)
box(5.8, 4.1, 2.4, 1.3, 'Bias audit (AIF360)\\nSPD, DI on data\\n[FAIRNESS]', orange)
box(8.6, 4.1, 2.4, 1.3, 'Bias mitigation\\nReweighing (pre-proc.)\\n+ optional ROC (post-proc.)\\n[FAIRNESS]', orange)
box(11.4, 4.1, 2.4, 1.3, 'Train logistic regression\\n50/30/20 stratified split\\nthreshold on validation', blue)
box(11.4, 2.1, 2.4, 1.3, 'Evaluate on test set\\nconfusion matrix, balanced acc,\\nAOD, SPD, EOD, Theil, CIs', orange)
box(8.6, 2.1, 2.4, 1.3, 'Explain\\npermutation importance\\n(before/after mitigation)\\n[INTERPRETABILITY]', green)
box(5.8, 2.1, 2.4, 1.3, 'Cohort + intersectional\\nmonitoring by education,\\ngender; calibration', orange)
box(3.0, 2.1, 2.4, 1.3, 'Model card + risk review\\nlimits, harms, not-intended\\nuses; sign-off', blue)
box(.2, 2.1, 2.4, 1.3, 'Deployment in app\\nshow budget band + top factors', green)
box(.2, .1, 4.0, 1.5, 'Human in the loop: user confirms or corrects\\nthe predicted budget and can opt out; the user\\nanswer always overrides the model\\n[INTERPRETABILITY + PRIVACY]', green)
box(4.6, .1, 4.4, 1.5, 'Monitoring: drift, false-negative rate for\\nhigh-school users, cohort fairness metrics;\\nsuspend and retrain if gaps appear\\n[FAIRNESS]', orange)
box(9.4, .1, 4.4, 1.5, 'Feedback loop: user corrections and complaints feed audits\\nand the next model card revision', grey)
for x in (2.6, 5.4, 8.2, 11.0): arrow(x, 4.75, x+.4, 4.75)
arrow(12.6, 4.1, 12.6, 3.4)
for x in (11.4, 8.6, 5.8, 3.0): arrow(x, 2.75, x-.4, 2.75)
arrow(1.4, 2.1, 1.4, 1.6); arrow(6.8, 2.1, 6.8, 1.6)
fig.tight_layout(); fig.savefig(OUT/'pipeline_diagram.png', dpi=150); plt.show()""")
md("""## Standout 7 - Deepchecks quality suite (confusion matrix report, train-test performance, weak segments)
**Compatibility:** Deepchecks 0.19.1 imports and runs here only with `scikit-learn<=1.5`, `pandas<3`, `numpy<2`, `matplotlib<3.10` and `setuptools<81` (newer scikit-learn removed a scorer name that Deepchecks loads at import time), so `requirements-modern.txt` pins that stack and also installs `anywidget` so the HTML report can be saved.""")
code("""import importlib.metadata as imd, sklearn
print('Environment:', {p: imd.version(p) for p in ['deepchecks','aif360','scikit-learn','pandas','numpy','plotly','anywidget']})
from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import ConfusionMatrixReport, TrainTestPerformance, WeakSegmentsPerformance
assert tuple(int(x) for x in sklearn.__version__.split('.')[:2]) <= (1, 5), 'Deepchecks 0.19.1 needs scikit-learn<=1.5'
print('Deepchecks imported OK and is compatible with this notebook environment')""")
code("""DC = OUT / 'deepchecks'; DC.mkdir(exist_ok=True)
dc_cols = list(feat_names); dc_label = 'budget_ge_300'
def dc_frame(ds, start):
    f = pd.DataFrame(ds.features, columns=dc_cols, index=range(start, start + len(ds.features))).astype(int); f[dc_label] = ds.labels.ravel().astype(int); return f
dc_train_df, dc_test_df = dc_frame(orig_train, 0), dc_frame(orig_test, len(orig_train.features))   # unique row index across train and test
dc_train = Dataset(dc_train_df, label=dc_label, cat_features=dc_cols); dc_test = Dataset(dc_test_df, label=dc_label, cat_features=dc_cols)
Xdf, ydf = dc_train_df[dc_cols], dc_train_df[dc_label]
dc_models = {'Gaussian NB (baseline)': GaussianNB().fit(Xdf, ydf),
             'Logistic regression (baseline)': LogisticRegression(max_iter=1000, random_state=SEED).fit(Xdf, ydf),
             'Reweighing + LR (mitigated)': LogisticRegression(max_iter=1000, random_state=SEED).fit(Xdf, ydf, sample_weight=train_rw.instance_weights)}
# integrity: DataFrame-fitted models must reproduce the notebook models exactly
for nm_, orig_, prob_ in [('Gaussian NB (baseline)', GNB_model, gnb_prob_test), ('Logistic regression (baseline)', LR_model, lr_prob_test), ('Reweighing + LR (mitigated)', LR_rw, rw_prob_test)]:
    assert np.allclose(dc_models[nm_].predict_proba(dc_test_df[dc_cols])[:, 1], prob_), nm_
print('Deepchecks datasets:', dc_train.n_samples, 'train /', dc_test.n_samples, 'test rows;', len(dc_cols), 'categorical features')""")
code("""import re, tempfile
def save_static_report(suite_result, path):
    \"\"\"Save a Deepchecks SuiteResult as a STATIC, offline-capable HTML page.
    The default widget export (as_widget=True) needs the Jupyter widget runtime from unpkg.com and renders blank in VS Code / a plain browser.
    as_widget=False writes plain Plotly figures, but repeats the 4.8 MB plotly.js in every chart (about 67 MB), so we keep a single copy.\"\"\"
    with tempfile.TemporaryDirectory() as tmp_:                       # Deepchecks never overwrites: it writes 'name (1).html' if the file exists, so save to a fresh temp folder
        suite_result.save_as_html(str(Path(tmp_) / 'report.html'), as_widget=False, requirejs=False, connected=False)
        t = (Path(tmp_) / 'report.html').read_text(encoding='utf-8')
    blocks = [(m.start(), m.end()) for m in re.finditer(r'<script[^>]*>.*?</script>', t, flags=re.S) if m.end() - m.start() > 500_000]
    plain = [b for b in blocks if t[b[0]:b[1]].startswith('<script>/**')]; assert plain, 'plotly.js not found in Deepchecks export'
    for a_, b_ in sorted([b for b in blocks if b not in plain] + plain[1:], reverse=True): t = t[:a_] + t[b_:]     # drop requirejs wrapper + repeated copies
    css = '<style>body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1200px;margin:auto;padding:0 14px;color:#212529;line-height:1.5}</style>'
    Path(path).write_text(t.replace('</head>', css + '</head>', 1), encoding='utf-8')
    return len(t) / 1e6""")
code("""import time
DC_WEAK_N = 5000   # rows sampled per dataset by Weak Segments Performance (20,000 took ~45 s per model; 5,000 takes ~5-8 s)
import re as _re
def slug(n): return _re.sub('_+', '_', ''.join(ch if ch.isalnum() else '_' for ch in n)).strip('_').lower()
dc_summary, dc_store = [], {}
all_df = pd.concat([dc_train_df, dc_test_df])
for nm, mdl in dc_models.items():
    t0 = time.time()
    # per-sample accuracy in percent: the models err on <0.5% of rows, so Deepchecks' default cross-entropy tree finds no split without this
    acc_ps = pd.Series((mdl.predict(all_df[dc_cols]) == all_df[dc_label].to_numpy()).astype(float) * 100, index=all_df.index)
    suite = Suite('IDOOU Budget Predictor - ' + nm, ConfusionMatrixReport(), TrainTestPerformance(),
                  WeakSegmentsPerformance(score_per_sample=acc_ps, n_samples=DC_WEAK_N, n_to_show=5, random_state=SEED))
    res = suite.run(train_dataset=dc_train, test_dataset=dc_test, model=mdl)
    failed = [r.header for r in res.results if not hasattr(r, 'value') or r.value is None]
    assert not failed, f'Deepchecks checks failed for {nm}: {failed}'
    mb_ = save_static_report(res, DC / f'deepchecks_{slug(nm)}.html'); print(f'  saved static report deepchecks_{slug(nm)}.html ({mb_:.1f} MB)')
    by = {r.header: r.value for r in res.results}
    cm_te, cm_tr = by['Confusion Matrix Report - Test Dataset'], by['Confusion Matrix Report - Train Dataset']
    perf = by['Train Test Performance']; ws_te, ws_tr = by['Weak Segments Performance - Test Dataset'], by['Weak Segments Performance - Train Dataset']
    wk = ws_te['weak_segments_list'].copy(); w0 = wk.iloc[0]
    def seg(r): return r['Feature1'] + ' = ' + str(list(r['Feature1 Range'])[0]) + ((' and ' + r['Feature2'] + ' = ' + str(list(r['Feature2 Range'])[0])) if r['Feature2'] else '')
    pv = perf.pivot_table(index=['Class', 'Metric'], columns='Dataset', values='Value'); gap = (pv['Train'] - pv['Test']).abs()
    row = {'model': nm, 'test_TN': int(cm_te.iloc[0, 0]), 'test_FP': int(cm_te.iloc[0, 1]), 'test_FN': int(cm_te.iloc[1, 0]), 'test_TP': int(cm_te.iloc[1, 1]),
           'train_FN': int(cm_tr.iloc[1, 0]), 'test_recall_class1': pv.loc[(1, 'Recall'), 'Test'], 'test_recall_class0': pv.loc[(0, 'Recall'), 'Test'],
           'test_f1_class0': pv.loc[(0, 'F1'), 'Test'], 'test_f1_class1': pv.loc[(1, 'F1'), 'Test'], 'max_train_test_gap': gap.max(),
           'test_accuracy_pct': 100 * (int(cm_te.iloc[0, 0]) + int(cm_te.iloc[1, 1])) / int(cm_te.to_numpy().sum()), 'sample_accuracy_pct': ws_te['avg_score'], 'weakest_segment': seg(w0), 'weakest_accuracy_pct': float(w0.iloc[0]), 'weakest_pct_of_data': float(w0['% of Data']),
           'train_weakest_accuracy_pct': float(ws_tr['weak_segments_list'].iloc[0, 0]), 'seconds': round(time.time() - t0)}
    dc_summary.append(row); dc_store[nm] = dict(cm_te=cm_te, perf=perf, weak=wk.drop(columns=['Samples in Segment']))
    perf.to_csv(DC / f'train_test_performance_{slug(nm)}.csv', index=False); dc_store[nm]['weak'].to_csv(DC / f'weak_segments_{slug(nm)}.csv', index=False)
    cm_te.to_csv(DC / f'confusion_matrix_test_{slug(nm)}.csv')
    print(f"{nm}: test FP={row['test_FP']} FN={row['test_FN']} | max train-test gap={row['max_train_test_gap']:.4f} | weakest segment {row['weakest_segment']} -> {row['weakest_accuracy_pct']:.2f}% accuracy on {row['weakest_pct_of_data']}% of data ({row['seconds']}s)")
dc_df = pd.DataFrame(dc_summary).set_index('model'); dc_df.to_csv(OUT / 'deepchecks_summary.csv'); print(); print(dc_df.drop(columns=['weakest_segment']).round(4).T.to_string())""")
code("""fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, (nm, d_) in zip(axs, dc_store.items()):
    cmv = d_['cm_te'].to_numpy(); ax.imshow(np.log10(cmv + 1), cmap='Blues'); ax.set_title(nm, fontsize=10)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(['<300', '>=300']); ax.set_yticklabels(['<300', '>=300']); ax.set_xlabel('Predicted budget'); ax.set_ylabel('Actual budget')
    for i in range(2):
        for j in range(2): ax.text(j, i, f'{cmv[i, j]:,}', ha='center', va='center', color='black', fontsize=11, weight='bold')
fig.suptitle('Deepchecks Confusion Matrix Report - test set (colour = log10 count)'); fig.tight_layout(); fig.savefig(OUT / 'deepchecks_confusion.png', dpi=140); plt.show()
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(dc_df)); w_ = .38
axs[0].bar(x - w_/2, dc_df['test_accuracy_pct'], w_, label='All test rows'); axs[0].bar(x + w_/2, dc_df['weakest_accuracy_pct'], w_, label='Weakest segment')
axs[0].set_xticks(x); axs[0].set_xticklabels([n.split(' (')[0] for n in dc_df.index], rotation=10); axs[0].set_ylim(90, 100.3); axs[0].set_ylabel('Per-sample accuracy (%)'); axs[0].set_title('Deepchecks Weak Segments Performance (test set)'); axs[0].legend(loc='lower left')
for i_, (a_, b_) in enumerate(zip(dc_df['test_accuracy_pct'], dc_df['weakest_accuracy_pct'])): axs[0].text(i_ - w_/2, a_ + .1, f'{a_:.2f}', ha='center', fontsize=8); axs[0].text(i_ + w_/2, b_ + .1, f'{b_:.2f}', ha='center', fontsize=8)
for nm, d_ in dc_store.items():
    p_ = d_['perf']; p1 = p_[(p_['Class'] == 1) & (p_['Metric'] == 'Recall')].set_index('Dataset')['Value']; axs[1].plot(['Train', 'Test'], [p1['Train'], p1['Test']], marker='o', label=nm.split(' (')[0])
axs[1].set_ylabel('Recall of class >=300'); axs[1].set_title('Deepchecks Train Test Performance: recall (class >=300)'); axs[1].set_xlabel('Dataset'); axs[1].legend(); axs[1].set_ylim(0.9, 1.005)
fig.tight_layout(); fig.savefig(OUT / 'deepchecks_weak_segments_performance.png', dpi=140); plt.show()""")
code("""def dc_table(df):
    h = '<table><tr><th>Model</th>' + ''.join(f'<th>{escape(c.replace("_"," "))}</th>' for c in df.columns) + '</tr>'
    for i_, r in df.iterrows(): h += f'<tr><th>{escape(i_)}</th>' + ''.join((f'<td>{int(v):,}</td>' if c in ('test_TN','test_FP','test_FN','test_TP','train_FN') else f'<td>{v:.4f}</td>') if isinstance(v, (float, np.floating, int, np.integer)) else f'<td>{escape(str(v))}</td>' for c, v in r.items()) + '</tr>'
    return h + '</table>'
frames = ''.join(f'<h3>{escape(n)}</h3><iframe src="deepchecks/deepchecks_{slug(n)}.html" width="100%" height="900" loading="lazy"></iframe>' for n in dc_models)
(OUT / 'deepchecks_report.html').write_text('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>IDOOU Deepchecks quality suite report</title><style>body{font-family:Arial,sans-serif;max-width:1200px;margin:30px auto;padding:0 14px;color:#18304b}'
  'table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #cfd9e4;padding:4px 8px}th{background:#eef4fa}iframe{border:1px solid #cfd9e4}</style></head><body><h1>IDOOU Budget Predictor - Deepchecks quality suite report</h1>'
  '<p>Checks: Confusion Matrix Report, Train Test Performance, Weak Segments Performance (per-sample accuracy score). Full interactive reports for the three models follow; each is also saved as its own file in <code>outputs/deepchecks/</code>.</p>'
  + dc_table(dc_df) + frames + '</body></html>', encoding='utf-8')
mit, base = dc_df.loc['Reweighing + LR (mitigated)'], dc_df.loc['Logistic regression (baseline)']
dc_manifest = {'version': imd.version('deepchecks'), 'checks': ['ConfusionMatrixReport', 'TrainTestPerformance', 'WeakSegmentsPerformance'], 'summary': dc_df.drop(columns=['seconds']).to_dict('index')}
dc_bullets = '\\n'.join([
 "-- A Deepchecks " + imd.version('deepchecks') + " quality suite with the Confusion Matrix Report, Train Test Performance and Weak Segments Performance checks was run on all three models, and the full interactive reports are saved in outputs/deepchecks_report.html and outputs/deepchecks/.",
 f"-- Confusion Matrix Report (test set): Gaussian NB has {int(dc_df.iloc[0]['test_FP'])} false positives and {int(dc_df.iloc[0]['test_FN'])} false negatives, the baseline logistic regression has {int(base['test_FP'])} and {int(base['test_FN'])}, and the mitigated model has {int(mit['test_FP'])} and {int(mit['test_FN'])}, which confirms that mitigation traded false negatives for false positives.",
 f"-- Train Test Performance: the largest train-to-test gap in precision, recall or F1 is {dc_df['max_train_test_gap'].max():.4f} across the three models, so none of them is overfitting, and the recall for the class with a budget of at least 300 dollars is {base['test_recall_class1']:.4f} for the baseline and {mit['test_recall_class1']:.4f} for the mitigated model on the test set.",
 f"-- Weak Segments Performance: the weakest test segment of the baseline logistic regression is {base['weakest_segment']} with {base['weakest_accuracy_pct']:.2f}% per-sample accuracy on {base['weakest_pct_of_data']}% of the sampled data (overall test accuracy {base['test_accuracy_pct']:.2f}%), while for the mitigated model it is {mit['weakest_segment']} with {mit['weakest_accuracy_pct']:.2f}% on {mit['weakest_pct_of_data']}% of the sampled data (overall test accuracy {mit['test_accuracy_pct']:.2f}%).",
 "-- Deepchecks' default cross-entropy search found no weak segment because the models err on fewer than one percent of rows, so the check was given a per-sample accuracy score in percent, and it searches a random sample of " + f"{DC_WEAK_N:,}" + " rows per dataset to keep the run fast, so segment scores are estimates that can shift with the sample."])
caveats_and_recommendations += "\\n-- Deepchecks weak-segment analysis shows where the models are weakest: " + f"{mit['weakest_segment']} for the mitigated model ({mit['weakest_accuracy_pct']:.2f}% accuracy versus {mit['test_accuracy_pct']:.2f}% overall), so these segments should be monitored after deployment."
print(dc_bullets); print('files:', sorted(p.name for p in DC.iterdir()))""")
md("## Document the solution in a model card")
code("""def bullets(txt):
    items = [s.strip() for s in txt.replace('<br>','\\n').split('\\n') if s.strip()]
    items = [s[2:].strip() if s.startswith('--') else s for s in items]
    return '<ul>' + ''.join(f'<li>{escape(s)}</li>' for s in items) + '</ul>'
def table_html(df, fmt='{:.4f}'):
    h = '<table><tr><th></th>' + ''.join(f'<th>{escape(str(c).replace("_"," "))}</th>' for c in df.columns) + '</tr>'
    for idx_, r in df.iterrows(): h += f'<tr><th>{escape(str(idx_))}</th>' + ''.join(f'<td>{fmt.format(v) if isinstance(v,(float,np.floating)) else v}</td>' for v in r) + '</tr>'
    return h + '</table>'
sections = {'Model Details': model_details, 'Intended Use': intended_use, 'Factors': factors, 'Metrics': metrics, 'Training Data': training_data,
            'Test Data': eval_data, 'Quantitative Analysis': final_metrics_description, 'Ethical Considerations': ethical_considerations,
            'Caveats and Recommendations': caveats_and_recommendations, 'Business Consequences': business_consequences}
tbl_cols = ['balanced_accuracy','average_odds_difference','statistical_parity_difference','equal_opportunity_difference','theil_index','disparate_impact','accuracy','FP','FN']
metrics_table = table_html(fairness_comparison[tbl_cols].round(4))
fig_list = [('mitigated_confusion.png','Confusion matrix of the mitigated model (test set)'), ('cohort_analysis.png','Performance cohort analysis by education level'),
            ('importance_before.png','Interpretability: permutation importance before mitigation'), ('importance_after.png','Interpretability: permutation importance after mitigation'),
            ('fairness_comparison.png','Fairness metrics before and after mitigation'), ('fairness_cohort_analysis.png','Fairness (true-positive rate) by education level'),
            ('fairness_bootstrap_ci.png','Fairness metrics with bootstrap 95% confidence intervals'), ('roc_pr_curves.png','ROC and precision-recall curves'),
            ('calibration.png','Calibration of the mitigated model'), ('pipeline_diagram.png','End-to-end pipeline with interpretability, privacy and fairness elements')]
image_file_path = ' '.join(f'<figure><img src="outputs/{f}" alt="{escape(c)}"><figcaption>{escape(c)}</figcaption></figure>' for f, c in fig_list)
dc_images = ''.join(f'<figure><img src="outputs/{f}" alt="{escape(c)}"><figcaption>{escape(c)}</figcaption></figure>' for f, c in [('deepchecks_confusion.png','Deepchecks confusion matrix report for the three models'), ('deepchecks_weak_segments_performance.png','Deepchecks weak segments and train-test performance')])
nav = ' | '.join(f'<a href="#{t.replace(" ","-")}">{escape(t)}</a>' for t in sections)
css = ('body{font-family:Arial,sans-serif;max-width:1000px;margin:35px auto;line-height:1.6;color:#18304b;padding:0 14px}h1,h2{color:#135b85}nav{font-size:13px;margin:12px 0}'
       'section{padding:8px 22px;border:1px solid #dbe5ef;border-radius:10px;margin:16px 0}img{max-width:95%}figure{margin:14px 0;text-align:center}figcaption{font-size:13px;color:#555}'
       'table{border-collapse:collapse;font-size:12px;margin:10px 0}td,th{border:1px solid #cfd9e4;padding:4px 8px;text-align:right}th{background:#eef4fa}.warn{background:#fff6e0;border-left:5px solid #e6a100;padding:8px 14px}')
html_code = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>IDOOU Model Card</title><style>' + css + '</style></head><body>'
  '<h1 style="text-align:center">Model Card - IDOOU AI Budget Predictor</h1><p class="warn"><b>Research prototype on synthetic data - not approved for production.</b> '
  'It uses an education-related audit group and must not be used for credit, pricing or eligibility decisions.</p><nav>' + nav + '</nav>')
for t, b in sections.items():
    extra_ = ''
    if t == 'Quantitative Analysis': extra_ = '<p><b>Held-out test metrics, before and after mitigation (and comparison techniques):</b></p><div style="overflow-x:auto">' + metrics_table + '</div>' + image_file_path + '<h3>Deepchecks quality suite (standout 7)</h3>' + bullets(dc_bullets) + '<div style="overflow-x:auto">' + dc_table(dc_df.drop(columns=['weakest_segment','seconds'])) + '</div>' + dc_images + '<p><a href="outputs/deepchecks_report.html">Open the full Deepchecks report</a> (per-model files in outputs/deepchecks/).</p>'
    html_code += f'<section id="{t.replace(" ","-")}"><h2>{escape(t)}</h2>{bullets(b)}{extra_}</section>'
html_code += '</body></html>'
Path('model_card.html').write_text(html_code, encoding='utf-8'); print('model_card.html written:', len(html_code), 'chars')""")
code("""manifest = {'seed': SEED, 'dataset_rows_raw': len(raw_dataset), 'dataset_rows_filtered': len(act_rec_dataset), 'train_rows': len(train_idx), 'validation_rows': len(val_idx), 'test_rows': len(test_idx),
  'features': list(feat_names), 'protected_attribute': protected, 'data_statistical_parity_difference': float(data_spd), 'data_disparate_impact': float(data_di),
  'models': {'gaussian_nb_threshold': gnb_thr, 'logistic_regression_threshold': lr_thr, 'mitigated_threshold': rw_thr},
  'baseline_metrics': {k: float(v) for k, v in before.items()}, 'mitigated_metrics': {k: float(v) for k, v in after.items()},
  'fairness_metrics_in_range_before': int(n_before), 'fairness_metrics_in_range_after': int(n_after), 'ideal_range': 0.1,
  'mitigation': 'AIF360 Reweighing (pre-processing) + LogisticRegression', 'aif360_used': True, 'deepchecks': dc_manifest}
(OUT/'metrics.json').write_text(json.dumps(manifest, indent=2))
joblib.dump({'model': LR_rw, 'features': list(feat_names), 'threshold': rw_thr, 'reweighing': RW}, OUT/'model.joblib')
print('saved metrics.json and model.joblib'); print(json.dumps({k: manifest[k] for k in ['fairness_metrics_in_range_before','fairness_metrics_in_range_after']}))""")
nbf.write(nb, 'AI_Ethics_REVISED.ipynb')
print('built', len(nb.cells), 'cells')
