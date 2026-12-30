"""Acceptance tests mapped to activity_instructions.docx (requirements + 6 standouts).  Run: python verify.py"""
import json, re, sys
from pathlib import Path
import joblib, nbformat, numpy as np, pandas as pd
P = Path('outputs'); R = []
def check(name, ok, detail=''):
    R.append(bool(ok)); print(('PASS' if ok else 'FAIL'), '-', name, ('| ' + str(detail)) if detail else '')
m = json.loads((P/'metrics.json').read_text()); h = Path('model_card.html').read_text(encoding='utf-8')
nbp = 'AI_Ethics_STARTER.ipynb' if Path('AI_Ethics_STARTER.ipynb').exists() and Path('AI_Ethics_STARTER.ipynb').stat().st_size > 60000 else 'AI_Ethics_REVISED_EXECUTED.ipynb'
nb = nbformat.read(nbp, as_version=4); code = [c for c in nb.cells if c.cell_type == 'code']; src = '\n'.join(c.source for c in nb.cells)
md = [c.source for c in nb.cells if c.cell_type == 'markdown']
print('Notebook checked:', nbp, '\n\n== Code quality and submission ==')
errs = [o for c in code for o in c.get('outputs', []) if o.get('output_type') == 'error']
check('C1 code works: no errors, every code cell executed', not errs and all(c.execution_count for c in code))
check('C2 no unfilled placeholders', not re.search(r'FILL IN|TBD|REPLACE_FILE_NAME|Budget Predicter AI is a model that \.\.\.', src))
secs = ['Model Details','Intended Use','Factors','Metrics','Training Data','Test Data','Quantitative Analysis','Ethical Considerations','Caveats and Recommendations','Business Consequences']
check('C3 model_card.html has the 10 required sections', all(f'<h2>{s}</h2>' in h for s in secs))
qa = h[h.index('id="Quantitative-Analysis"'):h.index('id="Ethical-Considerations"')]; imgs = re.findall(r'src="([^"]+)"', qa)
check('C4 quantitative analysis has >=3 plots incl. confusion matrix, cohort plot, interpretability plot', len(imgs) >= 3 and all(Path(i).is_file() for i in imgs)
      and any('confusion' in i for i in imgs) and any('cohort' in i for i in imgs) and any('importance' in i for i in imgs), len(imgs))
bul = re.findall(r'<li>(.*?)</li>', h, flags=re.S); short = [b[:60] for b in bul if len(b.split()) < 6 or not b.rstrip().endswith('.')]
check('C5 every model-card bullet is a full sentence (>=6 words, ends with period)', bul and not short, short[:3] or f'{len(bul)} bullets')
print('\n== Exploratory data analysis ==')
check('E1 bar plots of representation + correlation matrix saved', all((P/f).is_file() for f in ['representation.png','correlations.png']))
check('E2 data SPD within [-1.00,-0.95]', -1.0 <= m['data_statistical_parity_difference'] <= -0.95, round(m['data_statistical_parity_difference'], 4))
check('E3 data DI within [0.008,0.010]', 0.008 <= m['data_disparate_impact'] <= 0.010, round(m['data_disparate_impact'], 5))
check('E4 selection bias AND sample bias discussed with numbers', all(w in src for w in ['selection bias', 'sample bias']) and '52.1%' in src)
check('E5 plots have titles and axis labels', src.count('set_xlabel') + src.count('plt.xlabel') >= 8 and src.count('title') >= 15)
check('E6 a question/answer follows each plot (6 answered questions >200 chars)', sum(1 for q in ['Is there a greater representation','What trends','Evaluate the fairness','Interpret and compare','Pick one','Which interpretability']
      if any(q in s and len(s.split('Your answer:**')[-1]) > 200 for s in md)) == 6)
print('\n== Model exploration and bias mitigation ==')
mc = pd.read_csv(P/'model_comparison.csv', index_col=0)
check('M1 two models compared on accuracy + all 5 fairness metrics (table)', set(mc.index) == {'Gaussian NB','Logistic regression'} and all(c in mc for c in ['accuracy','balanced_accuracy','average_odds_difference','statistical_parity_difference','equal_opportunity_difference','theil_index']))
check('M2 confusion matrices for both models', all((P/f).is_file() for f in ['gnb_confusion.png','lr_confusion.png']))
check('M3 design decision with reasoning + ideal values referenced', any('I selected logistic regression because' in s for s in md) and 'ideal' in ' '.join(md).lower())
check('M4 interpretability mechanism implemented before and after mitigation', 'permutation_importance' in src and all((P/f).is_file() for f in ['importance_before.png','importance_after.png']))
check('M5 AIF360 used for metrics AND a mitigation algorithm generates new predictions', all(k in src for k in ['BinaryLabelDatasetMetric','ClassificationMetric','Reweighing(','RejectOptionClassification(']) and m.get('aif360_used'))
b, a = m['baseline_metrics'], m['mitigated_metrics']; keys = ['average_odds_difference','statistical_parity_difference','equal_opportunity_difference','theil_index']
nb_, na_ = (sum(abs(x[k]) <= m['ideal_range'] for k in keys) for x in (b, a))
check('M6 >=2 fairness metrics in ideal range after mitigation', na_ >= 2, f'{na_}/4: ' + ', '.join(k for k in keys if abs(a[k]) <= .1))
check('M7 significant improvement (more metrics in range, EOD/AOD moved)', na_ > nb_ and abs(a['equal_opportunity_difference']) < abs(b['equal_opportunity_difference']) and abs(a['average_odds_difference']) < abs(b['average_odds_difference']), f'{nb_}/4 -> {na_}/4')
check('M8 balanced accuracy in 85-100% (recommended)', .85 <= a['balanced_accuracy'] <= 1, round(a['balanced_accuracy'], 4))
check('M9 before/after compared in Quantitative Analysis; 1-2 metrics interpreted vs ideal', 'Before mitigation' in qa and 'After mitigation' in qa and 'Interpretation' in qa)
check('M10 mitigation choice explained in Ethical Considerations', 'Risk mitigation applied and why' in h and 'Reweighing' in h)
co = pd.read_csv(P/'cohort_audit.csv'); check('M11 cohort plot: accuracy on y, education level on x (3 levels)', len(co) == 3 and 'accuracy' in co and (P/'cohort_analysis.png').is_file())
print('\n== Model card content ==')
low = h.lower()
check('K1 Factors: data types + target variable described', 'categorical' in low and 'target variable' in low)
check('K2 Training/Test data sizes reported', f"{m['train_rows']:,}" in h and f"{m['test_rows']:,}" in h)
check('K3 Intended use: use, NOT-intended use, prompting, interpretability', all(w in low for w in ['is intended to help','is not intended for','prompt users to confirm','interpretability']))
check('K4 Ethical: human-in-loop, data bias, model failures, mitigation, harms, interpretability before/after', all(w in low for w in ['human in the loop','limitations and bias','failures of the model','risk mitigation applied','potential harms','interpretability findings']))
check('K5 Caveats: inclusiveness, FP/FN, further analyses', all(w in low for w in ['lack of inclusiveness','predisposition to errors','further ethical ai analyses']))
check('K6 Business: positive impact + trust/revenue/brand', all(w in low for w in ['positive impact','lose trust','revenue','brand']))
art = joblib.load(P/'model.joblib'); check('K7 saved model loads and predicts', art['model'].predict_proba(np.zeros((1, len(art['features'])))).shape == (1, 2))
print('\n== The 6 standouts in activity_instructions.docx ==')
check('S1 other performance analyses (ROC-AUC, PR curves, calibration)', all((P/f).is_file() for f in ['roc_pr_curves.png','calibration.png','extra_performance.csv']))
ci = pd.read_csv(P/'fairness_bootstrap_ci.csv'); gd = pd.read_csv(P/'fairness_by_gender.csv')
check('S2 further stratification of fairness metrics (bootstrap CIs, per-gender, per-model)', len(ci) == 6 and len(gd) == 5 and len(mc) == 2)
cm = pd.read_csv(P/'combined_mitigation.csv', index_col=0); check('S3 combined mitigation techniques (Reweighing + ROC) evaluated', any('Reweighing + ROC' in i for i in cm.index) and len(cm) >= 3, list(cm.index)[1:])
fc = pd.read_csv(P/'fairness_before_after.csv') if False else None
check('S4 fairness cohort plot by education level saved and in card', (P/'fairness_cohort_analysis.png').is_file() and 'fairness_cohort_analysis.png' in h)
check('S5 model card HTML enhanced (CSS, nav, tables, captions, warning banner)', all(t in h for t in ['<style>','<nav>','<table>','<figcaption>','class="warn"']))
check('S6 pipeline diagram saved and in card', (P/'pipeline_diagram.png').is_file() and 'pipeline_diagram.png' in h)
print('\n== Standout 7 (added): Deepchecks quality suite ==')
dcd = P/'deepchecks'; dm = m.get('deepchecks', {}); dsum = pd.read_csv(P/'deepchecks_summary.csv', index_col=0)
check('S7a Deepchecks 0.19.1 installed and recorded; compatible stack (scikit-learn<=1.5)', dm.get('version') == '0.19.1' and set(dm.get('checks', [])) == {'ConfusionMatrixReport','TrainTestPerformance','WeakSegmentsPerformance'})
expected = ['deepchecks_gaussian_nb_baseline.html', 'deepchecks_logistic_regression_baseline.html', 'deepchecks_reweighing_lr_mitigated.html']
htmls = [dcd/n for n in expected if (dcd/n).is_file()]; stray = sorted(x.name for x in dcd.glob('*.html') if x.name not in expected)
if stray: print('WARNING: unexpected extra HTML files (probably duplicate downloads named "... (1).html"); delete them:', stray)
check('S7b the 3 expected per-model HTML reports plus combined deepchecks_report.html exist', len(htmls) == 3 and (P/'deepchecks_report.html').is_file(), [x.name for x in htmls])
txt = [x.read_text(encoding='utf-8', errors='ignore') for x in htmls]
check('S7c each report contains all three checks', all(all(k in t for k in ['Confusion Matrix Report','Train Test Performance','Weak Segments Performance']) for t in txt))
check('S7d summary covers 3 models with FP/FN, train-test gap, weakest segment', len(dsum) == 3 and all(c in dsum for c in ['test_FP','test_FN','max_train_test_gap','weakest_segment','weakest_accuracy_pct']))
mit = dsum.loc['Reweighing + LR (mitigated)']
check('S7e Deepchecks confusion matrix agrees with AIF360 metrics (FP/FN)', int(mit['test_FP']) == a['FP'] and int(mit['test_FN']) == a['FN'], (int(mit['test_FP']), int(mit['test_FN'])))
qa2 = h[h.index('id="Quantitative-Analysis"'):h.index('id="Ethical-Considerations"')]
check('S7f model card Quantitative Analysis reports Deepchecks results, figures and link', 'Deepchecks quality suite' in qa2 and 'deepchecks_confusion.png' in qa2 and 'outputs/deepchecks_report.html' in qa2 and f"the mitigated model has {int(mit['test_FP'])} and {int(mit['test_FN'])}" in qa2)
check('S7g Deepchecks weak-segment finding in Caveats section', 'Deepchecks weak-segment analysis' in h)
check('S7h reports are static (no Jupyter widget runtime), self-contained, one plotly.js copy, no CDN script', all('widget-view' not in t and 'unpkg.com' not in t and t.count('window.Plotly = Plotly') == 1 and t.count('Plotly.newPlot') >= 13 for t in txt) and all(x.stat().st_size < 12e6 for x in htmls), [round(x.stat().st_size/1e6, 1) for x in htmls])
print(f'\n{sum(R)}/{len(R)} checks passed'); sys.exit(0 if all(R) else 1)
