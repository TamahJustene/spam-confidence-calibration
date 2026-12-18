# A5 — Random-forest TreeSHAP diagnosis (5 emails)

Date: 2026-12-18

## Setup
- Pipeline: `xai_cache/pipeline_random_forest.joblib`
- Matrix: dense float64 TF-IDF, shape (5, 20000), same vectoriser the forest was fit on
- Model `predict_proba` spam scores on the five emails: [0.92, 0.93, 0.875, 0.03, 0.945]

## Path-dependent (previous pipeline)
- `TreeExplainer(clf, feature_perturbation="tree_path_dependent")`
- `check_additivity=True` → **ExplainerError: Additivity check failed**
- `check_additivity=False` → shape (5, 20000, 2); class-1 `sum(SHAP)+base` is astronomical (order 1e85–1e90); abs SHAP max ~1e88
- Conclusion: disabling additivity hid a broken explanation, matching Sop A5

## Interventional + probability (candidate fix)
- `TreeExplainer(clf, data=background, feature_perturbation="interventional", model_output="probability")` with a 100-row dense float64 background
- `check_additivity=True` → **passes**
- `sum(SHAP_class1) + expected_value[1]` matches `predict_proba[:,1]` within 3e-9
- Absolute SHAP magnitudes are O(0.1), not O(1e87)

## Decision
**RF SHAP is fixable.** Re-run RF attributions with interventional TreeSHAP, `model_output="probability"`, `check_additivity=True`, class axis = 1, dense float64 matrix, and at least 100 random emails. Do not report the old path-dependent RF faithfulness result.
