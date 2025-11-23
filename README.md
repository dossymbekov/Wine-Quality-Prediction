# Wine Quality Prediction CLI

## 1. Project Description
This project provides a console application for training, evaluating, and serving wine-quality classifiers on the classic UCI Wine Quality dataset. The pipeline:
- loads the dataset from `data/input/winequality.csv` (original source: [UCI ML Repository – Wine Quality](https://archive.ics.uci.edu/ml/datasets/wine+Quality)),
- cleans and engineers features (numeric chemistry measurements) plus binned quality labels (`low`, `medium`, `high`),
- trains four models: a Dummy baseline, Logistic Regression (with StandardScaler), Random Forest, and XGBoost; the tree-based models run hyperparameter tuning via `GridSearchCV`,
- reports metrics (accuracy/precision/recall/F1), best hyperparameters, and confusion matrix in `data/output/model_training_report.txt`,
- saves the best estimator and metadata (`best_model.pkl`, `metadata.json`),
- logs every CLI prediction (timestamp, entered features, predicted class, confidence) to `data/output/wine_prediction_history.csv`,
- exposes an interactive CLI (see `ui.py`) where users enter feature values (with min/max ranges derived from the dataset) to get quality predictions, confidence, and tips for each quality class.

## 2. Requirements
- Python 3.9+ (tested on macOS, should work cross-platform).
- Packages: `pandas`, `scikit-learn`, `xgboost`, `numpy`. Install with `pip install -r requirements.txt` or manually.
- For Apple Silicon/macOS users, XGBoost also needs the OpenMP runtime: `brew install libomp`.
- Dataset file at `data/input/winequality.csv` (use the UCI link above if it’s missing).

## 3. How to Run
1. Install dependencies in your environment (`pip install -r requirements.txt`).
2. Ensure `data/input/winequality.csv` exists (download from UCI if necessary).
3. From the `code/` directory, execute:
   ```bash
   python3 main.py
   ```
   - On first run, the script trains all models, performs tuning, saves the best model plus artifacts.
   - Subsequent runs reuse the saved model unless you delete `data/output/best_model.pkl`.
4. Follow the CLI prompts to inspect features, read class descriptions, or enter feature values for predictions. Inputs display expected ranges so you can scale entries appropriately.

## Sample Screenshots
![Main Menu](data/output/screens/1.png)
![Prediction Input](data/output/screens/2.png)
![Prediction Result](data/output/screens/3.png)
