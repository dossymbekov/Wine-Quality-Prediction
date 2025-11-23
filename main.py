# main.py

import os
import pickle

from data_utils import (
    load_raw_data,
    prepare_features,
    build_quality_info,
    build_feature_vector,
    save_metadata,
    load_metadata,
)
from models import (
    train_test_split_data,
    train_baseline,
    train_logistic_regression_with_grid,
    train_random_forest,
    train_xgboost,
    evaluate_model,
    get_confusion_matrix_and_report,
    select_best_model,
)
from ui import main_menu_loop


OUTPUT_DIR = 'data/output'


def train_and_evaluate():
    df = load_raw_data()
    X, y, feature_names, class_labels, feature_ranges = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    metrics = {}
    best_params = {}

    # 1) Dummy baseline
    dummy = train_baseline(X_train, y_train)
    metrics['Dummy'] = evaluate_model('Dummy', dummy, X_test, y_test)
    best_params['Dummy'] = 'No hyperparameters (baseline model)'

    # 2) Logistic Regression (with StandardScaler + GridSearchCV)
    lr, lr_params = train_logistic_regression_with_grid(X_train, y_train)
    metrics['LogisticRegression'] = evaluate_model('LogisticRegression', lr, X_test, y_test)
    best_params['LogisticRegression'] = lr_params

    # 3) Random Forest
    rf, rf_params = train_random_forest(X_train, y_train)
    metrics['RandomForest'] = evaluate_model('RandomForest', rf, X_test, y_test)
    best_params['RandomForest'] = rf_params

    # 4) XGBoost
    xgb, xgb_params = train_xgboost(X_train, y_train)
    metrics['XGBoost'] = evaluate_model('XGBoost', xgb, X_test, y_test)
    best_params['XGBoost'] = xgb_params

    # Choose best model by F1
    best_name, best_metrics = select_best_model(metrics)
    print(f'\n[INFO] Best model: {best_name} (F1={best_metrics["f1"]:.4f})')

    best_model = {
        'Dummy': dummy,
        'LogisticRegression': lr,
        'RandomForest': rf,
        'XGBoost': xgb,
    }[best_name]

    # Confusion matrix & classification report for best model
    cm, report = get_confusion_matrix_and_report(best_model, X_test, y_test)

    # Quality info (description + suggestions)
    quality_info = build_quality_info(class_labels)

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save model & metadata
    model_path = os.path.join(OUTPUT_DIR, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)

    save_metadata(feature_names, class_labels, feature_ranges)

    # Save training report (metrics + hyperparameters + confusion matrix)
    report_path = os.path.join(OUTPUT_DIR, 'model_training_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Model comparison results\n')
        f.write('========================\n\n')

        for name, m in metrics.items():
            f.write(f"=== {name} ===\n")
            f.write(f"Accuracy:  {m['accuracy']:.4f}\n")
            f.write(f"Precision: {m['precision']:.4f}\n")
            f.write(f"Recall:    {m['recall']:.4f}\n")
            f.write(f"F1-score:  {m['f1']:.4f}\n\n")

            f.write('  Hyperparameters info:\n')
            params = best_params[name]
            if isinstance(params, str):
                f.write(f'    {params}\n')
            else:
                for k, v in params.items():
                    f.write(f'    {k}: {v}\n')
            f.write('\n')

        f.write('\nBest model: ' + best_name + '\n\n')
        f.write('Classification report for best model:\n')
        f.write(report)
        f.write('\n\nConfusion matrix (rows=true, cols=pred):\n')
        for row in cm:
            f.write(' '.join(str(x) for x in row) + '\n')

    print(f'\n[INFO] Training report saved to {report_path}')

    return best_model, quality_info, feature_names, class_labels, feature_ranges


def load_model_and_metadata():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model_path = os.path.join(OUTPUT_DIR, 'best_model.pkl')
    metadata_path = os.path.join(OUTPUT_DIR, 'metadata.json')

    if os.path.exists(model_path) and os.path.exists(metadata_path):
        print('[INFO] Loading existing model and metadata...')
        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        feature_names, class_labels, feature_ranges = load_metadata(metadata_path)
        if not feature_ranges:
            try:
                df_ranges = load_raw_data()
                _, _, _, _, feature_ranges = prepare_features(df_ranges)
            except Exception as exc:
                print(f'[WARNING] Could not derive feature ranges: {exc}')
                feature_ranges = {}
        quality_info = build_quality_info(class_labels)

        return model, quality_info, feature_names, class_labels, feature_ranges

    print('[INFO] No saved model found. Training a new one...')
    return train_and_evaluate()


def main():
    model, quality_info, feature_names, class_labels, feature_ranges = load_model_and_metadata()
    main_menu_loop(
        model,
        feature_names,
        class_labels,
        quality_info,
        build_feature_vector,
        feature_ranges
    )


if __name__ == '__main__':
    main()
