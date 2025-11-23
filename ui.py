# ui.py

import os
from typing import Dict, List, Optional
from datetime import datetime
import csv

FEATURE_DESCRIPTIONS = {
    'fixed acidity': 'Fixed acidity (tartaric acid g/dm^3)',
    'volatile acidity': 'Volatile acidity (acetic acid g/dm^3)',
    'citric acid': 'Citric acid (g/dm^3)',
    'residual sugar': 'Residual sugar (g/dm^3)',
    'chlorides': 'Chlorides (sodium chloride g/dm^3)',
    'free sulfur dioxide': 'Free SO2 (mg/dm^3)',
    'total sulfur dioxide': 'Total SO2 (mg/dm^3)',
    'density': 'Density (g/cm^3)',
    'pH': 'pH value',
    'sulphates': 'Sulphates (potassium sulphate g/dm^3)',
    'alcohol': 'Alcohol (% vol)'
}


def print_menu():
    print('\n===== Wine Quality Prediction =====')
    print('1. Show required input features')
    print('2. Show quality class descriptions')
    print('3. Predict wine quality')
    print('4. Exit')
    print('==================================')


def show_features(feature_names: List[str]):
    print('\nProvide the following numeric characteristics:')
    for name in feature_names:
        label = FEATURE_DESCRIPTIONS.get(name, name)
        print(f' - {label}')


def show_quality_info(class_labels: List[str], quality_info: Dict[str, Dict[str, object]]):
    print('\nQuality classes:')
    for label in class_labels:
        info = quality_info.get(label, {})
        print(f'\n[{label.upper()}]')
        print('Description:', info.get('description', 'No description available.'))
        tips = info.get('tips', [])
        if tips:
            print('Suggestions:')
            for tip in tips:
                print(' -', tip)


def ask_user_features(
    feature_names: List[str],
    feature_ranges: Optional[Dict[str, Dict[str, float]]] = None
) -> Dict[str, float]:
    print('\nEnter measurements for each feature. Leave blank to cancel.')
    values = {}
    for name in feature_names:
        label = FEATURE_DESCRIPTIONS.get(name, name)
        while True:
            try:
                min_val = max_val = None
                if feature_ranges:
                    range_info = feature_ranges.get(name)
                    if range_info:
                        min_val = range_info.get('min')
                        max_val = range_info.get('max')
                range_text = ''
                if min_val is not None and max_val is not None:
                    range_text = f' [{min_val:.4g} - {max_val:.4g}]'

                raw = input(f'  {label}{range_text}: ').strip()
                if raw == '':
                    raise KeyboardInterrupt  # treat blank as cancel
                values[name] = float(raw)
                break
            except ValueError:
                print('[ERROR] Please enter a numeric value.')
            except KeyboardInterrupt:
                print('\n[INFO] Input cancelled.')
                return {}
    return values


def save_history(
    history_file: str,
    timestamp: str,
    feature_values: Dict[str, float],
    predicted_class: str,
    confidence: float
):
    '''
    Save prediction to CSV file in data/output.
    '''
    try:
        os.makedirs(os.path.dirname(history_file), exist_ok=True)

        exists = False
        try:
            with open(history_file, 'r', newline='', encoding='utf-8') as f:
                exists = True
        except FileNotFoundError:
            exists = False

        with open(history_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(['timestamp', 'features', 'predicted_class', 'confidence'])
            feature_str = ';'.join(f'{k}={v}' for k, v in feature_values.items())
            writer.writerow([timestamp, feature_str, predicted_class, f'{confidence:.4f}'])
    except Exception as e:
        print(f'[WARNING] Could not save history: {e}')


def handle_prediction(
    model,
    feature_names: List[str],
    class_labels: List[str],
    quality_info: Dict[str, Dict[str, object]],
    encode_fn,
    feature_ranges: Optional[Dict[str, Dict[str, float]]] = None
):
    '''
    Ask user for numeric features, encode, predict wine quality, show description.
    encode_fn(feature_values, feature_names) -> (vector, missing_list)
    '''
    feature_values = ask_user_features(feature_names, feature_ranges)
    if not feature_values:
        print('[INFO] No inputs captured.')
        return

    vector, missing = encode_fn(feature_values, feature_names)
    if missing:
        print('[WARNING] Missing features filled with 0.0:', ', '.join(missing))

    X_user = [vector]
    try:
        prediction = model.predict(X_user)[0]
        confidence = None
        prob_per_class = None
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_user)[0]
            classes = getattr(model, 'classes_', class_labels)
            prob_per_class = dict(zip(classes, probs))
            confidence = prob_per_class.get(prediction)
    except Exception as e:
        print(f'[ERROR] Prediction failed: {e}')
        return

    print('\n=== Prediction Result ===')
    print('Predicted quality class:', prediction)
    if confidence is not None:
        print(f'Confidence: {confidence * 100:.2f}%')
    if prob_per_class:
        print('\nClass probabilities:')
        for label in class_labels:
            prob = prob_per_class.get(label)
            if prob is not None:
                print(f'  {label}: {prob * 100:.2f}%')

    info = quality_info.get(prediction, {})
    desc = info.get('description')
    tips = info.get('tips', [])
    if desc:
        print('\nDescription:')
        print(desc)
    if tips:
        print('\nSuggestions:')
        for tip in tips:
            print(' -', tip)

    ts = datetime.now().isoformat(timespec='seconds')
    save_history(
        'data/output/wine_prediction_history.csv',
        ts,
        feature_values,
        prediction,
        confidence if confidence is not None else 0.0
    )
    print('\n[INFO] Prediction saved to data/output/wine_prediction_history.csv')


def main_menu_loop(
    model,
    feature_names: List[str],
    class_labels: List[str],
    quality_info: Dict[str, Dict[str, object]],
    encode_fn,
    feature_ranges: Optional[Dict[str, Dict[str, float]]] = None
):
    '''
    Main loop of console UI.
    '''
    while True:
        print('\n' + '-' * 60)
        print_menu()
        choice = input('Enter your choice: ').strip()
        try:
            if choice == '1':
                show_features(feature_names)
            elif choice == '2':
                show_quality_info(class_labels, quality_info)
            elif choice == '3':
                handle_prediction(
                    model,
                    feature_names,
                    class_labels,
                    quality_info,
                    encode_fn,
                    feature_ranges
                )
            elif choice == '4':
                print('Goodbye!')
                break
            else:
                print('[ERROR] Invalid choice. Please enter 1, 2, 3, or 4.')
        except KeyboardInterrupt:
            print('\n[INFO] Interrupted by user. Exiting.')
            break
        except Exception as e:
            print(f'[ERROR] Something went wrong: {e}')
