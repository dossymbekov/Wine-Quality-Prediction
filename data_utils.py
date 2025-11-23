# data_utils.py

import json
import os
from typing import Tuple, Dict, List

import pandas as pd

QUALITY_COLUMN = 'quality'
FEATURE_COLUMNS = [
    'fixed acidity',
    'volatile acidity',
    'citric acid',
    'residual sugar',
    'chlorides',
    'free sulfur dioxide',
    'total sulfur dioxide',
    'density',
    'pH',
    'sulphates',
    'alcohol'
]
QUALITY_CLASS_ORDER = ['low', 'medium', 'high']


def load_raw_data(dataset_path: str = 'data/input/winequality.csv') -> pd.DataFrame:
    '''
    Load the wine quality dataset.
    '''
    try:
        df = pd.read_csv(dataset_path)
    except FileNotFoundError as e:
        print(f'[ERROR] File not found: {e}')
        raise
    except Exception as e:
        print(f'[ERROR] Unexpected error while loading data: {e}')
        raise

    return df


def categorize_quality(score: float) -> str:
    '''Map raw numeric quality score to a quality category.'''
    if score <= 4:
        return 'low'
    if score <= 6:
        return 'medium'
    return 'high'


def prepare_features(df: pd.DataFrame):
    '''
    Prepare X/y for modeling. X contains numeric feature columns,
    y uses binned quality labels for better class balance.
    '''
    missing_cols = [col for col in FEATURE_COLUMNS + [QUALITY_COLUMN] if col not in df.columns]
    if missing_cols:
        raise ValueError(f'Dataset is missing required columns: {missing_cols}')

    df = df.dropna(subset=FEATURE_COLUMNS + [QUALITY_COLUMN]).copy()
    df['quality_label'] = df[QUALITY_COLUMN].apply(categorize_quality)

    X = df[FEATURE_COLUMNS].values
    y = df['quality_label'].values
    class_labels = sorted(
        df['quality_label'].unique(),
        key=lambda x: QUALITY_CLASS_ORDER.index(x) if x in QUALITY_CLASS_ORDER else x
    )

    feature_ranges = {}
    for idx, col in enumerate(FEATURE_COLUMNS):
        col_values = X[:, idx]
        feature_ranges[col] = {
            'min': float(col_values.min()),
            'max': float(col_values.max())
        }

    return X, y, FEATURE_COLUMNS, class_labels, feature_ranges


def build_quality_info(class_labels: List[str]) -> Dict[str, Dict[str, object]]:
    '''
    Provide short descriptions/tips for each quality class so that the UI
    can display context along with predictions.
    '''
    default_info = {
        'low': {
            'description': 'Lower-rated wines (scores <= 4) – often unbalanced or oxidized.',
            'tips': [
                'Check fermentation parameters if this is a sample from your process.',
                'Consider blending or adjusting acidity/sugar balance.'
            ]
        },
        'medium': {
            'description': 'Average table wines (scores 5-6) with acceptable balance.',
            'tips': [
                'Minor tweaks to acidity or sulphates could improve perception.',
                'Evaluate storage conditions to maintain stability.'
            ]
        },
        'high': {
            'description': 'Well-rated wines (scores >= 7) showing good balance and structure.',
            'tips': [
                'Maintain current production parameters.',
                'Monitor bottling and storage to preserve quality.'
            ]
        }
    }

    quality_info = {}
    for label in class_labels:
        info = default_info.get(label, {
            'description': f'Quality label "{label}"',
            'tips': []
        })
        quality_info[label] = info
    return quality_info


def build_feature_vector(
    feature_values: Dict[str, float],
    feature_names: List[str]
) -> Tuple[List[float], List[str]]:
    '''
    Convert user-provided feature dict into a vector ordered by feature_names.
    Returns the vector plus a list of missing feature names (if any).
    '''
    vector = []
    missing = []
    for name in feature_names:
        if name in feature_values:
            vector.append(feature_values[name])
        else:
            missing.append(name)
            vector.append(0.0)
    return vector, missing


def save_metadata(
    feature_names: List[str],
    class_labels: List[str],
    feature_ranges: Dict[str, Dict[str, float]],
    path: str = 'data/output/metadata.json'
):
    '''Persist feature names, class labels, and feature ranges for UI usage.'''
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {
        'feature_names': feature_names,
        'class_labels': class_labels,
        'feature_ranges': feature_ranges
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_metadata(path: str = 'data/output/metadata.json') -> Tuple[List[str], List[str], Dict[str, Dict[str, float]]]:
    '''Load feature names, class labels, and feature ranges from metadata JSON file.'''
    if not os.path.exists(path):
        raise FileNotFoundError(f'Metadata file not found: {path}')
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    feature_ranges = data.get('feature_ranges', {})
    return data['feature_names'], data['class_labels'], feature_ranges
