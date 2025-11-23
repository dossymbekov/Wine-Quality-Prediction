# models.py

from typing import Dict, Tuple

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - informative fallback
    XGBClassifier = None

RANDOM_STATE = 42

def train_test_split_data(X, y, test_size: float = 0.25, random_state: int = RANDOM_STATE):
    '''Split data into train and test sets.'''
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def evaluate_model(name: str, model, X_test, y_test) -> Dict[str, float]:
    '''Compute accuracy, precision, recall, F1 (macro).'''
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )

    print(f'\n=== {name} ===')
    print(f'Accuracy:  {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall:    {rec:.4f}')
    print(f'F1-score:  {f1:.4f}')

    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
    }


def train_baseline(X_train, y_train):
    '''Dummy baseline: always predicts most frequent class.'''
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(X_train, y_train)
    return dummy


# ============================================================
# Logistic Regression with StandardScaler + GridSearchCV
# ============================================================
def train_logistic_regression_with_grid(X_train, y_train):
    '''
    Logistic Regression preceded by StandardScaler, tuned with GridSearchCV.
    '''
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            max_iter=1000,
            multi_class='auto',
            random_state=RANDOM_STATE
        ))
    ])

    param_grid = {
        'clf__C': [0.01, 0.1, 1.0, 10.0],
        'clf__solver': ['lbfgs', 'liblinear'],
        'clf__penalty': ['l2'],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring='f1_macro',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    print('\n[LogisticRegression] Best params from GridSearchCV:', grid.best_params_)
    return grid.best_estimator_, grid.best_params_


# ============================================================
# Random Forest Classifier
# ============================================================
def train_random_forest(X_train, y_train):
    '''
    Random Forest with sensible defaults for medium-sized tabular data.
    '''
    base_model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    param_grid = {
        'n_estimators': [200, 400],
        'max_depth': [None, 12],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 0.8],
    }

    grid = GridSearchCV(
        base_model,
        param_grid,
        cv=3,
        scoring='f1_macro',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    print('\n[RandomForest] Best params from GridSearchCV:', grid.best_params_)
    return grid.best_estimator_, grid.best_params_


# ============================================================
# XGBoost Classifier
# ============================================================
class LabelEncodedWrapper(BaseEstimator, ClassifierMixin):
    '''
    Wraps models that require numeric labels (e.g., XGBoost) while exposing
    the original string labels to the rest of the pipeline.
    '''
    def __init__(self, base_model):
        self.base_model = base_model
        self.encoder = LabelEncoder()
        self.classes_ = None

    def fit(self, X, y):
        self.encoder = LabelEncoder()
        y_encoded = self.encoder.fit_transform(y)
        self.base_model.fit(X, y_encoded)
        self.classes_ = self.encoder.classes_
        return self

    def predict(self, X):
        preds = self.base_model.predict(X)
        return self.encoder.inverse_transform(preds)

    def predict_proba(self, X):
        if not hasattr(self.base_model, 'predict_proba'):
            raise AttributeError('Base model does not support predict_proba')
        proba = self.base_model.predict_proba(X)
        return proba

    def get_params(self, deep=True):
        params = {'base_model': self.base_model}
        if deep and hasattr(self.base_model, 'get_params'):
            for key, value in self.base_model.get_params(deep=deep).items():
                params[f'base_model__{key}'] = value
        return params

    def set_params(self, **params):
        base_params = {}
        for key, value in params.items():
            if key == 'base_model':
                self.base_model = value
            elif key.startswith('base_model__'):
                base_params[key.split('__', 1)[1]] = value
            else:
                setattr(self, key, value)
        if base_params:
            if hasattr(self.base_model, 'set_params'):
                self.base_model.set_params(**base_params)
            else:
                raise ValueError('Base model does not support parameter setting')
        return self


def train_xgboost(X_train, y_train):
    '''
    Gradient boosted trees via XGBoost. Requires xgboost to be installed.
    '''
    if XGBClassifier is None:
        raise ImportError(
            'xgboost is not installed. Install it with "pip install xgboost" '
            'to enable the XGBoost model.'
        )

    base_model = XGBClassifier(
        objective='multi:softprob',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric='mlogloss',
        verbosity=0,
    )
    wrapper = LabelEncodedWrapper(base_model)

    param_grid = {
        'base_model__n_estimators': [300, 500],
        'base_model__learning_rate': [0.03, 0.1],
        'base_model__max_depth': [4, 6],
        'base_model__subsample': [0.8, 1.0],
    }

    grid = GridSearchCV(
        wrapper,
        param_grid,
        cv=3,
        scoring='f1_macro',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    print('\n[XGBoost] Best params from GridSearchCV:', grid.best_params_)
    return grid.best_estimator_, grid.best_params_


def get_confusion_matrix_and_report(model, X_test, y_test):
    '''Return confusion matrix and classification report string.'''
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return cm, report


def select_best_model(metrics: Dict[str, Dict[str, float]]) -> Tuple[str, Dict[str, float]]:
    '''
    Given metrics dict {name: {accuracy, precision, recall, f1}}, choose the best by F1.
    '''
    best_name = None
    best_f1 = -1.0
    for name, m in metrics.items():
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_name = name
    return best_name, metrics[best_name]
