"""Model definitions for the first comparison stage."""

from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from phishing_project.preprocessing import (
    RANDOM_STATE,
    categorical_code_preprocessor,
    one_hot_preprocessor,
    state_preprocessor,
)


def first_stage_models() -> dict[str, object]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "baseline_stratified": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "logistic_state": Pipeline(
            [
                ("preprocess", state_preprocessor()),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        "logistic_regularized_one_hot": GridSearchCV(
            Pipeline(
                [
                    ("preprocess", one_hot_preprocessor()),
                    ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ]
            ),
            {"model__C": [0.01, 0.1, 1, 10, 100]},
            scoring="f1_macro",
            cv=cv,
        ),
        "lda_state": Pipeline(
            [("preprocess", state_preprocessor()), ("model", LinearDiscriminantAnalysis())]
        ),
        "qda_state": Pipeline(
            [
                ("preprocess", state_preprocessor()),
                ("model", QuadraticDiscriminantAnalysis(reg_param=0.1)),
            ]
        ),
        "knn_one_hot": GridSearchCV(
            Pipeline([("preprocess", one_hot_preprocessor()), ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": [3, 5, 7, 11, 15, 21]},
            scoring="f1_macro",
            cv=cv,
        ),
        "categorical_nb": Pipeline(
            [
                ("preprocess", categorical_code_preprocessor()),
                ("model", CategoricalNB(alpha=1.0)),
            ]
        ),
    }


def tree_models() -> dict[str, object]:
    return {
        "decision_tree_pruned": Pipeline(
            [
                ("preprocess", state_preprocessor()),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=5,
                        min_samples_leaf=5,
                        ccp_alpha=0.001,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", state_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("preprocess", state_preprocessor()),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.05,
                        max_depth=2,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
