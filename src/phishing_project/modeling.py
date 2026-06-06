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
    categorical_encoder,
    one_hot_encoder,
)


def first_stage_models() -> dict[str, object]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "baseline_stratified": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "logistic_state": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "logistic_regularized_one_hot": GridSearchCV(
            Pipeline(
                [
                    ("preprocess", one_hot_encoder()),
                    ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ]
            ),
            {"model__C": [0.01, 0.1, 1, 10, 100]},
            scoring="f1_macro",
            cv=cv,
        ),
        "lda_state": LinearDiscriminantAnalysis(),
        "qda_state": QuadraticDiscriminantAnalysis(reg_param=0.1),
        "knn_one_hot": GridSearchCV(
            Pipeline([("preprocess", one_hot_encoder()), ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": [3, 5, 7, 11, 15, 21]},
            scoring="f1_macro",
            cv=cv,
        ),
        "categorical_nb": Pipeline(
            [
                ("preprocess", categorical_encoder()),
                ("model", CategoricalNB(alpha=1.0)),
            ]
        ),
    }


def tree_models() -> dict[str, object]:
    return {
        "decision_tree_pruned": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=5,
            ccp_alpha=0.001,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
    }
