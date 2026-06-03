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
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from phishing_project.preprocessing import (
    RANDOM_STATE,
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
                ("preprocess", state_preprocessor()),
                ("shift", FunctionTransformer(lambda x: x + 1)),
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


ASSUMPTION_ROWS = [
    {
        "model": "baseline_majority / baseline_stratified",
        "assumptions": "Brak założeń o zależności cech z klasą.",
        "check": "Porównanie z rozkładem klas.",
        "verdict": "Modele służą tylko jako punkt odniesienia.",
    },
    {
        "model": "logistic_state / logistic_regularized_one_hot",
        "assumptions": "Addytywny wpływ cech na logarytm szans; brak silnej separacji.",
        "check": "Porównano wariant z kodami stanu i wariant one-hot.",
        "verdict": "Założenie liniowości jest uproszczeniem, dlatego użyto też one-hot.",
    },
    {
        "model": "lda_state",
        "assumptions": "Rozkłady zbliżone do normalnych i wspólna macierz kowariancji klas.",
        "check": "Cechy są dyskretne z 2-3 poziomami.",
        "verdict": "Założenia są słabe; model traktowany jako klasyczny punkt porównania.",
    },
    {
        "model": "qda_state",
        "assumptions": "Osobne macierze kowariancji klas i wystarczająca liczność klas.",
        "check": "Klasa podejrzana ma tylko 82 obserwacje w treningu.",
        "verdict": "Zastosowano regularizację QDA, wyniki należy interpretować ostrożnie.",
    },
    {
        "model": "knn_one_hot",
        "assumptions": "Sensowna metryka odległości między obserwacjami.",
        "check": "Użyto one-hot, aby nie narzucać odległości między kodami -1, 0 i 1.",
        "verdict": "Model jest dopuszczalny, ale wrażliwy na wybór k.",
    },
    {
        "model": "categorical_nb",
        "assumptions": "Warunkowa niezależność cech przy znanej klasie.",
        "check": "EDA pokazuje zależności między częścią cech.",
        "verdict": "Założenie jest uproszczone, lecz model pasuje do dyskretnych cech.",
    },
]


TREE_ASSUMPTION_ROWS = [
    {
        "model": "decision_tree_pruned",
        "assumptions": "Podziały drzewa powinny być stabilne i niezbyt dopasowane do szumu.",
        "check": "Ograniczono głębokość, minimalną liczność liścia i zastosowano ccp_alpha.",
        "verdict": "Model jest interpretowalny, ale może mieć większą wariancję niż zespoły drzew.",
    },
    {
        "model": "random_forest",
        "assumptions": "Wiele częściowo różnych drzew powinno zmniejszać wariancję predykcji.",
        "check": "Użyto losowania cech przy podziałach i kontroli minimalnej liczności liści.",
        "verdict": "Model dobrze pasuje do dyskretnych cech, lecz jest mniej przejrzysty od jednego drzewa.",
    },
    {
        "model": "gradient_boosting",
        "assumptions": "Kolejne słabe drzewa mogą poprawiać błędy poprzednich bez przeuczenia.",
        "check": "Zastosowano małą głębokość drzew i umiarkowane tempo uczenia.",
        "verdict": "Model wymaga kontroli złożoności; wyniki należy porównać z walidacją krzyżową.",
    },
]
