"""
CODTECH IT SOLUTIONS - Data Science Internship
Task 2: Titanic Passenger Survival Study

Performs complete survival analysis and predictive modeling (pure NumPy/Pandas/SciPy/Seaborn):
- Loads real Titanic dataset (via seaborn) with fallback to synthetic CSV
- Handles missing values and engineers features (family_size, is_alone, age_group)
- Visualizes survival rates by Sex, Passenger Class, Age, and Embarkation Port
- Trains & evaluates Logistic Regression (L2-regularized gradient descent) and
  Gaussian Naive Bayes classifiers, reporting accuracy, precision/recall/F1, and confusion matrix
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")


def load_titanic(csv_path: str) -> pd.DataFrame:
    """Load real Titanic dataset from seaborn or synthesize a realistic fallback."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    try:
        df = sns.load_dataset("titanic")
        df.to_csv(csv_path, index=False)
        return df
    except Exception:
        rng = np.random.default_rng(42)
        n = 891
        pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
        sex = rng.choice(["male", "female"], size=n, p=[0.65, 0.35])
        age = np.clip(rng.normal(29.7, 14.0, size=n), 0.5, 80).round(1)
        sibsp = rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.23, 0.06, 0.03])
        parch = rng.choice([0, 1, 2], size=n, p=[0.76, 0.13, 0.11])
        fare = np.where(
            pclass == 1, rng.uniform(30, 260, n),
            np.where(pclass == 2, rng.uniform(12, 45, n), rng.uniform(7, 25, n))
        ).round(2)
        embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])
        prob = (
            0.18
            + np.where(sex == "female", 0.50, 0.0)
            + np.where(pclass == 1, 0.20, np.where(pclass == 2, 0.08, -0.05))
            + np.where(age < 12, 0.12, 0.0)
        )
        survived = rng.binomial(1, np.clip(prob, 0.05, 0.95))
        df = pd.DataFrame({
            "survived": survived, "pclass": pclass, "sex": sex, "age": age,
            "sibsp": sibsp, "parch": parch, "fare": fare, "embarked": embarked,
        })
        for col, k in [("age", 120), ("embarked", 2)]:
            df.loc[rng.choice(df.index, size=k, replace=False), col] = np.nan
        df.to_csv(csv_path, index=False)
        return df


def stratified_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_predict_logreg(X_train, y_train, X_test, lr=0.1, epochs=1500, l2=0.01):
    w = np.zeros(X_train.shape[1])
    b = 0.0
    n = len(y_train)
    for _ in range(epochs):
        probs = sigmoid(X_train @ w + b)
        grad_w = (X_train.T @ (probs - y_train)) / n + l2 * w
        grad_b = np.mean(probs - y_train)
        w -= lr * grad_w
        b -= lr * grad_b
    return (sigmoid(X_test @ w + b) >= 0.5).astype(int)


def fit_predict_gnb(X_train, y_train, X_test):
    classes = np.unique(y_train)
    scores = []
    for c in classes:
        Xc = X_train[y_train == c]
        prior = np.log(len(Xc) / len(X_train))
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + 1e-6
        log_lik = -0.5 * np.sum(np.log(2 * np.pi * var) + ((X_test - mu) ** 2) / var, axis=1)
        scores.append(prior + log_lik)
    return classes[np.argmax(np.vstack(scores), axis=0)]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = (y_true == y_pred).mean()
    prec = cm[1, 1] / max(cm[0, 1] + cm[1, 1], 1)
    rec = cm[1, 1] / max(cm[1, 0] + cm[1, 1], 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return acc, prec, rec, f1, cm


def main() -> None:
    csv_path = os.path.join(DATA_DIR, "titanic.csv")
    raw_df = load_titanic(csv_path)

    cols = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    df = raw_df[cols].copy()
    missing_before = df.isna().sum().to_dict()

    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    # Feature engineering
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"]
    )

    X_df = pd.get_dummies(
        df[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "family_size", "is_alone"]],
        drop_first=True,
    ).astype(float)
    X = X_df.to_numpy()
    y = df["survived"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, seed=42)
    X_train_s, X_test_s = standardize(X_train, X_test)

    preds = {
        "Logistic Regression": fit_predict_logreg(X_train_s, y_train, X_test_s),
        "Gaussian Naive Bayes": fit_predict_gnb(X_train_s, y_train, X_test_s),
    }

    lines = [
        "=== TITANIC PASSENGER SURVIVAL STUDY ===",
        f"Total Passengers: {len(df)}",
        f"Overall Survival Rate: {df['survived'].mean() * 100:.2f}%",
        f"Missing Values Before Cleaning: {missing_before}",
        "",
        "--- Survival Rate by Sex (%) ---",
        (df.groupby("sex")["survived"].mean() * 100).round(2).to_string(),
        "",
        "--- Survival Rate by Passenger Class (%) ---",
        (df.groupby("pclass")["survived"].mean() * 100).round(2).to_string(),
        "",
        "--- Model Evaluation ---",
    ]
    best_name, best_acc, best_cm = "", -1.0, None
    for name, pred in preds.items():
        acc, prec, rec, f1, cm = compute_metrics(y_test, pred)
        lines.append(
            f"Model: {name} | Accuracy: {acc * 100:.2f}% | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}"
        )
        if acc > best_acc:
            best_name, best_acc, best_cm = name, acc, cm
    lines.append(f"\nBest Model: {best_name} ({best_acc * 100:.2f}%)")

    with open(os.path.join(OUT_DIR, "titanic_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Plot 1: Survival by Sex and Class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    sns.barplot(data=df, x="sex", y="survived", ax=axes[0], errorbar=None)
    axes[0].set_title("Survival Rate by Sex", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Survival Rate")
    axes[0].set_ylim(0, 1)

    sns.barplot(data=df, x="pclass", y="survived", hue="sex", ax=axes[1], errorbar=None)
    axes[1].set_title("Survival Rate by Class & Sex", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Survival Rate")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_survival_by_sex_class.png"), dpi=150)
    plt.close(fig)

    # Plot 2: Age Distribution by Survival
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=df, x="age", hue="survived", kde=True, bins=25, element="step", ax=ax)
    ax.set_title("Age Distribution by Survival Status", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age")
    ax.legend(title="Survived", labels=["Yes (1)", "No (0)"])
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_age_distribution.png"), dpi=150)
    plt.close(fig)

    # Plot 3: Survival by Age Group & Embarkation
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    sns.barplot(data=df, x="age_group", y="survived", ax=axes[0], errorbar=None)
    axes[0].set_title("Survival Rate by Age Group", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0, 1)
    plt.setp(axes[0].get_xticklabels(), rotation=15)

    sns.barplot(data=df, x="embarked", y="survived", ax=axes[1], errorbar=None)
    axes[1].set_title("Survival Rate by Embarkation Port", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_age_group_embarked.png"), dpi=150)
    plt.close(fig)

    # Plot 4: Best Model Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        best_cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Did Not Survive", "Survived"],
        yticklabels=["Did Not Survive", "Survived"], ax=ax
    )
    ax.set_title(f"Confusion Matrix — {best_name}\n(Accuracy: {best_acc * 100:.2f}%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    print("Titanic study complete! Best model:", best_name, f"{best_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
