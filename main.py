
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# VERİ SETİ
# --------------------------------------------------

def load_dataset():
    """Digits veri setini yükler."""
    digits = load_digits()
    X = digits.data
    y = digits.target

    return digits, X, y


def show_dataset_info(X, y):
    """Veri setinin temel bilgilerini ekrana yazdırır."""
    print("DIGITS DATASET")
    print("-------------------------")
    print("Örnek sayısı:", X.shape[0])
    print("Özellik sayısı:", X.shape[1])
    print("Sınıf sayısı:", len(np.unique(y)))
    print("Sınıflar:", np.unique(y))


def show_sample_images(digits):
    """Veri setinden ilk 10 rakamı görselleştirir."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))

    for index, ax in enumerate(axes.flat):
        ax.imshow(digits.images[index], cmap="gray")
        ax.set_title(f"Gerçek rakam: {digits.target[index]}")
        ax.axis("off")

    plt.suptitle("Digits Dataset - Örnek Görüntüler")
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)

    plt.savefig(
        "outputs/digits_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


def split_dataset(X, y):
    """Veri setini eğitim ve test olarak ikiye ayırır."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nVERİ SETİ AYIRMA")
    print("-------------------------")
    print("Eğitim örnek sayısı:", len(X_train))
    print("Test örnek sayısı:", len(X_test))

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# DECISION TREE
# --------------------------------------------------

def evaluate_decision_tree(X_train, X_test, y_train, y_test):
    """1-20 arasındaki max_depth değerlerini değerlendirir."""

    results = []

    for depth in range(1, 21):

        model = DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        test_accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        results.append({
            "max_depth": depth,
            "training_accuracy": train_accuracy,
            "test_accuracy": test_accuracy
        })

    results_df = pd.DataFrame(results)

    os.makedirs("outputs", exist_ok=True)

    results_df.to_csv(
        "outputs/decision_tree_results.csv",
        index=False
    )

    print("\nDECISION TREE SONUÇLARI")
    print("-------------------------")

    print(
        results_df.to_string(
            index=False,
            formatters={
                "training_accuracy": "{:.4f}".format,
                "test_accuracy": "{:.4f}".format
            }
        )
    )

    return results_df


def plot_decision_tree_results(results_df):
    """Decision Tree eğitim ve test doğruluklarını grafikleştirir."""

    best_index = results_df["test_accuracy"].idxmax()
    best_depth = int(results_df.loc[best_index, "max_depth"])
    best_accuracy = results_df.loc[best_index, "test_accuracy"]

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["max_depth"],
        results_df["training_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        results_df["max_depth"],
        results_df["test_accuracy"],
        marker="s",
        label="Test Accuracy"
    )

    plt.axvline(
        x=best_depth,
        linestyle="--",
        label=f"Best test depth: {best_depth}"
    )

    plt.title("Decision Tree - Overfitting and Underfitting Analysis")
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Accuracy")
    plt.xticks(range(1, 21))
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)

    plt.savefig(
        "outputs/decision_tree_analysis.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\nDECISION TREE MODEL DEĞERLENDİRMESİ")
    print("-------------------------")
    print("En yüksek test doğruluğu:", f"{best_accuracy:.4f}")
    print("En başarılı derinlik:", best_depth)


def evaluate_best_model(X_train, X_test, y_train, y_test, results_df):
    """En başarılı Decision Tree modelini ek metriklerle değerlendirir."""

    best_index = results_df["test_accuracy"].idxmax()
    best_depth = int(results_df.loc[best_index, "max_depth"])

    model = DecisionTreeClassifier(
        max_depth=best_depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\nDECISION TREE EK DEĞERLENDİRME METRİKLERİ")
    print("-------------------------")
    print("Seçilen max_depth:", best_depth)
    print(f"Precision (Macro): {precision:.4f}")
    print(f"Recall (Macro):    {recall:.4f}")
    print(f"F1-score (Macro):  {f1:.4f}")

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(10)
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    plt.title(
        f"Confusion Matrix - Decision Tree (Depth={best_depth})"
    )

    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)

    plt.savefig(
        "outputs/confusion_matrix.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    metrics_df = pd.DataFrame([{
        "max_depth": best_depth,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_score_macro": f1
    }])

    metrics_df.to_csv(
        "outputs/decision_tree_metrics.csv",
        index=False
    )


# --------------------------------------------------
# RANDOM FOREST
# --------------------------------------------------

def evaluate_random_forest(X_train, X_test, y_train, y_test):
    """Farklı ağaç sayılarında Random Forest modelini değerlendirir."""

    tree_counts = [1, 5, 10, 25, 50, 100, 150, 200]

    results = []

    for tree_count in tree_counts:

        model = RandomForestClassifier(
            n_estimators=tree_count,
            random_state=42,
            n_jobs=1
        )

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        test_accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        results.append({
            "n_estimators": tree_count,
            "training_accuracy": train_accuracy,
            "test_accuracy": test_accuracy
        })

    results_df = pd.DataFrame(results)

    os.makedirs("outputs", exist_ok=True)

    results_df.to_csv(
        "outputs/random_forest_results.csv",
        index=False
    )

    print("\nRANDOM FOREST SONUÇLARI")
    print("-------------------------")

    print(
        results_df.to_string(
            index=False,
            formatters={
                "training_accuracy": "{:.4f}".format,
                "test_accuracy": "{:.4f}".format
            }
        )
    )

    return results_df


def plot_random_forest_results(results_df):
    """Random Forest eğitim ve test doğruluklarını grafikleştirir."""

    best_index = results_df["test_accuracy"].idxmax()
    best_trees = int(results_df.loc[best_index, "n_estimators"])
    best_accuracy = results_df.loc[best_index, "test_accuracy"]

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["n_estimators"],
        results_df["training_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        results_df["n_estimators"],
        results_df["test_accuracy"],
        marker="s",
        label="Test Accuracy"
    )

    plt.axvline(
        x=best_trees,
        linestyle="--",
        label=f"Best test result: {best_trees} trees"
    )

    plt.title("Random Forest - Model Performance Analysis")
    plt.xlabel("Number of Trees (n_estimators)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.xticks(results_df["n_estimators"])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)

    plt.savefig(
        "outputs/random_forest_analysis.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\nRANDOM FOREST MODEL DEĞERLENDİRMESİ")
    print("-------------------------")
    print("En yüksek test doğruluğu:", f"{best_accuracy:.4f}")
    print("En başarılı ağaç sayısı:", best_trees)


# --------------------------------------------------
# MODEL KARŞILAŞTIRMASI
# --------------------------------------------------

def compare_models(decision_tree_results, random_forest_results):
    """Decision Tree ve Random Forest sonuçlarını karşılaştırır."""

    dt_best = decision_tree_results.loc[
        decision_tree_results["test_accuracy"].idxmax()
    ]

    rf_best = random_forest_results.loc[
        random_forest_results["test_accuracy"].idxmax()
    ]

    comparison = pd.DataFrame([
        {
            "model": "Decision Tree",
            "best_parameter": int(dt_best["max_depth"]),
            "parameter_name": "max_depth",
            "training_accuracy": dt_best["training_accuracy"],
            "test_accuracy": dt_best["test_accuracy"]
        },
        {
            "model": "Random Forest",
            "best_parameter": int(rf_best["n_estimators"]),
            "parameter_name": "n_estimators",
            "training_accuracy": rf_best["training_accuracy"],
            "test_accuracy": rf_best["test_accuracy"]
        }
    ])

    os.makedirs("outputs", exist_ok=True)

    comparison.to_csv(
        "outputs/model_comparison.csv",
        index=False
    )

    print("\nMODEL KARŞILAŞTIRMASI")
    print("-------------------------")

    print(
        comparison.to_string(
            index=False,
            formatters={
                "training_accuracy": "{:.4f}".format,
                "test_accuracy": "{:.4f}".format
            }
        )
    )

    difference = (
        rf_best["test_accuracy"] - dt_best["test_accuracy"]
    ) * 100

    print(
        f"\nTest doğruluğu farkı: {difference:.2f} yüzde puan"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    # Veri setini yükle
    digits, X, y = load_dataset()

    # Veri setini incele ve görselleştir
    show_dataset_info(X, y)
    show_sample_images(digits)

    # Eğitim ve test verilerini ayır
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Decision Tree deneyini gerçekleştir
    results_df = evaluate_decision_tree(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Decision Tree sonuç grafiğini oluştur
    plot_decision_tree_results(results_df)

    # Decision Tree ek değerlendirme metrikleri
    evaluate_best_model(
        X_train,
        X_test,
        y_train,
        y_test,
        results_df
    )

    # Random Forest deneyini gerçekleştir
    random_forest_results = evaluate_random_forest(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Random Forest sonuç grafiğini oluştur
    plot_random_forest_results(random_forest_results)

    # İki algoritmanın sonuçlarını karşılaştır
    compare_models(
        results_df,
        random_forest_results
    )


if __name__ == "__main__":
    main()
