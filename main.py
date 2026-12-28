
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


def load_dataset():
    """Digits veri setini yükler ve özellikleriyle etiketleri döndürür."""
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


def evaluate_decision_tree(X_train, X_test, y_train, y_test):
    """1-20 arasındaki max_depth değerlerini değerlendirir."""

    results = []

    for depth in range(1, 21):

        model = DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )

        # Modeli eğitim verileriyle eğit
        model.fit(X_train, y_train)

        # Eğitim ve test verileri üzerinde tahmin yap
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        # Doğruluk oranlarını hesapla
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

    # Sonuçları CSV dosyasına kaydet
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
    """Eğitim ve test doğruluklarını aynı grafikte gösterir."""

    # Test doğruluğunun en yüksek olduğu derinliği bul
    best_index = results_df["test_accuracy"].idxmax()
    best_depth = int(results_df.loc[best_index, "max_depth"])
    best_accuracy = results_df.loc[best_index, "test_accuracy"]

    plt.figure(figsize=(10, 6))

    # Eğitim doğruluğu
    plt.plot(
        results_df["max_depth"],
        results_df["training_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    # Test doğruluğu
    plt.plot(
        results_df["max_depth"],
        results_df["test_accuracy"],
        marker="s",
        label="Test Accuracy"
    )

    # En yüksek test doğruluğuna sahip derinliği işaretle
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

    # Grafiği kaydet
    os.makedirs("outputs", exist_ok=True)

    plt.savefig(
        "outputs/decision_tree_analysis.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\nMODEL DEĞERLENDİRMESİ")
    print("-------------------------")
    print("En yüksek test doğruluğu:", f"{best_accuracy:.4f}")
    print("En yüksek test doğruluğuna sahip derinlik:", best_depth)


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

    # Sonuç grafiğini oluştur
    plot_decision_tree_results(results_df)


if __name__ == "__main__":
    main()
