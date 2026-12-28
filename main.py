
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits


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
    plt.savefig("outputs/digits_samples.png", dpi=150)
    plt.show()


def main():
    digits, X, y = load_dataset()

    show_dataset_info(X, y)
    show_sample_images(digits)


if __name__ == "__main__":
    main()
