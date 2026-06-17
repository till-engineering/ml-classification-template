from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm


def analyse_images(image_dir):
    """
    Analysiert alle Bilder in einem Ordner und erstellt
    einen Scatter-Plot:
        X-Achse = Varianz
        Y-Achse = Mittelwert
    """

  
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    # Bilder suchen
    image_paths = [
        p for p in Path(image_dir).rglob("*")
        if p.suffix.lower() in extensions
    ]

    print(f"\n{len(image_paths)} Bilder gefunden\n")

    if len(image_paths) == 0:
        print("Keine Bilder gefunden.")
        return

    means = []
    variances = []
    filenames = []

    # Bilder analysieren
    for path in tqdm(image_paths, desc="Analysiere Bilder"):

        try:
            # Bild laden und in Graustufen umwandeln
            img = Image.open(path).convert("L")

            # NumPy Array
            arr = np.array(img, dtype=np.float32)

            # Kennzahlen
            mean_val = np.mean(arr)
            var_val = np.var(arr)

            means.append(mean_val)
            variances.append(var_val)
            filenames.append(path.name)

        except Exception as e:
            print(f"Fehler bei {path}: {e}")

    # Scatter Plot
    plt.figure(figsize=(10, 8))

    plt.scatter(
        variances,
        means,
        alpha=0.7
    )

    plt.xlabel("Varianz")
    plt.ylabel("Mittelwert")
    plt.title("Bildanalyse: Mittelwert vs. Varianz")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # Auffällige Bilder ausgeben
    threshold = np.percentile(variances, 5)

    print("\nBilder mit sehr niedriger Varianz:\n")

    for fname, var in zip(filenames, variances):

        if var < threshold:
            print(f"{fname:40s} Varianz = {var:.2f}")


# ============================================
# Call
# ============================================

analyse_images(r"data\train\0_KGT_noDefect")