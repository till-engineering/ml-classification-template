import random
from pathlib import Path

import cv2



IMAGE_DIR = Path(r"data/Dataset/train/normal")
N = 385
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DISPLAY_SIZE = (150, 150)

images = [
    p for p in IMAGE_DIR.rglob("*")
    if p.suffix.lower() in EXTENSIONS
]

if len(images) < N:
    raise ValueError(
        f"Nur {len(images)} Bilder gefunden, "
        f"aber {N} angefordert."
    )

sample = random.sample(images, N)


WINDOW_NAME = "Label Check"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, *DISPLAY_SIZE)


correct = 0
wrong = 0


for idx, img_path in enumerate(sample, start=1):

    img = cv2.imread(str(img_path))

    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    display_img = cv2.resize(
        img,
        DISPLAY_SIZE,
        interpolation=cv2.INTER_NEAREST
    )

    display_img = cv2.cvtColor(
        display_img,
        cv2.COLOR_RGB2BGR
    )

    


    cv2.imshow(WINDOW_NAME, display_img)

    while True:

        key = cv2.waitKey(0) & 0xFF

        if key == ord("r"):
            correct += 1
            break

        elif key == ord("f"):
            wrong += 1
            break

        elif key == ord("q"):

            total = correct + wrong

            if total > 0:
                p_hat = correct / total

                print("\nAbbruch")
                print(f"Bewertet: {total}")
                print(f"Richtig: {correct}")
                print(f"Falsch: {wrong}")
                print(f"p̂ = {p_hat:.4f}")
                print(f"Genauigkeit = {100*p_hat:.2f}%")

            cv2.destroyAllWindows()
            raise SystemExit

cv2.destroyAllWindows()

total = correct + wrong
p_hat = correct / total

print("\nFertig")
print("-" * 40)
print(f"Bewertete Bilder: {total}")
print(f"Richtig: {correct}")
print(f"Falsch: {wrong}")
print(f"p̂ = {p_hat:.4f}")
print(f"Genauigkeit = {100*p_hat:.2f}%")