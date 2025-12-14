import os
import numpy as np
import joblib
from preprocessing import extract_color_histogram
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

IMAGE_DIR = "images"
MODEL_DIR = "models"

def load_dataset(data_dir):
    X, y = [], []

    print("Loading dataset from:", os.path.abspath(data_dir))

    for label in os.listdir(data_dir):
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            continue

        print("Processing folder:", label)

        for img_file in os.listdir(folder):
            if img_file.lower().endswith((".jpg", ".jpeg", ".png")):

                img_path = os.path.join(folder, img_file)

                try:
                    features = extract_color_histogram(img_path)

                    X.append(features)
                    y.append(label)

                except Exception as e:
                    print(f"[ERROR] Cannot process {img_path}: {e}")

    print(f"Loaded {len(X)} images from {len(set(y))} classes.")
    return np.array(X), np.array(y)


# ---------------------------------------------------------
# TRAINING SECTION (your original code — corrected & safe)
# ---------------------------------------------------------
def train_models():
    X, y = load_dataset(IMAGE_DIR)

    if len(X) == 0:
        print("❌ No images found. Check your dataset path!")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)

    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "tree": DecisionTreeClassifier(),
        "forest": RandomForestClassifier(),
        "knn": KNeighborsClassifier(),
        "svm": SVC(probability=True)
    }

    for name, model in models.items():
        print(f"\nTraining model: {name}")
        model.fit(X, y)
        joblib.dump(model, f"{MODEL_DIR}/{name}.pkl")
        print(f"✔ Saved {name}.pkl")

    print("\n🎉 All models trained and saved successfully!")


if __name__ == "__main__":
    train_models()
