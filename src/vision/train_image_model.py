from pathlib import Path
from PIL import Image
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt

from src.vision.feature_extractor import extract_features
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

DATASET_DIR = Path("data/processed/images")
MODEL_PATH = Path("models/image_model.joblib")

def load_image_split(split_dir):
    X = []
    y = []
    class_dirs = sorted([
        path for path in split_dir.iterdir()
        if path.is_dir()
    ])
    for class_dir in class_dirs:
        class_name = class_dir.name
        image_files = sorted([
            path for path in class_dir.iterdir()
            if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])
        for image_path in image_files:
            with Image.open(image_path) as image:
                features = extract_features(image)
            X.append(features)
            y.append(class_name)
    X = np.array(X)
    y = np.array(y)
    return X, y

def load_training_and_test_data():
    train_dir = DATASET_DIR / "train"
    test_dir = DATASET_DIR / "test"
    X_train, y_train = load_image_split(train_dir)
    X_test, y_test = load_image_split(test_dir)
    print("=== Image ML Dataset ===")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    print("=== Training Image Classifier ===")
    print(f"Training samples: {len(X_train)}")
    print(f"Number of features per image: {X_train.shape[1]}")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Model trained")
    return model

def evaluate_model(model, X_test, y_test):
    print("=== Model Evaluation ===")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Number of test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    return accuracy

def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("=== Saving Model ===")
    print(f"Saved model: {MODEL_PATH}")

# Task 11: Multi-model Comparison
def run_comparison(X_train, X_test, y_train, y_test):
    # Task 11.1: Define models
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC()
    }
    
    results = []
    print("\n=== Comparing Multiple Models ===")

    for model_name, model in models.items():
        
        start_time = time.time()
        model.fit(X_train, y_train)
        end_time = time.time()
        training_time = end_time - start_time

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        results.append({
            "model_name": model_name,
            "accuracy": accuracy,
            "training_time": training_time,
            "model": model
        })
        print(f"Model: {model_name} | Accuracy: {accuracy:.4f} | Time: {training_time:.2f} s")
    
    return results

def main():
    
    X_train, X_test, y_train, y_test = load_training_and_test_data()

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model)

    results = run_comparison(X_train, X_test, y_train, y_test)
    
    names = [r["model_name"] for r in results]
    accs = [r["accuracy"] for r in results]
    times = [r["training_time"] for r in results]

    plt.figure(figsize=(10, 6))
    plt.scatter(times, accs, color='blue', s=100)
    for i, name in enumerate(names):
        plt.annotate(name, (times[i], accs[i]), xytext=(5, 5), textcoords='offset points')
    
    plt.title("Accuracy vs Training Time")
    plt.xlabel("Training Time (seconds)")
    plt.ylabel("Accuracy")
    plt.grid(True)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    plot_path = reports_dir / "model_comparison_plot.png"
    plt.savefig(str(plot_path))
    print("\nComparison plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
