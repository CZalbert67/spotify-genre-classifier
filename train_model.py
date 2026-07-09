import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def train():
    # 1. Load data
    print("Loading dataset...")
    df = pd.read_csv("spotify_songs.csv")
    
    # 2. Preprocess data
    X = df[['danceability', 'energy', 'tempo', 'valence']]
    y = df['genre']
    
    # Encode genres (target variable) to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save the class mapping to JSON for the API to map integers back to genre names
    mapping = {int(i): str(label) for i, label in enumerate(le.classes_)}
    print(f"Genre mapping: {mapping}")
    with open("class_mapping.json", "w") as f:
        json.dump(mapping, f, indent=4)
        
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # 3. Train Decision Tree Classifier
    # Capping max_depth to prevent overfitting and make the tree interpretable
    print("Training Decision Tree Classifier...")
    clf = DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42)
    clf.fit(X_train, y_train)
    
    # 4. Evaluate the model
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Export textual rules mapping classes back to names
    try:
        print("Exporting decision tree rules as text...")
        rules = export_text(clf, feature_names=['danceability', 'energy', 'tempo', 'valence'])
        for i, label in enumerate(le.classes_):
            rules = rules.replace(f"class: {i}", f"class: {label}")
        with open("tree_rules.txt", "w", encoding="utf-8") as f:
            f.write(rules)
        print("Tree rules saved to tree_rules.txt successfully.")
    except Exception as rule_err:
        print(f"Warning: Could not export tree rules: {rule_err}")

    # Plot the decision tree diagram as a PNG image
    try:
        print("Generating decision tree visual plot...")
        plt.figure(figsize=(24, 12), facecolor='#121212')
        plot_tree(clf, 
                  feature_names=['danceability', 'energy', 'tempo', 'valence'], 
                  class_names=le.classes_, 
                  filled=True, 
                  rounded=True, 
                  fontsize=8)
        
        # Save image with transparent/dark background
        plt.savefig("spotify_tree.png", dpi=150, bbox_inches='tight', facecolor='#121212')
        plt.close()
        print("Decision tree plot saved to spotify_tree.png successfully.")
    except Exception as plot_err:
        print(f"Warning: Could not save tree plot: {plot_err}")
    
    # 5. Export to Joblib (Fallback)
    try:
        import joblib
        joblib.dump(clf, "spotify_genre_model.joblib")
        print("Model saved to spotify_genre_model.joblib successfully.")
    except Exception as e:
        print(f"Warning: Could not save joblib model: {e}")
        # Pickle fallback if joblib is missing
        import pickle
        with open("spotify_genre_model.pkl", "wb") as f:
            pickle.dump(clf, f)
        print("Model saved to spotify_genre_model.pkl as pickle fallback.")
        
    # 6. Export to ONNX
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        
        # X has 4 float columns: danceability, energy, tempo, valence
        initial_type = [('float_input', FloatTensorType([None, 4]))]
        onx = convert_sklearn(clf, initial_types=initial_type)
        
        with open("spotify_genre_model.onnx", "wb") as f:
            f.write(onx.SerializeToString())
        print("Model saved to spotify_genre_model.onnx successfully.")
    except Exception as e:
        print(f"\nWarning: Could not convert model to ONNX: {e}")
        print("This is normal if dependencies (skl2onnx, onnxruntime) are not installed yet.")

if __name__ == "__main__":
    train()
