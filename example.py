"""
Example usage of the standalone emotion recognition model
"""

from emotion_model import load_model, predict, predict_batch, EMOTIONS
from PIL import Image
import sys

def main():
    # Load model
    print("Loading emotion recognition model...")
    model, device = load_model()
    print(f"Model loaded on {device}")
    print(f"Supported emotions: {', '.join(EMOTIONS)}\n")
    
    # Example 1: Single image prediction
    # Replace with your image path
    image_path = "path/to/your/face_image.jpg"
    
    try:
        emotion, confidence, probs = predict(model, image_path, device)
        
        print(f"Image: {image_path}")
        print(f"Predicted emotion: {emotion}")
        print(f"Confidence: {confidence:.2%}")
        print("\nAll probabilities:")
        for e, p in sorted(probs.items(), key=lambda x: -x[1]):
            print(f"  {e}: {p:.2%}")
            
    except FileNotFoundError:
        print(f"Example image not found: {image_path}")
        print("Please provide a valid image path")
    
    # Example 2: Batch prediction
    # image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
    # results = predict_batch(model, image_paths, device)
    # for path, (emotion, conf, _) in zip(image_paths, results):
    #     print(f"{path}: {emotion} ({conf:.2%})")

if __name__ == "__main__":
    # Check if image path provided as argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        
        model, device = load_model()
        emotion, confidence, probs = predict(model, image_path, device)
        
        print(f"\nPrediction: {emotion} ({confidence:.2%})")
        print("\nTop 3 emotions:")
        for e, p in sorted(probs.items(), key=lambda x: -x[1])[:3]:
            print(f"  {e}: {p:.2%}")
    else:
        main()
