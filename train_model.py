import cv2
import os
import numpy as np
import sys

dataset_path = 'dataset'
trainer_path = 'trainer'
os.makedirs(trainer_path, exist_ok=True)

try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    print("✅ Face recognizer created successfully")
except AttributeError:
    print("❌ ERROR: OpenCV face module not available.")
    print("Run: pip install opencv-contrib-python")
    sys.exit(1)

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
ids = []

print("=" * 50)
print("🔍 Scanning dataset folder...")
print("=" * 50)

if not os.path.exists(dataset_path):
    print(f"❌ Dataset folder not found!")
    sys.exit(1)

total_images = 0
total_students = 0
valid_folders = 0

# Debug: Print all folders in dataset
print("\n📁 Folders found in dataset:")
for folder in os.listdir(dataset_path):
    folder_full_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_full_path):
        print(f"   - {folder}")
        valid_folders += 1
print(f"Total folders: {valid_folders}\n")

for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)

    if not os.path.isdir(folder_path):
        continue

    try:
        # Try to get ID from folder name
        parts = folder_name.split('_')
        if len(parts) >= 1:
            user_id = int(parts[0])
            user_name = parts[1] if len(parts) > 1 else "Unknown"
            print(f"\n📁 Processing: {user_name} (ID: {user_id})")
            total_students += 1
        else:
            print(f"⚠️ Skipping invalid folder: {folder_name}")
            continue
    except (ValueError, IndexError) as e:
        print(f"⚠️ Skipping invalid folder: {folder_name} - {e}")
        continue

    image_count = 0
    # Get all image files
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"   Found {len(image_files)} images")
    
    for image_name in image_files:
        image_path = os.path.join(folder_path, image_name)
        
        face_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if face_img is None:
            print(f"  ⚠️ Cannot read: {image_name}")
            continue
        
        # Detect face
        faces_detected = faceCascade.detectMultiScale(face_img, 1.3, 5)
        
        if len(faces_detected) == 0:
            print(f"  ⚠️ No face in: {image_name}")
            continue
        
        # Use the largest face
        (x, y, w, h) = max(faces_detected, key=lambda rect: rect[2]*rect[3])
        face_roi = face_img[y:y+h, x:x+w]
        
        # Resize for consistent training
        face_roi = cv2.resize(face_roi, (200, 200))
        
        # Apply histogram equalization for better recognition
        face_roi = cv2.equalizeHist(face_roi)
        
        faces.append(face_roi)
        ids.append(user_id)
        image_count += 1
        total_images += 1
    
    if image_count > 0:
        print(f"  ✅ Added {image_count} images")
    else:
        print(f"  ❌ No valid face images found in this folder")

print("\n" + "=" * 50)
print(f"📊 Summary:")
print(f"   - Students: {total_students}")
print(f"   - Images: {total_images}")
print(f"   - Unique IDs: {len(set(ids)) if ids else 0}")
print("=" * 50)

if len(faces) > 0:
    print(f"\n🔄 Training on {len(faces)} images...")
    
    ids_np = np.array(ids)
    
    # Train with adjusted parameters for better accuracy
    try:
        recognizer.train(faces, ids_np)
        
        # Ensure trainer directory exists
        os.makedirs(trainer_path, exist_ok=True)
        
        model_path = os.path.join(trainer_path, 'trainer.yml')
        recognizer.save(model_path)
        
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            print(f"\n✅ Training completed successfully!")
            print(f"   Model saved to: {model_path}")
            print(f"   File size: {file_size} bytes")
            
            # Verify model can be read back
            test_recognizer = cv2.face.LBPHFaceRecognizer_create()
            test_recognizer.read(model_path)
            print("   ✅ Model verification successful")
            
            # Test a few samples
            print("\n🔍 Quick verification (confidence values - lower is better):")
            test_count = min(5, len(faces))
            for i in range(test_count):
                id_pred, conf = recognizer.predict(faces[i])
                print(f"   Sample {i+1}: Predicted ID={id_pred}, Confidence={conf:.2f}")
            
            # Show average confidence
            if test_count > 0:
                avg_conf = sum([recognizer.predict(faces[i])[1] for i in range(test_count)]) / test_count
                print(f"\n📊 Average confidence: {avg_conf:.2f}")
                print(f"   💡 Recommended threshold: {avg_conf + 15:.0f}")
            
        else:
            print(f"\n❌ ERROR: Model file not saved to {model_path}")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
else:
    print("\n❌ No training data found!")
    print("Please ensure you have uploaded valid face images in the dataset folder.")
    print("Check that:")
    print("  1. Images are in folders named 'ID_Name' format")
    print("  2. Images contain clear faces")
    print("  3. Images are in JPG/PNG format")
    sys.exit(1)