import cv2
import os
import numpy as np

dataset_path = "dataset"
trainer_path = "trainer"
os.makedirs(trainer_path, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}
current_label = 0

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_map[current_label] = person_name

    for image_name in os.listdir(person_folder):
        image_path = os.path.join(person_folder, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(current_label)

    current_label += 1

recognizer.train(faces, np.array(labels))
recognizer.save(os.path.join(trainer_path, "trainer.yml"))

with open(os.path.join(trainer_path, "labels.txt"), "w", encoding="utf-8") as f:
    for label, name in label_map.items():
        f.write(f"{label},{name}\n")

print("Training complete.")