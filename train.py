"""Fruit freshness classifier: MobileNetV2 transfer learning. Run on Google Colab (GPU)."""
import glob, json, os
import numpy as np
import kagglehub
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

SIZE, BATCH, SEED = (224, 224), 32, 42
tf.keras.utils.set_random_seed(SEED)

# 1. Data
root = kagglehub.dataset_download("sriramr/fruits-fresh-and-rotten-for-classification")
train_dir = next(p for p in glob.glob(f"{root}/**/train", recursive=True)
                 if os.path.isdir(f"{p}/freshapples"))
test_dir = os.path.join(os.path.dirname(train_dir), "test")
import random, shutil
for part in ("train", "test"):
    shutil.copytree(f"{os.path.dirname(train_dir)}/{part}", f"data/{part}", dirs_exist_ok=True)
train_dir, test_dir = "data/train", "data/test"
other = kagglehub.dataset_download("prasunroy/natural-images")
unique = {(os.path.basename(os.path.dirname(f)), os.path.basename(f)): f
          for f in glob.glob(f"{other}/**/*.jpg", recursive=True)}
files = [f for k, f in sorted(unique.items()) if k[0] != "fruit"]
random.Random(SEED).shuffle(files)
for folder, chosen in ((train_dir, files[:1600]), (test_dir, files[1600:2000])):
    os.makedirs(f"{folder}/notfruit", exist_ok=True)
    for i, f in enumerate(chosen):
        shutil.copy(f, f"{folder}/notfruit/{i}.jpg")


load = tf.keras.utils.image_dataset_from_directory
opts = dict(image_size=SIZE, batch_size=BATCH, label_mode="int")
train_ds, val_ds = load(train_dir, validation_split=0.2, subset="both", seed=SEED, **opts)
test_ds = load(test_dir, shuffle=False, **opts)
classes = train_ds.class_names
json.dump(classes, open("classes.json", "w"))

# 2. Model
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15),
], name="augment")

base = tf.keras.applications.MobileNetV2(input_shape=SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input(SIZE + (3,))
x = augment(inputs)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D(name="pool")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(classes), activation="softmax", name="out")(x)
model = tf.keras.Model(inputs, outputs)

def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[stop]).history

# 3. Train the head, then fine-tune the last 30 layers
h1 = fit(1e-3, 8)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
h2 = fit(1e-5, 6)
model.save("model.keras")

# 4. Evaluation (use these in your report)
for key in ("accuracy", "loss"):
    plt.figure()
    plt.plot(h1[key] + h2[key], label="train")
    plt.plot(h1["val_" + key] + h2["val_" + key], label="validation")
    plt.title(key); plt.xlabel("epoch"); plt.legend(); plt.savefig(f"{key}.png")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = model.predict(test_ds).argmax(axis=1)
print(classification_report(y_true, y_pred, target_names=classes, digits=4))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, xticks_rotation=45)
plt.tight_layout(); plt.savefig("confusion_matrix.png")
print("TensorFlow version:", tf.__version__)
