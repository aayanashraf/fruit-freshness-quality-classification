"""Good / Bad / Mixed quality model for apple, banana, orange (FruitNet). Run on Colab GPU."""
import glob, json, os
import numpy as np
import kagglehub
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

tf.keras.utils.set_random_seed(42)
root = kagglehub.dataset_download("shashwatwork/fruitnet-indian-fruits-dataset-with-quality")
CLASSES = ["Bad", "Good", "Mixed"]
paths, labels = [], []
for f in glob.glob(f"{root}/**/*.*", recursive=True):
    if not f.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    rel = os.path.relpath(f, root).lower()
    if not any(x in os.path.dirname(rel).split(os.sep)[-1] for x in ("apple", "banana", "orange")):
        continue
    for i, key in enumerate(("bad quality", "good quality", "mixed qualit")):
        if key in rel:
            paths.append(f)
            labels.append(i)
print("Images per class:", dict(zip(CLASSES, np.bincount(labels, minlength=3))))
assert min(np.bincount(labels, minlength=3)) > 0, "A class is empty: check folder names"

x_tr, x_rest, y_tr, y_rest = train_test_split(paths, labels, test_size=0.3, stratify=labels, random_state=42)
x_va, x_te, y_va, y_te = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

def read(path, y):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (224, 224)), y

def data(x, y, train=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(len(x))
    return ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = data(x_tr, y_tr, True), data(x_va, y_va), data(x_te, y_te)
base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False
inp = layers.Input((224, 224, 3))
x = layers.RandomFlip("horizontal")(inp)
x = layers.RandomRotation(0.1)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
model = tf.keras.Model(inp, layers.Dense(3, activation="softmax")(x))
weights = dict(enumerate(compute_class_weight("balanced", classes=np.arange(3), y=y_tr)))

def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=weights, callbacks=[stop])

fit(1e-3, 6)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
fit(1e-5, 5)
model.save("quality_model.keras")
json.dump(CLASSES, open("quality_classes.json", "w"))
pred = model.predict(test_ds).argmax(axis=1)
print(classification_report(y_te, pred, target_names=CLASSES, digits=4))
