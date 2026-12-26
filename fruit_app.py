import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Fruit Freshness and Quality Classification System", page_icon="🥭", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;600;800&display=swap');
html, body, .stApp, h1, h2, h3, p, button, label {font-family:'Bricolage Grotesque', sans-serif;}
.stApp {background:#2b1b3d; color:#fff;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:720px; padding-top:3.5rem;}
h1.title {color:#fff; font-size:clamp(1.8rem, 5vw, 3.2rem); font-weight:800; line-height:1.05; margin:0 0 10px; padding:0;}
.sub {color:#d9cdea; font-size:1.05rem; margin-bottom:26px;}
.st-key-input, .st-key-output {background:#fff; color:#2b1b3d; border-radius:24px; padding:22px;}
.st-key-input p, .st-key-input label, .st-key-output p {color:#2b1b3d;}
.st-key-input button, .st-key-output button {border-radius:999px; font-weight:600;}
[data-testid="stFileUploaderDropzone"] {background:#fff6df; border:2px dashed #ffb000; border-radius:18px;}
.stamp {width:190px; height:190px; margin:6px auto 16px; border-radius:50%; border:8px double; display:flex; flex-direction:column; align-items:center; justify-content:center; transform:rotate(-6deg);}
.stamp b {font-size:2.2rem; font-weight:800;}
.stamp span {font-size:1rem; font-weight:600;}
.row {display:flex; justify-content:space-between; border-bottom:1px solid #e8e1f0; padding:10px 2px; color:#2b1b3d;}
.empty {text-align:center; font-size:4rem; padding:30px 0 0;}
.center {text-align:center;}
@media (max-width:640px) {.block-container {padding:3.5rem 0.8rem 2rem;} .st-key-input, .st-key-output {padding:14px;}}
.st-key-input,.st-key-output {border-top:8px solid #ffb000; box-shadow:0 18px 45px rgba(0,0,0,.35); } .st-key-input::before,.st-key-output::before {font-size:1.3rem; font-weight:800; color:#2b1b3d;} .st-key-input::before {content:'1. Add a photo';} .st-key-output::before {content:'2. Result';} .row {background:#f5f1fa; border:0; border-radius:12px; padding:12px 16px; margin-bottom:8px;} @media (max-width:640px) {.st-key-input,.st-key-output {min-height:0;}}
.block-container {max-width:760px !important; padding:3.5rem 1.5rem 2rem !important;}
h1.title {font-size:clamp(1.4rem, 4.5vw, 2.4rem) !important; line-height:1.15; text-align:center;}
.sub {font-size:clamp(0.9rem, 2.5vw, 1.05rem); text-align:center;}
.st-key-input, .st-key-output {padding:clamp(14px, 3vw, 24px) !important; min-height:0 !important;}
.stamp {width:clamp(140px, 40vw, 190px); height:clamp(140px, 40vw, 190px);}
.stamp b {font-size:clamp(1.5rem, 6vw, 2.2rem);}
.empty {font-size:clamp(2.5rem, 10vw, 4rem); padding-top:10px;}
@media (max-width:640px) {.block-container {padding:3.5rem 0.7rem 1.5rem !important;}}
</style>
<h1 class="title">Fruit Freshness and Quality Classification System</h1>
<div class="sub">Apple, banana or orange: add a photo and get the verdict.</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return tf.keras.models.load_model("model.keras"), json.load(open("classes.json"))

def predict(model, img):
    base = model.get_layer("mobilenetv2_1.00_224")
    x = tf.constant(np.array(img, dtype="float32")[None] / 127.5 - 1)
    with tf.GradientTape() as tape:
        feats = base(x, training=False)
        tape.watch(feats)
        probs = model.get_layer("out")(model.get_layer("pool")(feats))
        score = tf.reduce_max(probs[0])
    weights = tf.reduce_mean(tape.gradient(score, feats), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(feats * weights[:, None, None, :], axis=-1))[0].numpy()
    return probs[0].numpy(), cam / (cam.max() + 1e-8)

left, right = (st.container(), st.container())
file = None

with left, st.container(key="input"):
    mode = st.segmented_control("Choose source", ["📁 Upload", "📷 Camera"], default="📁 Upload")
    if mode == "📷 Camera":
        on = st.session_state.get("camera_on", False)
        if st.button("Turn camera off" if on else "Turn camera on", width='stretch'):
            st.session_state.camera_on = not on
            st.rerun()
        if on:
            file = st.camera_input("Hold one fruit in front of the camera")
    else:
        st.session_state.camera_on = False
        file = st.file_uploader("Drop a fruit photo here", type=["jpg", "jpeg", "png"])
    if file:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB").resize((224, 224))

with right, st.container(key="output"):
    if not file:
        st.markdown('<div class="empty">🍎🍌🍊</div><p class="center">Your result will appear here.</p>', unsafe_allow_html=True)
    else:
        model, classes = load()
        with st.spinner("Checking..."):
            probs, cam = predict(model, img)
        best = int(probs.argmax())
        label, conf = classes[best], float(probs[best])

        if label == "notfruit":
            word, note, color, rows = "NO FRUIT", "Try another photo", "#6b5b7b", []
        elif conf < 0.70:
            word, note, color, rows = "UNSURE", "Use a plain background", "#b77900", []
        else:
            fresh = label.startswith("fresh")
            fruit = label.replace("fresh", "").replace("rotten", "").rstrip("s").title()
            word = "FRESH" if fresh else "ROTTEN"
            note = "Accepted" if fresh else "Rejected"
            color = "#168a4a" if fresh else "#c62f3b"
            rows = [("Fruit", fruit), ("Decision", note), ("Confidence", f"{conf:.1%}")]

        st.markdown(f'<div class="stamp" style="color:{color}"><b>{word}</b><span>{note}</span></div>', unsafe_allow_html=True)
        for name, value in rows:
            st.markdown(f'<div class="row"><span>{name}</span><b>{value}</b></div>', unsafe_allow_html=True)

        heat = np.array(Image.fromarray(np.uint8(cam * 255)).resize((224, 224)), dtype="float32") / 255
        overlay = np.array(img, dtype="float32")
        overlay = overlay * (1 - 0.5 * heat[..., None]) + np.array([255, 230, 0]) * 0.5 * heat[..., None]
        photo, focus = st.tabs(["Your photo", "What the model saw"])
        photo.image(img, width='stretch')
        focus.image(overlay.astype("uint8"), width='stretch')
if file:
    st.subheader("Prediction chart")
    order = np.argsort(probs)[::-1][:3]
    html = ""
    for rank, i in enumerate(order):
        key = classes[i]
        name = "Not a fruit" if key == "notfruit" else key.replace("fresh", "Fresh ").replace("rotten", "Rotten ").rstrip("s").title()
        pct = float(probs[i]) * 100
        color = "#b9b2c6"
        if rank == 0:
            color = "#168a4a" if key.startswith("fresh") else "#c62f3b" if key.startswith("rotten") else "#6b5b7b"
        html += f'<div style="display:grid;grid-template-columns:120px 1fr 60px;gap:12px;align-items:center;padding:12px 0;border-bottom:{0 if rank == len(order) - 1 else 1}px solid #eee9f5"><span style="font-weight:600">{name}</span><div style="background:#f1eef6;border-radius:6px;height:10px"><div style="width:{pct:.1f}%;background:{color};height:10px;border-radius:6px"></div></div><span style="text-align:right;font-weight:800">{pct:.1f}%</span></div>'
    st.markdown(f'<div style="background:#fff;color:#2b1b3d;border-radius:18px;padding:8px 20px;margin-bottom:28px">{html}</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.image(img, caption="Your photo", width='stretch')
    b.image(overlay.astype("uint8"), caption="Areas the model focused on", width='stretch')

@st.cache_resource
def load_quality():
    return tf.keras.models.load_model("quality_model.keras"), json.load(open("quality_classes.json"))

if file and label != "notfruit" and conf >= 0.70:
    qmodel, qclasses = load_quality()
    q = qmodel.predict(np.array(img, dtype="float32")[None], verbose=0)[0]
    st.subheader(f"Quality grade: {qclasses[int(q.argmax())]} ({float(q.max()):.0%})")
