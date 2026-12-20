from pathlib import Path
import time
import numpy as np
import streamlit as st
import torch
import matplotlib
from PIL import Image, ImageOps
from common import load_model, predict

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "efficientnet.pt"
st.set_page_config(page_title="Plant Health Monitor", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem}
.hero {background: linear-gradient(115deg,#123e31,#28684b); color: white;
       padding: 1.7rem 2rem; border-radius: 18px; margin-bottom: 1.4rem}
.hero h1 {color:white; font-size:clamp(2rem,5vw,3.2rem); margin:0}
.hero p {color:#e3f3e8; margin:.4rem 0 0; font-size:1.05rem}
.eyebrow {font-size:.78rem; letter-spacing:.12em; font-weight:700; color:#c6e8d1}
div[data-testid="stMetric"] {border:1px solid #91b6a0; border-radius:12px; padding: .8rem 1rem}
</style>
<div class="hero"><div class="eyebrow">PLANT HEALTH MONITOR</div>
<h1>Leaf health scanner</h1>
<p>Upload a leaf photograph to explore possible conditions and review the model's visual explanation.</p></div>
""", unsafe_allow_html=True)

def recommendation(label):
    label = label.lower()
    if "healthy" in label:
        return "Continue routine monitoring and check new growth for changes."
    if "virus" in label:
        return "Keep suspect plants separate where practical and ask a local agricultural specialist to confirm the diagnosis."
    if "mite" in label:
        return "Inspect the undersides of leaves for mites and consult local integrated pest management guidance."
    return "Check nearby leaves for similar symptoms and consult local agricultural guidance for confirmation and treatment."

@st.cache_resource
def get_model(path, modified, device):
    return load_model(path, device)

device = "cuda" if torch.cuda.is_available() else "cpu"
with st.sidebar:
    st.header("About the scanner")
    st.write("The model recognizes 15 PlantVillage categories across pepper, potato and tomato.")
    st.write("For best results, photograph one leaf in clear light with symptoms in focus.")
    st.divider()
    st.caption("Predictions are screening estimates. Confirm uncertain results with a local agricultural specialist.")

if not MODEL.is_file():
    st.error("The model checkpoint is missing. Follow the training instructions in README.md.")
    st.stop()

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("1  Upload a leaf")
    upload = st.file_uploader("Choose a JPG or PNG photograph", type=["jpg", "jpeg", "png"])
    use_example = st.checkbox("Try a sample leaf", value=False, disabled=upload is not None)
    show_cam = st.checkbox("Include visual explanation", value=True)
    image = None
    try:
        if upload is not None:
            image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        elif use_example:
            image = Image.open(ROOT / "models" / "sample.jpg").convert("RGB")
        if image is not None:
            st.image(image, caption="Selected leaf", width="stretch")
    except Exception:
        st.error("This image could not be opened. Please select another photograph.")
    analyze = st.button("Analyze leaf", type="primary", disabled=image is None, width="stretch")

with right:
    st.subheader("2  Review findings")
    if analyze and image is not None:
        try:
            with st.spinner("Analyzing the leaf…"):
                model, classes = get_model(str(MODEL), MODEL.stat().st_mtime, device)
                start = time.perf_counter()
                scores, heat = predict(model, image, device, cam=show_cam)
                elapsed = time.perf_counter() - start
            index = int(scores.argmax())
            label = classes[index].replace("___", " · ").replace("_", " ")
            st.metric("Most likely condition", label, f"{float(scores[index]):.1%} model score")
            if float(scores[index]) < 0.7:
                st.warning("The model is uncertain. Try a clearer photo or seek expert assessment.")
            st.caption(f"Analysis completed in {elapsed:.2f} seconds. Scores are not calibrated probabilities.")
            st.markdown("**Suggested next step**")
            st.write(recommendation(label))
            st.markdown("**Other model scores**")
            top = torch.topk(scores, min(3, len(classes)))
            for score, idx in zip(top.values, top.indices):
                name = classes[int(idx)].replace("___", " · ").replace("_", " ")
                st.write(f"{name} — {float(score):.1%}")
                st.progress(float(score))
            if heat is not None:
                base = np.asarray(image.resize((224, 224))).astype(float) / 255
                color = matplotlib.colormaps["jet"](heat)[:, :, :3]
                st.image(np.clip(0.6 * base + 0.4 * color, 0, 1),
                         caption="Grad-CAM overlay · warmer areas influenced the prediction", width="stretch")
            st.download_button("Download findings", f"Condition: {label}\nModel score: {float(scores[index]):.1%}\nNext step: {recommendation(label)}\n",
                               file_name="leaf-findings.txt")
        except Exception as exc:
            st.error(f"Analysis could not finish. Please try again. ({type(exc).__name__})")
    else:
        st.info("Select a photograph and choose Analyze leaf to see the predicted condition, model scores and suggested next steps.")

