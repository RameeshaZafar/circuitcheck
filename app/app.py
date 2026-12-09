# app/app.py
# CircuitCheck Streamlit QA Prototype — clean industrial UI, side-by-side inspection card,
# frozen model caching (@st.cache_resource), and strict bad-file + refusal guards.

from pathlib import Path
import sys
import time
from PIL import Image, UnidentifiedImageError
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from src.predict import load_artifacts, predict

MIN_DIM = 32
MAX_DIM = 4096
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB

DEFECT_GUIDANCE = {
    "missing_hole": "A drilled mounting or via hole is missing on the board. Flag for rework.",
    "mouse_bite": "Small ragged notches appear along the copper trace edge. Inspect trace integrity.",
    "open_circuit": "A copper trace is broken or disconnected, interrupting electrical continuity.",
    "short": "Unintended copper bridge connects two adjacent traces or pads.",
    "spur": "Extra unwanted copper spike protrudes from a trace edge.",
    "spurious_copper": "Isolated stray copper deposit remains on the board substrate.",
}

st.set_page_config(
    page_title="CircuitCheck QA",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1040px; padding-top: 2.2rem; padding-bottom: 2.5rem; }
    h1 { font-size: 2.25rem !important; font-weight: 700 !important; letter-spacing: -0.02em; margin-bottom: 0.25rem !important; }
    .subtitle { font-size: 1.05rem; color: #475569; margin-bottom: 1.25rem; }
    .verdict-box {
        padding: 1.35rem 1.5rem;
        border-radius: 10px;
        border-left: 5px solid;
        margin-bottom: 1rem;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    .verdict-pass { background-color: #ECFDF5; border-color: #059669; color: #064E3B; }
    .verdict-fault { background-color: #FEF2F2; border-color: #DC2626; color: #7F1D1D; }
    .verdict-refuse { background-color: #FFFBEB; border-color: #D97706; color: #78350F; }
    .verdict-title { font-size: 1.45rem; font-weight: 700; margin-bottom: 0.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def init_pipeline():
    """Load frozen model, PCA detector, and config.json once at startup (never retrains)."""
    return load_artifacts(REPO_ROOT / "models")


init_pipeline()

st.title("CircuitCheck — PCB Defect Inspection")
st.markdown(
    '<div class="subtitle">Close-up optical screening with out-of-distribution and confidence refusal checks.</div>',
    unsafe_allow_html=True,
)
st.info("This tool supports human QA and does not replace it.")

with st.expander("How to Use This Tool", expanded=False):
    st.markdown(
        """
        1. **Upload a close-up PCB crop** (`JPG` or `PNG`, at least `32x32 px`, ideally centered around `128x128 px` on a specific region rather than a full board).
        2. **Pass:** No defect detected above the confidence threshold; board can proceed.
        3. **Fault Detected:** Shows the predicted defect class (`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`) and confidence score.
        4. **Manual QA Bench Refusal:** Displayed when an image is unfamiliar/non-PCB or when prediction confidence is too low for a reliable call.
        """
    )

st.markdown("### 1. Upload Close-Up PCB Crop")
uploaded = st.file_uploader(
    "Select a JPG or PNG close-up PCB image (32x32 to 4096x4096 px, max 10 MB)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    t_start = time.perf_counter()

    if uploaded.size == 0 or uploaded.size > MAX_FILE_BYTES:
        st.error("Invalid file size: please upload a non-empty JPG or PNG image under 10 MB.")
    else:
        try:
            img = Image.open(uploaded)
            img.verify()
            uploaded.seek(0)
            img = Image.open(uploaded).convert("RGB")
            w, h = img.size

            if w < MIN_DIM or h < MIN_DIM or w > MAX_DIM or h > MAX_DIM:
                st.error(
                    f"Unsupported image dimensions ({w}x{h} px). Please upload a close-up crop between {MIN_DIM}x{MIN_DIM} and {MAX_DIM}x{MAX_DIM} px."
                )
            else:
                st.markdown("### 2. Inspection Result")
                col_img, col_res = st.columns([1, 1.35], gap="large")

                with col_img:
                    st.image(img, caption=f"Uploaded crop ({w}x{h} px)", use_container_width=True)

                with col_res:
                    with st.spinner("Running inspection..."):
                        label_or_refuse, confidence, reason = predict(img)
                    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                    if label_or_refuse == "REFUSE":
                        st.markdown(
                            f"""
                            <div class="verdict-box verdict-refuse">
                                <div class="verdict-title">Uncertain inspection, send to manual QA bench.</div>
                                <div><strong>Reason:</strong> {reason}</div>
                                <div><strong>Top class confidence:</strong> {confidence:.2%}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write("**Recommended action:** Route this image or board to a human QA technician for manual inspection.")
                    elif label_or_refuse.lower() == "pass":
                        st.markdown(
                            f"""
                            <div class="verdict-box verdict-pass">
                                <div class="verdict-title">Result: Pass</div>
                                <div><strong>Confidence:</strong> {confidence:.2%}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write("**Recommended action:** No defect identified in this crop.")
                    else:
                        pretty_name = label_or_refuse.replace("_", " ").title()
                        guide_text = DEFECT_GUIDANCE.get(label_or_refuse, "Defect detected; inspect board.")
                        st.markdown(
                            f"""
                            <div class="verdict-box verdict-fault">
                                <div class="verdict-title">Fault Detected: {pretty_name} (<code>{label_or_refuse}</code>)</div>
                                <div><strong>Confidence:</strong> {confidence:.2%}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write(f"**What this means:** {guide_text}")

                    m1, m2 = st.columns(2)
                    m1.metric("Confidence", f"{confidence:.2%}")
                    m2.metric("Response Time", f"{elapsed_ms:.1f} ms")

        except (UnidentifiedImageError, OSError, ValueError):
            st.error("Could not read image file. The file may be corrupted or not a valid JPG/PNG image.")