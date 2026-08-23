"""
Brain Abnormality & Tumor Detection Web Application.
This is a production-ready Streamlit app that loads a fine-tuned ResNet50 model,
allows the user to upload a brain MRI scan (or select from generated sample images),
runs prediction, and displays classification results with confidence scores.
"""

import os
import streamlit as st
import tensorflow as tf
from PIL import Image

# Import utility functions for preprocessing and prediction
from utils import preprocess_mri_image, predict_abnormality

# Set page configuration for a premium look
st.set_page_config(
    page_title="Brain Abnormality Detection (MRI)",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling and aesthetics
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0f111a;
        color: #e0e0e0;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    /* Header and Title */
    .title-text {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .subtitle-text {
        font-size: 1.2rem;
        color: #a0aec0;
        margin-bottom: 25px;
    }
    
    /* Custom Card Containers */
    .metric-card {
        background-color: #1a1e2e;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2d3748;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
        margin-bottom: 15px;
    }
    
    /* Color-coded result cards */
    .result-healthy {
        background: linear-gradient(135deg, rgba(39, 174, 96, 0.15), rgba(46, 204, 113, 0.05));
        border: 2px solid #2ecc71;
        border-radius: 12px;
        padding: 25px;
        text-align: center;
        box-shadow: 0 8px 16px rgba(46, 204, 113, 0.1);
    }
    .result-abnormal {
        background: linear-gradient(135deg, rgba(192, 57, 43, 0.15), rgba(231, 76, 60, 0.05));
        border: 2px solid #e74c3c;
        border-radius: 12px;
        padding: 25px;
        text-align: center;
        box-shadow: 0 8px 16px rgba(231, 76, 60, 0.1);
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .result-desc {
        color: #cbd5e0;
        font-size: 1.05rem;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d0e15;
        border-right: 1px solid #1e293b;
    }
    
    /* Utility classes */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #4facfe, #00f2fe);
    }
</style>
""", unsafe_allow_html=True)

# Cache model loader to avoid reloading on every run
@st.cache_resource
def load_detection_model():
    """
    Loads the trained model from the weights folder.
    """
    model_path = os.path.join("weights", "the_best_model3.keras")
    if not os.path.exists(model_path):
        # Fallback to direct filename check if directory structure is different
        model_path = "the_best_model3.keras"
        
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights file not found. Place your keras model in 'weights/the_best_model3.keras'")
        
    model = tf.keras.models.load_model(model_path)
    return model

# Load model
try:
    model = load_detection_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Error loading model: {e}")
    st.info("Ensure the model weights are placed at `weights/the_best_model3.keras` before starting the app.")

# Sidebar - Project Information and Model Progression Table
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/brain.png", width=120)
    st.title("Project Info")
    
    st.markdown("### Methodology & Progression")
    st.markdown(
        "A 3-phase development approach was taken to achieve maximum classification capability for abnormality detection:"
    )
    
    # Custom styled table for comparisons
    st.markdown("""
    <table style="width:100%; border-collapse: collapse; margin-bottom: 20px; font-size: 0.9rem;">
        <tr style="background-color: #1e293b; text-align: left;">
            <th style="padding: 8px; border-bottom: 1px solid #475569;">Phase</th>
            <th style="padding: 8px; border-bottom: 1px solid #475569;">Accuracy</th>
            <th style="padding: 8px; border-bottom: 1px solid #475569;">ROC-AUC</th>
        </tr>
        <tr>
            <td style="padding: 8px; border-bottom: 1px solid #334155;">1. Baseline CNN</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #f59e0b;">~87%</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #f59e0b;">0.9345</td>
        </tr>
        <tr>
            <td style="padding: 8px; border-bottom: 1px solid #334155;">2. Feature Ext.</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #10b981;">~94%</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #10b981;">0.9912</td>
        </tr>
        <tr style="background-color: rgba(79, 172, 254, 0.1);">
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: bold; color: #60a5fa;">3. Fine-Tuned</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #60a5fa;">~96%</td>
            <td style="padding: 8px; border-bottom: 1px solid #334155; font-weight: 700; color: #60a5fa;">0.9884</td>
        </tr>
    </table>
    """, unsafe_allow_html=True)
    
    st.markdown("### Model Properties")
    st.markdown("- **Base Model**: ResNet50 (pre-trained)")
    st.markdown("- **Fine-Tuned Layers**: Last dense layers + partial unfreezing of base")
    st.markdown("- **Input Image Shape**: `(224, 224, 3)`")
    st.markdown("- **Total parameters**: 42,237,573")
    
    st.divider()
    st.caption("Developed as part of Deep Learning Graduation Project.")

# Main page layout
st.markdown("<div class='title-text'>🧠 Brain Abnormality & Tumor Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>Deep Learning Decision Support Tool powered by Keras and ResNet50</div>", unsafe_allow_html=True)

# Layout division: columns
col1, col2 = st.columns([1.1, 1.0])

selected_image_source = None
sample_selected = None

with col1:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.subheader("📁 Image Selection & Upload")
    
    # Sample selection buttons (extra out-of-the-box convenience)
    st.markdown("##### Test with Synthetic MRI Scans:")
    sub_col1, sub_col2 = st.columns(2)
    
    # Path to sample images
    healthy_sample_path = os.path.join("sample_images", "healthy_sample.jpg")
    tumor_sample_path = os.path.join("sample_images", "tumor_sample.jpg")
    
    with sub_col1:
        if st.button("🟢 Load Healthy MRI Sample", use_container_width=True):
            if os.path.exists(healthy_sample_path):
                sample_selected = healthy_sample_path
                st.toast("Loaded healthy MRI sample!", icon="🟢")
            else:
                st.error("Healthy sample file not found. Run generate_samples.py first.")
                
    with sub_col2:
        if st.button("🔴 Load Abnormal MRI Sample", use_container_width=True):
            if os.path.exists(tumor_sample_path):
                sample_selected = tumor_sample_path
                st.toast("Loaded abnormal MRI sample!", icon="🔴")
            else:
                st.error("Abnormal sample file not found. Run generate_samples.py first.")
                
    st.markdown("<div style='text-align: center; margin: 10px 0; color: #718096;'>- OR -</div>", unsafe_allow_html=True)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a brain MRI scan image (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
        help="Upload the axial slice image of the brain MRI scan."
    )
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Determine the current active image
    if uploaded_file is not None:
        selected_image_source = uploaded_file
        st.session_state.sample_selected = None
    elif sample_selected is not None:
        selected_image_source = sample_selected
        st.session_state.sample_selected = sample_selected
    elif hasattr(st.session_state, 'sample_selected') and st.session_state.sample_selected is not None:
        selected_image_source = st.session_state.sample_selected

    # Display image preview in Column 1
    if selected_image_source is not None:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("##### Image Preview")
        image = Image.open(selected_image_source)
        st.image(image, use_container_width=True, caption="Active MRI Scan Slice")
        st.markdown("</div>", unsafe_allow_html=True)

with col2:
    if selected_image_source is None:
        # User hasn't uploaded or selected anything yet
        st.markdown("""
        <div style='background-color: #1a1e2e; border: 1px dashed #4a5568; border-radius: 12px; padding: 50px; text-align: center; color: #a0aec0; margin-top: 15px;'>
            <img src='https://img.icons8.com/wired/64/a0aec0/brain.png' style='margin-bottom: 15px;' />
            <h4>Awaiting MRI Image Input</h4>
            <p>Upload a brain MRI image file or click one of the sample load buttons on the left to run abnormality analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    elif model_loaded:
        # Run prediction
        with st.spinner("Analyzing image features..."):
            try:
                # Preprocess image
                preprocessed = preprocess_mri_image(selected_image_source)
                
                # Predict abnormality
                results = predict_abnormality(model, preprocessed)
                
                label = results['label']
                confidence = results['confidence']
                class_id = results['class_id']
                raw_prob = results['raw_probability']
                
                st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
                st.subheader("📊 Diagnostic Analysis Results")
                
                # Render results in color-coded card
                if class_id == 1:
                    # Healthy
                    st.markdown(f"""
                    <div class='result-healthy'>
                        <div class='result-title' style='color: #2ecc71;'>🧠 {label}</div>
                        <div class='result-desc'>No suspicious structural abnormality or tumor lesions detected.</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Abnormal
                    st.markdown(f"""
                    <div class='result-abnormal'>
                        <div class='result-title' style='color: #e74c3c;'>⚠️ {label}</div>
                        <div class='result-desc'>Possible tumor lesion or tissue abnormality detected in the scan slice.</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.markdown("<div class='metric-card' style='margin-top: 20px;'>", unsafe_allow_html=True)
                st.markdown("##### Prediction Details")
                
                # Display metric labels with color coding
                conf_color = "#2ecc71" if class_id == 1 else "#e74c3c"
                st.markdown(f"""
                <div style='display: flex; justify-content: space-between; margin-bottom: 8px;'>
                    <span style='color: #a0aec0;'>Confidence Level:</span>
                    <span style='font-weight: 700; color: {conf_color}; font-size: 1.15rem;'>{confidence:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress bar displaying confidence
                st.progress(confidence / 100.0)
                
                # Technical values (for presentation review)
                st.divider()
                st.markdown("##### Technical Details (Graduation Review)")
                st.markdown(f"- **Raw Sigmoid Value ($p$)**: `{raw_prob:.6f}`")
                st.markdown(f"- **Predicted Class Index**: `{class_id}`")
                st.markdown("- **Model Input Format**: RGB color matrix resized to `224x224x3`")
                st.markdown("- **Image Preprocessing**: Subtraction of ImageNet RGB channel means")
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Clinician note
                st.info(
                    "ℹ️ **Clinical Reference Disclaimer**: This output is generated by an artificial neural network trained for academic research. "
                    "It is designed for educational demonstrations and decision-support verification, not as an official medical diagnostic report. "
                    "Scan readings must be verified by a board-certified radiologist."
                )
                
            except Exception as e:
                st.error(f"An error occurred during prediction processing: {e}")
                st.exception(e)
    else:
        st.warning("Prediction unavailable: Model weights failed to load. Please fix the error displayed at the top.")
