import streamlit as st
import numpy as np
import cv2
import pickle
import os
import csv
import time
from datetime import datetime
from deepface import DeepFace
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from sklearn.preprocessing import normalize
matplotlib.use('Agg')

# ══════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════
DATASET_DIR       = "/content/drive/MyDrive/Dataset3"
MODELS_DIR        = os.path.join(DATASET_DIR, "models")
EMBEDDINGS_DIR    = os.path.join(DATASET_DIR, "embeddings")
EVAL_DIR          = os.path.join(DATASET_DIR, "evaluation_report")
ATTENDANCE_CSV    = os.path.join(DATASET_DIR, "attendance.csv")
CASCADE_PATH      = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
MODEL_NAME        = "Facenet"
FACE_SIZE         = (128, 128)
UNKNOWN_THRESHOLD = 0.6

st.set_page_config(
    page_title = "Face Recognition Attendance System",
    page_icon  = "Face ID",
    layout     = "wide"
)

# ══════════════════════════════════════════════════
#  LOAD MODELS (cached)
# ══════════════════════════════════════════════════
@st.cache_resource
def load_models():
    with open(os.path.join(MODELS_DIR, "svm.pkl"),           "rb") as f:
        svm = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f:
        le  = pickle.load(f)
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    return svm, le, cascade

svm_model, label_encoder, face_cascade = load_models()

# ══════════════════════════════════════════════════
#  PREPROCESSING FUNCTIONS (same as training)
# ══════════════════════════════════════════════════
def apply_bilateral(img_bgr):
    """Bilateral filter — smooths noise while keeping edges."""
    return cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)

def apply_clahe(img_bgr):
    """CLAHE on the Y channel of YUV — improves contrast."""
    yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

def preprocess_face(face_bgr):
    """Apply bilateral + CLAHE exactly like training."""
    face = apply_bilateral(face_bgr)
    face = apply_clahe(face)
    return face

# ══════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════
def detect_faces_haar(img_bgr):
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return []
    return faces

def get_embedding(face_bgr):
    """
    Extract DeepFace embedding then L2-normalize it —
    must match exactly what was done during training.
    """
    try:
        # ✅ FIX 1: preprocess before extracting embedding
        face_preprocessed = preprocess_face(face_bgr)

        result = DeepFace.represent(
            img_path          = face_preprocessed,
            model_name        = MODEL_NAME,
            enforce_detection = False
        )
        emb = np.array(result[0]["embedding"])

        # ✅ FIX 2: L2-normalize — same as training (normalize(X, norm="l2"))
        emb = normalize([emb], norm="l2")[0]

        return emb
    except:
        return None

def predict_face(embedding):
    scores    = svm_model.decision_function([embedding])[0]
    pred_id   = svm_model.predict([embedding])[0]
    name      = label_encoder.inverse_transform([pred_id])[0]
    max_score = np.max(scores)
    min_score = np.min(scores)
    conf      = (max_score - min_score) / (max_score - min_score + 1e-9)
    if conf < UNKNOWN_THRESHOLD:
        return "Unknown", conf
    return name, conf

def mark_attendance(name):
    today    = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    existing = set()
    if os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "r") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 2 and row[1] == today:
                    existing.add(row[0])
    if name not in existing and name != "Unknown":
        write_header = not os.path.exists(ATTENDANCE_CSV) or \
                       os.path.getsize(ATTENDANCE_CSV) == 0
        with open(ATTENDANCE_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["Name", "Date", "Time"])
            writer.writerow([name, today, now_time])
        return True
    return False

def load_attendance():
    if not os.path.exists(ATTENDANCE_CSV):
        return []
    with open(ATTENDANCE_CSV, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        return [row for row in reader if row]

# ══════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════
st.sidebar.image("https://img.icons8.com/fluency/96/face-id.png", width=80)
st.sidebar.title("Face Attendance")
page = st.sidebar.radio("Navigate", [
    "Live Recognition",
    "Evaluation Dashboard",
    "Attendance Log",
    "Pipeline Viewer"
])
st.sidebar.markdown("---")
st.sidebar.caption("Automated Face Recognition\nAttendance System — CV Project")

# ══════════════════════════════════════════════════
#  PAGE 1 — LIVE RECOGNITION
# ══════════════════════════════════════════════════
if page == "Live Recognition":
    st.title("Live Face Recognition")
    st.markdown("Upload a photo or use your webcam to recognize a face and mark attendance.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input")
        source  = st.radio("Image source", ["Upload Image", "Take Photo"], horizontal=True)
        img_pil = None
        if source == "Upload Image":
            uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
            if uploaded:
                img_pil = Image.open(uploaded).convert("RGB")
        else:
            captured = st.camera_input("Take a photo")
            if captured:
                img_pil = Image.open(captured).convert("RGB")

    with col2:
        st.subheader("Result")
        if img_pil is not None:
            img_np  = np.array(img_pil)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            with st.spinner("Detecting and recognizing faces..."):
                t_start   = time.perf_counter()
                faces     = detect_faces_haar(img_bgr)
                annotated = img_bgr.copy()
                results   = []

                for (x, y, w, h) in faces:
                    face_crop    = img_bgr[y:y+h, x:x+w]
                    face_resized = cv2.resize(face_crop, FACE_SIZE)
                    # ✅ get_embedding now handles preprocessing + normalization internally
                    embedding    = get_embedding(face_resized)
                    if embedding is None:
                        continue
                    name, conf = predict_face(embedding)
                    newly      = mark_attendance(name)
                    results.append((name, conf, newly))

                    color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)
                    cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(
                        annotated, f"{name} ({conf*100:.0f}%)",
                        (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                    )
                t_end = time.perf_counter()

            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                     use_container_width=True)

            if results:
                st.markdown("---")
                for name, conf, newly in results:
                    if name != "Unknown":
                        status = "Marked" if newly else "Already recorded"
                        st.success(f"{name} — Confidence: {conf*100:.1f}%  |  {status}")
                    else:
                        st.warning(f"Unknown — Confidence too low ({conf*100:.1f}%)")
                st.caption(
                    f"Total time: {(t_end-t_start)*1000:.0f} ms  |  "
                    f"Faces detected: {len(faces)}"
                )
            else:
                st.info("No faces detected. Try another image.")
        else:
            st.info("Upload or capture an image to start.")

# ══════════════════════════════════════════════════
#  PAGE 2 — EVALUATION DASHBOARD
# ══════════════════════════════════════════════════
elif page == "Evaluation Dashboard":
    st.title("Evaluation Dashboard — Member 8")

    try:
        from sklearn.metrics import (accuracy_score, precision_score,
                                     recall_score, f1_score)
        X_test = np.load(os.path.join(EMBEDDINGS_DIR, "test_embeddings.npy"))
        y_test = np.load(os.path.join(EMBEDDINGS_DIR, "test_labels.npy"),
                         allow_pickle=True)
        y_enc  = label_encoder.transform(y_test)
        y_pred = svm_model.predict(X_test)

        acc  = accuracy_score(y_enc, y_pred)
        prec = precision_score(y_enc, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_enc, y_pred,    average="weighted", zero_division=0)
        f1   = f1_score(y_enc, y_pred,        average="weighted", zero_division=0)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy",  f"{acc*100:.2f}%")
        m2.metric("Precision", f"{prec*100:.2f}%")
        m3.metric("Recall",    f"{rec*100:.2f}%")
        m4.metric("F1-Score",  f"{f1*100:.2f}%")
        st.markdown("---")
    except Exception as e:
        st.warning(f"Could not compute live metrics: {e}")

    plots = {
        "Confusion Matrix"           : "confusion_matrix_member8.png",
        "Per-Identity Recall"        : "per_identity_recall.png",
        "Embedding Similarity"       : "embedding_similarity_dist.png",
        "PCA Embeddings"             : "pca_embeddings.png",
        "t-SNE Embeddings"           : "tsne_embeddings.png",
        "Prediction Latency"         : "prediction_latency.png",
        "Pipeline Latency Breakdown" : "pipeline_latency_breakdown.png",
        "Full Dashboard"             : "member8_evaluation_dashboard.png",
    }

    cols = st.columns(2)
    for i, (title, fname) in enumerate(plots.items()):
        path = os.path.join(EVAL_DIR, fname)
        with cols[i % 2]:
            st.subheader(title)
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.info(f"Run Member 8 notebook cells to generate: {fname}")

# ══════════════════════════════════════════════════
#  PAGE 3 — ATTENDANCE LOG
# ══════════════════════════════════════════════════
elif page == "Attendance Log":
    st.title("Attendance Log")

    records = load_attendance()
    today   = datetime.now().strftime("%Y-%m-%d")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records",   len(records))
    c2.metric("Present Today",   sum(1 for r in records
                                     if len(r) >= 2 and r[1] == today))
    c3.metric("Unique Students", len(set(r[0] for r in records if r)))

    st.markdown("---")

    if records:
        import pandas as pd
        df = pd.DataFrame(records, columns=["Name", "Date", "Time"])
        df = df.sort_values(["Date", "Time"], ascending=False).reset_index(drop=True)

        filter_date = st.date_input("Filter by date (optional)", value=None)
        if filter_date:
            df = df[df["Date"] == str(filter_date)]

        st.dataframe(df, use_container_width=True, height=400)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv_data,
                           file_name="attendance.csv", mime="text/csv")

        st.markdown("---")
        st.subheader("Attendance per Day")
        daily = df.groupby("Date")["Name"].count().reset_index()
        daily.columns = ["Date", "Count"]
        st.bar_chart(daily.set_index("Date"))
    else:
        st.info("No attendance records yet. Go to Live Recognition to start.")

# ══════════════════════════════════════════════════
#  PAGE 4 — PIPELINE VIEWER
# ══════════════════════════════════════════════════
elif page == "Pipeline Viewer":
    st.title("Full Recognition Pipeline")
    st.markdown("Upload an image to see each processing step from input to final recognition.")

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        img_pil = Image.open(uploaded).convert("RGB")
        img_np  = np.array(img_pil)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        st.markdown("---")

        # ── STEP 1: Original Image ──────────────────
        st.subheader("Step 1 — Original Image")
        st.image(img_pil, width=300)
        st.caption(f"Size: {img_pil.width} x {img_pil.height} px")

        # ── STEP 2: Preprocessing ───────────────────
        st.subheader("Step 2 — Image Preprocessing")
        # ✅ Using BGR bilateral + CLAHE (same as training pipeline)
        bilateral_bgr = apply_bilateral(img_bgr)
        clahe_bgr     = apply_clahe(bilateral_bgr)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(img_pil, caption="Original", width=180)
        with c2:
            st.image(cv2.cvtColor(bilateral_bgr, cv2.COLOR_BGR2RGB),
                     caption="Bilateral Filter", width=180)
        with c3:
            st.image(cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB),
                     caption="CLAHE", width=180)
        st.success("Bilateral filter applied -> CLAHE applied")

        # ── STEP 3: Face Detection ──────────────────
        st.subheader("Step 3 — Face Detection (Haar Cascade)")
        t0     = time.perf_counter()
        faces  = detect_faces_haar(img_bgr)
        det_ms = (time.perf_counter() - t0) * 1000

        annotated = img_bgr.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 200, 0), 2)

        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=300)
        if len(faces) > 0:
            st.success(f"{len(faces)} face(s) detected  |  {det_ms:.1f} ms")
        else:
            st.error("No faces detected — try another image.")
            st.stop()

        # ── STEP 4: Face Crop ───────────────────────
        st.subheader("Step 4 — Face Crop and Resize (128x128)")
        crops    = []
        col_list = st.columns(min(len(faces), 4))
        for i, (x, y, w, h) in enumerate(faces):
            crop    = img_bgr[y:y+h, x:x+w]
            resized = cv2.resize(crop, FACE_SIZE)
            crops.append(resized)
            with col_list[i % 4]:
                st.image(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
                         caption=f"Face {i+1} — 128x128", width=128)
        st.success(f"{len(crops)} face(s) cropped and resized")

        # ── STEP 5: Embedding Extraction ────────────
        st.subheader("Step 5 — Feature Extraction (DeepFace Embeddings)")
        embeddings = []
        for i, crop in enumerate(crops):
            with st.spinner(f"Extracting embedding for face {i+1}..."):
                t0     = time.perf_counter()
                # ✅ get_embedding handles preprocess + normalize internally
                emb    = get_embedding(crop)
                emb_ms = (time.perf_counter() - t0) * 1000

            if emb is not None:
                embeddings.append(emb)
                st.success(f"Face {i+1} — embedding extracted (preprocessed + L2-normalized)  |  "
                           f"dim={len(emb)}  |  {emb_ms:.1f} ms")

                fig, ax = plt.subplots(figsize=(10, 1))
                ax.imshow([emb], aspect="auto", cmap="RdYlGn")
                ax.set_yticks([])
                ax.set_xlabel("Embedding dimensions", fontsize=8)
                ax.set_title(f"Face {i+1} — {len(emb)}-dim embedding vector (L2-normalized)",
                             fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.error(f"Face {i+1} — embedding failed")

        if not embeddings:
            st.stop()

        # ── STEP 6: SVM Classification ──────────────
        st.subheader("Step 6 — SVM Classification")
        results = []
        for i, emb in enumerate(embeddings):
            t0         = time.perf_counter()
            name, conf = predict_face(emb)
            pred_ms    = (time.perf_counter() - t0) * 1000
            results.append((name, conf, pred_ms))

            scores          = svm_model.decision_function([emb])[0]
            top_n           = 5
            top_idx         = np.argsort(scores)[::-1][:top_n]
            top_names       = label_encoder.inverse_transform(top_idx)
            top_scores      = scores[top_idx]
            top_scores_norm = (top_scores - top_scores.min()) / \
                              (top_scores.max() - top_scores.min() + 1e-9)

            colors = []
            for n in top_names[::-1]:
                if n == name and name != "Unknown":
                    colors.append("mediumseagreen")
                else:
                    colors.append("steelblue")

            st.markdown(f"**Face {i+1} — Top {top_n} candidates:**")
            fig2, ax2 = plt.subplots(figsize=(6, 2.5))
            ax2.barh(top_names[::-1], top_scores_norm[::-1] * 100,
                     color=colors, edgecolor="white")
            ax2.set_xlabel("Normalised score (%)")
            ax2.set_title(f"Face {i+1} — SVM decision scores")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

            if name != "Unknown":
                st.success(f"Face {i+1} -> {name}  |  "
                           f"confidence={conf*100:.1f}%  |  {pred_ms:.2f} ms")
            else:
                st.warning(f"Face {i+1} -> Unknown  |  "
                           f"confidence too low ({conf*100:.1f}%)")

        # ── STEP 7: Attendance ──────────────────────
        st.subheader("Step 7 — Attendance Marking")
        for i, (name, conf, _) in enumerate(results):
            newly = mark_attendance(name)
            if name != "Unknown":
                if newly:
                    st.success(f"{name} — marked present")
                else:
                    st.info(f"{name} — already recorded today")
            else:
                st.warning(f"Face {i+1} — Unknown, not recorded")

        # ── SUMMARY ─────────────────────────────────
        st.markdown("---")
        st.subheader("Pipeline Summary")
        s1, s2, s3 = st.columns(3)
        s1.metric("Faces detected",   len(faces))
        s2.metric("Faces recognized", sum(1 for r in results if r[0] != "Unknown"))
        s3.metric("Marked present",   sum(1 for r in results if r[0] != "Unknown"))

    else:
        st.info("Upload an image to view the full pipeline.")
