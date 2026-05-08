import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'

import streamlit as st
import numpy as np
import tensorflow as tf
import imagehash
import cv2
import io
from PIL import Image, ImageChops, ImageEnhance
from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────────────────────
DAMAGE_MODEL = r"D:\Insurance_fraud_detection\models\damage_model.keras"
YOLO_MODEL   = r"D:\Insurance_fraud_detection\models\damage_detector.pt"
CLAIMS_DB    = r"D:\Insurance_fraud_detection\data\raw\cardd\CarDD_SOD\CarDD-TR\CarDD-TR-Image"

# ── Car Type Cost Map ─────────────────────────────────────────────────────────
CAR_TYPE_COSTS = {
    "Hatchback": {
        'dent'         : (5000,   15000),
        'scratch'      : (1500,   5000),
        'crack'        : (3000,   10000),
        'glass shatter': (4000,   12000),
        'lamp broken'  : (2000,   8000),
        'tire flat'    : (1500,   4000),
    },
    "Sedan": {
        'dent'         : (8000,   25000),
        'scratch'      : (2000,   8000),
        'crack'        : (5000,   15000),
        'glass shatter': (6000,   20000),
        'lamp broken'  : (3000,   12000),
        'tire flat'    : (2000,   6000),
    },
    "SUV": {
        'dent'         : (12000,  35000),
        'scratch'      : (3000,   12000),
        'crack'        : (7000,   20000),
        'glass shatter': (9000,   28000),
        'lamp broken'  : (5000,   18000),
        'tire flat'    : (3000,   9000),
    },
    "MUV / MPV": {
        'dent'         : (10000,  30000),
        'scratch'      : (2500,   10000),
        'crack'        : (6000,   18000),
        'glass shatter': (8000,   25000),
        'lamp broken'  : (4000,   15000),
        'tire flat'    : (2500,   8000),
    },
    "Luxury Car": {
        'dent'         : (25000,  80000),
        'scratch'      : (8000,   25000),
        'crack'        : (15000,  45000),
        'glass shatter': (20000,  60000),
        'lamp broken'  : (12000,  40000),
        'tire flat'    : (8000,   20000),
    },
    "Sports Car": {
        'dent'         : (20000,  60000),
        'scratch'      : (6000,   20000),
        'crack'        : (12000,  35000),
        'glass shatter': (15000,  50000),
        'lamp broken'  : (10000,  30000),
        'tire flat'    : (6000,   15000),
    },
    "Hypercar": {
        'dent'         : (80000,  300000),
        'scratch'      : (30000,  100000),
        'crack'        : (50000,  200000),
        'glass shatter': (60000,  250000),
        'lamp broken'  : (40000,  150000),
        'tire flat'    : (20000,  80000),
    },
    "Electric Vehicle": {
        'dent'         : (15000,  50000),
        'scratch'      : (5000,   18000),
        'crack'        : (10000,  30000),
        'glass shatter': (12000,  40000),
        'lamp broken'  : (8000,   25000),
        'tire flat'    : (5000,   15000),
    },
    "Pickup Truck": {
        'dent'         : (14000,  40000),
        'scratch'      : (4000,   14000),
        'crack'        : (8000,   22000),
        'glass shatter': (10000,  30000),
        'lamp broken'  : (6000,   20000),
        'tire flat'    : (4000,   10000),
    },
    "Vintage / Classic": {
        'dent'         : (30000,  120000),
        'scratch'      : (10000,  40000),
        'crack'        : (20000,  80000),
        'glass shatter': (25000,  90000),
        'lamp broken'  : (15000,  60000),
        'tire flat'    : (10000,  30000),
    },
}

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Insurance Fraud Detector",
    page_icon  = "🔍",
    layout     = "wide"
)

# ── Default Values ────────────────────────────────────────────────────────────
fraud_score    = 0.0
cost_gap       = 0.0
breakdown      = []
severity_score = 0.0
duplicate_flag = 0
est_min        = 0
est_max        = 0

# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_severity_model():
    return tf.keras.models.load_model(DAMAGE_MODEL)

@st.cache_resource
def load_yolo_model():
    return YOLO(YOLO_MODEL)

@st.cache_resource
def build_hash_database():
    database  = {}
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    if os.path.exists(CLAIMS_DB):
        for filename in os.listdir(CLAIMS_DB):
            if filename.lower().endswith(valid_ext):
                path = os.path.join(CLAIMS_DB, filename)
                try:
                    database[filename] = imagehash.phash(
                        Image.open(path).convert('RGB')
                    )
                except:
                    pass
    return database

# ── ELA Generation ────────────────────────────────────────────────────────────
def generate_ela(image, quality=90):
    buffer     = io.BytesIO()
    image.convert('RGB').save(buffer, 'JPEG', quality=quality)
    buffer.seek(0)
    temp_image = Image.open(buffer).copy()
    ela        = ImageChops.difference(image.convert('RGB'), temp_image)
    extrema    = ela.getextrema()
    max_diff   = max([ex[1] for ex in extrema])
    max_diff   = max_diff if max_diff != 0 else 1
    scale      = 255.0 / max_diff
    ela        = ImageEnhance.Brightness(ela).enhance(scale)
    return ela

# ── YOLOv8 Detection ──────────────────────────────────────────────────────────
def detect_damage_yolo(image, model, car_type="Sedan"):
    img_array = np.array(image.convert('RGB'))
    results   = model(img_array, verbose=False)

    detections = []
    total_min  = 0
    total_max  = 0
    annotated  = img_array.copy()

    cost_map = CAR_TYPE_COSTS.get(car_type, CAR_TYPE_COSTS["Sedan"])

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id     = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            if confidence < 0.25:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            min_c, max_c    = cost_map.get(class_name, (2000, 10000))
            total_min      += min_c
            total_max      += max_c

            detections.append({
                'class'     : class_name,
                'confidence': round(confidence, 2),
                'cost_min'  : min_c,
                'cost_max'  : max_c,
                'bbox'      : (x1, y1, x2, y2)
            })

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 212, 160), 2)
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(annotated, label, (x1, max(y1-8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 212, 160), 2)

    annotated_pil = Image.fromarray(annotated)
    return detections, total_min, total_max, annotated_pil

# ── Severity Estimation ───────────────────────────────────────────────────────
def estimate_severity(image, model):
    img      = image.convert('RGB').resize((224, 224))
    arr      = np.array(img, dtype=np.float32) / 255.0
    arr      = np.expand_dims(arr, axis=0)
    severity = model.predict(arr, verbose=0)[0][0]
    return float(severity)

# ── Duplicate Detection ───────────────────────────────────────────────────────
def check_duplicate(image, database, threshold=10):
    new_hash = imagehash.phash(image.convert('RGB'))
    matches  = []
    for claim_id, stored_hash in database.items():
        distance = new_hash - stored_hash
        if distance <= threshold:
            matches.append({
                'claim_id'  : claim_id,
                'similarity': round((1 - distance / 64) * 100, 2)
            })
    return matches

# ── Fraud Score ───────────────────────────────────────────────────────────────
def compute_fraud_score(severity, claimed,
                        est_min, est_max, duplicate_flag):
    score     = 0.0
    breakdown = []
    est_avg   = (est_min + est_max) / 2 if est_max > 0 else 0

    # Signal 1 — Cost Gap
    cost_gap = (claimed - est_avg) / est_avg if est_avg > 0 else 0.0

    if cost_gap > 3.0:
        score += 45
        breakdown.append(
            f"🚨 Extreme cost inflation ({cost_gap:.1f}x) : +45")
    elif cost_gap > 2.0:
        score += 35
        breakdown.append(
            f"🚨 High cost inflation ({cost_gap:.1f}x) : +35")
    elif cost_gap > 1.0:
        score += 25
        breakdown.append(
            f"⚠️ Moderate cost inflation ({cost_gap:.1f}x) : +25")
    elif cost_gap > 0.5:
        score += 10
        breakdown.append(
            f"⚠️ Slight cost inflation ({cost_gap:.1f}x) : +10")
    else:
        breakdown.append(
            f"✅ Cost gap normal ({cost_gap:.1f}x) : +0")

    # Signal 2 — Severity Mismatch
    severity_pct = severity * 100
    if severity < 0.15 and claimed > 80000:
        score += 35
        breakdown.append(
            f"🚨 Severe mismatch: {severity_pct:.1f}% damage "
            f"but ₹{claimed:,} claimed : +35")
    elif severity < 0.25 and claimed > 60000:
        score += 25
        breakdown.append(
            f"⚠️ High mismatch: {severity_pct:.1f}% damage "
            f"but ₹{claimed:,} claimed : +25")
    elif severity < 0.35 and claimed > 40000:
        score += 15
        breakdown.append(
            f"⚠️ Moderate mismatch: {severity_pct:.1f}% damage "
            f"but ₹{claimed:,} claimed : +15")
    else:
        breakdown.append(
            f"✅ Severity matches claim "
            f"({severity_pct:.1f}% damage, ₹{claimed:,}) : +0")

    # Signal 3 — Duplicate
    if duplicate_flag == 1:
        score += 40
        breakdown.append("🚨 Duplicate photo detected : +40")
    else:
        breakdown.append("✅ No duplicate found : +0")

    return min(round(score, 2), 100.0), cost_gap, breakdown


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔍 Insurance Claim Fraud Detector")
st.markdown("Upload a vehicle damage photo to analyze if the claim is fraudulent.")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📋 Claim Details")

    claimed_amount = st.number_input(
        "Claimed Repair Amount (₹)",
        min_value = 0,
        max_value = 10000000,
        value     = 50000,
        step      = 1000
    )

    car_type = st.selectbox(
        "🚗 Select Car Type",
        options = list(CAR_TYPE_COSTS.keys()),
        index   = 1
    )

    # Show cost reference for selected car type
    st.markdown("---")
    st.markdown(f"### 💰 Cost Reference ({car_type})")
    costs = CAR_TYPE_COSTS[car_type]
    for damage, (mn, mx) in costs.items():
        st.markdown(
            f"- **{damage.title()}**: ₹{mn:,} – ₹{mx:,}"
        )
     

    st.markdown("---")
    st.markdown("### 🤖 Models Used")
    st.markdown("- **Detection:** YOLOv8n (mAP50: 0.716)")
    st.markdown("- **Severity:** ResNet50 (MAE: 0.103)")
    st.markdown("- **Duplicate:** Perceptual Hashing")
    st.markdown("- **Forensics:** ELA Visualization")
    st.markdown("---")
    st.markdown("### 🎯 Score Thresholds")
    st.markdown("- 🟢 0–40  : Legitimate")
    st.markdown("- 🟡 40–70 : Review Needed")
    st.markdown("- 🔴 70–100: Fraud Flagged")

# Upload
uploaded_file = st.file_uploader(
    "📁 Upload Vehicle Damage Photo",
    type=['jpg', 'jpeg', 'png', 'bmp']
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    with st.spinner("⏳ Loading models..."):
        severity_model = load_severity_model()
        yolo_model     = load_yolo_model()
        hash_db        = build_hash_database()

    with st.spinner("🔎 Analyzing claim..."):
        ela_image                              = generate_ela(image)
        detections, est_min, est_max, yolo_img = detect_damage_yolo(
                                                 image, yolo_model, car_type)
        severity_score                         = estimate_severity(
                                                 image, severity_model)
        duplicates                             = check_duplicate(
                                                 image, hash_db)
        duplicate_flag                         = 1 if len(duplicates) > 0 else 0

        fraud_score, cost_gap, breakdown       = compute_fraud_score(
            severity_score,
            claimed_amount,
            est_min, est_max,
            duplicate_flag
        )

    st.success("✅ Analysis Complete!")
    st.markdown("---")

    # 3 column images
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("📸 Original")
        st.image(image, use_container_width=True)
    with c2:
        st.subheader("🎯 YOLOv8 Detection")
        st.image(yolo_img, use_container_width=True)
    with c3:
        st.subheader("🔬 ELA Forensic Map")
        st.image(ela_image, use_container_width=True,
                 caption="Bright = potential tampering")

    st.markdown("---")

    # YOLOv8 detections
    st.subheader(f"🔧 Detected Damages & Cost Estimate ({car_type})")
    if len(detections) > 0:
        cols = st.columns(min(len(detections), 4))
        for i, det in enumerate(detections[:4]):
            with cols[i]:
                st.metric(
                    label = f"🔴 {det['class'].title()}",
                    value = f"₹{det['cost_min']:,}–₹{det['cost_max']:,}",
                    delta = f"Conf: {det['confidence']}"
                )
        st.info(
            f"💰 Total Estimated Repair: "
            f"**₹{est_min:,} – ₹{est_max:,}**  |  "
            f"Claimed: **₹{claimed_amount:,}**  |  "
            f"Car Type: **{car_type}**"
        )
    else:
        st.info("✅ No significant damage detected by YOLOv8")
        est_min = est_max = 0

    st.markdown("---")

    # Module scores
    st.subheader("📊 Module Analysis")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric(
            label = "💥 Damage Severity",
            value = f"{severity_score:.2f} / 1.0",
            delta = f"{severity_score*100:.1f}% area damaged"
        )
    with m2:
        st.metric(
            label = "🔄 Duplicate Photo",
            value = "YES 🚨" if duplicate_flag else "NO ✅"
        )
    with m3:
        st.metric(
            label = "💰 Cost Gap Ratio",
            value = f"{cost_gap:.2f}x",
            delta = "⚠️ Suspicious" if cost_gap > 0.5 else "✅ Normal"
        )

    st.markdown("---")

    # Final score
    st.subheader("🎯 Final Fraud Risk Score")
    if fraud_score >= 70:
        color   = "red"
        verdict = "🚨 HIGH RISK — Flag for Investigation"
        bg      = "#ffcccc"
    elif fraud_score >= 40:
        color   = "orange"
        verdict = "⚠️ MEDIUM RISK — Manual Review Needed"
        bg      = "#fff3cc"
    else:
        color   = "green"
        verdict = "✅ LOW RISK — Likely Legitimate"
        bg      = "#ccffcc"

    st.markdown(
        f"<div style='background:{bg}; padding:20px; "
        f"border-radius:10px; text-align:center;'>"
        f"<h1 style='color:{color};'>{fraud_score} / 100</h1>"
        f"<h3>{verdict}</h3></div>",
        unsafe_allow_html=True
    )

    # Duplicate matches
    if duplicate_flag:
        st.markdown("---")
        st.subheader("⚠️ Duplicate Matches Found")
        for match in duplicates[:3]:
            st.warning(
                f"📁 `{match['claim_id']}` — "
                f"Similarity: {match['similarity']}%"
            )

    # Score breakdown
    st.markdown("---")
    with st.expander("📋 View Detailed Score Breakdown"):
        st.markdown("### How score was calculated:")
        for item in breakdown:
            st.markdown(f"- {item}")
        st.markdown("---")
        st.markdown(f"**Car Type           :** {car_type}")
        st.markdown(f"**Damage Severity    :** {severity_score*100:.1f}%")
        st.markdown(f"**YOLOv8 Estimate    :** ₹{est_min:,} – ₹{est_max:,}")
        st.markdown(f"**Claimed Amount     :** ₹{claimed_amount:,}")
        st.markdown(f"**Cost Gap Ratio     :** {cost_gap:.2f}x")
        st.markdown(f"**Duplicate Flag     :** {'Yes 🚨' if duplicate_flag else 'No ✅'}")
        st.markdown(f"**Damages Detected   :** {len(detections)}")
        st.markdown(f"**Final Score        :** {fraud_score}/100")