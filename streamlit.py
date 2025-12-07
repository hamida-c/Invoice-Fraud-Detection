import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import easyocr
import numpy as np
import re
import joblib
import json
from PIL import Image
from tensorflow.keras.models import load_model
import datetime


# ---------------------------------------------------
# LOAD MODELS & SCALER
# ---------------------------------------------------
scaler = joblib.load("scaler_invoice.pkl")
feature_cols = joblib.load("feature_cols.pkl")
autoencoder = load_model("invoice_autoencoder.h5", compile=False)

with open("threshold.txt", "r") as f:
    threshold = float(f.read().strip())

reader = easyocr.Reader(['en'], gpu=False)


# ---------------------------------------------------
# OCR FUNCTION
# ---------------------------------------------------
def extract_text(image_np):
    try:
        result = reader.readtext(image_np, detail=0)
        text = "\n".join(result)
        return text if text.strip() != "" else ""
    except:
        return ""


# ---------------------------------------------------
# SAFE FLOAT PARSER
# ---------------------------------------------------
def parse_amount(x):
    if x is None:
        return 0.0
    x = str(x).replace(",", "").strip()
    x = re.sub(r"[^0-9.\-]", "", x)
    try:
        return float(x)
    except:
        return 0.0


# ---------------------------------------------------
# FEATURE EXTRACTION FROM OCR TEXT
# ---------------------------------------------------
def extract_invoice_fields(text):

    # 1️ Vendor Name
    vendor = None
    patterns_vendor = [
        r"Seller[:\s]+([A-Za-z0-9 ,.-]+)",
        r"Client[:\s]+([A-Za-z0-9 ,.-]+)",
        r"Vendor[:\s]+([A-Za-z0-9 ,.-]+)"
    ]
    for pat in patterns_vendor:
        found = re.search(pat, text)
        if found:
            vendor = found.group(1).strip()
            break
    vendor = vendor or "Unknown"

    # 2️ Invoice Number
    inv_match = re.search(r"Invoice\s*no[:\s]+([0-9]+)", text, re.I)
    invoice_number = inv_match.group(1) if inv_match else ""

    # 3️ Invoice Date
    dt_match = re.search(r"Date of issue[:\s]+([0-9/]+)", text, re.I)
    invoice_date = dt_match.group(1) if dt_match else ""

    # 4️ TOTAL AMOUNT
    total_match = re.search(r"Total\s*\$?\s*([0-9\.,]+)", text, re.I)
    total_amount = parse_amount(total_match.group(1)) if total_match else 0.0

    # 5️ ITEM COUNTS
    qty_matches = re.findall(r"\b(\d+)[\.,]00\b", text)
    item_count = len(qty_matches)

    # 6️ ITEM AMOUNTS
    all_amounts = re.findall(r"\b([0-9]{1,7}[.,][0-9]{2})\b", text)
    items_sum = sum(parse_amount(a) for a in all_amounts) if all_amounts else total_amount

    # 7️ TAX (fallback → count occurrences)
    tax_matches = re.findall(r"Tax Id[:\s]+([0-9\-]+)", text, re.I)
    tax_amount = len(tax_matches)

    # 8️ LENGTH FEATURES
    vendor_len = len(vendor)
    inv_num_len = len(invoice_number)
    raw_text_len = len(text)

    # 9️ AMOUNT DIFF
    amount_diff = total_amount - items_sum
    rel_amount_diff = (amount_diff / items_sum) if items_sum > 0 else 0

    #  Date → weekday
    try:
        mm, dd, yy = invoice_date.split("/")
        yy = int("20" + yy[-2:])
        dt = datetime.datetime(yy, int(mm), int(dd))
        day_of_week = dt.weekday()
        is_weekend = int(day_of_week >= 5)
    except:
        day_of_week = 0
        is_weekend = 0

    return {
        "vendor": vendor,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "item_count": item_count,
        "items_sum": items_sum,
        "total_amount": total_amount,
        "tax_amount": tax_amount,
        "vendor_len": vendor_len,
        "inv_num_len": inv_num_len,
        "raw_text_len": raw_text_len,
        "amount_diff": amount_diff,
        "rel_amount_diff": rel_amount_diff,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend
    }


# ---------------------------------------------------
# RULE-BASED EXPLANATION
# ---------------------------------------------------
def rule_reasons(f):
    reasons = []

    if f["inv_num_len"] == 0:
        reasons.append("Missing invoice number")

    if f["total_amount"] <= 0:
        reasons.append("Missing or invalid total amount")

    if f["item_count"] == 0:
        reasons.append("No items detected")

    if f["items_sum"] > 0:
        ratio = abs(f["amount_diff"]) / f["items_sum"]
        if ratio > 0.30:
            reasons.append("Severe amount mismatch")

    return reasons if reasons else ["No rule-based fraud indicators"]


# ---------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------
st.title("📄 Invoice Fraud Detector")
st.write("Upload an invoice image to detect possible fraud.")

uploaded = st.file_uploader("Upload Invoice Image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Invoice", use_container_width=True)

    img_np = np.array(img)

    with st.spinner("Extracting OCR text..."):
        text = extract_text(img_np)

    if text.strip() == "":
        st.error(" OCR could not extract any text.")
        st.stop()

    st.subheader("📑 Extracted Text")
    st.text(text)

    fields = extract_invoice_fields(text)

    # ORDER FEATURES
    X_input = np.array([[fields[c] for c in feature_cols]], dtype=float)

    # SCALE
    X_scaled = scaler.transform(X_input)

    # AUTOENCODER
    recon = autoencoder.predict(X_scaled)
    error = np.mean(np.square(X_scaled - recon))

    # FINAL DECISION
    is_fraud = int(error > threshold)
    reasons = rule_reasons(fields)

    st.subheader("🔍 Fraud Detection Result")

    if is_fraud == 1:
        st.error(f"⚠️ Fraud Detected\nReconstruction Error: {error:.4f}")
        st.write("### Why?")
        for r in reasons:
            st.write("- " + r)
    else:
        st.success(f"✅ Invoice Appears Normal\nReconstruction Error: {error:.4f}")
        # st.write("### Notes:")
        # for r in reasons:
        #     st.write("- " + r)
