from collections import Counter

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Shelf Stock Counter", layout="centered")
st.title("Shelf Stock Counter")
st.write("Upload a photo of the shelf. The app counts each product and warns about low stock.")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


def send_telegram(text):
    try:
        token = st.secrets["TELEGRAM_TOKEN"]
        chat_id = st.secrets["TELEGRAM_CHAT_ID"]
    except Exception:
        return None
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": text},
        timeout=10,
    )
    return r.ok


model = load_model()

shop = st.text_input("Shop name", placeholder="e.g. Rahim Store, Mirpur 10")
conf = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
min_stock = st.number_input("Warn when a product is below this quantity", min_value=0, value=5)

files = st.file_uploader(
    "Upload shelf photo(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

for f in files:
    image = Image.open(f).convert("RGB")
    result = model.predict(image, conf=conf)[0]
    st.image(result.plot()[..., ::-1], caption=f.name, use_container_width=True)

    found = Counter(model.names[int(b.cls)] for b in result.boxes)
    rows = [{"Product": name, "Quantity": found.get(name, 0)} for name in model.names.values()]
    df = pd.DataFrame(rows)
    df["Status"] = df["Quantity"].apply(lambda q: "LOW" if q < min_stock else "OK")

    st.dataframe(df, hide_index=True)
    st.write(f"Total products counted: {int(df['Quantity'].sum())}")

    low = df[df["Status"] == "LOW"]
    if len(low) > 0:
        shop_name = shop if shop else "Unknown shop"
        message = f"LOW STOCK at {shop_name}: " + ", ".join(
            f"{p} ({q})" for p, q in zip(low["Product"], low["Quantity"])
        )
        st.warning(message)
        if st.button("Send alert to the company", key="alert_" + f.name):
            ok = send_telegram(message)
            if ok is None:
                st.info("Alerts are not set up yet. Add the Telegram secrets first.")
            elif ok:
                st.success("Alert sent.")
            else:
                st.error("Could not send the alert.")

    st.download_button(
        "Download counts (CSV)", df.to_csv(index=False),
        file_name=f"{f.name}_counts.csv", key="csv_" + f.name,
    )