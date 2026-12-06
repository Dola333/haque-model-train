# Shelf Stock Counter (YOLO11)

A web app that counts products in a photo of a shop shelf and warns when a product is running low. A user uploads a photo, the model detects each product pack, and the app shows the quantity of every product. If a product is below the minimum level, the app shows a low stock warning and can send an alert to Telegram with the shop name.

**Live demo:** [Try the app](https://fnlgbyba5wzbmaycvthpgw.streamlit.app/)

> This is a learning and portfolio prototype, trained on a small self-collected dataset. It is not an official product of any company, and results can contain mistakes.

## Features

- Upload one or more shelf photos (JPG or PNG)
- Detects and counts each product, with boxes drawn on the photo
- Shows a quantity table for every product, including products with 0 visible
- Low stock warning when a quantity is below a level you choose
- Optional Telegram alert that includes the shop name and the low products
- Download the counts as a CSV file
- Works in a phone browser, with nothing to install

## How it works

1. The user enters the shop name and uploads a photo of the shelf.
2. A YOLO11 model detects every product pack in the photo.
3. The app counts the detections per product class.
4. Products below the minimum quantity are marked LOW, and an alert can be sent.

## Dataset and model

- **Images:** self-collected photos of product packs: [number] images
- **Classes:** [for example biscuit, chips, or your product names]
- **Labeling:** bounding boxes in Roboflow, one box around every visible pack
- **Preprocessing and augmentation:** Auto-Orient, resize to 640x640, flip, rotation (+/- 15 degrees), brightness
- **Model:** YOLO11n (Ultralytics), trained for up to 100 epochs with early stopping, batch size 8

### Results

| Metric | Value |
| --- | --- |
| Precision | [fill in] |
| Recall | [fill in] |
| mAP50 | [fill in] |
| mAP50-95 | [fill in] |

Add result images here:

```markdown
![Training results](results.png)
![Confusion matrix](confusion_matrix.png)
![Example detection](prediction.jpg)
```

## Tech stack

Python, Ultralytics YOLO11, PyTorch, Streamlit, Roboflow, Pandas, Pillow, OpenCV.

## Run it locally

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Your trained `best.pt` must be in the same folder as `app.py`.

## Train your own model

1. Label your photos in Roboflow with the rectangle tool and export the dataset in YOLOv11 format.
2. Unzip it into a `dataset` folder.
3. Train:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="dataset/data.yaml", epochs=100, patience=20, batch=8, imgsz=640, workers=0)
```

4. Copy `runs/detect/train/weights/best.pt` next to `app.py`.

## Telegram alerts (optional)

1. Create a bot with @BotFather in Telegram and copy the token.
2. Send a message to the bot, then open `https://api.telegram.org/botYOUR_TOKEN/getUpdates` to find your chat ID.
3. On Streamlit Cloud, open the app's Settings, then Secrets, and add:

```toml
TELEGRAM_TOKEN = "your_token"
TELEGRAM_CHAT_ID = "your_chat_id"
```

Never commit the token to GitHub.

## Deploy

The app is deployed on Streamlit Community Cloud from this repository. The repository contains `app.py`, `best.pt`, `requirements.txt` (Python packages) and `packages.txt` (system libraries needed by OpenCV).

## Known limitations

- The app counts only the packs it can see. Packs hidden behind others, or stacked, are not counted.
- A small dataset means the counts can be wrong, especially for similar-looking packaging or unusual angles.
- Photos taken straight on, in good light, with the whole shelf visible work best.
- A person should check the photo with boxes before acting on an alert.

## What I learned

- Counting needs every pack labeled, not just one pack per photo.
- Small and unbalanced datasets give noisy metrics, so a separate set of test photos matters.
- Confidence is not correctness: a model can be confident and wrong.
- Deployment problems (missing system libraries, empty model files, Git setup) are a big part of shipping a model.

## Next steps

- Collect more photos from different shops, lighting and angles.
- Add an `empty_shelf_gap` class to detect empty spaces directly.
- Store each result (shop, product, quantity, time) in a database and add a dashboard.
- Build a mobile version for sales representatives.
