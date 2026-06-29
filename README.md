# DecodeLabs – Project 4: Machine Perception Engine
### Image & Text Recognition · OCR + Object Detection Pipeline

---

## 📁 Project Structure

```
project4/
├── app.py                  ← Flask backend (OCR + detection logic)
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── templates/
│   └── index.html          ← Frontend UI
├── models/
│   ├── MobileNetSSD_deploy.prototxt
│   └── MobileNetSSD_deploy.caffemodel
└── uploads/                ← Temp folder (auto-created)
```

---

## ⚙️ Setup Instructions

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Tesseract OCR engine

**Windows:**
1. Download installer: https://github.com/UB-Mannheim/tesseract/wiki  
   *(e.g. `tesseract-ocr-w64-setup-5.x.x.exe`)*
2. Run the installer — default path is `C:\Program Files\Tesseract-OCR\`
3. Open `app.py` and **uncomment** this line near the top:
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

**macOS:**
```bash
brew install tesseract
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install tesseract-ocr
```

### 3. Model files (auto-downloaded)
**No manual download needed!**  
When you run `python app.py` for the first time, it will automatically download:
- `MobileNetSSD_deploy.prototxt` (~29 KB)
- `MobileNetSSD_deploy.caffemodel` (~23 MB)

into the `models/` folder. Just make sure you have an internet connection on first run.

### 4. Run the app
```bash
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

---

## 🔬 Pipeline Details

### Path 1 – OCR (pytesseract)
1. **Grayscale Conversion** — collapse 3-channel RGB to 1-channel intensity
2. **Gaussian Blur** — smooth micro-noise (kernel 5×5)
3. **Otsu Thresholding** — auto binary cutoff (black & white)
4. **Deskewing** — minAreaRect rotation correction
5. **pytesseract extraction** — configurable PSM modes
6. **Word-level bounding boxes** — confidence-colored annotations

### Path 2 – Object Detection (MobileNet-SSD)
1. **Blob Construction** — blobFromImage, 300×300, mean subtraction
2. **Forward Pass** — MobileNet-SSD via cv2.dnn
3. **Softmax Confidence** — probability per detected class
4. **80% Confidence Gate** — drop low-confidence detections
5. **Bounding Box Overlay** — (X,Y,W,H) drawn on original image

---

## 🎯 Milestone Validation Checklist
- [x] Library Integration — pytesseract + cv2.dnn
- [x] Pre-Processing Integrity — Grayscale + Otsu Threshold
- [x] Accuracy Benchmarking — 80% confidence gate
- [x] Visual Confirmation — annotated output image
