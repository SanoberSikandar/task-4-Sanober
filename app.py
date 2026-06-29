import os, sys, cv2, numpy as np, pytesseract, base64, urllib.request, time
from flask import Flask, request, jsonify, Response

pytesseract.pytesseract.tesseract_cmd = r'C:\Users\N TECH\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PROTOTXT   = os.path.join(MODELS_DIR, 'MobileNetSSD_deploy.prototxt')
CAFFEMODEL = os.path.join(MODELS_DIR, 'MobileNetSSD_deploy.caffemodel')
PROTO_URL  = 'https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/MobileNetSSD_deploy.prototxt'
CAFFE_URL  = 'https://github.com/djmv/MobilNet_SSD_opencv/raw/master/MobileNetSSD_deploy.caffemodel'

CLASSES = ["background","aeroplane","bicycle","bird","boat","bottle","bus","car",
           "cat","chair","cow","diningtable","dog","horse","motorbike","person",
           "pottedplant","sheep","sofa","train","tvmonitor"]
COLORS = np.random.uniform(50, 220, size=(len(CLASSES), 3))

def _prog(cnt, bs, tot):
    if tot > 0:
        p = min(int(cnt*bs*100/tot), 100)
        print(f'\r   [{"#"*(p//5)}{"-"*(20-p//5)}] {p}%', end='', flush=True)
    if tot > 0 and cnt*bs >= tot: print()

def download_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for path, url, name in [(PROTOTXT, PROTO_URL, 'prototxt'), (CAFFEMODEL, CAFFE_URL, 'caffemodel (~23MB)')]:
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            print(f'  Downloading {name}...')
            try: urllib.request.urlretrieve(url, path, reporthook=_prog); print()
            except Exception as e: print(f'  FAILED: {e}'); sys.exit(1)
        else: print(f'  OK  {name}')

print('\n── Checking models ──'); download_models()
print('── Loading MobileNet-SSD ──')
net = cv2.dnn.readNetFromCaffe(PROTOTXT, CAFFEMODEL)
print('── Model ready ──\n')

def to_b64(img):
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode()
def gray_b64(g): return to_b64(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
def read_img(f):
    data = np.frombuffer(f.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def run_ocr(img, psm=6):
    t0 = time.time()
    S = {'original': to_b64(img)}
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); S['grayscale'] = gray_b64(gray)
    blurred = cv2.GaussianBlur(gray, (5,5), 0);      S['blur']      = gray_b64(blurred)
    otsu_v, thresh = cv2.threshold(blurred,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    S['threshold'] = gray_b64(thresh)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords):
        ang = cv2.minAreaRect(coords)[-1]; ang = -(90+ang) if ang < -45 else -ang
        h,w = thresh.shape; M = cv2.getRotationMatrix2D((w//2,h//2), ang, 1.0)
        deskewed = cv2.warpAffine(thresh,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    else: deskewed = thresh; ang = 0.0
    S['deskew'] = gray_b64(deskewed)
    cfg2 = f'--oem 3 --psm {psm}'
    raw  = pytesseract.image_to_string(deskewed, config=cfg2)
    data = pytesseract.image_to_data(deskewed, config=cfg2, output_type=pytesseract.Output.DICT)
    ann  = img.copy(); wc = 0; cv_list = []; word_confs = []
    for i in range(len(data['text'])):
        c = int(data['conf'][i]); w2 = data['text'][i].strip()
        if c > 0 and w2:
            wc += 1; cv_list.append(c); word_confs.append({'word':w2,'conf':c})
            x,y,bw,bh = data['left'][i],data['top'][i],data['width'][i],data['height'][i]
            col = (34,197,94) if c>=80 else (234,179,8) if c>=60 else (239,68,68)
            cv2.rectangle(ann,(x,y),(x+bw,y+bh),col,2)
            cv2.putText(ann,f'{c}%',(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.38,col,1)
    S['annotated'] = to_b64(ann)
    return {'steps':S,'text':' '.join(l for l in raw.splitlines() if l.strip()),
            'word_count':wc,'confidence':round(float(np.mean(cv_list)),1) if cv_list else 0.0,
            'otsu_value':int(otsu_v),'deskew_angle':round(ang,2),'psm':psm,
            'word_confs':word_confs[:25],'processing_time':round(time.time()-t0,2)}

def run_detection(img, thr=0.60):
    t0 = time.time()
    S = {'original': to_b64(img)}
    h,w = img.shape[:2]
    try:
        blob = cv2.dnn.blobFromImage(cv2.resize(img,(300,300)),0.007843,(300,300),127.5)
        S['blob'] = to_b64(cv2.resize(img,(300,300)))
        net.setInput(blob); dets = net.forward()
    except Exception as e:
        return {'error': f'Detection failed: {str(e)}'}
    ann = img.copy(); results = []
    for i in range(dets.shape[2]):
        cf = float(dets[0,0,i,2]); ci = int(dets[0,0,i,1])
        if ci >= len(CLASSES) or CLASSES[ci] == 'background' or cf < 0.2: continue
        lbl = CLASSES[ci]; passed = cf >= thr
        col = tuple(int(c) for c in COLORS[ci])
        box = dets[0,0,i,3:7]*np.array([w,h,w,h]); x1,y1,x2,y2 = box.astype(int)
        x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(w-1,x2),min(h-1,y2)
        if x2<=x1 or y2<=y1: continue
        results.append({'label':lbl,'conf':round(cf*100,1),'passed':passed,
                        'box':[int(x1),int(y1),int(x2-x1),int(y2-y1)],
                        'color':[int(c) for c in COLORS[ci]]})
        if passed:
            cv2.rectangle(ann,(x1,y1),(x2,y2),col,3)
            tag = f'{lbl}: {cf*100:.1f}%'
            (tw,th2),_ = cv2.getTextSize(tag,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
            cv2.rectangle(ann,(x1,max(0,y1-th2-10)),(x1+tw+8,y1),col,-1)
            cv2.putText(ann,tag,(x1+4,y1-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    S['annotated'] = to_b64(ann)
    passed_list = [r for r in results if r['passed']]
    return {'steps':S,'detections':results,'passed':passed_list,
            'avg_conf':round(float(np.mean([r['conf'] for r in passed_list])),1) if passed_list else 0.0,
            'threshold':int(thr*100),'img_shape':[h,w],'processing_time':round(time.time()-t0,2)}

@app.route('/')
def index():
    html_path = os.path.join(BASE_DIR, 'index.html')
    with open(html_path, encoding='utf-8') as f:
        return Response(f.read(), mimetype='text/html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files: return jsonify({'error':'No image uploaded'}),400
    f = request.files['image']
    if not f.filename: return jsonify({'error':'No file selected'}),400
    img = read_img(f)
    if img is None: return jsonify({'error':'Could not decode image.'}),400
    mode = request.form.get('mode','ocr')
    try:
        if mode == 'ocr':
            res = run_ocr(img, int(request.form.get('psm',6))); res['mode']='ocr'
        else:
            thr = float(request.form.get('confidence',0.60))
            res = run_detection(img, thr)
            if 'error' in res: return jsonify(res), 500
            res['mode']='detection'
        return jsonify(res)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print('\n  ╔══════════════════════════════════╗')
    print('  ║  VisionAI · http://127.0.0.1:5000  ║')
    print('  ╚══════════════════════════════════╝\n')
    app.run(debug=True, port=5000)
