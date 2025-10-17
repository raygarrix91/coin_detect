# coin_detect_final.py
import os
import cv2
import numpy as np

# ========= 可調參數 =========
IMG_FILE = "coins.jpg"
OUT_FILE = "result.png"

DP = 1.2
MINDIST = 95
P1, P2 = 110, 28
MIN_R, MAX_R = 20, 140

H_LO, H_HI = 10, 45
S_MIN, V_MIN = 50, 80

FONT_PATH_CAND = [
    r"C:\Windows\Fonts\msjh.ttc",
    r"C:\Windows\Fonts\mingliu.ttc",
    r"C:\Windows\Fonts\NotoSansCJK-Regular.ttc"
]

FIX_THRESHOLDS = (50, 75, 95)

# ========= 讀圖 =========
print("目前工作資料夾:", os.getcwd())
if not os.path.exists(IMG_FILE):
    print(f" 找不到圖片：{IMG_FILE}")
    raise SystemExit

img = cv2.imread(IMG_FILE)
if img is None:
    print(" 圖片讀取失敗")
    raise SystemExit

h, w = img.shape[:2]
print(f"圖片大小: {w}x{h}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (11, 11), 0)

# ========= 偵測圓 =========
circles = cv2.HoughCircles(
    blur, cv2.HOUGH_GRADIENT,
    dp=DP, minDist=MINDIST,
    param1=P1, param2=P2,
    minRadius=MIN_R, maxRadius=MAX_R
)
if circles is None:
    print(" 沒找到圓")
    raise SystemExit
circles = np.uint16(np.around(circles[0]))
print("初步找到圓圈數:", len(circles))

# ========= 去重 =========
def dedup(cs, center_thr=40, radius_thr=12):
    cs = sorted(cs.tolist(), key=lambda t: int(t[2]), reverse=True)
    keep = []
    for x, y, r in cs:
        dup = False
        for i, (xx, yy, rr) in enumerate(keep):
            if np.hypot(x - xx, y - yy) < center_thr and abs(int(r) - int(rr)) < radius_thr:
                dup = True
                if r > rr:
                    keep[i] = (x, y, r)
                break
        if not dup:
            keep.append((x, y, r))
    return np.array(keep, dtype=np.uint16)

circles = dedup(circles)
print("去重後枚數:", len(circles))

# ========= 先抓金色50元 =========
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
labels = [None] * len(circles)

def is_gold(x, y, r):
    H, W = img.shape[:2]
    x0, x1 = max(0, x - r), min(W, x + r)
    y0, y1 = max(0, y - r), min(H, y + r)
    roi = hsv[y0:y1, x0:x1]
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(mask, (x - x0, y - y0), r, 255, -1)
    roi_h = roi[:, :, 0][mask == 255]
    roi_s = roi[:, :, 1][mask == 255]
    roi_v = roi[:, :, 2][mask == 255]
    Hm, Sm, Vm = np.mean(roi_h), np.mean(roi_s), np.mean(roi_v)
    return (H_LO <= Hm <= H_HI) and (Sm >= S_MIN) and (Vm >= V_MIN)

for i, (x, y, r) in enumerate(circles):
    if is_gold(int(x), int(y), int(r)):
        labels[i] = "50元"

# ========= 銀色幣分群 =========
values = {"1元": 1, "5元": 5, "10元": 10, "50元": 50}
remain_idx = [i for i, lab in enumerate(labels) if lab is None]
remain_r = np.array([[float(circles[i][2])] for i in remain_idx], dtype=np.float32)

used_kmeans = False
if len(remain_idx) > 0:
    try:
        from sklearn.cluster import KMeans
        k = min(3, len(remain_idx))
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(remain_r)
        centers = km.cluster_centers_.ravel()
        centers_sorted = np.sort(centers)
        expected = np.array([20, 22, 26], dtype=np.float32)
        s = centers_sorted[0] / expected[0]
        mapping = {}
        used = set()
        for ci in centers:
            distances = {
                "1元": abs(ci - s * expected[0]),
                "5元": abs(ci - s * expected[1]),
                "10元": abs(ci - s * expected[2]),
            }
            lab = min(distances, key=distances.get)
            if lab in used:
                for cand, _ in sorted(distances.items(), key=lambda kv: kv[1]):
                    if cand not in used:
                        lab = cand
                        break
            used.add(lab)
            mapping[ci] = lab
        pred_ids = km.predict(remain_r)
        for idx, ci in zip(remain_idx, pred_ids):
            labels[idx] = mapping[centers[ci]]
        used_kmeans = True
    except Exception as e:
        print(" KMeans 不可用，改用固定門檻。", e)

if not used_kmeans and len(remain_idx) > 0:
    t1, t5, t10 = FIX_THRESHOLDS
    for idx in remain_idx:
        r = float(circles[idx][2])
        if r < t1:
            labels[idx] = "1元"
        elif r < t5:
            labels[idx] = "5元"
        elif r < t10:
            labels[idx] = "10元"
        else:
            labels[idx] = "50元"

# --- 後置校正：以固定半徑門檻重貼標（非 50 元才套用） ---
# 這組門檻是依你這張圖的量測：<69 → 1元；<75 → 5元；<90 → 10元
t1, t5, t10 = 69, 75, 90
for i, (x, y, r) in enumerate(circles):
    r = int(r)
    if labels[i] != "50元":  # 保留顏色判到的 50 元
        if r < t1:
            labels[i] = "1元"
        elif r < t5:
            labels[i] = "5元"
        elif r < t10:
            labels[i] = "10元"
        else:
            labels[i] = "50元"  # 幾乎不會走到這，保險

# ========= 統計與畫圖 =========
counts = {"1元": 0, "5元": 0, "10元": 0, "50元": 0}
total_value = 0
out = img.copy()
for i, ((x, y, r), lab) in enumerate(zip(circles, labels)):
    x, y, r = int(x), int(y), int(r)
    cv2.circle(out, (x, y), r, (0, 255, 0), 3)
    cv2.circle(out, (x, y), 2, (0, 0, 255), 3)
    if lab not in counts:
        lab = "未知"
    else:
        counts[lab] += 1
        total_value += values[lab]
    print(f"[#{i}] r={r:>3d} → {lab}")

# ========= 中文輸出 =========
try:
    from PIL import Image, ImageDraw, ImageFont
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    font = None
    for fp in FONT_PATH_CAND:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, 28)
                break
            except:
                pass
    if font is None:
        font = ImageFont.load_default()

    x0, y0 = 25, 25
    line_y = y0

    def put(txt, color=(255, 0, 0)):
        nonlocal_line_y = put.__dict__.setdefault("y", line_y)
        draw.text((x0, nonlocal_line_y), txt, fill=color, font=font)
        put.__dict__["y"] = nonlocal_line_y + 36

    put(f"總枚數: {len(circles)}", (255, 0, 0))
    put(f"1元: {counts['1元']}", (0, 0, 255))
    put(f"5元: {counts['5元']}", (0, 0, 255))
    put(f"10元: {counts['10元']}", (0, 0, 255))
    put(f"50元: {counts['50元']}", (0, 0, 255))
    put(f"總金額: NT${total_value}", (0, 128, 0))

    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
except Exception as e:
    print(" Pillow 中文標註失敗，改用 OpenCV 英文：", e)
    cv2.putText(out, f"Total: {len(circles)}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# ========= 輸出 =========
cv2.imwrite(OUT_FILE, out)
cv2.imshow("Result", out)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f" 完成，輸出 {OUT_FILE}")
print("統計：", counts, "總金額 NT$", total_value)
