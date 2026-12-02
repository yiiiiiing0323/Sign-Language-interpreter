import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import json
from PIL import Image, ImageDraw, ImageFont
from collections import deque


# -----------------------------
# 1. 模型定義
# -----------------------------
class SignRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.rnn = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


# -----------------------------
# 2. 初始化與載入
# -----------------------------
TOTAL_DIM = 218
SEQ_LEN = 30

with open("label_map.json", "r", encoding="utf-8") as f:
    idx2label = {
        int(k): v
        for k, v in json.load(f).items()
    }

device = "cuda" if torch.cuda.is_available() else "cpu"

model = SignRNN(
    input_dim=TOTAL_DIM,
    hidden_dim=128,
    num_layers=2,
    num_classes=len(idx2label)
).to(device)

model.load_state_dict(
    torch.load(
        "best_sign_model.pth",
        map_location=device
    )
)

model.eval()


# -----------------------------
# 3. MediaPipe 初始化
# -----------------------------
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

face = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)


FACE_IDS = [
    33, 133, 362, 263,
    1, 61, 291, 199
]

POSE_IDS = [
    0, 7, 8, 11, 12,
    13, 14, 15, 16, 23
]


# -----------------------------
# 4. 中文字型
# -----------------------------
try:
    FONT = ImageFont.truetype(
        "C:/Windows/Fonts/msjh.ttc",
        36
    )
except OSError:
    FONT = ImageFont.load_default()


# -----------------------------
# 5. 工具函式
# -----------------------------
def angle_between_points(a, b, c):
    ba = a - b
    bc = c - b

    norm = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc) +
        1e-6
    )

    value = np.dot(ba, bc) / norm

    return np.arccos(
        np.clip(value, -1.0, 1.0)
    )


def get_px_coord(lm, img_w, img_h):
    return np.array([
        lm.x * img_w,
        lm.y * img_h,
        lm.z * img_w
    ], dtype=np.float32)


def hand_angles(hand_lms, img_w, img_h):
    fingers = [
        [0, 1, 2, 3, 4],
        [0, 5, 6, 7, 8],
        [0, 9, 10, 11, 12],
        [0, 13, 14, 15, 16],
        [0, 17, 18, 19, 20]
    ]

    angles = []

    for finger in fingers:
        pts = np.array([
            get_px_coord(
                hand_lms[i],
                img_w,
                img_h
            )
            for i in finger
        ])

        for j in range(1, 4):
            angles.append(
                angle_between_points(
                    pts[j - 1],
                    pts[j],
                    pts[j + 1]
                )
            )

    return angles


def draw_chinese_text(img, text, pos=(20, 40)):
    x, y = pos
    img_h, img_w = img.shape[:2]

    # 在文字位置附近建立足夠大的區域
    x0 = max(0, x - 5)
    y0 = max(0, y - 5)
    x1 = min(img_w, x + 800)
    y1 = min(img_h, y + 55)

    roi = img[y0:y1, x0:x1]

    pil_img = Image.fromarray(
        cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(pil_img)

    draw.text(
        (x - x0, y - y0),
        text,
        font=FONT,
        fill=(0, 255, 0)
    )

    img[y0:y1, x0:x1] = cv2.cvtColor(
        np.asarray(pil_img),
        cv2.COLOR_RGB2BGR
    )

    return img

# -----------------------------
# 6. 即時推論
# -----------------------------
cap = cv2.VideoCapture(0)

buffer = deque(maxlen=SEQ_LEN)

prev_left_wrist_y = None
prev_right_wrist_y = None


while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    img_h, img_w = frame.shape[:2]

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe 不需要修改影像
    rgb.flags.writeable = False

    # -----------------------------
    # A. 先偵測手
    # -----------------------------
    hres = hands.process(rgb)

    hand_exist = bool(
        hres.multi_hand_landmarks
        and hres.multi_handedness
    )

    # 沒有手時，略過 Face 和 Pose
    if not hand_exist:
        buffer.clear()

        prev_left_wrist_y = None
        prev_right_wrist_y = None

        display_text = "請做手勢"

        frame = draw_chinese_text(
            frame,
            display_text
        )

        cv2.imshow(
            "Sign Recognition Real-time",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

        continue

    # -----------------------------
    # B. 預設特徵
    # -----------------------------
    pose_feat = [0.0] * 30
    face_feat = [0.0] * 24

    l_hand_feat = [0.0] * 63
    r_hand_feat = [0.0] * 63

    l_finger_ang = [0.0] * 15
    r_finger_ang = [0.0] * 15

    elbow_ang = [0.0, 0.0]
    extra_feats = [0.0] * 6

    norm_dist = 1.0
    ref_pt = np.zeros(3, dtype=np.float32)

    nose_x = 0.5 * img_w
    l_ear_x = 0.5 * img_w
    r_ear_x = 0.5 * img_w

    # -----------------------------
    # C. Pose
    # -----------------------------
    pres = pose.process(rgb)

    if pres.pose_landmarks:
        lms = pres.pose_landmarks.landmark

        ref_pt = get_px_coord(
            lms[0],
            img_w,
            img_h
        )

        p11 = get_px_coord(
            lms[11],
            img_w,
            img_h
        )

        p12 = get_px_coord(
            lms[12],
            img_w,
            img_h
        )

        norm_dist = (
            np.linalg.norm(p11 - p12) +
            1e-6
        )

        nose_x = get_px_coord(
            lms[0],
            img_w,
            img_h
        )[0]

        l_ear_x = get_px_coord(
            lms[7],
            img_w,
            img_h
        )[0]

        r_ear_x = get_px_coord(
            lms[8],
            img_w,
            img_h
        )[0]

        pose_feat = []

        for i in POSE_IDS:
            point = get_px_coord(
                lms[i],
                img_w,
                img_h
            )

            pose_feat += (
                (point - ref_pt) / norm_dist
            ).tolist()

        p13 = get_px_coord(
            lms[13],
            img_w,
            img_h
        )

        p14 = get_px_coord(
            lms[14],
            img_w,
            img_h
        )

        p15 = get_px_coord(
            lms[15],
            img_w,
            img_h
        )

        p16 = get_px_coord(
            lms[16],
            img_w,
            img_h
        )

        elbow_ang = [
            angle_between_points(
                p11,
                p13,
                p15
            ) / np.pi,

            angle_between_points(
                p12,
                p14,
                p16
            ) / np.pi
        ]

    # -----------------------------
    # D. Face
    # -----------------------------
    fres = face.process(rgb)

    if fres.multi_face_landmarks:
        face_feat = []

        face_lms = (
            fres.multi_face_landmarks[0].landmark
        )

        for i in FACE_IDS:
            point = get_px_coord(
                face_lms[i],
                img_w,
                img_h
            )

            face_feat += (
                (point - ref_pt) / norm_dist
            ).tolist()

    # -----------------------------
    # E. Hands
    # -----------------------------
    for idx, hand_lms in enumerate(
        hres.multi_hand_landmarks
    ):
        label = (
            hres.multi_handedness[idx]
            .classification[0]
            .label
        )

        landmarks = hand_lms.landmark

        wrist = landmarks[0]

        wrist_pt = get_px_coord(
            wrist,
            img_w,
            img_h
        )

        feat = []

        for lm in landmarks:
            point = get_px_coord(
                lm,
                img_w,
                img_h
            )

            feat += (
                (point - wrist_pt) / norm_dist
            ).tolist()

        angles = hand_angles(
            landmarks,
            img_w,
            img_h
        )

        if label == "Left":
            l_hand_feat = feat
            l_finger_ang = angles

            if prev_left_wrist_y is not None:
                extra_feats[3] = (
                    wrist_pt[1] -
                    prev_left_wrist_y
                ) / norm_dist

            prev_left_wrist_y = wrist_pt[1]

            extra_feats[4] = (
                wrist_pt[0] - nose_x
            ) / norm_dist

            extra_feats[5] = (
                wrist_pt[0] - l_ear_x
            ) / norm_dist

        else:
            r_hand_feat = feat
            r_finger_ang = angles

            if prev_right_wrist_y is not None:
                extra_feats[0] = (
                    wrist_pt[1] -
                    prev_right_wrist_y
                ) / norm_dist

            prev_right_wrist_y = wrist_pt[1]

            extra_feats[1] = (
                wrist_pt[0] - nose_x
            ) / norm_dist

            extra_feats[2] = (
                wrist_pt[0] - r_ear_x
            ) / norm_dist

    # -----------------------------
    # F. 組合特徵
    # -----------------------------
    combined = (
        face_feat +
        l_hand_feat +
        r_hand_feat +
        l_finger_ang +
        r_finger_ang +
        pose_feat +
        elbow_ang +
        extra_feats
    )

    buffer.append(combined)

    # -----------------------------
    # G. LSTM 預測
    # -----------------------------
    display_text = "請做手勢"

    if len(buffer) == SEQ_LEN:
        arr = np.asarray(
            list(buffer),
            dtype=np.float32
        )

        x_in = torch.from_numpy(
            arr
        ).unsqueeze(0).to(device)

        with torch.inference_mode():
            out = model(x_in)

            conf, idx = torch.softmax(
                out,
                dim=1
            ).max(dim=1)

        conf_value = conf[0].item()
        idx_value = idx[0].item()

        if conf_value > 0.7:
            display_text = (
                f"{idx2label[idx_value]} "
                f"({conf_value:.2f})"
            )
        else:
            display_text = "辨識中..."
    else:
        display_text = "辨識中..."

    # -----------------------------
    # H. 顯示畫面
    # -----------------------------
    frame = draw_chinese_text(
        frame,
        display_text
    )

    cv2.imshow(
        "Sign Recognition Real-time",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break


# -----------------------------
# 7. 關閉
# -----------------------------
cap.release()
cv2.destroyAllWindows()