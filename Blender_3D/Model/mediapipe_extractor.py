import cv2
import mediapipe as mp
import json
import os

def process_video_safe():
    video_path = r"C:\Users\Peggy\Desktop\Data\經過、過、越過、穿越\經過、過、越過、穿越.mp4"
    output_json = r"C:\Users\Peggy\Desktop\Data\經過、過、越過、穿越\經過、過、越過、穿越_data.json" # ✨ 換一個全新檔名，避開任何檔案衝突！
    
    print("🚀 1. 開始讀取影片...")
    if not os.path.exists(video_path):
        print(f"❌ 嚴重錯誤：找不到影片 {video_path}")
        return

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(video_path)
    frames_data = []

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        frame_idx = 0
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("🎬 影片播放完畢，準備進入存檔程序！")
                break

            h, w, _ = image.shape
            aspect_ratio = h / w  

            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            
            cv2.imshow('MediaPipe Validation', image)
            # ⚠️ 注意：想提早結束請按鍵盤 'q'，絕對不要用滑鼠點 X 關閉視窗！
            if cv2.waitKey(5) & 0xFF == ord('q'):
                print("🛑 偵測到手動中斷，準備進入存檔程序！")
                break

            frame_dict = {"frame": frame_idx, "pose": [], "left_hand": [], "right_hand": []}

            # 身體大關節備案機制
            if results.pose_world_landmarks:
                for lm in results.pose_world_landmarks.landmark:
                    frame_dict["pose"].append({"x": lm.x, "y": lm.z, "z": -lm.y})
            elif results.pose_landmarks:
                for lm in results.pose_landmarks.landmark:
                    frame_dict["pose"].append({
                        "x": (lm.x - 0.5) * 2.0, 
                        "y": lm.z, 
                        "z": -(lm.y - 0.5) * aspect_ratio * 2.0
                    })

            DEPTH_AMPLIFIER = 5.0
            print(f"🚀 成功走到這行！深度增幅器倍率：{DEPTH_AMPLIFIER}")
            # 左手
            if results.left_hand_landmarks:
                wrist = results.left_hand_landmarks.landmark[0]
                for lm in results.left_hand_landmarks.landmark:
                    lx = lm.x - wrist.x
                    ly = (lm.y - wrist.y) * aspect_ratio 
                    lz = lm.z - wrist.z
                    frame_dict["left_hand"].append({"x": lx * 0.4, "y": lz * 0.4 * DEPTH_AMPLIFIER, "z": -ly * 0.4})

            # 右手
            if results.right_hand_landmarks:
                wrist = results.right_hand_landmarks.landmark[0]
                for lm in results.right_hand_landmarks.landmark:
                    lx = lm.x - wrist.x
                    ly = (lm.y - wrist.y) * aspect_ratio
                    lz = lm.z - wrist.z
                    frame_dict["right_hand"].append({"x": lx * 0.4, "y": lz * 0.4 * DEPTH_AMPLIFIER, "z": -ly * 0.4})

            frames_data.append(frame_dict)
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    print("💾 2. 正在將數據寫入硬碟...")
    try:
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(frames_data, f, indent=4)
        print(f"🎉 3. 存檔成功！檔案真正的存放位置在：\n👉 {os.path.abspath(output_json)}")
    except Exception as e:
        print(f"❌ 存檔失敗，請檢查硬碟權限：{e}")

process_video_safe()