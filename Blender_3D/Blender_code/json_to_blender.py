import bpy
import json
import os

def import_json_cleanly():
    # ⚠️ 這裡的路徑請保持你剛剛測試成功的那個！
    json_path = r"JSON檔案的路徑.json"
    
    if not os.path.exists(json_path):
        print(f"❌ 找不到檔案: {json_path}")
        return
        
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            frames_data = json.load(f)
    except Exception as e:
        print(f"❌ JSON 讀取失敗: {e}")
        return

    # 1. 暴力清理舊點
    objs_to_delete = [obj for obj in bpy.data.objects if obj.type == 'EMPTY' and (obj.name.startswith("L_") or obj.name.startswith("R_"))]
    for obj in objs_to_delete:
        bpy.data.objects.remove(obj, do_unlink=True)

    # 2. 建立點與寫入動畫的輔助函數
    def create_empty(name):
        empty = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(empty)
        empty.empty_display_size = 0.02
        empty.empty_display_type = 'PLAIN_AXES'
        empty.animation_data_create()
        empty.animation_data.action = bpy.data.actions.new(name=f"{name}_Action")
        return empty

    # 3. 生成所有需要的十字線
    trackers = {}
    pose_names = {11: "L_Shoulder", 12: "R_Shoulder", 13: "L_Elbow", 14: "R_Elbow", 15: "L_Wrist", 16: "R_Wrist"}
    
    for idx, name in pose_names.items():
        trackers[name] = create_empty(name)
        
    for i in range(21):
        trackers[f"L_Hand_{i}"] = create_empty(f"L_Hand_{i}")
        trackers[f"R_Hand_{i}"] = create_empty(f"R_Hand_{i}")

    # 4. 把數據一幀一幀塞進去
    for frame_data in frames_data:
        frame_idx = frame_data["frame"]
        
        pose_data = frame_data.get("pose", [])
        if pose_data:
            for mp_idx, name in pose_names.items():
                if mp_idx < len(pose_data):
                    pt = pose_data[mp_idx]
                    obj = trackers[name]
                    obj.location = (pt["x"], pt["y"], pt["z"])
                    obj.keyframe_insert(data_path="location", frame=frame_idx)
                    
        left_data = frame_data.get("left_hand", [])
        if left_data:
            for i in range(min(21, len(left_data))):
                pt = left_data[i]
                obj = trackers[f"L_Hand_{i}"]
                obj.location = (pt["x"], pt["y"], pt["z"])
                obj.keyframe_insert(data_path="location", frame=frame_idx)

        right_data = frame_data.get("right_hand", [])
        if right_data:
            for i in range(min(21, len(right_data))):
                pt = right_data[i]
                obj = trackers[f"R_Hand_{i}"]
                obj.location = (pt["x"], pt["y"], pt["z"])
                obj.keyframe_insert(data_path="location", frame=frame_idx)

    print(f"🎉 成功匯入 {len(frames_data)} 幀數據！請去 3D 視圖看點有沒有在動。")

import_json_cleanly()
