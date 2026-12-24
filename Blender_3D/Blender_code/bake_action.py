import bpy

def bake_and_save_action(action_name="Sign_Motion"):
    armature_name = "Armature"
    armature = bpy.data.objects.get(armature_name)
    
    if not armature:
        print(f"找不到名為 {armature_name} 的骨架！")
        return
    
    # 1. 強制切換模式，確保選取狀態乾淨
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
        
    bpy.ops.object.select_all(action='DESELECT')
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    
    # 2. 切換到姿勢模式 (Pose Mode) 並全選所有骨頭
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.select_all(action='SELECT')
    
    # 3. 🧠 智慧偵測：自動去抓左手特徵點的動畫長度，決定烘焙的起止影格
    ref_obj = bpy.data.objects.get("L_Hand_0")
    if ref_obj and ref_obj.animation_data and ref_obj.animation_data.action:
        f_start = int(ref_obj.animation_data.action.frame_range[0])
        f_end = int(ref_obj.animation_data.action.frame_range[1])
    else:
        # 如果找不到特徵點動作，就退而求其次使用 Blender 場景目前的設定值
        f_start = bpy.context.scene.frame_start
        f_end = bpy.context.scene.frame_end
        
    print(f"🎬 偵測到動作長度，開始烘焙：第 {f_start} 幀 至 第 {f_end} 幀...")
    
    # 4. 🚀 執行核心烘焙 API (修正版)
    bpy.ops.nla.bake(
        frame_start=f_start,
        frame_end=f_end,
        step=1,
        only_selected=False,     # 烘焙整隻角色的所有骨頭
        visual_keying=True,      # 🌟 關鍵：將約束器的拉扯視覺結果，轉換成骨頭自己的旋轉數值
        clear_constraints=True,  # 🌟 關鍵：烘焙完成後，全自動把約束器扒乾淨，放骨頭自由
        clear_parents=False,
        bake_types={'POSE'}      # 只要留這行，Blender 就知道只要烘焙骨頭了！
    )
    
    # 5. 🛡️ 封裝進保險箱：重新命名動作，並點亮 Fake User 盾牌
    if armature.animation_data and armature.animation_data.action:
        new_action = armature.animation_data.action
        new_action.name = action_name
        new_action.use_fake_user = True  # 🌟 關鍵：這行等於點亮「盾牌 🛡️」，防止沒被使用時被 Blender 自動清空
        print(f"🎉 烘焙大成功！動作已儲存為：【 {action_name} 】，並已安全鎖進動畫庫中！")
        
        # 烘焙完自動回到物件模式，方便觀察
        bpy.ops.object.mode_set(mode='OBJECT')
    else:
        print("⚠️ 烘焙程序已結束，但似乎沒有成功生成 Action 動畫檔，請檢查骨頭選取狀態。")

# ==========================================
# 🌟 每次要存新單字時，在這裡修改名稱即可！
# ==========================================
action_word_name = "動作名稱" 
bake_and_save_action(action_word_name)