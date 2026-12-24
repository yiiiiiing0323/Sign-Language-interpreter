import bpy

def setup_perfect_fingers_pipeline():
    armature_name = "Armature"
    armature = bpy.data.objects.get(armature_name)
    if not armature:
        print("⚠️ 找不到 VRM 骨架 (Armature)！")
        return

    # 1. 徹底清除舊約束器
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='POSE')
    for bone in armature.pose.bones:
        for c in reversed(bone.constraints):
            bone.constraints.remove(c)
    bpy.ops.object.mode_set(mode='OBJECT')

    # 2. 建立空間箱子（這次手腕箱子不直接綁骨頭了！）
    def create_box(name):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        box = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(box)
        box.empty_display_type = 'CUBE'
        return box

    body_box = create_box("JSON_Master_Body_Box")
    body_box.empty_display_size = 0.3
    
    vrm_l_box = create_box("JSON_L_Wrist_Box")
    vrm_l_box.empty_display_size = 0.05
    vrm_r_box = create_box("JSON_R_Wrist_Box")
    vrm_r_box.empty_display_size = 0.05

    # ✨ 關鍵修復：手腕箱子認大箱子為父級（繼承放大倍率與乾淨的旋轉）
    vrm_l_box.parent = body_box
    vrm_r_box.parent = body_box

    # ✨ 關鍵修復：用約束器讓它「吸」在手腕上，不繼承旋轉
    c_l = vrm_l_box.constraints.new('COPY_LOCATION')
    c_l.target = armature
    c_l.subtarget = "J_Bip_L_Hand"
    
    c_r = vrm_r_box.constraints.new('COPY_LOCATION')
    c_r.target = armature
    c_r.subtarget = "J_Bip_R_Hand"

    # 3. 自動打包裝箱
    for obj in bpy.data.objects:
        if obj.type == 'EMPTY':
            if obj.name.startswith("L_Hand_"):
                obj.parent = vrm_l_box
                obj.matrix_parent_inverse.identity()
            elif obj.name.startswith("R_Hand_"):
                obj.parent = vrm_r_box
                obj.matrix_parent_inverse.identity()
            elif obj.name in ["L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Shoulder", "R_Shoulder"]:
                obj.parent = body_box
                obj.matrix_parent_inverse.identity()

    # 4. 強制 100% 牽線對接
    bone_mapping = {
        "J_Bip_L_UpperArm": "L_Elbow", "J_Bip_L_LowerArm": "L_Wrist",
        "J_Bip_R_UpperArm": "R_Elbow", "J_Bip_R_LowerArm": "R_Wrist",
        
        "J_Bip_L_Thumb1": "L_Hand_2", "J_Bip_L_Thumb2": "L_Hand_3", "J_Bip_L_Thumb3": "L_Hand_4",
        "J_Bip_L_Index1": "L_Hand_6", "J_Bip_L_Index2": "L_Hand_7", "J_Bip_L_Index3": "L_Hand_8",
        "J_Bip_L_Middle1": "L_Hand_10", "J_Bip_L_Middle2": "L_Hand_11", "J_Bip_L_Middle3": "L_Hand_12",
        "J_Bip_L_Ring1": "L_Hand_14", "J_Bip_L_Ring2": "L_Hand_15", "J_Bip_L_Ring3": "L_Hand_16",
        "J_Bip_L_Little1": "L_Hand_18", "J_Bip_L_Little2": "L_Hand_19", "J_Bip_L_Little3": "L_Hand_20",
        
        "J_Bip_R_Thumb1": "R_Hand_2", "J_Bip_R_Thumb2": "R_Hand_3", "J_Bip_R_Thumb3": "R_Hand_4",
        "J_Bip_R_Index1": "R_Hand_6", "J_Bip_R_Index2": "R_Hand_7", "J_Bip_R_Index3": "R_Hand_8",
        "J_Bip_R_Middle1": "R_Hand_10", "J_Bip_R_Middle2": "R_Hand_11", "J_Bip_R_Middle3": "R_Hand_12",
        "J_Bip_R_Ring1": "R_Hand_14", "J_Bip_R_Ring2": "R_Hand_15", "J_Bip_R_Ring3": "R_Hand_16",
        "J_Bip_R_Little1": "R_Hand_18", "J_Bip_R_Little2": "R_Hand_19", "J_Bip_R_Little3": "R_Hand_20"
    }

    bpy.ops.object.mode_set(mode='POSE')
    count = 0
    for vrm_bone, target_name in bone_mapping.items():
        pose_bone = armature.pose.bones.get(vrm_bone)
        target_obj = bpy.data.objects.get(target_name)
        if pose_bone and target_obj:
            constraint = pose_bone.constraints.new('DAMPED_TRACK')
            constraint.target = target_obj
            constraint.track_axis = 'TRACK_Y'
            constraint.influence = 1.0
            count += 1

    # 自動選取大箱子方便縮放
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    body_box.select_set(True)
    bpy.context.view_layer.objects.active = body_box
    
    print(f"🎉 完美手指管線建立成功！共接上 {count} 根骨頭！")

setup_perfect_fingers_pipeline()
