"""Blender (5.x, background): import target OBJ (UE cm, Z-up), convert to Blender metres
with the same mapping v05 used (UE = (bx, -by, bz) * 100), render a textured front portrait
and export FBX for UE."""
import bpy, json, math, sys
from mathutils import Matrix, Vector
D = r"C:\PROJECTS\les.media\Meta_Dench\conform\scan_v1"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=D + r"\target_head_ue.obj", forward_axis='Y', up_axis='Z')
ob = bpy.context.selected_objects[0]
ob.name = "denni_scan_v1"
ob.data.transform(Matrix.Diagonal((0.01, -0.01, 0.01, 1.0)))
ob.data.flip_normals()
ob.data.update()
vs = [ob.matrix_world @ v.co for v in ob.data.vertices]
mn = [min(v[i] for v in vs) for i in range(3)]; mx = [max(v[i] for v in vs) for i in range(3)]
nose = min(vs, key=lambda v: v.y)  # face looks -Y in Blender
eye_z = nose.z + 0.03
cam_loc = Vector((nose.x, nose.y - 0.75, eye_z)); target = Vector((nose.x, nose.y + 0.4, eye_z))
cam_data = bpy.data.cameras.new("cam"); cam_data.sensor_fit = 'HORIZONTAL'; cam_data.angle = math.radians(30)
cam = bpy.data.objects.new("cam", cam_data); bpy.context.scene.collection.objects.link(cam)
cam.location = cam_loc; cam.rotation_euler = (math.pi / 2, 0, 0)
sc = bpy.context.scene; sc.camera = cam
sc.render.engine = 'BLENDER_WORKBENCH'
sc.display.shading.light = 'FLAT'; sc.display.shading.color_type = 'TEXTURE'
sc.render.resolution_x = sc.render.resolution_y = 1024; sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w") if sc.world is None else sc.world
sc.render.filepath = D + r"\portrait_scan_v1.png"
bpy.ops.render.render(write_still=True)
json.dump({"bbox_min": list(mn), "bbox_max": list(mx), "nose": list(nose), "front_sign_y": -1,
           "cam_loc": list(cam_loc), "target": list(target), "fov_deg": 30, "res": 1024},
          open(D + r"\portrait_cam_scan_v1.json", "w"), indent=1)
bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.export_scene.fbx(filepath=D + r"\denni_scan_v1.fbx", use_selection=True, object_types={'MESH'})
print("DENNI_BLENDER_OK", mn, mx, list(nose))
