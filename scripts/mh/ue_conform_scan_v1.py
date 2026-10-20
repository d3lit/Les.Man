"""UE 5.8 commandlet: new MetaHuman Character from the scan-based GNM head (HEAD_ONLY conform).
Adapted from conform/ue_conform.py (v05). Mesh is already in MetaHuman head space (cm), so no K/T remap.
Creates /Game/Denni/ScanV1/MHC_Denni_scan_v1 — existing characters are not touched."""
import unreal, json, itertools, traceback
from pathlib import Path
C = r'C:\PROJECTS\les.media\Meta_Dench\conform\scan_v1'
log = {}
def L(k, v):
    log[k] = v; unreal.log(f'DENNI {k}: {v}')
    Path(C + r'\ue_conform_scan_v1.json').write_text(json.dumps(log, indent=1, default=str))
try:
    info = json.load(open(C + r'\portrait_cam_scan_v1.json'))
    t = unreal.AssetImportTask(); t.filename = C + r'\denni_scan_v1.fbx'
    t.destination_path = '/Game/Denni/ScanV1'; t.destination_name = 'SM_denni_scan_v1'
    t.automated = True; t.replace_existing = True; t.save = True
    opt = unreal.FbxImportUI(); opt.import_mesh = True; opt.import_as_skeletal = False
    opt.import_materials = False; opt.import_textures = False
    opt.static_mesh_import_data.combine_meshes = True
    t.options = opt
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    sm = unreal.load_asset('/Game/Denni/ScanV1/SM_denni_scan_v1'); L('mesh', str(sm))
    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    verts, idx, *_ = sub.get_mesh_data_for_conforming(sm); L('verts', len(verts))
    P = [(v.x, v.y, v.z) for v in verts]
    mn = [min(p[i] for p in P) for i in range(3)]; mx = [max(p[i] for p in P) for i in range(3)]
    L('ue_bbox', [mn, mx])
    bmn, bmx = info['bbox_min'], info['bbox_max']
    best = None  # Blender->UE axis mapping, verified by bbox + nose (same method as v05)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            mp = lambda b: [signs[i] * b[perm[i]] for i in range(3)]
            a = mp(bmn); b = mp(bmx); lo = [min(a[i], b[i]) for i in range(3)]; hi = [max(a[i], b[i]) for i in range(3)]
            ext_b = [hi[i] - lo[i] for i in range(3)]; ext_u = [mx[i] - mn[i] for i in range(3)]
            s = sum(ext_u) / sum(ext_b); off = [mn[i] - s * lo[i] for i in range(3)]
            err = sum(abs(ext_u[i] - s * ext_b[i]) for i in range(3))
            nose = [s * v + o for v, o in zip(mp(info['nose']), off)]
            dn = min(sum((p[i] - nose[i]) ** 2 for i in range(3)) for p in P) ** .5
            if best is None or err + dn < best[0]: best = (err + dn, perm, signs, s, off)
    score, perm, signs, s, off = best; L('mapping', [score, perm, signs, s, off])
    M = lambda b: unreal.Vector(*[signs[i] * s * b[perm[i]] + off[i] for i in range(3)])
    verts = [unreal.Vector3f(v.x, v.y, v.z) for v in verts]
    cam = M(info['cam_loc']); tgt = M(info['target'])
    rot = unreal.MathLibrary.find_look_at_rotation(cam, tgt); L('cam', [str(cam), str(rot)])
    size, pix = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(C + r'\portrait_scan_v1.png')
    res = sub.track_face_landmarks_from_image(pix, size.x, size.y)
    if isinstance(res, tuple) and len(res) == 1: res = res[0]
    L('curves', len(res) if res else 0)
    path = '/Game/Denni/ScanV1/MHC_Denni_scan_v1'
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        raise RuntimeError('target asset already exists, refusing to overwrite: ' + path)
    ch = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        asset_name='MHC_Denni_scan_v1', package_path='/Game/Denni/ScanV1', asset_class=unreal.MetaHumanCharacter,
        factory=unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew))
    if not sub.try_add_object_to_edit(ch): raise RuntimeError('cannot edit')
    try:
        p = unreal.ConformTargetParams()
        p.conform_target_mesh.target_parts_type = unreal.TargetPartsType.HEAD_ONLY
        p.conform_target_mesh.head_vertices = verts; p.conform_target_mesh.head_vertex_indices = idx
        p.auto_solve = True
        p.body_conform_solve_settings.pipeline_name = 'head_only'
        vi = unreal.MinimalViewInfo(); vi.location = cam; vi.rotation = rot; vi.fov = float(info['fov_deg'])
        vi.aspect_ratio = size.x / size.y; vi.projection_mode = unreal.CameraProjectionMode.PERSPECTIVE
        if res: p.curve_tracking_points = res
        p.camera_view_info = vi; p.image_size = size
        key = unreal.MetaHumanCharacterTargetMeshKey(); key.head_mesh = sm
        L('conform', sub.conform_to_target_meshes(ch, key, p))
        try: sub.commit_face_state(ch)
        except Exception as e: L('commit_face_state', repr(e))
        # geometry dump for verification (same format as seam/geo_*.json)
        try:
            gp = unreal.MetaHumanGeometryExportParams(); gp.set_editor_property('project_path', '/Game/Denni/ScanV1/Export')
            gp.set_editor_property('head_skeletal_mesh', True); gp.set_editor_property('body_skeletal_mesh', False)
            unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(ch, gp)
            out = {}
            for a in unreal.EditorAssetLibrary.list_assets('/Game/Denni/ScanV1/Export', recursive=True):
                m = unreal.load_asset(a)
                if isinstance(m, unreal.SkeletalMesh):
                    v2, t2 = unreal.MetaHumanCharacterEditorSubsystem.get_mesh_data_for_conforming(m)
                    out['face'] = {'v': [[x.x, x.y, x.z] for x in v2], 't': list(t2), 'asset': a}
            json.dump(out, open(C + r'\geo_scan_v1.json', 'w')); L('geo_dump', {k: len(v['v']) for k, v in out.items()})
        except Exception: L('geo_dump_error', traceback.format_exc())
    finally:
        sub.remove_object_to_edit(ch)
    L('saved', unreal.EditorAssetLibrary.save_loaded_asset(ch))
except Exception:
    L('error', traceback.format_exc())
