import unreal, json, traceback
from pathlib import Path
O = r'C:\PROJECTS\les.media\Meta_Dench\conform\v5'
out = {}
try:
    s = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    c = unreal.load_asset('/Game/Denni/SeamFix_20261014/MHC_Denni_SeamFix')
    head = unreal.load_asset('/Game/Denni/SeamFix_20261014/After/MHC_Denni_SeamFix_Head')
    body = unreal.load_asset('/Game/Denni/SeamFix_20261014/After/MHC_Denni_SeamFix_Body')
    out['assets'] = [str(head), str(body)]
    out['add'] = s.try_add_object_to_edit(c)
    code, verts = s.get_mesh_for_body_conforming_from_template(c, body, head, False)
    out['code'] = str(code); out['n'] = len(verts)
    json.dump([[v.x, v.y, v.z] for v in verts], open(O + r'\seamfix_combined.json', 'w'))
    code2, verts2 = s.get_mesh_for_body_conforming_from_template(c, body, None, False)
    out['code_body_only'] = str(code2); out['n_body_only'] = len(verts2)
    hv, ht = unreal.MetaHumanCharacterEditorSubsystem.get_mesh_data_for_conforming(head)
    out['head_sk_conform_verts'] = len(hv)
    out['landmarks'] = [[v.x, v.y, v.z] for v in s.get_face_landmarks(c)]
    s.remove_object_to_edit(c)
except Exception:
    out['error'] = traceback.format_exc()
json.dump(out, open(O + r'\dump_combined.json', 'w'), indent=1)
