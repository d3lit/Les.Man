import unreal, json, traceback
from pathlib import Path
O = r'C:\PROJECTS\les.media\Meta_Dench\conform\v5'
NAME = 'MHC_Denni_bald_v7'; DST = '/Game/Denni/ScanV6'
log = {}
def L(k, v):
    log[k] = v; Path(O + r'\v7_a.json').write_text(json.dumps(log, indent=1, default=str))
try:
    s = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    p = f'{DST}/{NAME}'
    ch = unreal.load_asset(p) if unreal.EditorAssetLibrary.does_asset_exist(p) else \
        unreal.AssetToolsHelpers.get_asset_tools().create_asset(NAME, DST, unreal.MetaHumanCharacter, unreal.MetaHumanCharacterFactoryNew())
    s.try_add_object_to_edit(ch)
    bc = s.get_body_constraints(ch)
    for c in bc:
        if str(c.name) == 'Height': c.target_measurement = 181.0; c.is_active = True
    s.set_body_constraints(ch, bc)
    L('height', [c.target_measurement for c in s.get_body_constraints(ch) if str(c.name) == 'Height'])
    r = s.get_mesh_for_body_conforming(ch)
    L('type', str(type(r)) + ' ' + str(r)[:200] if not isinstance(r, (list, tuple)) else str(type(r)) + str(len(r)))
    verts = r[-1] if isinstance(r, tuple) else r
    json.dump([[v.x, v.y, v.z] for v in verts], open(O + r'\v7_param_combined.json', 'w'))
    L('n', len(verts))
    s.commit_body_state(ch); s.remove_object_to_edit(ch)
    L('saved', unreal.EditorAssetLibrary.save_loaded_asset(ch, False))
except Exception:
    L('error', traceback.format_exc())
