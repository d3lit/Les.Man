"""Brand-new MetaHuman Character (no base asset, no rig, no groom) -> set_body_mesh(target) -> fit face -> save."""
import unreal, json, math, traceback
from pathlib import Path
O = r'C:\PROJECTS\les.media\Meta_Dench\conform\v5'
NAME = 'MHC_Denni_bald_v6'
DST = '/Game/Denni/ScanV6'
log = {'name': NAME}
def L(k, v):
    log[k] = v; unreal.log(f'DENNI {k}: {str(v)[:300]}')
    Path(O + rf'\apply_{NAME}.json').write_text(json.dumps(log, indent=1, default=str))
try:
    s = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if unreal.EditorAssetLibrary.does_asset_exist(f'{DST}/{NAME}'): raise RuntimeError('exists')
    fac = [c for c in dir(unreal) if 'MetaHumanCharacter' in c and 'Factory' in c]
    L('factories', fac)
    ch = unreal.AssetToolsHelpers.get_asset_tools().create_asset(NAME, DST, unreal.MetaHumanCharacter, getattr(unreal, fac[0])())
    L('created', str(ch))
    if not s.try_add_object_to_edit(ch): raise RuntimeError('cannot edit')
    L('rigged', getattr(s, 'is_rigged', lambda c: 'n/a')(ch) if hasattr(s, 'is_rigged') else 'n/a')
    tgt = json.load(open(O + r'\target_combined.json')); exp = json.load(open(O + r'\expected_landmarks.json'))
    L('set_body_mesh', s.set_body_mesh(ch, [unreal.Vector3f(*v) for v in tgt], False))
    L('fit_face', s.fit_face_state_from_body_with_eyes_teeth_template(ch, None, None, None, False))
    lm1 = [[v.x, v.y, v.z] for v in s.get_face_landmarks(ch)]
    err = [math.dist(a, b) * 10 for a, b in zip(lm1, exp)]
    L('landmark_err_mm', {'mean': sum(err) / len(err), 'max': max(err)})
    s.commit_body_state(ch); s.commit_face_state(ch)
    s.remove_object_to_edit(ch)
    L('saved', unreal.EditorAssetLibrary.save_loaded_asset(ch, False))
except Exception:
    L('error', traceback.format_exc())
