"""Apply the target head as the character's neutral combined mesh (recipe of v10-v12):
set_body_mesh(combined target) -> fit_face_state_from_body_with_eyes_teeth_* -> commit -> save.
Works on a fresh duplicate of SeamFix. Verifies MH face landmarks against the expected target landmarks."""
import unreal, json, math, traceback, sys
from pathlib import Path
O = r'C:\PROJECTS\les.media\Meta_Dench\conform\v5'
NAME = sys.argv[1] if len(sys.argv) > 1 else 'MHC_Denni_scan_v5b'
EYES = sys.argv[2] if len(sys.argv) > 2 else 'none'      # none | dna
DST = '/Game/Denni/ScanV5'
log = {'name': NAME, 'eyes': EYES}
def L(k, v):
    log[k] = v; unreal.log(f'DENNI {k}: {str(v)[:300]}')
    Path(O + rf'\apply_{NAME}.json').write_text(json.dumps(log, indent=1, default=str))
try:
    s = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if unreal.EditorAssetLibrary.does_asset_exist(f'{DST}/{NAME}'): raise RuntimeError('exists')
    base = unreal.load_asset('/Game/Denni/SeamFix_20261014/MHC_Denni_SeamFix')
    ch = unreal.AssetToolsHelpers.get_asset_tools().duplicate_asset(NAME, DST, base)
    if not s.try_add_object_to_edit(ch): raise RuntimeError('cannot edit')
    tgt = json.load(open(O + r'\target_combined.json')); exp = json.load(open(O + r'\expected_landmarks.json'))
    lm0 = [[v.x, v.y, v.z] for v in s.get_face_landmarks(ch)]
    L('set_body_mesh', s.set_body_mesh(ch, [unreal.Vector3f(*v) for v in tgt], False))
    if EYES == 'dna':
        ok = s.fit_face_state_from_body_with_eyes_teeth_dna(ch, r'C:\PROJECTS\les.media\Meta_Dench\work\fullrig_dimplefold\dcc_20261013_224651\MHC_Denni_DimpleFold\head.dna')
    else:
        ok = s.fit_face_state_from_body_with_eyes_teeth_template(ch, None, None, None, False)
    L('fit_face', ok)
    lm1 = [[v.x, v.y, v.z] for v in s.get_face_landmarks(ch)]
    err = [math.dist(a, b) * 10 for a, b in zip(lm1, exp)]
    mv = [math.dist(a, b) * 10 for a, b in zip(lm1, lm0)]
    L('landmark_err_mm', {'mean': sum(err) / len(err), 'p90': sorted(err)[int(.9 * len(err))], 'max': max(err), 'moved_mean': sum(mv) / len(mv)})
    L('landmark_err_each', [round(e, 2) for e in err])
    s.commit_body_state(ch); s.commit_face_state(ch)
    s.remove_object_to_edit(ch)
    L('saved', unreal.EditorAssetLibrary.save_loaded_asset(ch, False))
except Exception:
    L('error', traceback.format_exc())
