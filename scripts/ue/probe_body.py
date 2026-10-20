import unreal, json
s = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
out = {'sub': [m for m in dir(s) if not m.startswith('_')]}
ch = unreal.load_asset('/Game/Denni/ScanV6/MHC_Denni_bald_v6')
s.try_add_object_to_edit(ch)
for m in ['get_body_constraints', 'get_body_state', 'get_measurements']:
    if hasattr(s, m):
        try: out[m] = str(getattr(s, m)(ch))[:4000]
        except Exception as e: out[m] = 'ERR ' + str(e)
try:
    bc = s.get_body_constraints(ch)
    out['constraints'] = [[str(c.name), c.target_measurement, c.is_active, c.min_measurement, c.max_measurement] for c in bc]
except Exception as e: out['cons_err'] = str(e)
out['ch_props'] = [m for m in dir(ch) if not m.startswith('_')]
json.dump(out, open(r'C:\PROJECTS\les.media\Meta_Dench\conform\v5\probe_body.json', 'w'), indent=1)
