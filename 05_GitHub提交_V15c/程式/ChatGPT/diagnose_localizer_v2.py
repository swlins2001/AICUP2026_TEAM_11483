"""Early held-out geometry diagnostics for completed localization folds."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import solar_v1 as common
from solar_v2_data import ART,prepare
from solar_v2 import MODS,geom_score_case

if __name__=='__main__':
    index=prepare();maps=np.load(ART/'oof_seg_probability.npy',mmap_mode='r')
    done=[f for f in range(3) if (ART/'models'/f'seg_fold{f}.done.json').exists()]
    assert done
    out={}
    for mod in MODS:
        subset=[]
        for group in sorted({m['group'] for m in index['frames'] if m['fold'] in done}):
            ids=[i for i,m in enumerate(index['frames']) if m['mod']==mod and m['group']==group and m['fold'] in done]
            subset.extend(np.random.default_rng(20261111).choice(ids,min(12,len(ids)),replace=False).tolist())
        out[mod]=[]
        for cfg in [{'method':'old','threshold':0.},{'method':'direct','threshold':.55},{'method':'hybrid','threshold':.55},{'method':'hybrid','threshold':.70}]:
            with ThreadPoolExecutor(max_workers=4) as pool:
                stats=list(pool.map(geom_score_case,[(index['frames'][i],maps[i],cfg) for i in subset]))
            met=common.aggregate(stats)['solar_panel'];out[mod].append({'config':cfg,'metric':met});common.log(mod,cfg,met)
    common.save_json(ART/'localizer_early_diagnostic_v2.json',{'folds':done,'scores':out})
