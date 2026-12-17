"""Training-only diagnostics; never changes test predictions."""
from solar_v1 import *

def main():
    cv2.setNumThreads(1)
    with open(ART/'features_train.pkl','rb') as f:obj=pickle.load(f)
    summary={}
    for mod in ['EO','IR']:
        ms=[m for m in obj['meta'] if m['key'].split('/')[1]==mod]
        counts=collections.Counter(v for m in ms for v in m['labels'])
        oracle=[]
        for m in ms:
            pred=[{'label':l if l!='ignore' else 'solar_panel','points':p} for p,l in zip(m['points'],m['labels'])]
            oracle.append(tiou_stats(m['gt'],pred))
        result=aggregate(oracle)
        summary[mod]={'detected_modules':sum(len(m['points']) for m in ms),'GT_modules':sum(len(m['gt']) for m in ms),'candidate_matches':dict(counts),'oracle_candidate_label_localization':result}
        log(mod,summary[mod])
    save_json(ART/'geometry_diagnostic_v1.json',summary)

if __name__=='__main__':main()
