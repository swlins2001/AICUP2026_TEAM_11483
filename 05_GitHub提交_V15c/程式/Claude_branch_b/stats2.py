import json,csv,collections
g={r["frame_id"]:r["group"] for r in csv.DictReader(open(r"資料/test/SolarDefectDataset_supplement/train_groups.csv",encoding="utf-8"))}
print(collections.Counter(g.values()))
root=r"資料/Train/9_16_train_set/train"
for mod in ["IR","EO"]:
  st=collections.defaultdict(lambda: collections.Counter())
  for fid,grp in g.items():
    d=json.load(open(f"{root}/{mod}/label/{fid}.json",encoding="utf-8"))
    st[grp]["img"]+=1
    for s in d["shapes"]: st[grp][s["label"]]+=1
  for k in sorted(st): print(mod,k,dict(st[k]))
