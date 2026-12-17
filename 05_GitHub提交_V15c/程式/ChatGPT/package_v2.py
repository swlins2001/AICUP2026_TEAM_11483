"""Bundle the validated v2 result, exact checkpoints, code and audit evidence."""
from __future__ import annotations
import collections,importlib.metadata,json,os,zipfile
from pathlib import Path
from shapely.geometry import Polygon
import solar_v1 as common
from solar_v2_data import ART,HERE,ROOT,paths

def main():
    m=json.loads((ART/'delivery_manifest_v2.json').read_text(encoding='utf-8'));sub=Path(m['submission'])
    if common.sha256(sub)!=m['sha256']:raise ValueError('Submission digest mismatch')
    pred=json.loads(sub.read_text(encoding='utf-8'));keys=paths()[-1]
    if set(pred)!=set(keys) or m['official_format_checker_exit_code']!=0:raise ValueError('Submission not verified')
    counts=collections.Counter()
    for key,rows in pred.items():
        for row in rows:
            p=Polygon(row['points']);counts[row['label']]+=1
            if not p.is_valid or p.area<=0:raise ValueError('Invalid polygon '+key)
            if row['label']!='solar_panel' and not row.get('reason','').strip():raise ValueError('Missing defect reason '+key)
    if any(counts[c]==0 for c in common.CLASSES):raise ValueError('One of the target classes is absent; investigate before delivery')
    v=json.loads((ART/'validation_v2.json').read_text(encoding='utf-8'));base=json.loads((ART/'matched_fold_baseline_v1_1.json').read_text(encoding='utf-8'))['pooled_group_OOF_localization']
    g=json.loads((ART/'geometry_selection_v2.json').read_text(encoding='utf-8'))
    a=json.loads((ART/'cleaning_report_v2.json').read_text(encoding='utf-8'))['summary'];new=v['pooled_group_OOF_localization']
    results=['# v2.0.0 實際驗證與交付','',f'**上傳檔案：** `{sub.name}`','',f'位置：`{sub}`','',
        f'官方格式檢查通過，完整涵蓋 {len(pred):,} 張影像、{sum(counts.values()):,} 個有效多邊形，根因欄位已確認。','',
        f'提交物件：正常 {counts["solar_panel"]:,}、裂損 {counts["crack"]:,}、熱斑 {counts["hotspot"]:,}。','',
        '前版 Public 成績 0.1321394、排名 200/211，來自使用者提供的評分畫面。新版尚未上傳，以下為本機相同三折群組的定位比較：','',
        '| TIoU 指標 | v1.1.0 同分折重測 | v2.0.0 |','|---|---:|---:|']
    for label,title in [('solar_panel','正常模組'),('crack','裂損'),('hotspot','熱斑')]:
        results.append(f'| {title} F1 | {base[label]["F1"]:.6f} | {new[label]["F1"]:.6f} |')
    results.append(f'| **定位 F1_TIoU** | **{base["F1_TIoU"]:.6f}** | **{new["F1_TIoU"]:.6f}** |')
    results+=['','本機定位分數與 Public 正式總分口徑不同。官方文字參考資料未公開，沒有在本機估計正式 BERTScore 或名次。','',
        '## 清理結果','',f'- 檢查影像 {a["images"]:,} 張；可用訓練類別數量：`{a["eligible_training_classes"]}`。',
        f'- 逐筆修正：`{a["issue_counts"]}`。完全重複影格：{len(a["exact_duplicate_frames"])}；完全相同裁切但標註相反的集合：{a["exact_conflicting_crop_sets"]}。',
        '- 訓練裁切 144×224；訓練座標修復與裁切不改動原始驗證標註。','',
        '## 實際採用的架構與驗證','',
        '| 模態 | 選用定位法 | 定位驗證：舊輪廓 → 採用方式 | 鄰近模組分支比重 | 異常門檻 |','|---|---|---|---:|---:|']
    for mod in ['EO','IR']:
        chosen=g['scores'][mod]['best'];old=g['scores'][mod]['variants'][0]['F1'];cfg=chosen['config']
        results.append(f'| {mod} | {cfg["method"]} / {cfg["threshold"]} | {old:.4f} → {chosen["F1"]:.4f} | {v["context_weights"][mod]:.2f} | {v["thresholds"][mod]:.2f} |')
    results+=['','定位法對照為群組留出抽樣影像的類別無關定位 F1；上方全流程表納入瑕疵類別判斷。','',
        f'- EO 根因類型配對數：`{v["EO"]["selected"]["matches_by_derived_cause"]}`。',
        f'- IR 根因類型配對數：`{v["IR"]["selected"]["matches_by_derived_cause"]}`。',
        '- 分折與挑選參數見 `validation_v2.json`；所有正式測試預測由模型自動生成。','',
        f'SHA256：`{m["sha256"]}`。','',
        '要重跑使用 `run_v2.cmd`，已有權重只做推論用 `predict_v2.cmd`。']
    results+=['','## 根因診斷限制','']
    for mod in ['EO','IR']:
        s=v[mod]['selected'];n=sum(s['matches_by_derived_cause'].values());k=sum(s['correct_subtype_by_derived_cause'].values())
        results.append(f'- {mod}：留組定位已配對 {n} 個異常，其中 {k} 個衍生根因子類判斷吻合。')
    results+=['','部分根因高度集中在單一拍攝群組，留組時模型沒有看到該類樣本。衍生子類的精確吻合與官方 BERTScore 不同，但這是新版仍需改善的環節。']
    (HERE/'RESULTS_v2.md').write_text('\n'.join(results)+'\n',encoding='utf-8')
    versions={p:importlib.metadata.version(p) for p in ['numpy','opencv-python','scipy','scikit-learn','threadpoolctl','torch','torchvision','timm','safetensors','shapely']}
    (HERE/'requirements_v2.txt').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n',encoding='utf-8')
    files=[HERE/n for n in ['solar_v2.py','solar_v2_data.py','solar_v2_net.py','solar_v2_seg.py','solar_v2_thermal.py','solar_v1.py','solar_v1_1.py','probe_geometry_v1.py',
                           'train_classifiers_v2.py','diagnose_localizer_v2.py','benchmark_v1_in_v2_folds.py','package_v2.py','run_v2.cmd','predict_v2.cmd','README_v2.md','RESULTS_v2.md','requirements_v2.txt']]
    files.extend([sub,sub.with_suffix('.manifest.json')])
    for p in ART.iterdir():
        if p.is_file() and p.name not in ['index_v2.json','train_frames.ready.json'] and not p.name.startswith(('oof_pipeline_EO_fold','oof_pipeline_IR_fold')) and p.suffix in ['.json','.log','.txt','.pkl','.npz']:
            files.append(p)
    for p in (ART/'models').iterdir():
        if p.is_file() and (p.name.endswith('.done.json') or (p.suffix=='.pt' and not p.name.endswith('.last.pt'))):files.append(p)
    external=HERE/'artifacts_v1.1.0/external/efficientnet_b0.ra_in1k.safetensors'
    if not external.exists():external=ART/'external/efficientnet_b0.ra_in1k.safetensors'
    artifacts={p:str(p.relative_to(ROOT)) for p in files}
    artifacts[external]=str((ART/'external'/external.name).relative_to(ROOT))
    dist=importlib.metadata.distribution('timm')
    for p in dist.files or []:
        if p.name.upper()=='LICENSE' and 'dist-info' in str(p):
            artifacts[Path(dist.locate_file(p))]=str((ART/'external/LICENSE-timm.txt').relative_to(ROOT));break
    checksum=ART/'package_sha256_v2.json';common.save_json(checksum,{name:common.sha256(p) for p,name in artifacts.items()});artifacts[checksum]=str(checksum.relative_to(ROOT))
    dest=ROOT/'產出'/'ChatGPT'/f'solar_v2.0.0_delivery_{common.stamp()}.zip';tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in sorted(artifacts.items(),key=lambda x:x[1]):z.write(p,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP integrity verification failed')
    os.replace(tmp,dest)
    common.save_json(HERE/'package_delivery_v2.json',{'package':str(dest),'bytes':dest.stat().st_size,'sha256':common.sha256(dest),'submission':str(sub),'metrics':new,'previous_matched_fold':base,'counts':dict(counts)})
    common.log('PACKAGE',dest,dest.stat().st_size,'bytes',len(artifacts),'files')

if __name__=='__main__':main()
