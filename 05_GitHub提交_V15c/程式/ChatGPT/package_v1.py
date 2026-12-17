"""Package reproducible code, chosen weights and checked submission, no datasets."""
from solar_v1 import *
import zipfile

def main():
    art=HERE/'artifacts_v1.1.0'
    manifest=json.loads((art/'delivery_manifest_v1.json').read_text(encoding='utf-8'))
    result=json.loads((art/'validation_v1.json').read_text(encoding='utf-8'))
    baseline=json.loads((ART/'validation_v1.json').read_text(encoding='utf-8'))
    submission=Path(manifest['submission'])
    if sha256(submission)!=manifest['sha256']:raise ValueError('Submission digest changed')
    predictions=json.loads(submission.read_text(encoding='utf-8'))
    for key,rows in predictions.items():
        for row in rows:
            poly=as_polygon(row['points'])
            if not poly.is_valid or poly.area<=0:raise ValueError('Invalid output polygon '+key)
            if row['label']!='solar_panel' and not row.get('reason','').strip():raise ValueError('Blank root-cause text '+key)
    lines=['# 太陽能板 v1.1.0 實際執行結果','',f'產出時間：{stamp()}（臺灣時間）','',
        f'建議提交：`{submission.name}`','',f'本機位置：`{submission}`','',
        f'共 {manifest["images"]} 張影像，物件數：`{manifest["objects"]}`；JSON {manifest["bytes"]:,} bytes。',
        '',f'官方格式檢查器結束碼：{manifest["official_format_checker_exit_code"]}。格式通過不代表預測分數達標。','',
        '| 指標 | v1.0.0 | v1.1.0 |','|---|---:|---:|']
    for label in ['solar_panel','crack','hotspot']:
        lines.append(f'| TIoU {label} F1 | {baseline["pooled_group_OOF_localization"][label]["F1"]:.6f} | {result["pooled_group_OOF_localization"][label]["F1"]:.6f} |')
    lines.append(f'| F1_TIoU | {baseline["pooled_group_OOF_localization"]["F1_TIoU"]:.6f} | {result["pooled_group_OOF_localization"]["F1_TIoU"]:.6f} |')
    lines.extend(['','上述為3折官方拍攝群組 OOF 定位分數，並非 Public／Private 分數。特徵與門檻都經內部選模，數值仍有選模偏差。',
        '', '全資料重訓後，另以訓練分數分布將 OOF 操作分位數轉換為實際推論門檻，未使用測試資料擬合。上述 OOF 數字不是此最終模型在獨立資料上的實測結果。',
        '', '正式 F1_TEXT 與正式總分：**未取得**。官方隱藏成因類別與多參考句未公開，沒有把訓練句 proxy 冒充正式文字成績。',
        '', '**目前仍是第一輪可重現基線；跨場景異常辨識仍弱，沒有證據足以聲稱達到前三名。** 可先提交取得實際五項明細，再以最弱項安排下一輪。',
        '',f'輸出門檻：`{manifest["thresholds"]}`。', '',f'SHA256：`{manifest["sha256"]}`。',
        '', '重新訓練：雙擊 `run_v1_1.cmd`；已保存權重推論：雙擊 `predict_v1_1.cmd`。',
        '', '模型、參數、環境、訓練紀錄與詳盡規則研究已一併保存。未代為上傳 AIdea。'])
    (HERE/'RESULTS_v1.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Keep exact local package versions and source checksums.
    packages=['numpy','opencv-python','scikit-learn','scipy','torch','torchvision','timm','shapely','safetensors','threadpoolctl','beautifulsoup4']
    versions={p:importlib.metadata.version(p) for p in packages}
    (HERE/'requirements_v1.txt').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n',encoding='utf-8')
    files=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+list(HERE.glob('*.cmd'))+[HERE/'requirements_v1.txt']
    for p in art.rglob('*'):
        if p.is_file() and not p.name.startswith('features_') and p.name not in ['oof_predictions_v1.json','oof_v1.pkl']:
            files.append(p)
    for name in ['data_audit.json','validation_v1.json','geometry_diagnostic_v1.json','geometry_probe_v1.json','linear_probe_v1.json','invariant_probe_v1.json','camera_pairing_probe_v1.json']:
        p=ART/name
        if p.exists():files.append(p)
    files.extend([submission,submission.with_suffix('.manifest.json')])
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in files}
    save_json(HERE/'package_sha256_v1.json',hashes);files.append(HERE/'package_sha256_v1.json')
    out=ROOT/'產出'/'Chatgpt'/f'solar_v1.1.0_delivery_{stamp()}.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(out) as z:
        error=z.testzip()
        if error:raise ValueError('Bad package member '+error)
    log('PACKAGE',out,out.stat().st_size,'bytes',len(files),'files')
    save_json(HERE/'package_delivery_v1.json',{'package':str(out),'bytes':out.stat().st_size,'sha256':sha256(out),'submission':str(submission),'metrics':result['pooled_group_OOF_localization']})

if __name__=='__main__':main()
