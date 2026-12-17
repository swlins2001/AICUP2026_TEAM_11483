"""Verify and package the checked v5 result and its training record."""
from pathlib import Path
import os
import zipfile

import solar_v1 as common
import solar_v4 as v4
from solar_v3 import HERE, ROOT, read_json
from solar_v5 import ART, MODS, VERSION


def package():
    meta=ART/'delivery_manifest_v5.json'
    m=read_json(meta)
    r=read_json(ART/'validation_v5.json')
    source=Path(m['submission'])
    if m['official_format_checker_exit_code']!=0 or common.sha256(source)!=m['sha256']:
        raise ValueError('Submission verification failed')
    new=read_json(source)
    old=read_json(Path(read_json(v4.ART/'delivery_manifest_v4.json')['submission']))
    if set(old)!=set(new) or len(new)!=1392:
        raise ValueError('Unexpected test keys')
    for key in new:
        if len(old[key])!=len(new[key]) or any(a['points']!=b['points'] for a,b in zip(old[key],new[key])):
            raise ValueError(f'Polygon identity changed on {key}')
        if any(p['label']!='solar_panel' and not p.get('reason','').strip() for p in new[key]):
            raise ValueError(f'Missing defect reason on {key}')
    lines=[f'# SolarDefect {VERSION}', '', f'提交檔 `{source.name}`', '',
           f'官方格式檢查通過，涵蓋 {m["images"]:,} 張影像。類別數量 `{m["objects"]}`。', '',
           'v4 Public 實測 0.7006047（98／217），F1_TEXT 1.0。', '',
           '| 指標 | v4 Public | v4 本機留組 | v5 本機留組 |','|---|---:|---:|---:|']
    for key,title,public in [('solar_panel','正常板',.88034),('crack','裂紋',.56271),('hotspot','熱點',.27382)]:
        lines.append(f'| {title} TIoU | {public:.5f} | {r["baseline"][key]["F1"]:.6f} | {r["selected"][key]["F1"]:.6f} |')
    lines += [f'| F1_TIoU | 0.57229 | {r["baseline"]["F1_TIoU"]:.6f} | {r["selected"]["F1_TIoU"]:.6f} |', '',
              '沿用相同留組資料選參數及比較候選組合，可能有模型選擇偏差。v5 公榜與文字得分以平台評分為準。', '',
              '## 訓練與選擇', '', '將模組透視校正後，分別取全板、內部、邊緣和角落的對比與峰值特徵。'
              '可見光另用高頻去格紋殘差與對角紋理能量，紅外使用灰階差異及鄰板參考。', '',
              '用 RootSIFT 局部特徵找候選影格，經仿射、重疊區域相關性和多邊形一對一驗證後才加入配對。'
              '留組配對限於同一 fold，測試配對限於官方測試影像。', '',
              '| 模態 | 留組嚴格 → 擴大配對數 | 擴大圖跨組數 | 採用圖 | 分支及權重 | 門檻 | 新增異常 | 撤回異常 |',
              '|---|---:|---:|---|---|---:|---:|---:|']
    for mod in MODS:
        t,c,a=r[mod],m['settings'][mod],m['audit'][mod]
        lines.append(f'| {mod} | {t["strict_pairs"]:,} → {t["wide_pairs"]:,} | {t["cross_group_pairs"]} | '
                     f'{c["graph"]} | {c["branch"]} {c["weight"]:.2f} | {c["threshold"]:.2f} | {a["promoted"]} | {a["demoted"]} |')
    lines += ['', '紅外另比較局部訊號補判、按模組像素尺度調整門檻，以及按畫面級異常分數調整門檻。實際參數見 `validation_v5.json` 與提交 manifest。', '',
              '## 重跑', '', '解壓縮到太陽能板專案根目錄，使用官方影像與本機既有 v2 至 v4 程式、權重、索引與提交檔。'
              '執行 `run_v5.cmd predict` 重建提交，執行 `run_v5.cmd all` 重跑訓練、留組評分、推論和打包。', '',
              f'提交 SHA-256 `{m["sha256"]}`', '',
              '可參考 [無人機紅外與可見光光電模組檢測研究](https://doi.org/10.1016/j.enconman.2022.116495)。']
    readme=HERE/'README_v5.md'
    readme.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[HERE/x for x in ('solar_v5.py','solar_v5_train.py','solar_v5_features.py','solar_v5_views.py','package_v5.py','run_v5.cmd')]
    files += [readme,meta,source,source.with_suffix('.manifest.json'),ART/'validation_v5.json',ART/'format_check_v5.txt']
    files += sorted(ART.glob('cells_models_*.pkl'))
    if m['settings']['IR']['scene_delta']:
        files.append(ART/'scene_models_IR.pkl')
    checksums=ART/'package_sha256_v5.json'
    common.save_json(checksums,{p.relative_to(ROOT).as_posix():common.sha256(p) for p in files})
    files.append(checksums)
    out=source.parent/f'solar_{VERSION}_delivery_{common.stamp()}.zip'
    tmp=out.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    os.replace(tmp,out)
    common.save_json(ART/'package_delivery_v5.json',{'package':str(out),'sha256':common.sha256(out),'bytes':out.stat().st_size})
    common.log('PACKAGE',out,out.stat().st_size)


if __name__=='__main__':
    package()
