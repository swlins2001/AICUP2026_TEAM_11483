"""Bundle the checked v4 submission and its reproducibility report."""
from pathlib import Path
import os
import zipfile

from shapely.geometry import Polygon

import solar_v1 as common
from solar_v3 import HERE, ROOT, read_json
from solar_v4 import ART, VERSION


def main():
    meta = ART/'delivery_manifest_v4.json'
    m = read_json(meta)
    source = Path(m['submission'])
    if m['official_format_checker_exit_code'] != 0 or common.sha256(source)!=m['sha256']:
        raise ValueError('Submission verification failed')
    data = read_json(source)
    if len(data) != m['images']:
        raise ValueError('Image count differs from manifest')
    for key, rows in data.items():
        for item in rows:
            p = Polygon(item['points'])
            if not p.is_valid or p.area <= 0:
                raise ValueError(f'Invalid polygon in {key}')
            if item['label'] != 'solar_panel' and not item.get('reason', '').strip():
                raise ValueError(f'Missing defect reason in {key}')
    r = read_json(ART/'validation_v4.json')
    lines = [f'# SolarDefect {VERSION}', '', f'提交檔 `{source.name}`', '',
             f'官方格式檢查通過，{m["images"]:,} 張影像，提交物件 `{m["objects"]}`。', '',
             'v3 Public 實測總分 0.6807464（103／216），F1_TEXT 1.0。', '',
             '| 指標 | v3 Public | v3 本機留組 | v4 本機留組 |', '|---|---:|---:|---:|']
    public = {'solar_panel':.87959, 'crack':.52130, 'hotspot':.23087}
    for key, name in [('solar_panel','正常板'),('crack','裂紋'),('hotspot','熱點')]:
        lines.append(f'| {name} TIoU | {public[key]:.5f} | {r["baseline"][key]["F1"]:.6f} | {r["selected"][key]["F1"]:.6f} |')
    lines += [f'| F1_TIoU | 0.54392 | {r["baseline"]["F1_TIoU"]:.6f} | {r["selected"]["F1_TIoU"]:.6f} |', '',
              '以同一份留組預測比較候選設定並選定參數，表中本機成績可能有模型選擇偏差。Public 與 F1_TEXT 以平台評分為準。', '']
    if 'sparse_IR_view_audit' in r:
        lines += ['| 紅外留組影格配對數 | 熱點 TIoU |', '|---:|---:|']
        for a in r['sparse_IR_view_audit']['cases']:
            lines.append(f'| {a["pairs"]:,} | {a["hotspot_F1"]:.6f} |')
        lines.append('')
    lines += ['## 改善方法', '', '用 SIFT、仿射對齊、影像重疊與一對一多邊形配對確認影格可比對。'
              '留組驗證的比對只在同一留組 fold 內進行，正式推論只在測試影像之間配對。保留 v3 的原圖座標，'
              '以多次觀測的判斷修正類別。新增缺陷用 v2 文字模型選擇成因描述。', '',
              '另測試以鄰板灰階殘差與合成熱型態訓練的輕量 CNN。CNN 與影格融合的取捨由留組結果選定。', '',
              '| 模態 | 熱點 CNN 權重 | 融合方式 | 門檻 | 融合係數 | 新增缺陷 | 轉回正常 |',
              '|---|---:|---|---:|---:|---:|---:|']
    for mod,c in m['settings'].items():
        a = m['audit'][mod]
        lines.append(f'| {mod} | {c["weight"]:.2f} | {c["mode"]} | {c["threshold"]:.2f} | {c["strength"]:.2f} | {a["promoted"]} | {a["demoted"]} |')
    lines += ['', '## 重跑', '', '解壓縮到太陽能板專案根目錄，沿用官方資料與 v2、v3 提交檔、模型及索引。'
              '執行 `run_v4.cmd predict` 重建提交。執行 `run_v4.cmd all` 先訓練熱點 CNN，再跑留組驗證與推論。', '',
              f'SHA-256 `{m["sha256"]}`', '',
              '跨影像對位可參考 [PV 空拍熱影像檢測研究](https://doi.org/10.1016/j.renene.2016.10.046)。']
    readme = HERE/'README_v4.md'
    readme.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files = [HERE/n for n in ('solar_v4.py','solar_v4_thermal.py','solar_v4_views.py','package_v4.py','run_v4.cmd')]
    files += [meta,source,source.with_suffix('.manifest.json'),readme,ART/'validation_v4.json',ART/'format_check_v4.txt']
    files += sorted(ART.glob('thermal_cnn_fold*.pt'))
    checksums = ART/'package_sha256_v4.json'
    common.save_json(checksums,{p.relative_to(ROOT).as_posix():common.sha256(p) for p in files})
    files.append(checksums)
    out = source.parent/f'solar_{VERSION}_delivery_{common.stamp()}.zip'
    tmp = out.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP integrity verification failed')
    os.replace(tmp,out)
    common.save_json(ART/'package_delivery_v4.json',{'package':str(out),'sha256':common.sha256(out),'bytes':out.stat().st_size})
    common.log('PACKAGE',out,out.stat().st_size)


if __name__=='__main__':
    main()
