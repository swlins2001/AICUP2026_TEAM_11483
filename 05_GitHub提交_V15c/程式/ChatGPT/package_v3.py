"""Bundle the official-format-checked v3 prediction and reproducibility files."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import zipfile

from shapely.geometry import Polygon

import solar_v1 as common
from solar_v3 import ART, HERE, MIXES, ROOT, VERSION, read_json


def package():
    manifest_path = ART/'delivery_manifest_v3.json'
    manifest = read_json(manifest_path)
    sub = Path(manifest['submission'])
    if manifest['official_format_checker_exit_code'] != 0 or common.sha256(sub) != manifest['sha256']:
        raise ValueError('Submission verification failed')
    pred = read_json(sub)
    for key, rows in pred.items():
        for r in rows:
            poly = Polygon(r['points'])
            if not poly.is_valid or poly.area <= 0:
                raise ValueError(f'Invalid polygon in {key}')
            if r['label'] != 'solar_panel' and not r.get('reason', '').strip():
                raise ValueError(f'Missing defect reason in {key}')
    if set(manifest['objects']) != set(common.CLASSES):
        raise ValueError('One or more target classes absent')
    report = read_json(ART/'validation_v3.json')
    lines = [f'# SolarDefect {VERSION}', '', f'上傳檔案 `{sub.name}`', '',
             f'官方格式檢查通過。共 {len(pred):,} 張，正常板 {manifest["objects"]["solar_panel"]:,} 個、'
             f'裂紋 {manifest["objects"]["crack"]:,} 個、熱點 {manifest["objects"]["hotspot"]:,} 個。', '',
             'v2 Public 為 0.6636981（108／216），F1_TEXT 1.0，F1_TIoU 0.51956。'
             '三類依序為正常板 0.82073、裂紋 0.51893、熱點 0.21903。', '',
             '## 相同三折的留組定位驗證', '', '| 指標 | v2.0.0 | v3.0.0 |', '|---|---:|---:|']
    for key, label in [('solar_panel', '正常板'), ('crack', '裂紋'), ('hotspot', '熱點')]:
        lines.append(f'| {label} TIoU | {report["baseline"][key]["F1"]:.6f} | {report["selected"][key]["F1"]:.6f} |')
    lines.append(f'| F1_TIoU | {report["baseline"]["F1_TIoU"]:.6f} | {report["selected"]["F1_TIoU"]:.6f} |')
    lines.extend(['', '用同一組留組預測選擇設定與計算分數，結果可能受模型選擇影響。新版 Public 分數與文字分數需等官方評分。', '',
                  '## 模型設定', '',
                  '在原圖前景上校正多邊形外緣。以原始灰階的鄰板差異、區域尺度與細胞熱點特徵，'
                  '訓練三組分類器並與 v2 分數做留組比較。灰階差異以影像強度計量。', '',
                  '| 模態 | 新分類分支 | 新分支權重 | 異常門檻 | 外緣係數 |', '|---|---|---:|---:|---:|'])
    for mod in ('EO', 'IR'):
        c = manifest['settings'][mod]
        model = c['model'] if c['weight'] else 'v2'
        lines.append(f'| {mod} | {model} | {c["weight"]:.2f} | {c["threshold"]:.3f} | {c["rim"]:.3f} |')
    lines.extend(['', '沿用 v2 的三折分組、清理資料與文字模型。用程式讀入原圖與 v2 自動推論的候選框，'
                  '校正輪廓並重新分類。保留仍被判定為同一缺陷的原文字，新缺陷由 v2 文字模型選擇模板。', '',
                  '## 重跑', '', '將本包解壓至專案根目錄，與 v2.0.0 交付包共用目錄結構。'
                  '需有原本官方資料及 v2.0.0 自動產出的提交檔、清理與留組預測。', '',
                  '- 重新推論可執行 `run_v3.cmd predict`。移機時以 `--baseline` 指定 v2 JSON 路徑。',
                  '- 完整重跑可執行 `run_v3.cmd all`，使用 `artifacts_v2.0.0/index_v2.json` 與 `oof_pipeline_v2.json`。',
                  '- 已有的模型與特徵快取會重用。要完整重訓時，先將舊版 `artifacts_v3.0.0` 移到備份位置。', '',
                  f'提交 SHA-256 `{manifest["sha256"]}`', '',
                  '規則與評分可查閱 [AIdea 競賽頁](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699) 與官方 author kit。'])
    readme = HERE/'README_v3.md'
    readme.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    versions = ['numpy', 'opencv-python', 'scipy', 'scikit-learn', 'threadpoolctl', 'torch', 'torchvision', 'timm', 'safetensors', 'shapely']
    requirements = HERE/'requirements_v3.txt'
    requirements.write_text(''.join(f'{p}=={importlib.metadata.version(p)}\n' for p in versions), encoding='utf-8')
    files = [HERE/n for n in ['solar_v3.py', 'solar_v3_features.py', 'solar_v3_geometry.py', 'package_v3.py', 'run_v3.cmd']]
    files.extend([readme, requirements, sub, sub.with_suffix('.manifest.json'), manifest_path,
                  ART/'validation_v3.json', ART/'geometry_v3.json', ART/'format_check_v3.txt'])
    for mod, c in manifest['settings'].items():
        if c['weight'] and any(MIXES[c['model']][:3]):
            files.append(ART/f'models_{mod}.pkl')
    checksum = ART/'package_sha256_v3.json'
    common.save_json(checksum, {p.relative_to(ROOT).as_posix(): common.sha256(p) for p in files})
    files.append(checksum)
    dest = sub.parent/f'solar_{VERSION}_delivery_{common.stamp()}.zip'
    temp = dest.with_suffix('.partial')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    os.replace(temp, dest)
    common.save_json(ART/'package_delivery_v3.json', {'package': str(dest), 'sha256': common.sha256(dest),
                    'bytes': dest.stat().st_size, 'submission': str(sub)})
    common.log('PACKAGE', dest, dest.stat().st_size, 'bytes')


if __name__ == '__main__':
    package()
