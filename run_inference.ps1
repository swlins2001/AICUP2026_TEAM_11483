<#
  TEAM_11483 最終提交檔重現腳本（只用已訓練權重與已保存的模型測試分數）

  產生：輸出\v30_v18a_m3removeonly.json（Private Leaderboard 0.8801017 的提交檔）
  步驟：
    1. 重建測試影像切圖 v8_ctx135_te.npy（本包不附，含測試影像像素；已存在就跳過）
    2. v25_fuse.py（V18_A、COLOR 數量 1,230）           -> 輸出\v18a.json
    3. v25_fuse.py（再混入方法 3 分數，w = 0.30）＋ v25_splice.py -> 輸出\v28.json
    4. v30_remove_only.py（只採用 v28 的刪除）             -> 輸出\v30_v18a_m3removeonly.json
    5. 官方 make_submission.py --check，並和參考輸出比對 SHA256
  需要：NVIDIA GPU（約 1.7 GB 記憶體）、比賽資料放在 資料\（見 README.md）。RTX 3080 約 12.5 分鐘（含重建切圖約 4 分鐘）。

  執行（在本資料夾）：
    powershell -ExecutionPolicy Bypass -File .\run_inference.ps1 -Python "C:\path\to\python.exe"
#>
param([string]$Python = "python")

$ErrorActionPreference = "Continue"
$P = $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"

function Stop-WithError([string]$msg) { Write-Host "錯誤：$msg" -ForegroundColor Red; exit 1 }
function Invoke-Py([string[]]$PyArgs) {
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) { Stop-WithError "python $($PyArgs -join ' ') 結束碼 $LASTEXITCODE" }
}

# 0. 比賽資料與連結
$data = Join-Path $P "資料"
foreach ($n in @("Train\9_16_train_set\train", "test\9_30_test_set\test", "test\author-kit_1012\make_submission.py",
                 "test\author-kit_1012\test_images.csv", "test\SolarDefectDataset_supplement\train_groups.csv")) {
    if (-not (Test-Path (Join-Path $data $n))) { Stop-WithError "缺少比賽資料 資料\$n（放置方式見 README.md 第 3 節）" }
}
$link = Join-Path $P "05_GitHub提交_V15c\資料"
if (-not (Test-Path $link)) {
    New-Item -ItemType Junction -Path $link -Target (Resolve-Path $data).Path | Out-Null
    Write-Host "已建立連結 05_GitHub提交_V15c\資料 -> 資料"
}

$OUT = Join-Path $P "輸出"
New-Item -ItemType Directory -Force $OUT | Out-Null
$V25 = Join-Path $P "02_Claude程式\V25_熱斑框幾何"
$V30 = Join-Path $P "02_Claude程式\V30_方法3只採刪除"
foreach ($k in "V25_MONO_N", "V25_MONO_DUMP", "V23_EXT", "V23_EXT_W", "V20_EXT", "V20_EXT_W", "V18_B", "V18_B_KEY",
               "V18_STOP", "V23_MONO", "V23_MONO_MIX", "V24_DUMP", "V19_TRACKS", "V18_A_NAMES", "V18_A_MIX") {
    Remove-Item "Env:$k" -ErrorAction SilentlyContinue
}
$env:V18_A = "1"
$env:V18_ART_DIR = Join-Path $P "02_Claude程式\V18_熱斑集成\artifacts_v18"
$env:V24_COLOR_N = "1230"

function Get-Newest([string]$pattern) {
    Get-ChildItem (Join-Path $V25 "產出") -Filter $pattern | Sort-Object LastWriteTime | Select-Object -Last 1 -ExpandProperty FullName
}

$t0 = Get-Date

Write-Host "=== 1/5 重建測試影像切圖 v8_ctx135_te.npy ===" -ForegroundColor Cyan
$ctx = Join-Path $P "05_GitHub提交_V15c\程式\Gemini\artifacts_v8\v8_ctx135_te.npy"
if (Test-Path $ctx) {
    Write-Host "已存在，跳過"
} else {
    Set-Location (Join-Path $P "重建測試切圖")
    Invoke-Py @("rebuild_v8_ctx135_te.py")
}

Set-Location $V25
Write-Host "=== 2/5 融合：v18a ===" -ForegroundColor Cyan
$env:V18_TAG = "repro_v18a"
Invoke-Py @("v25_fuse.py")
$v18a = Join-Path $OUT "v18a.json"
Copy-Item (Get-Newest "repro_v18a_*.json") $v18a -Force

Write-Host "=== 3/5 融合：v28（方法 3 分數 w = 0.30）＋ 組裝 ===" -ForegroundColor Cyan
$env:V23_EXT = Join-Path $P "02_Claude程式\V28_方法3_合併融合\out\p28_m3_test.npy"
$env:V23_EXT_W = "0.30"
$env:V18_TAG = "repro_v28raw"
Invoke-Py @("v25_fuse.py")
$v28 = Join-Path $OUT "v28.json"
Invoke-Py @("-I", "v25_splice.py", $v18a, $v18a, (Get-Newest "repro_v28raw_*.json"), $v28)
Remove-Item Env:V23_EXT, Env:V23_EXT_W

Write-Host "=== 4/5 只採用方法 3 的刪除：v30 ===" -ForegroundColor Cyan
Set-Location $V30
$v30 = Join-Path $OUT "v30_v18a_m3removeonly.json"
Invoke-Py @("-I", "v30_remove_only.py", $v18a, $v28, $v30)

Write-Host "=== 5/5 官方格式檢查與 SHA256 比對 ===" -ForegroundColor Cyan
Set-Location $P
Invoke-Py @((Join-Path $data "test\author-kit_1012\make_submission.py"), "--check", $v30,
            "--test-images", (Join-Path $data "test\author-kit_1012\test_images.csv"))
$expect = [ordered]@{
    "v18a.json"                   = "B260388AC35F0B5A3CFE7BDC0F60C7EA15C0351AE43BD85EC7D3E9168F4E3734"
    "v28.json"                    = "049652F08CBCA3B8FF031299FE688DDF72B077F648814FEED061277137C2AE74"
    "v30_v18a_m3removeonly.json"  = "C3622EC0701B433566C8BBCE372BCF5B232F18B0FA9AC2DDA8D9D13143B8D659"
}
$allOk = $true
foreach ($name in $expect.Keys) {
    $h = (Get-FileHash (Join-Path $OUT $name) -Algorithm SHA256).Hash
    $ok = $h -eq $expect[$name]
    if (-not $ok) { $allOk = $false }
    Write-Host ("{0,-30} {1}  {2}" -f $name, $h, $(if ($ok) { "與當初上傳的檔案相同" } else { "不同（見 README.md 第 4 節）" }))
}
Write-Host ("總時間 {0:N1} 分鐘；最終提交檔：{1}" -f ((Get-Date) - $t0).TotalMinutes, $v30)
if ($allOk) { exit 0 } else { exit 2 }
