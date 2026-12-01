# Zone check: assemble <scene>/scene.blend, render one zone plus the splat from evaluation views,
# masked edge-compare, report the acceptance bar (median model->photo edge distance <= 2 px in >= 5 of 6 views),
# then sync the Blender preview.
param(
    [Parameter(Mandatory = $true)][string]$Scene,
    [Parameter(Mandatory = $true)][string]$Collection,
    [Parameter(Mandatory = $true)][string]$Views,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$ParamsFile = "",
    [string]$SplatBlend = "",
    [string]$SplatObject = "export_30000",
    [int]$Res = 1000,
    [switch]$SkipSplat,
    [string]$Context = "",
    [string]$Blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
)
$ErrorActionPreference = 'Continue'
$Repo = Split-Path $PSScriptRoot -Parent
$Scene = (Resolve-Path $Scene).Path
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$Cfg = Join-Path $Scene "scene_config.json"
$Blend = Join-Path $Scene "scene.blend"
$Tf = Join-Path $Scene "data\transforms.json"
$Images = Join-Path $Scene "data\images"
if (-not $SplatBlend) { $SplatBlend = Join-Path $Scene "splat.blend" }
New-Item -ItemType Directory -Force $Out | Out-Null

function Invoke-Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
    if (Test-Path $Py) { & $Py -I @Rest } else { & py -3 -I @Rest }
}

Push-Location $Scene
try {
    & $Blender -b --factory-startup --python (Join-Path $Repo "sync\assemble_scene.py") -- --config $Cfg 2>$null |
        Select-String 'Assembled|Traceback' | ForEach-Object { $_.Line }
    $only = if ($Context) { "$Collection,$Context" } else { $Collection }
    & $Blender -b $Blend --factory-startup --python (Join-Path $Repo "survey\render_views.py") -- `
        --transforms $Tf --frames $Views --out $Out --res $Res --only $only --film-transparent --world 0.8 `
        "--sun=-60,40,0.6" --suffix _model 2>$null | Select-String 'Traceback' | ForEach-Object { $_.Line }
    if ($Context) {
        & $Blender -b $Blend --factory-startup --python (Join-Path $Repo "survey\render_views.py") -- `
            --transforms $Tf --frames $Views --out $Out --res $Res --only $Collection --film-transparent --world 0.8 `
            "--sun=-60,40,0.6" --suffix _mask 2>$null | Select-String 'Traceback' | ForEach-Object { $_.Line }
    }
    if (-not $SkipSplat) {
        if (-not (Test-Path $SplatBlend)) { throw "Splat blend not found: $SplatBlend (pass -SplatBlend or -SkipSplat)" }
        & $Blender -b $SplatBlend --factory-startup --python (Join-Path $Repo "survey\render_views.py") -- `
            --transforms $Tf --frames $Views --out $Out --res $Res --only $SplatObject --world 0.0 --suffix _splat 2>$null |
            Select-String 'Traceback' | ForEach-Object { $_.Line }
    }
    $pass = 0; $n = 0
    foreach ($v in $Views.Split(',')) {
        $b = $v.Replace('.jpg', ''); $n++
        $cmp = @(
            (Join-Path $Images $v),
            (Join-Path $Out "${b}_model.png"),
            (Join-Path $Out "${b}_compare.jpg")
        )
        if (Test-Path (Join-Path $Out "${b}_splat.png")) { $cmp += @('--splat', (Join-Path $Out "${b}_splat.png")) }
        $cmp += @('--title', "$Collection $b", '--json', (Join-Path $Out "${b}_metrics.json"))
        if ($Context) { $cmp += @('--mask', (Join-Path $Out "${b}_mask.png")) }
        Invoke-Py (Join-Path $Repo "survey\edge_compare_masked.py") @cmp | Out-Null
        $metrics = Join-Path $Out "${b}_metrics.json"
        if (-not (Test-Path $metrics)) { "{0}: NO METRICS (compare failed) -> counted as over" -f $b; continue }
        $m = Get-Content $metrics -Raw | ConvertFrom-Json
        $ok = [double]$m.model.med_model_px -le 2.0; if ($ok) { $pass++ }
        "{0}: median {1}px {2} | match {3}% | photo->model {4}px" -f $b, $m.model.med_model_px, $(if ($ok) { 'OK' } else { 'over' }), $m.model.match_pct, $m.model.med_photo_px
    }
    "BAR: $pass of $n views with median <= 2 px -> $(if ($pass -ge 5) { 'MET' } else { 'NOT MET' })"
    if ($ParamsFile) { Invoke-Py (Join-Path $Repo "sync\sync_zone_to_blender.py") $ParamsFile }
} finally { Pop-Location }
