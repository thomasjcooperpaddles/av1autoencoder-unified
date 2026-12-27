# build_macos_installer.ps1, builds AV1PipelineSetup-macOS.command. One file
# to hand to a Mac user, same as the exe on Windows. It's the template script,
# a marker line, then a base64 tar.gz of the pipeline. At run time the script
# finds the marker in its own text and unpacks what's below it.

$ErrorActionPreference = "Stop"

$here   = Split-Path -Parent $MyInvocation.MyCommand.Path
$sw     = Split-Path -Parent $here
$py     = "C:\Program Files\Python314\python.exe"
$tmpl   = Join-Path $here "install_av1_pipeline.command"
$outCmd = Join-Path $here "AV1PipelineSetup-macOS.command"
$stage  = Join-Path $here "stage_macos"
$tgz    = Join-Path $here "payload.tar.gz"

function Say($m) { Write-Host ("  " + $m) }

Write-Host ""
Write-Host "AV1 Pipeline macOS installer build"
Write-Host "=================================="

if (-not (Test-Path $tmpl)) { throw "template missing: $tmpl" }
if (-not (Test-Path $py))   { throw "python missing: $py" }

# Payload. av1_upscale_cuda.py goes along even though a Mac has no CUDA, the
# .command checks for it and the pipeline just falls through to ncnn.
$fromSw   = @("av1_pipeline_v0_1.py", "av1_pipeline_gui_v0_1.py",
              "av1_metadata.py", "av1_subs.py", "av1_warp.py",
              "av1_upscale_cuda.py", "av1_hardware.py",
              "av1_pipeline_config.txt",
              "av1_universe_order.json")
$fromUnix = @("av1_platform_unix.py", "av1_accel_macos.py")

# Fresh stage folder every build.
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage | Out-Null

$total = 0
foreach ($f in $fromSw) {
    $src = Join-Path $sw $f
    if (-not (Test-Path $src)) { throw "payload file missing: $src" }
    Copy-Item $src (Join-Path $stage $f) -Force
    $total += (Get-Item $src).Length
    Say ("payload  : {0,-28} {1,9:N0} bytes" -f $f, (Get-Item $src).Length)
}
foreach ($f in $fromUnix) {
    $src = Join-Path $here $f
    if (-not (Test-Path $src)) { throw "payload file missing: $src" }
    Copy-Item $src (Join-Path $stage $f) -Force
    $total += (Get-Item $src).Length
    Say ("payload  : {0,-28} {1,9:N0} bytes" -f $f, (Get-Item $src).Length)
}
Say ("total    : {0:N0} bytes" -f $total)

# The TMDB key never ships, same scrub as the Windows build (0.267, 0.289).
$scrub = @'
import re, sys, pathlib
p = pathlib.Path(sys.argv[1])
b = p.read_bytes()
b2, n = re.subn(rb"(?m)^([ \t]*tmdb_api_key[ \t]*=)[ \t]*[^\r\n]*", rb"\1", b)
# the scratch folder is this machine's too: another one chooses its own
b2, ns = re.subn(rb"(?m)^([ \t]*sr_tmp_dir[ \t]*=)[ \t]*[^\r\n]*", rb"\1", b2)
p.write_bytes(b2)
left = re.search(rb"(?m)^[ \t]*(tmdb_api_key|sr_tmp_dir)[ \t]*=[ \t]*\S", b2)
print("blanked %d line(s), scratch path %d" % (n, ns))
sys.exit(1 if left else 0)
'@
$scrubPath = Join-Path $here "_scrub_key.py"
Set-Content -Path $scrubPath -Value $scrub -Encoding ascii
$scrubOut = & $py $scrubPath (Join-Path $stage "av1_pipeline_config.txt")
$scrubRc = $LASTEXITCODE
Remove-Item $scrubPath -Force
if ($scrubRc -ne 0) { throw "the staged config still contains a TMDB key" }
Say ("api key  : $scrubOut in the staged config")

# Refuses to build when the template's VERSION doesn't match the pipeline's.
$pyVer = (Select-String -Path (Join-Path $sw "av1_pipeline_v0_1.py") `
                        -Pattern '^VERSION = "([0-9.]+)"' |
          Select-Object -First 1).Matches[0].Groups[1].Value
$shVer = (Select-String -Path $tmpl -Pattern 'VERSION="([0-9.]+)"' |
          Select-Object -First 1).Matches[0].Groups[1].Value
if ($pyVer -ne $shVer) {
    throw ("version mismatch: pipeline is $pyVer, installer script says " +
           "$shVer. Update VERSION in install_av1_pipeline.command.")
}
Say ("version  : $pyVer, matching the pipeline")

# tar.gz through Python's tarfile so the scripts land executable on the Mac
# and BSD tar reads it without complaining.
$mk = @'
import sys, tarfile, pathlib, io
stage = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
def norm(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = "root"
    ti.mtime = 0
    ti.mode = 0o755 if ti.name.endswith((".py", ".command", ".sh")) else 0o644
    return ti
with tarfile.open(out, "w:gz", format=tarfile.GNU_FORMAT) as t:
    for f in sorted(stage.iterdir()):
        if f.is_file():
            data = f.read_bytes().replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(f.name)
            ti.size = len(data)
            t.addfile(norm(ti), io.BytesIO(data))
print(out.stat().st_size)
'@
$mkPath = Join-Path $here "_mktar.py"
Set-Content -Path $mkPath -Value $mk -Encoding utf8
$tgzSize = & $py $mkPath $stage $tgz
if ($LASTEXITCODE -ne 0) { throw "tar.gz build failed" }
Remove-Item $mkPath -Force
Say ("archive  : {0:N0} bytes compressed" -f [int]$tgzSize)

# Assemble. Written as bytes with LF endings and no BOM, a CRLF would break
# the shebang and every heredoc. exit 0 goes in before the marker so the shell
# never reaches the payload.
$scriptText = [System.IO.File]::ReadAllText($tmpl) -replace "`r`n", "`n"
if ($scriptText -notmatch '__AV1_PAYLOAD_BELOW__') {
    Say "marker not in template (expected) - appending"
}
$b64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($tgz), `
                                 [Base64FormattingOptions]::InsertLineBreaks)
$b64 = $b64 -replace "`r`n", "`n"

$sb = New-Object System.Text.StringBuilder
[void]$sb.Append($scriptText)
if (-not $scriptText.EndsWith("`n")) { [void]$sb.Append("`n") }
[void]$sb.Append("exit 0`n")
[void]$sb.Append("__AV1_PAYLOAD_BELOW__`n")
[void]$sb.Append($b64)
[void]$sb.Append("`n")

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($outCmd, $sb.ToString(), $utf8NoBom)

Remove-Item $stage -Recurse -Force
Remove-Item $tgz -Force

# Prints where it landed and the commands the Mac user needs to clear the
# quarantine flag (README_macOS.md, Gatekeeper).
$info = Get-Item $outCmd
Write-Host ""
Say ("built    : " + $info.FullName)
Say ("size     : {0:N0} bytes ({1:N2} MB)" -f $info.Length, ($info.Length/1MB))
Write-Host ""
Write-Host "Hand this ONE file to the Mac. On arrival it will be"
Write-Host "quarantined, so the recipient runs:"
Write-Host ""
Write-Host "    xattr -d com.apple.quarantine AV1PipelineSetup-macOS.command"
Write-Host "    chmod +x AV1PipelineSetup-macOS.command"
Write-Host "    ./AV1PipelineSetup-macOS.command"
Write-Host ""
Write-Host "or right-click, Open, then Open in the dialog."
Write-Host ""
