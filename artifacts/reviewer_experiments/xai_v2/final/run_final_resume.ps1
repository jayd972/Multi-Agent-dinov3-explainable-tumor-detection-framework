# Resume of run_final.ps1 after the CUDA OOM in v2-validate (IG selection, image 17/100).
# verify-checkpoint and v2-integrity already passed. A step is retried (same command, resumes from caches)
# only when its attempt log shows a CUDA error; any other failure stops the sequence.
$ErrorActionPreference = "Continue"
$out = "artifacts\reviewer_experiments\xai_v2\final"
$maxAttempts = 5
$steps = @(
    @("v2-validate", "--out", $out),
    @("v2-freeze", "--out", $out),
    @("v2-test", "--out", $out)
)
foreach ($s in $steps) {
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        $log = Join-Path $out "console_$($s[0])_attempt$attempt.log"
        Write-Output "STEP_START $($s[0]) attempt=$attempt $(Get-Date -Format o)"
        python -m xai @s 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
        Write-Output "STEP_END $($s[0]) attempt=$attempt exit=$code $(Get-Date -Format o)"
        if ($code -eq 0) { break }
        $cuda = Select-String -Path $log -Pattern "out of memory|CUDA error" -Quiet
        if (-not $cuda -or $attempt -eq $maxAttempts) { Write-Output "FINAL_STOPPED_AT $($s[0])"; exit $code }
        Start-Sleep -Seconds 20
    }
}
Write-Output "FINAL_ALL_DONE $(Get-Date -Format o)"
