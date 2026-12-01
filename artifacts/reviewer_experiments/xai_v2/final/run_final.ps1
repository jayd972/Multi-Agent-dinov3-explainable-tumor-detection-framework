$ErrorActionPreference = "Continue"
$out = "artifacts\reviewer_experiments\xai_v2\final"
$steps = @(
    @("verify-checkpoint", "--out", $out),
    @("v2-integrity", "--partitions", "validation,test", "--out", $out),
    @("v2-validate", "--out", $out),
    @("v2-freeze", "--out", $out),
    @("v2-test", "--out", $out)
)
foreach ($s in $steps) {
    Write-Output "STEP_START $($s[0]) $(Get-Date -Format o)"
    python -m xai @s
    $code = $LASTEXITCODE
    Write-Output "STEP_END $($s[0]) exit=$code $(Get-Date -Format o)"
    if ($code -ne 0) { Write-Output "FINAL_STOPPED_AT $($s[0])"; exit $code }
}
Write-Output "FINAL_ALL_DONE $(Get-Date -Format o)"
