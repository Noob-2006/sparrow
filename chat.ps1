# 一問一答聊天：連到本機 moe serve（/v1/chat/completions，串流輸出）。
# 用法：powershell -ExecutionPolicy Bypass -File C:\dev\moe-engine\chat.ps1 [-Port 8000] [-MaxTokens 32768] [-Effort off|low|high]
# 輸入 /new 清空對話、/exit 離開。
param([int]$Port = 8000, [int]$MaxTokens = 32768, [string]$Effort = '')

[Console]::OutputEncoding = [Text.Encoding]::UTF8
[Console]::InputEncoding = [Text.Encoding]::UTF8
$url = "http://127.0.0.1:$Port/v1/chat/completions"
$history = New-Object System.Collections.ArrayList

Write-Host "連線 $url　（/new 新對話，/exit 離開）" -ForegroundColor DarkGray
while ($true) {
    Write-Host ''
    $q = Read-Host '你'
    if ($null -eq $q) { break }
    $q = $q.Trim()
    if ($q -eq '') { continue }
    if ($q -eq '/exit') { break }
    if ($q -eq '/new') { $history.Clear(); Write-Host '（已開新對話）' -ForegroundColor DarkGray; continue }

    [void]$history.Add(@{ role = 'user'; content = $q })
    $body = @{ model = 'moe'; messages = @($history); stream = $true; stream_options = @{ include_usage = $true }; max_tokens = $MaxTokens }
    if ($Effort) { $body.reasoning_effort = $Effort }
    $bytes = [Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 8 -Compress))

    $sw = [Diagnostics.Stopwatch]::StartNew(); $first = $null; $n = 0
    $answer = New-Object Text.StringBuilder; $thinking = $false; $toks = 0
    try {
        $req = [Net.HttpWebRequest]::Create($url)
        $req.Method = 'POST'; $req.ContentType = 'application/json'; $req.Timeout = 3600000; $req.ReadWriteTimeout = 3600000
        $s = $req.GetRequestStream(); $s.Write($bytes, 0, $bytes.Length); $s.Close()
        $rd = New-Object IO.StreamReader($req.GetResponse().GetResponseStream(), [Text.Encoding]::UTF8)
        Write-Host ''
        Write-Host 'AI: ' -NoNewline -ForegroundColor Cyan
        while (-not $rd.EndOfStream) {
            $line = $rd.ReadLine()
            if (-not $line.StartsWith('data: ')) { continue }
            $d = $line.Substring(6)
            if ($d -eq '[DONE]') { break }
            $j = $d | ConvertFrom-Json
            if ($j.usage) { $toks = [int]$j.usage.completion_tokens }
            if (-not $j.choices -or $j.choices.Count -eq 0) { continue }
            $delta = $j.choices[0].delta
            if ($delta.reasoning_content) {
                if (-not $first) { $first = $sw.Elapsed.TotalSeconds }
                if (-not $thinking) { Write-Host '[思考] ' -NoNewline -ForegroundColor DarkGray; $thinking = $true }
                Write-Host $delta.reasoning_content -NoNewline -ForegroundColor DarkGray; $n++
            }
            if ($delta.content) {
                if (-not $first) { $first = $sw.Elapsed.TotalSeconds }
                if ($thinking) { Write-Host ''; $thinking = $false }
                Write-Host $delta.content -NoNewline; [void]$answer.Append($delta.content); $n++
            }
        }
        $rd.Close()
        $t = $sw.Elapsed.TotalSeconds
        if ($toks -eq 0) { $toks = $n }
        $rate = if ($first -and $t -gt $first) { ($toks - 1) / ($t - $first) } else { 0 }
        Write-Host ''
        Write-Host ("（首字 {0:N1} 秒，{1} tokens，{2:N1} tok/s，平均每次推論 {3:N2} token）" -f $first, $toks, $rate, ($toks / [math]::Max($n,1))) -ForegroundColor DarkGray
        [void]$history.Add(@{ role = 'assistant'; content = $answer.ToString() })
    } catch {
        Write-Host "錯誤：$($_.Exception.Message)" -ForegroundColor Red
        $history.RemoveAt($history.Count - 1)
    }
}
