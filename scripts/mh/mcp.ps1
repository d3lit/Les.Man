# usage: mcp.ps1 <method> <params-json-file|-> ; prints result content
param([string]$Method, [string]$ParamsFile = '')
$u = 'http://127.0.0.1:8000/mcp'; $h = @{Accept = 'application/json, text/event-stream'}
$init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"claude","version":"1"}}}'
$r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Method Post -ContentType 'application/json' -Headers $h -Body $init $u
$h['Mcp-Session-Id'] = $r.Headers['Mcp-Session-Id']
Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Method Post -ContentType 'application/json' -Headers $h -Body '{"jsonrpc":"2.0","method":"notifications/initialized"}' $u | Out-Null
$p = if ($ParamsFile) { Get-Content $ParamsFile -Raw } else { '{}' }
$body = '{"jsonrpc":"2.0","id":2,"method":"' + $Method + '","params":' + $p + '}'
$r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 600 -Method Post -ContentType 'application/json; charset=utf-8' -Headers $h -Body ([Text.Encoding]::UTF8.GetBytes($body)) $u
[Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray())
