param([string]$TS)
cd C:\PROJECTS\les.media\Les.Man\scripts\mh
('{"name":"describe_toolset","arguments":{"toolset_name":"' + $TS + '"}}') | Set-Content qd.json -Encoding utf8
$o = .\mcp.ps1 tools/call qd.json
$t = ($o | ConvertFrom-Json).result.content[0].text
try { $j = $t | ConvertFrom-Json; $j.tools | % { $_.name + " :: " + ($_.description -replace "`n"," ").Substring(0,[Math]::Min(200,$_.description.Length)) + " || " + ($_.inputSchema.properties | ConvertTo-Json -Compress -Depth 3).Substring(0,[Math]::Min(300,($_.inputSchema.properties | ConvertTo-Json -Compress -Depth 3).Length)) } } catch { $t.Substring(0,[Math]::Min(6000,$t.Length)) }
