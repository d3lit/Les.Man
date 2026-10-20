param([string]$Tool, [string]$ArgsJson, [string]$OutPng)
cd C:\PROJECTS\les.media\Les.Man\scripts\mh
('{"name":"call_tool","arguments":{"toolset_name":"EditorToolset.EditorAppToolset","tool_name":"' + $Tool + '","arguments":' + $ArgsJson + '}}') | Set-Content pc.json -Encoding utf8
$o = & .\mcp.ps1 tools/call pc.json
$j = $o | ConvertFrom-Json
if ($j.error) { "ERROR: " + ($j.error | ConvertTo-Json -Compress); exit }
$i = 0
foreach ($c in $j.result.content) {
  if ($c.type -eq 'image') { $p = $OutPng -replace '\.png$', "_$i.png"; [IO.File]::WriteAllBytes($p, [Convert]::FromBase64String($c.data)); "image -> $p"; $i++ }
  else { try { $rv=($c.text | ConvertFrom-Json).returnValue; if($rv.data){ [IO.File]::WriteAllBytes($OutPng,[Convert]::FromBase64String($rv.data)); "image -> $OutPng"; continue } } catch {}; "text: " + $c.text.Substring(0, [Math]::Min(400, $c.text.Length)) }
}

