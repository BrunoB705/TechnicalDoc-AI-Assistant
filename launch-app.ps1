$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$port = 8000
$url = "http://127.0.0.1:$port"

$logDir = Join-Path $env:LOCALAPPDATA 'TechnicalDocAIAssistant\logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$stdoutLog = Join-Path $logDir 'server.out.log'
$stderrLog = Join-Path $logDir 'server.err.log'

$serverProc = $null
$startedByUs = $false

try {
    $listening = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $listening) {
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if (-not $uvCmd) {
            throw "No encontré 'uv' en el PATH."
        }

        $serverProc = Start-Process -FilePath $uvCmd.Source `
            -ArgumentList @('run', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', "$port") `
            -WorkingDirectory $repo `
            -WindowStyle Hidden `
            -RedirectStandardOutput $stdoutLog `
            -RedirectStandardError $stderrLog `
            -PassThru
        $startedByUs = $true

        $deadline = (Get-Date).AddSeconds(30)
        $ready = $false
        while ((Get-Date) -lt $deadline) {
            if ($serverProc.HasExited) {
                throw "El servidor se cerró inesperadamente (código $($serverProc.ExitCode)). Revisa $stderrLog."
            }
            try {
                $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
                if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
                    $ready = $true
                    break
                }
            } catch {
                Start-Sleep -Milliseconds 500
            }
        }

        if (-not $ready) {
            throw "El servidor no respondió en $url dentro de 30 segundos. Revisa $stderrLog."
        }
    }

    $programs = [Environment]::GetFolderPath('Programs')
    $shell = New-Object -ComObject WScript.Shell
    $pwaShortcut = Get-ChildItem -LiteralPath $programs -Filter 'TechnicalDoc*.lnk' -File -Recurse -ErrorAction SilentlyContinue |
        ForEach-Object {
            $sc = $shell.CreateShortcut($_.FullName)
            if ($sc.TargetPath -match 'chrome_proxy\.exe$' -and $sc.Arguments -match '--app-id=') {
                [pscustomobject]@{ TargetPath = $sc.TargetPath; Arguments = $sc.Arguments }
            }
        } |
        Select-Object -First 1

    if ($pwaShortcut) {
        $chromeProc = Start-Process -FilePath $pwaShortcut.TargetPath -ArgumentList $pwaShortcut.Arguments -PassThru
        if ($startedByUs) {
            if (-not ('TechDocWindowMonitor' -as [type])) {
                Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public static class TechDocWindowMonitor
{
    private delegate bool EnumWindowsCallback(IntPtr handle, IntPtr state);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsCallback callback, IntPtr state);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr handle);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr handle, StringBuilder text, int maxCount);

    public static string[] GetVisibleWindowTitles()
    {
        var titles = new List<string>();
        EnumWindows((handle, state) => {
            if (!IsWindowVisible(handle)) return true;
            var text = new StringBuilder(512);
            if (GetWindowText(handle, text, text.Capacity) > 0 && text.Length > 0)
                titles.Add(text.ToString());
            return true;
        }, IntPtr.Zero);
        return titles.ToArray();
    }
}
'@
            }

            $windowPattern = '^TechnicalDoc AI Assistant'
            $launchDeadline = (Get-Date).AddSeconds(30)
            while ((Get-Date) -lt $launchDeadline) {
                if ([TechDocWindowMonitor]::GetVisibleWindowTitles() | Where-Object { $_ -match $windowPattern }) {
                    break
                }
                Start-Sleep -Milliseconds 500
            }
            while ([TechDocWindowMonitor]::GetVisibleWindowTitles() | Where-Object { $_ -match $windowPattern }) {
                Start-Sleep -Seconds 1
            }
        }
    } else {
        $chromePaths = @(
            'C:\Program Files\Google\Chrome\Application\chrome.exe',
            'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
            (Join-Path $env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe')
        )
        $chrome = $chromePaths | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if (-not $chrome) {
            throw 'No encontré Google Chrome instalado.'
        }

        $userDataDir = Join-Path $env:LOCALAPPDATA 'TechnicalDocAIAssistant\chrome-profile'
        $chromeProc = Start-Process -FilePath $chrome `
            -ArgumentList @("--app=$url", "--user-data-dir=$userDataDir") `
            -PassThru

        if ($startedByUs -and $chromeProc) {
            $chromeProc.WaitForExit()
        }
    }
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
finally {
    if ($startedByUs -and $serverProc -and -not $serverProc.HasExited) {
        try {
            Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue
            Get-CimInstance Win32_Process -Filter "ParentProcessId = $($serverProc.Id)" -ErrorAction SilentlyContinue |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        } catch {
        }
    }
}
