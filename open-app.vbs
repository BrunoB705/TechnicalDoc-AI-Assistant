Option Explicit

Dim shell, fso, scriptPath, command, exitCode, logPath
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptPath = fso.BuildPath(fso.GetParentFolderName(WScript.ScriptFullName), "launch-app.ps1")
command = "powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File """ & scriptPath & """"
exitCode = shell.Run(command, 0, True)

If exitCode <> 0 Then
    logPath = shell.ExpandEnvironmentStrings("%LOCALAPPDATA%") & "\TechnicalDocAIAssistant\logs"
    MsgBox "TechnicalDoc AI Assistant no pudo iniciarse. Revisa los registros en " & logPath & ".", 16, "TechnicalDoc AI Assistant"
End If
