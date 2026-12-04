; Installeur Windows (Inno Setup 6). Construit par GitHub Actions.
#define AppVersion GetEnv("MUSIPARTS_VERSION")
#if AppVersion == ""
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6E0B7C1E-7A0B-4D49-9C0F-0B2B7C6A4F11}
AppName=MusiParts
AppVersion={#AppVersion}
AppPublisher=MusiParts
DefaultDirName={localappdata}\Programs\MusiParts
DefaultGroupName=MusiParts
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=MusiParts-{#AppVersion}-Windows-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\MusiParts.exe
Compression=lzma2/ultra64
SolidCompression=yes
DiskSpanning=no
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktopicon"; Description: "Créer une icône sur le Bureau"; GroupDescription: "Raccourcis :"

[Files]
Source: "..\dist\MusiParts\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MusiParts"; Filename: "{app}\MusiParts.exe"
Name: "{group}\Désinstaller MusiParts"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MusiParts"; Filename: "{app}\MusiParts.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MusiParts.exe"; Description: "Lancer MusiParts"; Flags: nowait postinstall skipifsilent
