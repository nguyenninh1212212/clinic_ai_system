from pathlib import Path

root = Path(__file__).resolve().parent.parent / "clinic_management_system_fe/src/features/ai-chat"
for filename, expected in (("ClinicalAiChatWidget.tsx", ["CloseIcon", "SendIcon"]),
                           ("DoctorAiChatPage.tsx", ["SendOutlinedIcon"])):
    path = root / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    for position, line in enumerate(lines):
        if "@mui/icons-material/" not in line or "ChatOutlinedIcon" in line or "RestartAltIcon" in line:
            continue
        alias = line.split()[1]
        canonical = expected[index]
        lines[position] = f"import {canonical} from '@mui/icons-material/{canonical}';"
        content = "\n".join(lines).replace(f"<{alias}/>", f"<{canonical}/>")
        lines = content.splitlines()
        index += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Restored MUI icon imports and JSX names.")
