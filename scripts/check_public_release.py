"""Read-only pre-push source and binary scan, NOT a substitute for a rights audit."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
banned={".pt",".pth",".ckpt",".onnx",".engine",".jpg",".jpeg",".mp4",".avi"}
bad=[]
for p in root.rglob("*"):
    if not p.is_file() or any(s in p.parts for s in (".venv","venv","dist","build",".git","__pycache__")):
        continue
    if p.suffix.lower() in banned:bad.append((p,"restricted binary/dataset material"));continue
    if p.stat().st_size>15*1024*1024:bad.append((p,"unexpected >15MiB"));continue
    if p.suffix.lower() in (".py",".md",".txt",".bat",".json",".toml",".yml",".yaml"):
        if p.name == "check_public_release.py":continue
        txt=p.read_text(encoding="utf-8",errors="replace")
        if re.search(r"[A-Za-z]:\\(?:Users|dataset|python_folder)\\",txt,re.I):
            bad.append((p,"workstation-specific absolute path"))
        if re.search(r"(?i)(github_pat_[A-Za-z0-9_]{12,}|ghp_[A-Za-z0-9]{15,}|pypi-[A-Za-z0-9_-]{25,}|-----BEGIN (?:RSA|OPENSSH) PRIVATE KEY-----)",txt):
            bad.append((p,"possible credential"))
if bad:
    for p,n in bad:print("FLAG:",p.relative_to(root),n)
    raise SystemExit(f"HOLD: {len(bad)} flagged items")
lic = root / "LICENSE"
if not lic.exists() or not lic.read_text(encoding="utf-8").startswith("MIT License\n"):
    raise SystemExit("HOLD: missing/invalid MIT LICENSE")
project_cfg = (root / "pyproject.toml").read_text(encoding="utf-8")
if 'license = "MIT"' not in project_cfg or 'license-files = ["LICENSE"]' not in project_cfg:
    raise SystemExit("HOLD: PyPI MIT metadata is absent")
print("Source safety scan passed; separate human rights review remains required")
