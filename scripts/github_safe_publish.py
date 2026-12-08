"""Careful GitHub upload helper for an already-initialized SST-ReID checkout.

This never replaces existing remotes, never force-pushes, and never publishes
existing commit history. Read-only inspect is available with --inspect.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGET_OWNER = "bekShohruh"
TARGET_REPO = "SST-ReID"
TARGET = f"{TARGET_OWNER}/{TARGET_REPO}"


class Hold(Exception):
    pass


def cmd(*args: str, check: bool = True, output: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(list(args), cwd=ROOT, text=True, encoding="utf-8", errors="replace", capture_output=True)
    if check and p.returncode != 0:
        raise Hold(f"Command failed: {args[0]} {args[1] if len(args)>1 else ''}. See local terminal error (not credentials).\n{p.stderr.strip()[:900]}")
    if output and p.stdout.strip():
        print(p.stdout.rstrip())
    return p


def ask(text: str, expected: str) -> None:
    got = input(f"{text}\nType {expected} to proceed: ").strip()
    if got != expected:
        raise Hold("Not confirmed; no GitHub publication was performed.")


def realpath(s: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.realpath(s)))


def validate_root() -> None:
    if not (ROOT / ".git").exists():
        raise Hold("No .git found in this folder. Use the original upload script instead.")
    top = cmd("git", "rev-parse", "--show-toplevel", output=False).stdout.strip()
    if realpath(top) != realpath(str(ROOT)):
        raise Hold("Git top-level directory differs from this SST-ReID release folder; STOP to avoid uploading the wrong files.")
    if not (ROOT / "LICENSE").is_file() or not (ROOT / "pyproject.toml").is_file():
        raise Hold("Expected LICENSE or pyproject.toml missing; this might not be the SST-ReID release folder.")


def list_branch_and_files() -> None:
    print("\n--- Local Git status ---")
    status = cmd("git", "status", "--short", "--branch", output=False)
    print(status.stdout[:6000].rstrip() or "(clean)")
    print("\n--- Git remotes ---")
    remotes = cmd("git", "remote", output=False).stdout.strip().splitlines()
    print(", ".join(remotes) if remotes else "(none)")
    print("\n--- Existing Git history ---")
    count = cmd("git", "rev-list", "--all", "--count", output=False).stdout.strip()
    print(f"Commit objects reachable from local refs: {count or '0'}")
    if remotes:
        print("HOLD: Existing remote configuration requires human inspection; remote URLs are intentionally not printed.")
    if count and count != "0":
        print("HOLD: Existing commit history must be checked for secrets before public publication.")


def verify_environment() -> None:
    for name in ("git", "gh"):
        p = cmd(name, "--version", check=False, output=False)
        if p.returncode != 0:
            raise Hold(f"{name} is not found in this terminal.")
    user = cmd("gh", "api", "user", "--jq", ".login", check=False, output=False)
    if user.returncode != 0:
        raise Hold("GitHub login could not be verified. Run: gh auth login")
    login = user.stdout.strip()
    print("GitHub login:", login)
    if login.lower() != TARGET_OWNER.lower():
        raise Hold(f"Expected GitHub owner {TARGET_OWNER}; currently logged in as {login}. Refusing to publish to a different account.")


def check_no_history_or_remote() -> None:
    remotes = cmd("git", "remote", output=False).stdout.strip()
    if remotes:
        raise Hold("Git remote(s) already exist. No remotes will be overwritten. Use the inspection results to check the existing origin first.")
    count = cmd("git", "rev-list", "--all", "--count", output=False).stdout.strip()
    if count and count != "0":
        raise Hold("Existing local commits found. Their history may contain private files; stopping before publication. Send the inspection summary for a safe continuation.")
    # Refuse to create a second repository; also stop on CLI/network errors to avoid unsafe guessing.
    check = cmd("gh", "repo", "view", TARGET, "--json", "nameWithOwner", "--jq", ".nameWithOwner", check=False, output=False)
    if check.returncode == 0:
        raise Hold(f"The GitHub repository {TARGET} already exists. No duplicate will be created; inspect it before adding a remote.")
    # Verify the exact repository really is absent (HTTP 404), rather than treating a network/auth problem as absent.
    api = cmd("gh", "api", f"repos/{TARGET}", "--include", check=False, output=False)
    if api.returncode == 0:
        raise Hold(f"GitHub repository {TARGET} already exists.")
    combined = (api.stdout + "\n" + api.stderr).lower()
    if not re.search(r"(http/[^\n]*404|http 404|not found \(http 404\))", combined):
        raise Hold("Could not confirm that the target GitHub repository is absent (possible API/network issue). No publication performed.")


def safety_scan() -> None:
    local = ROOT / "scripts" / "local_config.bat"
    if local.exists():
        raise Hold("scripts/local_config.bat is present. Remove it from the publication folder before continuing.")
    scan = ROOT / "scripts" / "check_public_release.py"
    if not scan.is_file():
        raise Hold("Missing scripts/check_public_release.py; release cannot be validated.")
    python = (ROOT / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else None
    py = str(python) if python and python.is_file() else sys.executable
    p = cmd(py, str(scan), check=False, output=True)
    if p.returncode != 0:
        raise Hold("The public source scan failed. Stop and fix flagged files.")


def validate_stage() -> None:
    forbidden_ext = {".pt", ".pth", ".ckpt", ".onnx", ".engine", ".jpg", ".jpeg", ".zip"}
    names = cmd("git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", output=False).stdout.split("\0")
    bad = []
    sizes = []
    for name in names:
        if not name:
            continue
        slash = name.replace("\\", "/").lower()
        p = ROOT / name
        if (p.suffix.lower() in forbidden_ext or slash.startswith(("local_results/", ".venv/", "venv/", "dist/", "build/", "release_upload_logs/")) or slash.endswith("local_config.bat") or p.name == ".env"):
            bad.append(name)
        if p.is_file() and p.stat().st_size > 15 * 1024 * 1024:
            sizes.append(name)
    if bad or sizes:
        raise Hold("Unsafe staged files detected. No publication performed.\n" + "\n".join((bad + sizes)[:30]))
    print(f"Staged files: {len([n for n in names if n])}")
    sample = [n for n in names if n]
    print("\n".join("  " + n for n in sample[:25]))
    if len(sample) > 25:
        print(f"  ... plus {len(sample)-25} more")
    if not sample:
        raise Hold("No files staged. Nothing to publish.")


def publish() -> None:
    validate_root()
    print(f"Target: https://github.com/{TARGET} (PUBLIC)")
    list_branch_and_files()
    verify_environment()
    check_no_history_or_remote()
    name = cmd("git", "config", "user.name", check=False, output=False).stdout.strip()
    email = cmd("git", "config", "user.email", check=False, output=False).stdout.strip()
    if not name or not email:
        raise Hold('Git commit author not configured. Run: git config --global user.name "Your Name" and git config --global user.email "Your GitHub email"')
    print("Git author configured:", name)
    safety_scan()
    print("\nRights review is a separate human responsibility: coauthors and third-party sources must be authorized.")
    ask("Confirm you have reviewed ownership, copyright, third-party licenses, and public release permissions.", "RIGHTS-APPROVED")
    ask("This will stage project files locally, then request a second confirmation before creating a PUBLIC GitHub repository.", "STAGE")
    cmd("git", "add", "-A", output=False)
    validate_stage()
    ask("Review the staged file list above. Authorize local commit and PUBLIC GitHub creation?", "PUBLISH")
    cmd("git", "commit", "-m", "Initial public SST-ReID research release")
    cmd("git", "branch", "-M", "main")
    print("Creating public GitHub repository and pushing main. No force options are used.")
    result = cmd("gh", "repo", "create", TARGET, "--public", "--source", ".", "--remote", "origin", "--push", check=False, output=True)
    if result.returncode != 0:
        raise Hold("GitHub creation/push failed after local commit; no remote was replaced. Run 'git remote' and 'gh repo view bekShohruh/SST-ReID' to diagnose; do not delete .git.")
    print(f"\nSUCCESS: https://github.com/{TARGET}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="Read-only diagnostics")
    ap.add_argument("--publish", action="store_true", help="Safely publish only an empty-history repo with no remotes")
    args = ap.parse_args()
    try:
        if args.inspect:
            validate_root()
            list_branch_and_files()
            print("\nInspection complete. No files were changed and nothing was uploaded.")
        elif args.publish:
            publish()
        else:
            ap.print_help()
    except (Hold, KeyboardInterrupt) as exc:
        print("\nHOLD:", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
