"""Enable existing retriever diagnostics without replacing cluster settings."""

import argparse
import datetime
import difflib
from pathlib import Path
import shutil
import subprocess
import tempfile


def update_launcher(source):
    old_start = '        python tools/search/retrieval_server.py \\\n'
    new_start = ('        RETRIEVER_STARTUP_DIAGNOSTICS="${RETRIEVER_STARTUP_DIAGNOSTICS:-1}" '
                 'python -u tools/search/retrieval_server.py \\\n')
    old_wait = '        wait_for_retriever "$RETRIEVER_URL"\n'
    new_wait = ('        wait_for_retriever "$RETRIEVER_URL" "$RETRIEVER_PID" '
                '"$RUN_LOG_DIR/retriever.log"\n')
    updated = source
    for old, new in ((old_start, new_start), (old_wait, new_wait)):
        if new in updated:
            continue
        if updated.count(old) != 1:
            raise ValueError("Cannot uniquely locate the retriever launch/wait command; no files changed")
        updated = updated.replace(old, new, 1)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--launcher", default="scripts/llama3-8b-to-qwen25-7b-base.sh")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    launcher = (root / args.launcher).resolve()
    server = root / "tools/search/retrieval_server.py"
    if "RETRIEVER_STARTUP_DIAGNOSTICS" not in server.read_text():
        parser.error("retrieval_server.py lacks startup diagnostics; upload the current version first")
    helper = root / "scripts/retriever_health.sh"
    if "retriever_log_file" not in helper.read_text():
        parser.error("retriever_health.sh lacks child/log diagnostics; upload the current version first")
    original = launcher.read_text()
    try:
        updated = update_launcher(original)
    except ValueError as error:
        parser.error(str(error))
    if updated == original:
        print("Retriever startup diagnostics already enabled; no files changed.")
        return
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh") as candidate:
        candidate.write(updated)
        candidate.flush()
        subprocess.run(["bash", "-n", candidate.name], check=True)
    if args.check_only:
        print("".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                         fromfile=str(launcher), tofile=str(launcher))), end="")
        return
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = root / "fix_backups" / ("retriever-startup-" + stamp) / launcher.name
    backup.parent.mkdir(parents=True)
    shutil.copy2(launcher, backup)
    launcher.write_text(updated)
    print("Updated:", launcher)
    print("Backup:", backup)
    print("Effective for the next retriever process started by this launcher.")


if __name__ == "__main__":
    main()
