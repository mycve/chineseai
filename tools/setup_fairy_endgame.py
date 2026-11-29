"""从 Fairy-Stockfish 官方 14.0.1 XQ 发布安装可选的象棋残局组件。"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import urllib.request

RELEASE = "https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/fairy_sf_14_0_1_xq/"
NETWORK = "xiangqi-83f16c17fe26.nnue"
DIGEST = {
    NETWORK: "83f16c17fe266f8d0904cb7cd8997777ee6a618a82b5d7fd32d52f570c760a25",
    "fairy-stockfish-largeboard_x86-64": "7584bbf366f4be1c88ed37ded80c496dd561ddf0c5b4f5a710702500aa49dc56",
    "fairy-stockfish-largeboard_x86-64.exe": "38c173576c13407b610a03da8c31144bbdee9f49d9d789c4e7b681cc18d36221",
    "fairy-stockfish-largeboard_x86-64-bmi2": "432ce4325533fa40bb4dfeb03ce7338bd8c994c602cad65b5452b1e8a6dfbaf3",
    "fairy-stockfish-largeboard_x86-64-bmi2.exe": "3e95f29fc5ce4d8f7fb3df433bc8323f4ff0386cfa1bd8195316e7db35d3d503",
}

def fetch(name, folder, local):
    file = folder / name
    if local:
        shutil.copyfile(local / name, file)
    else:
        with urllib.request.urlopen(RELEASE + name, timeout=60) as response, file.open("wb") as output:
            shutil.copyfileobj(response, output)
    with file.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST[name]:
        raise ValueError(f"{name} SHA-256 校验失败")
    return file

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("generic", "bmi2"), default="generic",
                        help="具备 BMI2 的 x86-64 主机可选 bmi2 以复现实测配置")
    parser.add_argument("--from-dir", type=Path, help="从已下载的官方发布文件离线安装")
    args = parser.parse_args()
    if platform.machine().lower() not in ("x86_64", "amd64") or platform.system() not in ("Linux", "Windows"):
        parser.error("此版本仅提供 Windows 或 Linux x86-64 程序")
    suffix = ".exe" if os.name == "nt" else ""
    name = "fairy-stockfish-largeboard_x86-64" + ("-bmi2" if args.arch == "bmi2" else "") + suffix
    dest = Path(__file__).resolve().parents[1] / "data/fairy-xiangqi"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        folder = Path(temp)
        network = fetch(NETWORK, folder, args.from_dir)
        binary = fetch(name, folder, args.from_dir)
        binary.chmod(0o755)
        probe = subprocess.run([str(binary)], cwd=folder, input=(
            "uci\nsetoption name UCI_Variant value xiangqi\nsetoption name Use NNUE value true\n"
            f"setoption name EvalFile value {NETWORK}\nisready\nposition startpos\ngo depth 1\nquit\n"
        ), capture_output=True, text=True, timeout=10, check=True)
        if "readyok" not in probe.stdout.splitlines() or not any(
            s.startswith("bestmove ") and s.split()[1] not in ("0000", "(none)") for s in probe.stdout.splitlines()
        ):
            raise RuntimeError("引擎初始化或试走失败")
        network.replace(dest / NETWORK)
        binary.replace(dest / ("fairy-stockfish" + suffix))
    print(f"Fairy-Stockfish 14.0.1 XQ 已安装到 {dest}")

if __name__ == "__main__":
    main()
