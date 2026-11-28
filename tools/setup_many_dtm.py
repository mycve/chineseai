"""安装正式 UCI 的多子残局表，压缩表约 2.29 GiB。
从项目根目录运行 python3 tools/setup_many_dtm.py，然后启动 chineseai-uci。
Linux x86-64 需要 git、rsync、C 和 C++ 编译器；Windows x64 使用 Zig 和 WSL rsync。
安装程序根据固定版本构建本地探针并校验每张表。对局期间从 data/chessdb-conversion 读取。
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from setup_chessdb_dtm import MIRROR, REVISION, SOURCE, standalone_reader

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src/uci/many_materials.txt"
DEST = ROOT / "data/chessdb-conversion"
GROUP_HASH = "bfa5048fa2293ea3da9ebe9e98dcfefd840229add8a303f12a386b3fe1bc2630"


def verified(path, expected):
    if not path.is_file():
        return False
    digest = sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


def compile_probe(source, zig):
    probe = source / "extensions/ccegtbprobe"
    windows = os.name == "nt"
    reader = standalone_reader(probe).replace('"/data/EGTB_DTC/"', '"./"')
    pieces = (probe / "piece_set.cpp").read_text(encoding="utf8").replace("/home/apache/GROUP.dat", "GROUP.dat")
    if windows:
        reader = reader.replace("#include <sys/uio.h>", "#include <io.h>").replace("#include <pthread.h>", "")
        reader = reader.replace("off64_t", "int64_t").replace(
            "ssize_t r = pread64(fd, buf, n, off);",
            "if (_lseeki64(fd, off, SEEK_SET) != off) return false;\n    int r = _read(fd, buf, (unsigned)n);",
        ).replace("open(file_name, O_RDONLY)", "open(file_name, O_RDONLY | O_BINARY)")
        pieces = pieces.replace('open("GROUP.dat", O_RDONLY)', 'open("GROUP.dat", O_RDONLY | O_BINARY)')
    driver = Path(__file__).with_name("many_probe.cpp").read_text(encoding="utf8")
    (probe / "many.cpp").write_text(reader + driver, encoding="utf8")
    (probe / "many_set.cpp").write_text(pieces, encoding="utf8")
    library = (probe / "LZMA/LzmaLib.c").read_text(encoding="utf8")
    (probe / "LZMA/ManyDecode.c").write_text(
        library[:library.index("MY_STDAPI LzmaCompress")] + library[library.index("MY_STDAPI LzmaUncompress"):], encoding="utf8"
    )
    common = ["-O2", "-ffunction-sections", "-fdata-sections"]
    def compiler(cxx):
        if windows:
            return [zig, "c++" if cxx else "cc", "-target", "x86_64-windows-gnu"]
        return ["c++" if cxx else "cc"]
    objects = []
    for src in ("many.cpp", "many_set.cpp", "../ccboard/xiangqi.cpp", "LZMA/Alloc.c", "LZMA/CpuArch.c", "LZMA/LzmaDec.c", "LZMA/ManyDecode.c"):
        obj = Path(src).stem + ".o"
        cxx = src.endswith(".cpp")
        flags = ["-std=c++17", "-Wno-register", "-mpopcnt"] if cxx else []
        subprocess.run([*compiler(cxx), *common, *flags, "-c", src, "-o", obj], cwd=probe, check=True)
        objects.append(obj)
    name = "probe-conversion.exe" if windows else "probe-conversion"
    subprocess.run([*compiler(True), "-Wl,--gc-sections", *objects, "-o", name], cwd=probe, check=True)
    return probe / name, probe / "GROUP.dat"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="固定版本源码的 Git 仓库，可以是本地路径")
    parser.add_argument("--tables-from", type=Path, help="从已有目录复制并校验压缩表")
    parser.add_argument("--zig", default="zig", help="Windows 原生 Zig 编译器路径")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    tables = {name: digest for name, digest, _ in (line.split() for line in MANIFEST.read_text(encoding="ascii").splitlines())}
    with tempfile.TemporaryDirectory(dir=DEST) as directory:
        stage = Path(directory)
        source = stage / "source"
        source.mkdir()
        repo = str(Path(args.source).resolve()) if Path(args.source).exists() else args.source
        for cmd in (["git","init","-q"], ["git","fetch","-q","--depth=1",repo,REVISION], ["git","checkout","-q","--detach","FETCH_HEAD"]):
            subprocess.run(cmd, cwd=source, check=True)
        binary, group = compile_probe(source, args.zig)
        if not verified(group, GROUP_HASH):
            raise ValueError("分组索引校验失败")
        missing = [name for name, digest in tables.items() if not verified(DEST / name, digest)]
        if args.tables_from:
            for name in missing:
                shutil.copy2(args.tables_from / name, stage / name)
        elif missing:
            rsync = ["wsl", "--exec", "rsync"] if os.name == "nt" else ["rsync"]
            for suffix, mirror in ((".lzdtm", MIRROR), (".lzdtc", MIRROR.replace("EGTB_DTM", "EGTB_DTC"))):
                names = [name for name in missing if name.endswith(suffix)]
                if names:
                    (stage / "files.txt").write_text("\n".join(names) + "\n", encoding="ascii", newline="\n")
                    subprocess.run([*rsync, "-4", "--timeout=60", "--contimeout=20", "--files-from=files.txt", mirror, "./"], cwd=stage, check=True)
        for name in missing:
            if not verified(stage / name, tables[name]):
                raise ValueError(f"{name} 校验失败")
        for name in missing:
            (stage / name).replace(DEST / name)
        shutil.copy2(group, stage / "GROUP.dat")
        (stage / "GROUP.dat").replace(DEST / "GROUP.dat")
        test = subprocess.run([str(binary)], cwd=DEST, input="", capture_output=True, text=True, timeout=8, check=True)
        if test.stdout.strip() != "ready":
            raise RuntimeError("探针启动校验失败")
        binary.replace(DEST / binary.name)
    print(f"{len(tables)} 个多子残局表已校验并安装到 {DEST}")


if __name__ == "__main__":
    main()
