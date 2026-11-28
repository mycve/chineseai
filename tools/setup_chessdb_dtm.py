"""Build the local ChessDB probe and fetch the file index. Run on Linux or WSL."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, groupby, islice, product
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile


SOURCE = "https://github.com/noobpwnftw/chessdb.git"
REVISION = "ab6c33133dba40e46a6f9828696c959fb4940221"
MIRROR = "rsync://ftp.chessdb.cn/ftp/pub/EGTB_DTM/"
DEST = Path(__file__).resolve().parents[1] / "data" / "chessdb-dtm"


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


def standalone_reader(probe_dir):
    upstream = (probe_dir / "ccegtbprobe.cpp").read_text(encoding="utf-8")
    # Keep the upstream index and file reader, replacing only the PHP entry point.
    reader = upstream[upstream.index("#include <unistd.h>"):]
    start = reader.index('#include "ccegtbprobe_arginfo.h"')
    end = reader.index("static inline int uncompress_lzma", start)
    reader = reader[:start] + reader[end:]
    start = reader.index("PHP_MINIT_FUNCTION(ccegtbprobe)")
    end = reader.index("static bool read_egtb_value_cached", start)
    reader = reader[:start] + reader[end:]
    reader = reader.replace('"/data/EGTB_DTM/"', '"./"')
    reader = reader.replace(
        "if (!slot || slot->error || !slot->done) return false;",
        "if (!slot || slot->error || !slot->done || "
        "(blk_offset << 1) + sizeof(U16) > slot->decoded_size) return false;",
    )
    return reader


def build(source, *, batch=False):
    probe_dir = source / "extensions" / "ccegtbprobe"
    reader = standalone_reader(probe_dir) + r"""

#include <iostream>
#include <string>

bool print_score(const char* fen) {
    Position position;
    if (!position.from_fen(fen) || !position.is_legal() ||
        position.number[WhitePawn] >= 4 || position.number[BlackPawn] >= 4) {
        return false;
    }
    ProbeSession session;
    U16 raw;
    U64 flags;
    if (!probe_egtb(position, true, raw, flags, &session)) return false;
    std::printf("%d\n", decode_root_dtm(raw));
    return true;
}

int main(int argc, char** argv) {
    if (argc > 2) return 1;
    init();
    piece_index_init();
    if (!group_init()) return 1;
    if (argc == 2) return print_score(argv[1]) ? 0 : 1;
    for (std::string fen; std::getline(std::cin, fen); ) {
        if (!print_score(fen.c_str())) std::puts("missing");
    }
    return 0;
}
"""
    (probe_dir / "probe.cpp").write_text(reader, encoding="utf-8")
    piece_set = probe_dir / "piece_set.cpp"
    piece_set.write_text(
        piece_set.read_text(encoding="utf-8").replace("/home/apache/GROUP.dat", "GROUP.dat"),
        encoding="utf-8",
    )
    objects = []
    for name in ("Alloc", "CpuArch", "LzmaDec"):
        obj = f"{name}.o"
        run("cc", "-O2", "-c", f"LZMA/{name}.c", "-o", obj, cwd=probe_dir)
        objects.append(obj)
    run(
        "c++", "-std=c++17", "-O2", "-pthread", "-mpopcnt",
        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
        "probe.cpp", "piece_set.cpp", "../ccboard/xiangqi.cpp",
        "LZMA/LzmaLib.c", *objects, "-o", "probe", cwd=probe_dir,
    )
    if batch:
        return probe_dir / "probe"
    for name in ("GROUP.dat", "probe"):
        temporary = DEST / f"{name}.new"
        shutil.copy2(probe_dir / name, temporary)
        temporary.replace(DEST / name)


def canonical_fen(board, side):
    def mirror(layout):
        return "/".join(rank[::-1] for rank in layout.split("/"))

    swapped = board[::-1].swapcase()
    other = "b" if side == "w" else "w"
    return min(
        f"{board} {side}",
        f"{mirror(board)} {side}",
        f"{swapped} {other}",
        f"{mirror(swapped)} {other}",
    )


def uci_cache_positions(attacker, advisor_count, elephant_count):
    red_palace = [r * 9 + f for r in (7, 8, 9) for f in (3, 4, 5)]
    black_palace = [r * 9 + f for r in (0, 1, 2) for f in (3, 4, 5)]
    advisors = (3, 5, 13, 21, 23)
    elephants = (2, 6, 18, 22, 26, 38, 42)
    symbols = "Kk" + attacker + "a" * advisor_count + "b" * elephant_count
    for red, black, piece, guard_a, guard_b in product(
        red_palace, black_palace, range(90),
        combinations(advisors, advisor_count), combinations(elephants, elephant_count),
    ):
        squares = (red, black, piece, *guard_a, *guard_b)
        if len(set(squares)) != len(symbols):
            continue
        # 帅将同列时，必须有棋子相隔。
        if red % 9 == black % 9 and not any(
            sq % 9 == red % 9 and black < sq < red for sq in squares[2:]
        ):
            continue
        board = ["."] * 90
        for square, symbol in zip(squares, symbols):
            board[square] = symbol
        ranks = [
            "".join(
                str(len(list(group))) if symbol == "." else "".join(group)
                for symbol, group in groupby(board[start:start + 9])
            )
            for start in range(0, 90, 9)
        ]
        if ranks > [rank[::-1] for rank in ranks]:
            continue
        layout = "/".join(ranks)
        for side in ("w", "b"):
            yield canonical_fen(layout, side)


def export_uci_cache(probe):
    required = ("GROUP.dat", "KNK.lzdtm", "KNKA.lzdtm", "KRK.lzdtm", "KRKB.lzdtm", "KRKBB.lzdtm")
    missing = [name for name in required if not (DEST / name).is_file()]
    if missing:
        raise RuntimeError("缺少残局表：" + ", ".join(missing))

    materials = (
        ("N", 0, 0), ("N", 1, 0), ("N", 0, 1), ("N", 2, 0), ("N", 0, 2), ("N", 1, 1),
        ("R", 0, 0), ("R", 0, 1), ("R", 0, 2), ("R", 1, 0), ("R", 1, 1), ("R", 1, 2),
    )
    # 批量探测时会反复访问这些表。先放到 WSL 本地文件系统，避免跨挂载点读取。
    with (tempfile.TemporaryDirectory(prefix="chessdb-uci-tables-") as tables,
          tempfile.TemporaryDirectory(dir=DEST) as cache,
          ThreadPoolExecutor(max_workers=8) as workers):
        temporary = Path(cache) / "uci-dtm.sqlite"
        shutil.copy2(DEST / "GROUP.dat", tables)

        def probe_batch(batch):
            output = subprocess.check_output(
                [str(probe)], input="\n".join(batch) + "\n", text=True, cwd=tables
            ).splitlines()
            if len(output) != len(batch):
                raise RuntimeError("残局探针输出的分数条数有误")
            return [(fen, int(score)) for fen, score in zip(batch, output) if score != "missing"]

        db = sqlite3.connect(temporary)
        try:
            with db:
                db.execute("CREATE TABLE uci_dtm (fen TEXT PRIMARY KEY, score INTEGER NOT NULL) WITHOUT ROWID")
                for attacker, advisors, elephants in materials:
                    table = DEST / (f"K{attacker}K" + "A" * advisors + "B" * elephants + ".lzdtm")
                    if not table.is_file():
                        continue
                    shutil.copy2(table, tables)
                    positions = uci_cache_positions(attacker, advisors, elephants)
                    batches = iter(lambda: list(islice(positions, 8192)), [])
                    while group := list(islice(batches, 8)):
                        for rows in workers.map(probe_batch, group):
                            db.executemany("INSERT OR IGNORE INTO uci_dtm VALUES (?, ?)", rows)
                count = db.total_changes
                if count == 0:
                    raise RuntimeError("残局探针没有返回可用分数")
        finally:
            db.close()
        temporary.replace(DEST / "uci-dtm.sqlite")
    print(f"UCI DTM cache ready ({count} scores)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="本地 ChessDB 源码仓库")
    parser.add_argument("--uci-cache", action="store_true", help="用已下载的残局表生成 UCI 缓存")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chessdb-probe-") as directory:
        source = Path(directory)
        run("git", "init", "-q", cwd=source)
        upstream = str(Path(args.source).resolve()) if args.source else SOURCE
        run("git", "fetch", "-q", "--depth=1", upstream, REVISION, cwd=source)
        run("git", "checkout", "-q", "--detach", "FETCH_HEAD", cwd=source)
        probe = build(source, batch=args.uci_cache)
        if args.uci_cache:
            export_uci_cache(probe)
            return

    listing = subprocess.check_output(
        ["rsync", "--list-only", "--contimeout=15", "--timeout=30", MIRROR],
        text=True,
    )
    files = sorted(set(re.findall(r"\bK[ABKRNCP]+\.lzdtm$", listing, re.MULTILINE)))
    if not files:
        raise RuntimeError("ChessDB DTM mirror returned an empty index")
    index = DEST / "files.txt.new"
    index.write_text("\n".join(files) + "\n", encoding="ascii")
    index.replace(DEST / "files.txt")
    print(f"ChessDB DTM probe ready ({len(files)} indexed tables)")


if __name__ == "__main__":
    main()
