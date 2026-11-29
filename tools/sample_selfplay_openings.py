"""从 WXF、DPXQ 的标准开局抽样，排除训练开局库和已用评测盘面。"""

import argparse
import csv
import gzip
import random
import re
import sys
from itertools import islice
from pathlib import Path

START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR"
START_TAG = f'[FEN "{START} w - - 0 1"]'
MOVE = re.compile(r"\b([a-i][0-9])-([a-i][0-9])\b", re.I)
PIECE_NAMES = bytes.maketrans(b"heHE", b"nbNB")


def board_keys(moves):
    """按 FEN 的行棋方区分左右镜像及旋转换色的同一盘面。"""
    board = list("".join(
        "." * int(piece) if piece.isdigit() else piece
        for rank in reversed(START.split("/")) for piece in rank
    ))
    for a, y, b, z in moves:
        source = ord(a) - ord("a") + 9 * int(y)
        target = ord(b) - ord("a") + 9 * int(z)
        if board[source] == ".":
            raise ValueError(f"棋谱起点为空 {a}{y}{b}{z}")
        board[target], board[source] = board[source], "."
    ranks = ["".join(board[i:i + 9]) for i in range(81, -1, -9)]
    side = b"b" if len(moves) % 2 else b"w"
    rotated = [rank[::-1].swapcase() for rank in reversed(ranks)]
    keys = set()
    for view, turn in ((ranks, side), (rotated, b"b" if side == b"w" else b"w")):
        for rows in (view, [rank[::-1] for rank in view]):
            fen = re.sub(r"\.+", lambda m: str(len(m[0])), "/".join(rows))
            keys.add((fen.encode("ascii"), turn))
    return keys


def sample_corpus(name, path, seed, count, used_ids, used_boards):
    games = path.read_text(encoding="utf-8", errors="replace").split('[Game "')[1:]
    order = random.Random(f"{seed}-{name}").sample(range(len(games)), len(games))
    candidates = []
    for index in order:
        game_id = f"{name}-{index}"
        if game_id in used_ids or START_TAG not in games[index]:
            continue
        moves = [(m[1] + m[2]).lower() for m in islice(MOVE.finditer(games[index]), 8)]
        if len(moves) != 8:
            continue
        keys = board_keys(moves)
        if not keys.isdisjoint(used_boards):
            continue
        used_ids.add(game_id)
        used_boards.update(keys)
        candidates.append((game_id, moves, keys))
        if len(candidates) == count:
            break
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wxf", type=Path, required=True)
    parser.add_argument("--dpxq", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--seed", required=True)
    parser.add_argument("--per-source", type=int, default=8)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("--per-source 必须为正数")
    used_ids, used_boards = set(), set()
    for fixture in args.exclude:
        with fixture.open(encoding="utf-8-sig") as source:
            for game_id, prefix in csv.reader(source, delimiter="\t"):
                used_ids.add(game_id)
                used_boards.update(board_keys(prefix.split()))
    groups = [
        sample_corpus(name, path, args.seed, max(100, 12 * args.per_source), used_ids, used_boards)
        for name, path in (("wxf", args.wxf), ("dpxq", args.dpxq))
    ]
    candidates = {key for group in groups for _, _, keys in group for key in keys}
    occupied = set()
    positions = 0
    with gzip.open(args.book, "rb") as book:
        for line in book:
            line = line.strip()
            if not (line.startswith(b'[FEN "') and line.endswith(b'"]')):
                continue
            board, side, *_ = line[6:-2].split()
            key = (board.translate(PIECE_NAMES), side)
            if key in candidates:
                occupied.add(key)
            positions += 1
    if not positions:
        parser.error("开局库没有可识别的 FEN")
    selected = []
    for group in groups:
        available = [(game_id, " ".join(moves)) for game_id, moves, keys in group
                     if keys.isdisjoint(occupied)]
        if len(available) < args.per_source:
            parser.error("库外开局不足，请更换种子或减少抽样数")
        selected.extend(available[:args.per_source])
    csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(selected)


if __name__ == "__main__":
    main()
