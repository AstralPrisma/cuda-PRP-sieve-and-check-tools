# SPDX-License-Identifier: GPL-2.0-or-later
"""Convert a GFPPSV mul-mode (ABC/ABCD) survivor file to GFPPS expressions or tasks.

Supports factorial (k*n!+/-1) and primorial (k*n#+/-1) twin or independent
ABC/ABCD files produced by GFPPSV --op mul (or legacy GPRSV_K -t 2/-t 3).
Does not upload anything or award credit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def parse_mul_survivors(path: Path):
    raw = path.read_bytes()
    if len(raw) > 512 * 1024 * 1024:
        raise ValueError("Input file exceeds 512 MiB limit")
    text = raw.decode("ascii")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Input file is empty")
    header = lines[0]
    sieved_to = None
    tail = re.search(r"\s*//\s*Sieved\s+to\s+(\d+)\s*$", header, re.I)
    if tail:
        sieved_to = int(tail.group(1))
        header = header[: tail.start()].rstrip()

    twin_m = re.fullmatch(
        r"ABC(D)?\s+\$a\*(\d+)([!#])\+1\s*&\s*\$a\*(\d+)([!#])-1(?:\s*\[(\d+)\])?",
        header,
        re.I,
    )
    ind_m = re.fullmatch(r"ABC\s+\$a\*(\d+)([!#])\$b", header, re.I)

    candidates: list[tuple[int, int]] = []
    if twin_m:
        if twin_m.group(2) != twin_m.group(4) or twin_m.group(3) != twin_m.group(5):
            raise ValueError("Mismatched twin header parameters")
        n = int(twin_m.group(2))
        family = twin_m.group(3)
        fmt = "ABCD" if twin_m.group(1) else "ABC"
        mode = "twin"
        ks: list[int] = []
        if fmt == "ABCD":
            if twin_m.group(6) is None:
                raise ValueError("ABCD header missing initial [k]")
            cur = int(twin_m.group(6))
            ks.append(cur)
            for row in lines[1:]:
                d = int(row)
                if d <= 0:
                    raise ValueError("ABCD delta must be positive")
                cur += d
                ks.append(cur)
        else:
            for row in lines[1:]:
                ks.append(int(row))
        for k in ks:
            candidates.append((k, 1))
            candidates.append((k, -1))
    elif ind_m:
        n = int(ind_m.group(1))
        family = ind_m.group(2)
        fmt = "ABC"
        mode = "independent"
        for row in lines[1:]:
            m = re.fullmatch(r"(\d+)\s+([+-]1)", row)
            if not m:
                raise ValueError(f"Malformed independent ABC row: {row}")
            candidates.append((int(m.group(1)), int(m.group(2))))
    else:
        raise ValueError(f"Unsupported GFPPSV mul header: {lines[0]}")

    meta = {
        "n": n,
        "family": family,
        "mode": mode,
        "format": fmt,
        "sieved_to": sieved_to,
        "candidates": len(candidates),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return meta, candidates


def expression(meta, k: int, sign: int) -> str:
    return f"{k}*{meta['n']}{meta['family']}{'+' if sign == 1 else '-'}1"


def server_tasks(meta, rows):
    fam_tag = "F" if meta["family"] == "!" else "P"
    for k, sign in rows:
        cand = expression(meta, k, sign)
        name = f"GFPPS_cand_MUL_{meta['n']}_{k}_{fam_tag}_{'S' if sign == 1 else 'R'}.txt"
        yield {"filename": name, "content": f"GFPPS\n{cand}\n"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    dest = ap.add_mutually_exclusive_group(required=True)
    dest.add_argument("--expressions", type=Path)
    dest.add_argument("--out-dir", type=Path)
    dest.add_argument("--manifest", type=Path)
    args = ap.parse_args()
    meta, rows = parse_mul_survivors(args.input)

    if args.expressions:
        with args.expressions.open("x", encoding="ascii", newline="\n") as f:
            for k, sign in rows:
                f.write(expression(meta, k, sign) + "\n")
    elif args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        marker = args.out_dir / "INCOMPLETE"
        marker.write_text("Do not import until manifest.json is present.\n", encoding="ascii")
        for task in server_tasks(meta, rows):
            with (args.out_dir / task["filename"]).open("x", encoding="ascii", newline="\n") as f:
                f.write(task["content"])
        (args.out_dir / "manifest.json").write_text(
            json.dumps({"format": "GFPPS-mul-v1", "source": meta, "files": len(rows)}, indent=2) + "\n",
            encoding="utf-8",
        )
        marker.unlink()
    else:
        with args.manifest.open("x", encoding="ascii", newline="\n") as f:
            for task in server_tasks(meta, rows):
                f.write(json.dumps(task, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())

    print(
        json.dumps(
            {
                "tasks": len(rows),
                "sieved_to": meta["sieved_to"],
                "input_sha256": meta["input_sha256"],
                "uploaded": False,
                "credit_awarded": False,
            }
        )
    )


if __name__ == "__main__":
    main()
