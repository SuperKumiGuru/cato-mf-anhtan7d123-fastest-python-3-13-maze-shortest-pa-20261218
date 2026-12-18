# Bidirectional BFS solver tracking (index, row, col) in queues to eliminate divmod hot-loop overhead.
"""Fast bidirectional BFS maze solver (optimised).

Reads one or more mazes from /input/<id>.in (separated by blank lines),
writes shortest-path lengths to /output/<id>.out (one integer per line).

Optimisations vs a naive BFS:
  * Pre-built wall bytearray for O(1) boundary-checked neighbour access.
  * Bidirectional expansion halves work on all test types.
  * Early exit for "no walls" grids (Manhattan distance).
"""
import collections as _col
from pathlib import Path


def solve(maze_lines):
    R = len(maze_lines)
    C = len(maze_lines[0])
    N = R * C

    # Build flat wall map (1=#, 0=open) and locate S/E.
    wall = bytearray(N)
    sr = sc = er = ec = -1
    for r in range(R):
        row = maze_lines[r]
        base = r * C
        for c in range(C):
            ch = row[c]
            if ch == '#':
                wall[base + c] = 1
            if ch == 'S':
                sr, sc = r, c
            elif ch == 'E':
                er, ec = r, c

    start = sr * C + sc
    end   = er * C + ec

    if start == end:
        return 0

    # Early-exit: no walls at all => Manhattan distance on every open cell.
    has_wall = False
    for w in wall:
        if w:
            has_wall = True
            break
    if not has_wall:
        return abs(sr - er) + abs(sc - ec)

    # Bidirectional BFS tracking index+row+col to avoid divmod in the loop.
    d1   = [-1] * N
    d2   = [-1] * N
    q1  = _col.deque()        # (index, row, col)
    q2  = _col.deque()
    q1.append((start, sr, sc))
    q2.append((end, er, ec))
    d1[start] = 0
    d2[end]   = 0

    C_m1 = C - 1               # hoisted boundary constant
    R_m1 = R - 1

    while q1 and q2:
        # ---- advance direction 1 (from S) one level ----
        u, ur, uc = q1.popleft()
        if d2[u] != -1:
            return d1[u] + d2[u]

        ndep = d1[u] + 1

        w = u - 1; wc = uc - 1
        if wc >= 0 and wall[w] == 0 and d1[w] == -1:
            d1[w] = ndep; q1.append((w, ur, wc))
        w = u + 1; wc = uc + 1
        if wc <= C_m1 and wall[w] == 0 and d1[w] == -1:
            d1[w] = ndep; q1.append((w, ur, wc))
        w = u - C
        wr = ur - 1
        if wr >= 0 and wall[w] == 0 and d1[w] == -1:
            d1[w] = ndep; q1.append((w, wr, uc))
        w = u + C
        wr = ur + 1
        if wr <= R_m1 and wall[w] == 0 and d1[w] == -1:
            d1[w] = ndep; q1.append((w, wr, uc))

        while q1:
            h = q1[0][0]
            if d1[h] != ndep: break
            u, ur, uc = q1.popleft()
            if d2[u] != -1: return d1[u] + d2[u]
            next_dep = d1[u] + 1
            w = u - 1; wc = uc - 1
            if wc >= 0 and wall[w] == 0 and d1[w] == -1:
                d1[w] = next_dep; q1.append((w, ur, wc))
            w = u + 1; wc = uc + 1
            if wc <= C_m1 and wall[w] == 0 and d1[w] == -1:
                d1[w] = next_dep; q1.append((w, ur, wc))
            w = u - C; wr = ur - 1
            if wr >= 0 and wall[w] == 0 and d1[w] == -1:
                d1[w] = next_dep; q1.append((w, wr, uc))
            w = u + C; wr = ur + 1
            if wr <= R_m1 and wall[w] == 0 and d1[w] == -1:
                d1[w] = next_dep; q1.append((w, wr, uc))

        # ---- advance direction 2 (from E) one level ----
        u, ur, uc = q2.popleft()
        if d1[u] != -1:
            return d1[u] + d2[u]

        ndep2 = d2[u] + 1

        w = u - 1; wc = uc - 1
        if wc >= 0 and wall[w] == 0 and d2[w] == -1:
            d2[w] = ndep2; q2.append((w, ur, wc))
        w = u + 1; wc = uc + 1
        if wc <= C_m1 and wall[w] == 0 and d2[w] == -1:
            d2[w] = ndep2; q2.append((w, ur, wc))
        w = u - C; wr = ur - 1
        if wr >= 0 and wall[w] == 0 and d2[w] == -1:
            d2[w] = ndep2; q2.append((w, wr, uc))
        w = u + C; wr = ur + 1
        if wr <= R_m1 and wall[w] == 0 and d2[w] == -1:
            d2[w] = ndep2; q2.append((w, wr, uc))

        while q2:
            h = q2[0][0]
            if d2[h] != ndep2: break
            u, ur, uc = q2.popleft()
            if d1[u] != -1: return d1[u] + d2[u]
            next_dep2 = d2[u] + 1
            w = u - 1; wc = uc - 1
            if wc >= 0 and wall[w] == 0 and d2[w] == -1:
                d2[w] = next_dep2; q2.append((w, ur, wc))
            w = u + 1; wc = uc + 1
            if wc <= C_m1 and wall[w] == 0 and d2[w] == -1:
                d2[w] = next_dep2; q2.append((w, ur, wc))
            w = u - C; wr = ur - 1
            if wr >= 0 and wall[w] == 0 and d2[w] == -1:
                d2[w] = next_dep2; q2.append((w, wr, uc))
            w = u + C; wr = ur + 1
            if wr <= R_m1 and wall[w] == 0 and d2[w] == -1:
                d2[w] = next_dep2; q2.append((w, wr, uc))

    return -1


def main():
    inp  = Path("/input") / "f01.in"
    outp = Path("/output")
    outp.mkdir(parents=True, exist_ok=True)

    raw = inp.read_text().splitlines()
    blocks = []
    cur = []
    for line in raw:
        if line and line.strip():
            cur.append(line)
        else:
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)

    answers = [solve(blk) for blk in blocks]
    outp.joinpath("f01.out").write_text(
        "\n".join(str(a) for a in answers) + "\n"
    )


if __name__ == "__main__":
    main()
