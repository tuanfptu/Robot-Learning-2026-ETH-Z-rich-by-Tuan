"""Sinh exercise.py từ solution.py.

Trong solution.py, phần lời giải được bọc giữa hai dòng:

    # BEGIN SOLUTION: <gợi ý cho người học>
    ...code lời giải...
    # END SOLUTION

Script thay mỗi khối bằng:

    # TODO: <gợi ý cho người học>
    raise NotImplementedError("TODO")

Chạy:  python tools/make_exercises.py          (sinh lại mọi exercise.py)
       python tools/make_exercises.py --check  (chỉ kiểm tra đã đồng bộ chưa)
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "exercises"
BEGIN = re.compile(r"^(\s*)# BEGIN SOLUTION(?::\s*(.*))?$")
END = re.compile(r"^\s*# END SOLUTION\s*$")


def convert(src: str) -> str:
    out, inside = [], False
    for line in src.splitlines():
        m = BEGIN.match(line)
        if m and not inside:
            indent, hint = m.group(1), (m.group(2) or "điền code của bạn").strip()
            out.append(f"{indent}# TODO: {hint}")
            out.append(f'{indent}raise NotImplementedError("TODO: {hint[:60]}")')
            inside = True
            continue
        if END.match(line) and inside:
            inside = False
            continue
        if not inside:
            out.append(line)
    if inside:
        raise ValueError("thiếu # END SOLUTION")
    header = '"""BÀI TẬP: điền vào các chỗ TODO. Lời giải mẫu ở solution.py (đừng mở vội!).\n\n'
    text = "\n".join(out) + "\n"
    if text.startswith('"""'):
        text = header + text[3:]
    return text


def main():
    check = "--check" in sys.argv
    bad = []
    for sol in sorted(ROOT.glob("ex*/solution.py")):
        ex = sol.with_name("exercise.py")
        new = convert(sol.read_text(encoding="utf-8"))
        if check:
            if not ex.exists() or ex.read_text(encoding="utf-8") != new:
                bad.append(str(ex))
        else:
            ex.write_text(new, encoding="utf-8")
            print("wrote", ex.relative_to(ROOT.parent))
    if bad:
        print("Chưa đồng bộ:", *bad, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
