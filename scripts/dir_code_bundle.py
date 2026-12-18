from collections import defaultdict
from pathlib import Path

root = Path("../engine/characters").resolve()
max_chars: int | None = 80_000  # Set to None for no limit (local use)
exclude: set[str] = set()       # e.g. {"_gl_shaders_solid.py", "gl_shaders.py"}

groups: dict[str, list[Path]] = defaultdict(list)
for path in sorted(root.rglob("*.py")):
    if not path.is_file() or path.name in exclude:
        continue
    rel = path.relative_to(root)
    bucket = rel.parts[0] if len(rel.parts) > 1 else "root"
    groups[bucket].append(path)

for bucket, files in sorted(groups.items()):
    chunks, buf, size = [], [], 0
    for path in files:
        block = (
            f"\n{'='*80}\n# FILE: {path.relative_to(root)}\n{'='*80}\n"
            + path.read_text(encoding="utf-8")
        )
        if max_chars is not None and buf and size + len(block) > max_chars:
            chunks.append("".join(buf))
            buf, size = [], 0
        buf.append(block)
        size += len(block)
    if buf:
        chunks.append("".join(buf))

    for i, content in enumerate(chunks, 1):
        suffix = f"_part{i}" if len(chunks) > 1 else ""
        out_path = Path(f"{root.name}_{bucket}{suffix}.txt")
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote {out_path} ({len(content):,} chars)")