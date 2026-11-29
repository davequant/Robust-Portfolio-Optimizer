"""Write the self-contained results page: python scripts/build_results_page.py out.html"""

import sys
from pathlib import Path

from rpo.config import ROOT, load_config
from rpo.webpage import render_page

out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "web" / "build" / "index.html")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(render_page(load_config(), ROOT / "web" / "results_page.html"), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
