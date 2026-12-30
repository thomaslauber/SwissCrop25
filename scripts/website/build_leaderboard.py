"""Write the leaderboard rows from docs/static/data/results.json into docs/index.html.

Run from the repository root after editing results.json:
    python scripts/website/build_leaderboard.py
"""
import json
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
METRICS = ["mIoU", "mF1", "OA", "GIoU"]
VIEWS = ["mean", "2021", "2022", "2023", "2024", "2025"]
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"


def build_view(models, view):
    """Return one <tbody>, sorted by mIoU, with the best value per metric in bold."""
    scores = [(m, m["mean"] if view == "mean" else m["years"][view]) for m in models]
    scores.sort(key=lambda item: item[1]["mIoU"], reverse=True)
    best = {k: max(s[k] for _, s in scores) for k in METRICS}
    hidden = "" if view == "mean" else " hidden"
    lines = [f'          <tbody data-view="{view}"{hidden}>']
    for model, score in scores:
        cells = [f'<th scope="row">{escape(model["name"])}</th>']
        for k in METRICS:
            text = f"{score[k]:.1f}"
            if view == "mean":
                text += f' ± {model["std"][k]:.1f}'
            cells.append(f"<td><strong>{text}</strong></td>" if score[k] == best[k] else f"<td>{text}</td>")
        cells.append(f'<td><a href="{escape(model["url"])}">{escape(model["source"])}</a></td>')
        lines.append(f'            <tr>{"".join(cells)}</tr>')
    lines.append("          </tbody>")
    return "\n".join(lines)


def main():
    models = json.loads((DOCS / "static/data/results.json").read_text(encoding="utf-8"))["models"]
    page = DOCS / "index.html"
    before, rest = page.read_text(encoding="utf-8").split(START)
    after = rest.split(END)[1]
    body = "\n".join(build_view(models, view) for view in VIEWS)
    page.write_text(f"{before}{START}\n{body}\n          {END}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
