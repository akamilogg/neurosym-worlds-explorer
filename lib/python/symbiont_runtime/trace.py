"""Render factor-by-token contributions, preserving node order across tokens."""
from html import escape
from math import log1p


def heatmap(rows, tokenizer, first_layer):
    if not rows:
        raise ValueError("A factor timeline requires an active swarm")
    layers, rank = len(rows[0]["factors"]), len(rows[0]["factors"][0])
    peak = max(v for row in rows for layer in row["factors"] for v in layer)
    width, height = 116 + 18*len(rows), 96+18*layers*rank
    title = "Norma de la contribución al huésped por factor y token"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<title>{title}</title><rect width="100%" height="100%" fill="white"/>',
           f'<text x="8" y="20">{title}</text>']
    for t, row in enumerate(rows):
        x = 100+18*t
        token = escape(str(tokenizer.convert_ids_to_tokens(row["token"])))
        svg.append(f'<text x="{x}" y="42" font-size="9">{t}</text>')
        for layer, values in enumerate(row["factors"]):
            for k, v in enumerate(values):
                y = 52+18*(layer*rank+k)
                if t == 0:
                    svg.append(f'<text x="5" y="{y+12}" font-size="12">L{first_layer+layer} · {k}</text>')
                shade = round(245-210*log1p(99*v/(peak or 1))/log1p(99))
                svg.append(f'<rect x="{x}" y="{y}" width="17" height="17" fill="rgb({shade},{shade},230)">'
                           f'<title>t={t} {token}, factor={k}, norma={v:.6g}</title></rect>')
    svg.append(f'<text x="5" y="{height-8}" font-size="12">Escala logarítmica relativa, máximo {peak:.6g}</text></svg>')
    return "".join(svg)
