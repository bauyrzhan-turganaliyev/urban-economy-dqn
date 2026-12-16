"""Cross-check the source register, BibTeX metadata and LaTeX keys."""
from pathlib import Path
import csv, re
root = Path(__file__).parent
rows = list(csv.DictReader((root/'evidence.csv').open(encoding='utf-8')))
bib = (root/'references.bib').read_text()
entries = dict(re.findall(r'@\w+\{(\w+),\n(.*?)\n\}', bib, re.S))
keys = {r['key'] for r in rows}
assert len(rows) == len(keys) == len(entries) == bib.count('@') == 40
assert set(entries) == keys and len({r['stable_link'] for r in rows}) == len(rows)
for r in rows:
    entry = entries[r['key']]
    for field in ('year', 'title', 'doi' if r['doi'] else 'stable_link'):
        assert r[field] in entry, (r['key'], field)
    assert r['checked_records'].startswith('https://')
    assert r['source_finding'] and r['design_use_and_limit']
src = (root/'related_work.tex').read_text()
cited = {k.strip() for group in re.findall(r'\\cite[pt]?\{([^}]+)\}',src) for k in group.split(',')}
assert keys == cited, (keys-cited, cited-keys)
print('40 distinct references, all cited and matched to the register.')
