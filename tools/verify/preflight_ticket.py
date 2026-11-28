#!/usr/bin/env python
"""Pre-dispatch ticket check (docs/40 12.5, docs/76).

Reads a ticket markdown (format docs/76) and reports self-contradictions before dispatch:
  - paths listed under 输入/Inputs that do not exist
  - paths mentioned in 禁止/Forbidden that also appear in 完成标准/Done commands or 输入
    (typical conflict: 'do not read workspaces/' vs a mandatory test that reads it)
  - missing required headers
Exit 0 = no findings, 1 = findings (fix the ticket, or add an explicit exception line).
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
REQUIRED = ['范围', '输入', '完成标准', '预算', '授权', '回报']
PATH_RE = re.compile(r'`([^`\s]+[/\\][^`\s]*|[^`\s]+\.(?:py|json|md|txt|toml))`')

if len(sys.argv) != 2:
    sys.exit(__doc__)
text = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')

# split into sections keyed by header word at line start (e.g. '输入：' or '## 输入')
sections, cur = {}, None
for line in text.splitlines():
    m = re.match(r'^(?:#+\s*)?(范围|输入|完成标准|预算|授权|回报|禁止)\s*[:：]?(.*)$', line.strip())
    if m:
        cur = m.group(1)
        sections.setdefault(cur, []).append(m.group(2))
    elif cur:
        sections[cur].append(line)
body = {k: '\n'.join(v) for k, v in sections.items()}
find = []

for h in REQUIRED:
    if not body.get(h, '').strip():
        find.append('missing section: ' + h)

for p in PATH_RE.findall(body.get('输入', '')):
    if '*' in p or '<' in p:
        continue
    if not (ROOT / p).exists() and not pathlib.Path(p).exists():
        find.append('input path not found: ' + p)

forbid = body.get('禁止', '') + '\n' + body.get('范围', '')
use = body.get('完成标准', '') + '\n' + body.get('输入', '')
for line in forbid.splitlines():
    if not re.search(r'禁止|不得|不要|forbid|never', line, re.I):
        continue
    if re.search(r'例外|除.{0,12}外|except', line, re.I):
        continue
    for p in PATH_RE.findall(line):
        key = p.rstrip('/\\')
        if key and key in use:
            find.append('forbidden path also used by inputs/done-commands without an exception: ' + p)

for f in find:
    print('PREFLIGHT:', f)
print('PREFLIGHT', 'FAIL' if find else 'OK')
sys.exit(1 if find else 0)
