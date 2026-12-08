from pathlib import Path
root=Path(__file__).resolve().parents[1]
failures=[];count=0
for f in root.rglob('*.py'):
    try:compile(f.read_text(encoding='utf-8-sig'),str(f),'exec');count+=1
    except Exception as e:failures.append((str(f.relative_to(root)),str(e)))
print('Python sources compiled:',count,'errors:',len(failures))
for x in failures:print(*x)
raise SystemExit(bool(failures))
