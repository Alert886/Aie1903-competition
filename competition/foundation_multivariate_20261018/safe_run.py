"""Guard repeat selection/confirmation before delegating to the frozen implementation."""
import sys
import run
if len(sys.argv)>1:
    if sys.argv[1]=='select' and (run.ROOT/'runs/frozen.json').exists():
        raise RuntimeError('Selection already frozen; no files were modified.')
    if sys.argv[1] in ['confirm','evaluate']:
        f=run.read(run.ROOT/'runs/frozen.json')
        assert f['protocol_sha256']==run.c.sha(run.ROOT/'protocol.json')
        assert f['development_sha256']==run.c.sha(run.ROOT/'runs/development.json')
run.main()
