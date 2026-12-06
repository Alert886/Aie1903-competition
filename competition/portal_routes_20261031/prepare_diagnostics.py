"""Port the fixed chronological diagnostic without old project imports."""
from pathlib import Path
import ast
R=Path(__file__).resolve().parent
s=(R.parent/'lstm_predictive_basis_probe_20261024/diagnostic.py').read_text(encoding='utf-8-sig')
nodes=ast.parse(s).body
functions='\n\n'.join(ast.get_source_segment(s,n) for n in nodes if isinstance(n,ast.FunctionDef))
functions=functions.replace('(217,3)','(CELLS,3)').replace("output=ROOT/'results.json';assert not output.exists()","output=RUN/'predictive_basis_diagnostic.json';output.parent.mkdir(parents=True,exist_ok=True)")
functions=functions.replace('217 cells are correlated.','Channels are correlated.')
header='import hashlib,json,numpy as np\nfrom pathlib import Path\nfrom common import ROOT,RUN,Data,CELLS,DEV\nRANK=8;RIDGE=1.;OUTER=DEV\n'
(R/'predictive_diagnostic.py').write_text(header+functions+'\nif __name__=="__main__":main()\n',encoding='utf-8')
