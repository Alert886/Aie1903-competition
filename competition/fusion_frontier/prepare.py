"""Derive a runner for two missing folds without editing frozen baseline code."""
from common import *
out=ROOT/'runs/reference';out.mkdir(parents=True,exist_ok=True)
source=FORECAST/'research_round5_20261012/extend_champion.py'
text=source.read_text(encoding='utf-8')
text=text.replace('from methods import HERE',"sys.path.insert(0,"+repr(str(source.parent))+ ")\nfrom methods import HERE",1)
text=text.replace("choices=[1439,1728]","choices=[720,1008]")
text=text.replace("out=HERE/'extension';out.mkdir(exist_ok=True)","out=__import__('pathlib').Path(__file__).resolve().parent/'runs/reference';out.mkdir(parents=True,exist_ok=True)")
(ROOT/'baseline_extension.py').write_text(text,encoding='utf-8',newline='\n')
write_json(out/'derivation.json',{'original_source':str(source),'original_sha256':sha(source),'runner_sha256':sha(ROOT/'baseline_extension.py'),'changes':['imports point to frozen source','origin choices 720/1008','new independent output directory'],'recipe_unchanged':True})
