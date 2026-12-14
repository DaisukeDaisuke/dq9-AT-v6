"""Main-loop boundary: unconfirmed AT scores must not change player paths."""
import json
import pathlib
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import run

with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    frames=root/'frames';frames.mkdir();(frames/'1.ppm').touch()
    out=root/'result'
    args=['run.py','rom.nds',str(frames),str(out),'--seed','1','--lo','0','--hi','1','--clock','0','--height','0','--active','1']
    paths={'p0':{'dx_q12':0},'p1':{'dx_q12':128}}
    original=json.dumps(paths,sort_keys=True)
    def fake_engine(cmd,**kwargs):
        if cmd[0]=='g++':return
        # Deliberately conflicting best paths for different unconfirmed ATs.
        (out/'candidates.tsv').write_text('path\tZ\tA_model\tscore\tstatus\n'
            'p0\t0\t0\t10\tmodel\np0\t1\t1\t0\tmodel\n'
            'p1\t0\t0\t0\tmodel\np1\t1\t1\t100\tmodel\n',encoding='utf-8')
    with patch.object(sys,'argv',args),patch.object(run,'Assets'),patch.object(run,'MapAdapter'),patch.object(run,'read_frames'),patch.object(run,'estimate',return_value={'positions':[]}),patch.object(run,'paths',return_value=paths) as sample,patch.object(run,'resources'),patch.object(run,'image_evidence'),patch.object(run.subprocess,'run',side_effect=fake_engine) as calls:
        run.main()
        assert sample.call_count==1 and calls.call_count==2 # compile + one engine invocation
        assert json.dumps(paths,sort_keys=True)==original
        summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
        assert summary['joint']==4 and summary['paths']==2 and not summary['certified']
        assert not list(out.glob('feedback*'))
    with patch.object(sys,'argv',args+['--feedback-rounds','1']):
        try:run.main()
        except SystemExit as e:assert e.code==2
        else:raise AssertionError('nonzero legacy feedback option accepted')
    assert 'validation.legacy_feedback' not in sys.modules
print('PASS no feedback import, exactly one engine invocation, all original paths retained, nonzero feedback rejected')