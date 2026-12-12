from rta_edit import *
# Only visually clear observations. Border/occluded ambiguous examples omitted.
L.update({180:{2:[],6:[(108,25,24,39,-1)],8:[(72,59,25,40,-1)],10:[(63,91,24,38,-1)],12:[(49,133,26,36,-1)],16:[],18:[]},2400:{4:[(35,21,37,42,-1)],6:[(75,20,32,40,-1)],8:[(110,20,35,40,-1)],16:[],18:[]}})
if __name__=='__main__':
    p=R/'refined_detector.onnx' if sys.argv[1]=='base' else P/'rta_refined_detector.onnx'
    evaluate(p,(180,2400),sys.argv[1]+'_crossmap.json')