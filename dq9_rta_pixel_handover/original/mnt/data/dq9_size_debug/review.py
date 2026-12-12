"""Review exact saved replay outputs, no annotation of unlabelled frames implied."""
from evaluate_sizes import *

def main():
    keys=[('base_predictions.json','Original'),('geometry_replay_predictions.json','Size + containment'),('combined_replay_predictions.json','Head + size + containment')]
    preds=[{(r['seq'],r['frame']):r['detections'] for r in json.loads((P/file).read_text())} for file,_ in keys]
    frames=[(98800,99100),(98800,99170),(98800,99270),(98800,99320),(98800,99390),(195000,197360)]
    sheet=np.full((len(frames)*218,4*256,3),235,np.uint8);counts=[]
    for j,(s,f) in enumerate(frames):
        im=image2(s,f)[:,:,::-1].copy();y=j*218
        panels=[im.copy()];numbers=[]
        for p in preds:
            ds=p[s,f];out=im.copy();numbers.append(len(ds))
            for d in ds:
                x,z,w,h=map(round,d['box']);cv2.rectangle(out,(x,z),(x+w,z+h),(0,145,255),1)
                cv2.putText(out,f"{d['species']}",(x,max(7,z-2)),0,.3,(0,145,255),1,cv2.LINE_AA)
            panels.append(out)
        for k,p in enumerate(panels):
            sheet[y+24:y+216,k*256:(k+1)*256]=p
            title=f'{f} RAW' if k==0 else f'{keys[k-1][1]}: {numbers[k-1]}'
            cv2.putText(sheet,title,(k*256+4,y+15),0,.35,(25,25,25),1,cv2.LINE_AA)
        counts.append(dict(seq=s,frame=f,original=numbers[0],geometry=numbers[1],combined=numbers[2]))
    cv2.imwrite(str(P/'review.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,95]);dump('review_counts.json',counts);print(counts)
    # Optional width sensitivity, frozen margin; exploratory fixed stream only.
    def width_limit(d):
        x,y,w,h=d['box'];m=ENV['models'].get(str(d['species']))
        if min(x,y,256-x-w,192-y-h)<2 or m is None or m['billboard'] or max(m['projected_min_h'])==0:return 0.
        return max(0.,CUT*np.interp(y+h/2,ENV['rows'],m['projected_min_w'])-SLACK)
    p=preds[0];g,_=getlabels();fresh=json.loads(pathlib.Path('/mnt/data/dq9_weight_diagnosis/fresh_labels.json').read_text());groups={'dev78000':[r for r in g if r['seq']==78000],'98800':[r for r in g if r['seq']==98800],'195000':[r for r in g if r['seq']==195000],'new160000':[r for r in fresh if r['seq']==160000],'new190000':[r for r in fresh if r['seq']==190000]}
    a={k:[d for d in ds if d['box'][2]>=width_limit(d)] for k,ds in p.items()};b={k:sizegate(ds) for k,ds in a.items()};dump('width_sensitivity.json',{'width_only':metrics(groups,a),'height_and_width':metrics(groups,b)})
if __name__=='__main__':main()