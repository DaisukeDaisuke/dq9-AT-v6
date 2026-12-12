from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'original/mnt/data/dq9_dynamic_teacher/renderer'))
import atlas
original=atlas.raster_clip
atlas.raster_clip=lambda poses,mats,yaw,pitch: original(poses,mats,yaw,pitch,size=96)
ids={int(x) for x in sys.argv[3].split(',')} if len(sys.argv)>3 else {1,4,7,20,23,30,32,43,56,57,63}
atlas.main(sys.argv[1],Path(sys.argv[2]),ids)