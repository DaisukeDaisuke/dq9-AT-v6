"""Build a read-only zone/RNG probe on a private copy of the supplied native v9."""
import argparse
from pathlib import Path
import shutil
import subprocess


# JPN rand is a leaf. 02031ea8 pushes {r3,r4,r5,lr} before calling it.
DRAW = r'''
  if (addr == AT && cpu == 0 && draw) {
   u32 sp = NDS_ARM9.R[13];
   trace << ",\"zone\":" << read16(0x020f37d0);
   if (lr == 0x02031eb4) {
    u32 saved = sp+12;
    if ((saved & ~0x3fffu) == MMU.DTCMRegion)
     trace << ",\"caller\":" << T1ReadLong_guaranteedAligned(MMU.ARM9_DTCM, saved & 0x3ffc);
    else if (ram(saved)) trace << ",\"caller\":" << read32(saved);
    trace << ",\"range\":" << NDS_ARM9.R[4];
   }
  }
'''
# These are call *targets*, not assertions about which overlay is active.
CALL = r'''
 if (observeEncounters && proc == 0 && encounterLog &&
     ((target == 0x02049170 && lr == 0x021668f0) || (target == 0x0215bbac && lr == 0x021668ac) ||
      target == 0x0200fb58 || target == 0x0207cb6c || target == 0x0219ee70 ||
      target == 0x0203d560 || target == 0x02074568 || target == 0x0208fa7c)) {
  u32 p = NDS_ARM9.R[0];
  encounterLog << "{\"frame\":" << currFrameCounter << ",\"target\":" << target
               << ",\"lr\":" << lr << ",\"zone\":" << read16(0x020f37d0)
               << ",\"at\":" << read32(0x020eee90);
  if (target == 0x0200fb58 && lr == 0x021669ac)
   encounterLog << ",\"landing\":[" << (int32_t)read32(0x020f37e0) << ','
                << (int32_t)read32(0x020f37e4) << ',' << (int32_t)read32(0x020f37e8) << ']';
  if (target == 0x0219ee70 && ram(p,12))
   encounterLog << ",\"stage\":" << (read16(p+8)&255);
  if (target == 0x02074568) encounterLog << ",\"dt\":" << read32(0x020f3790);
  if (target == 0x0203d560 || target == 0x0208fa7c || target == 0x0219ee70) {
   encounterLog << ",\"story\":[" << read32(0x020f8e28) << ',' << read32(0x020f8e2c)
                << ',' << read32(0x020f8e30) << "],\"tod\":" << read32(0x020f37b4);
  }
  encounterLog << "}\n";
 }
'''


def build(src, dst):
    if src in dst.parents or dst == src:
        raise ValueError('use a separate build directory')
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('.movie-build', 'dq9-movie'), dirs_exist_ok=True)
    runner = dst/'movie-native/runner.cpp'
    text = runner.read_text()
    for anchor, addition in [
        ('  // These call sites were checked', DRAW),
        ('extern "C" void wasmCallFunctionHook(',
         'static u32 read32(u32); static u16 read16(u32); static bool ram(u32,u32);\n'),
        (' if(observeEncounters&&proc==0&&target==0x0209cd4c)encounterSeen=true;', CALL),
        (r'<<",\"mapRaw\":"', r'<<",\"zone\":"<<read16(0x020f37d0)')
    ]:
        if text.count(anchor) != 1:
            raise ValueError('expected the original v9 runner.cpp')
        text = text.replace(anchor, addition + anchor)
    runner.write_text(text)
    subprocess.run(['bash', dst/'movie-native/build.sh'], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('desmume', type=Path)
    p.add_argument('build', type=Path)
    args = p.parse_args()
    build(args.desmume.resolve(), args.build.resolve())
