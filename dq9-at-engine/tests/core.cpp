// Tests of integration invariants, not proof of exact DQ9 field mechanics.
#define main field_original_main
#include "../src/field.cpp"
#undef main
#include <cassert>
int main(){
 for(uint32_t seed:{0u,1u,194290u,0xffffffffu}){auto s=seed;for(int i=0;i<10000;i++){assert(jump(seed,i)==s);s=s*0x41c64e6du+0x3039u;}}
 // Scaled selection must not be replaced by modulo.
 bool diff=false;for(int r=0;r<32768;r++){if(Random::convert(r,7,true)!=r%7)diff=true;}assert(diff);
 // Geometry branch at threshold: same nodes, tiny player change.
 Map m; m.nodes={{0,1,0,{0,0,0},{1}},{1,1,0,{20,0,0},{0}}};V a,b;
 assert(spawn_pos(m,0,1,{5,0,9.9},a));assert(!spawn_pos(m,0,1,{5,0,10.1},b));
 cout<<"LCG jump, scaled selection, geometric threshold: PASS\n";
}