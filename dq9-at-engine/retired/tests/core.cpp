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
 // Geometry is external to RNG and occupancy; occupied nodes are removed
 // only when evaluating a history. Equal geometry is not equal state.
 Map g;g.nodes={{0,0,0,{0,0,0},{2,1}},{1,0,0,{10,0,0},{0}},{2,0,0,{10,0,0},{0}}};
 auto geom=spawn_geometry(g,0,{0,0,0},6434);
 auto empty=select_node(geom,{});
 assert((empty.candidates==vector<int>{2,1})&&empty.best==2);
 Actor blocker{};blocker.node=2;
 auto occupied=select_node(geom,{blocker});
 assert((occupied.candidates==vector<int>{1})&&occupied.best==1);
 assert(select_node(g,0,{0,0,0},6434,{blocker}).best==occupied.best);
 using namespace rom_geometry;
 assert(party_blocks({0,0,0},{0x37ff,0,0}));
 assert(!party_blocks({0,0,0},{0x3800,0,0}));
 assert(distance({0,0,0},{3,4,0})==5);
 assert((normalize({4096,0,0})==Q{4096,0,0}));
 assert((normalize({0,0,0})==Q{}));
 assert(sqrt_q12(4096)==4096&&rom_geometry::div(4096,4096)==4096);
 Q projected{};
 assert(distance_to_segment({0,0,0},{40960,0,0},{20480,12288,0},projected)==12288);
 // Reciprocal rounding gives 4100 rather than 4096 for the segment
 // direction, so the projected point is not the real-number foot.
 assert((projected==Q{20504,0,0}));
 int yaw=18605;
 auto moved=walking_step({-177201,824,-1714},yaw,6178,2,0xe6);
 assert(yaw==16989);
 assert((moved==Q{-177263,824,-1754}));
#ifdef DQ9_EXPERIMENTAL_FREE_CHASE
 // 99497F, initial distance rounds to 31362. The first step puts the
 // actor back inside the 30720 leash before the state-4 test runs.
 Engine e;
 e.chase=true;
 e.behaviour=make_shared<const map<int,Behaviour>>(map<int,Behaviour>{{56,{4,1,1,1,1}}});
 Actor chaser{6,56,12,1,world_q12({-77045,824,17087})};
 chaser.state=4;chaser.yaw_raw=6355;chaser.walk_goal=6242;
 auto player=world_q12({-45724,819,18692});
 assert(distance(raw_q12(chaser.p),raw_q12(player))>0x7800);
 e.move_one(chaser,player,33);
 assert((raw_q12(chaser.p)==Q{-76146,824,17130}));
 assert(chaser.state==4 && chaser.yaw_raw==6242 && e.unsupported);
#endif
 cout<<"LCG jump, scaled selection, geometric threshold: PASS\n";
}
