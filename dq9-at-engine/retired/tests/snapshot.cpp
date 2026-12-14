#define DQ9_MICRO_SLIDE_LIBRARY
#include "../src/micro_slide.cpp"
#include <cassert>
int main(){
 Map m;m.nodes={{0,0,0,{0,0,0},{1}},{1,0,0,{0,0,8},{0}}};
 m.groups={{1,2,0,1,{{1,1},{2,1}}}};
 Engine e;e.rng.s=194290;e.snapshot_origin=true;e.zone=20001;e.timer=924;e.here=0;e.tod=1;
 Actor a{0,1,1,0,{0,0,0}};a.slot=0;a.initial_id=-1;a.birth_node=0;
 e.actors={a};auto c=move_target(m,e.actors[0],e.actors,e.rng);assert(c.node==0&&e.rng.y==0&&(e.actors[0].flag17d&64));
 c=move_target(m,e.actors[0],e.actors,e.rng);assert(c.node==1&&e.rng.y==1);
 Actor b{1,2,1,0,{0,0,8}};b.slot=1;b.initial_id=-2;b.birth_node=1;e.actors.push_back(b);
 c=move_target(m,e.actors[0],e.actors,e.rng);assert(c.node==0&&e.rng.y==1);
 e.rng.y=0;e.rng.s=194290;
 Row p{1,20001,0,0,{0,0,0},"oracle"};p.spawn_ms=p.move_ms=0;
 map<int,Map> maps{{20001,m}};auto old=key(e);advance(e,p,p,true,maps,0,0,0);assert(old==key(e));
 HistoryEvidence h;Observation o{1,.9},o2{2,.8};
 h.frames[1]={{"R_a",1,{o}},{"R_b",1,{o2}}};h.complete_counts[1]=2;
 PastHistory hist;hist.observe(h,e,p,false);assert(hist.backward().fit);
 h.complete_counts[1]=3;PastHistory mismatch;mismatch.observe(h,e,p,false);assert(!mismatch.backward().fit);
 h.complete_counts[1]=2;vector<Row> rows{p};
 Index idx{{},{},1,0,0,10000,maps,rows,h,0,0,{},0};idx.build(e);
 Slider slide(idx,0,32,194290,10000);auto got=slide.solve();assert(got.size()==1&&got.begin()->first.first==0&&got.begin()->second[0]==((uint64_t(1)<<33)-1));
 h.frames[1]={{"G_a",1,{o}},{"G_b",1,{o2}}};
 assert(abs(conditional_score(h,e,p).value()-1.7)<1e-9);
 e.actors.pop_back();assert(abs(conditional_score(h,e,p).value()-.9)<1e-9);
 // Earlier slot despawns before the next slot requests a node.
 Engine slots_engine;slots_engine.rng.s=194290;slots_engine.chase=true;
 slots_engine.behaviour=make_shared<const map<int,Behaviour>>(map<int,Behaviour>{{1,{0,0,0}},{2,{0,0,0}}});
 a.node=0;a.slot=1;a.flag17d=64;a.state=1;a.clock=4001;a.target=0;
 b.node=1;b.slot=0;b.p={100,0,0};
 slots_engine.actors={a,b};slots_engine.update_slots(m,p,33);
 assert(slots_engine.actors.size()==1&&slots_engine.actors[0].slot==1&&slots_engine.actors[0].node==1&&slots_engine.rng.y==1);
 // 02076df4/02076fdc: first move toward the unchanged target ID is
 // not an RNG request. The next update must not repeat state-1 selection.
 Engine enter;enter.chase=true;enter.behaviour=slots_engine.behaviour;
 Actor far{0,1,1,1,{2,0,0}};far.state=1;far.clock=4001;far.target=0;far.slot=0;
 enter.actors={far};
 enter.update_slots(m,p,33);
 assert(enter.actors[0].state==2&&enter.actors[0].clock==0&&enter.rng.y==0);
 enter.update_slots(m,p,33);
 assert(enter.rng.y==0);
 // A failed enter (<1 world unit) leaves the waiting state and clock,
 // but the first-request flag is set, so a later choice can consume.
 Engine near=enter;far.p={.5,0,0};near.actors={far};
 near.update_slots(m,p,33);
 assert(near.actors[0].state==1&&near.actors[0].clock>4000&&near.rng.y==0);
 near.update_slots(m,p,33);
 assert(near.rng.y==1);
 cout<<"snapshot, fixed draw, joint association and conditional score OK\n";
}