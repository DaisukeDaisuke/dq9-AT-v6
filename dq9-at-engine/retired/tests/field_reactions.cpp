// g++ -std=c++20 -O2 -Isrc tests/field_reactions.cpp -o reactions
#define DQ9_POSITION_Y_DAG_LIBRARY
#include "position_y_dag.cpp"
#include <cassert>
int main(){
 Behaviour b{0,2,3};
 Random r;r.s=194290;
 auto before=r.s;
 assert(resolve_reaction(b,r)==6+int((jump(before,1)>>16)&1));
 assert(r.y==1 && r.s==jump(before,1));
 b.strong_party=true;
 int s=resolve_reaction(b,r);
 assert((s==6||s==7) && r.y==2);
 b.strong=0;
 assert(resolve_reaction(b,r)==12 && r.y==2);
 b.strong=2;
 assert(resolve_reaction(b,r)==7 && r.y==2);
 b.strong_party=false;b.weak=1;
 assert(resolve_reaction(b,r)==4 && r.y==2);

 Map m;m.nodes={{0,0,0,{0,0,0},{1}},{8,0,0,{6,0,0},{0}}};
 m.groups={{12,0,0,0,{{1,1},{2,1}}}};
 assert(return_node_id(m,{3,0,0})==0);
 assert(return_node_id(m,{5,0,0})==8);
 Engine e;e.chase=true;
 e.behaviour=make_shared<const map<int,Behaviour>>(map<int,Behaviour>{
    {1,{4,1,0,1,1}}, {2,{4,2,3,1,2}}});
 e.actors.push_back(Actor{0,1,12,1,{4,0,0}});
 Actor& x=e.actors.front();
 x.previous=4;x.state=1;x.clock=4000;x.detect=0;
 e.move_one(x,{40,0,0},33,&m);
 assert(e.rng.y==0 && x.state==2 && x.node==1 && x.target==8);
 x.state=1;x.clock=4010;x.detect=2300;x.flag17b=1;
 e.move_one(x,{5,0,0},33,&m);
 assert(x.state==1 && e.rng.y==0);
 x.flag17b=0;x.previous=0;x.species=2;x.detect=0;
 e.move_one(x,{40,0,0},33,&m);
 assert(e.rng.y==1 && x.node==0 && x.state==3);

 // Deferred species: reread the old draw, then consume only on response 2.
 x.state=10;x.clock=225;x.species=-1;x.species_y=1;x.species_domain=3;
 e.defer_species=true;e.rng.y=1;
 vector<int> tape;
 e.rng.tape=&tape;
 try{e.move_one(x,{40,0,0},33,&m);assert(false);}
 catch(const Need& n){assert(!n.consumes && n.y==1 && n.equivalent[0]!=n.equivalent[1]);}
 tape={32767,1};e.rng.cursor=0;
 e.move_one(x,{40,0,0},33,&m);
 assert(e.rng.y==2 && x.state==7 && x.species_domain==2);
 cout<<"PASS response, return, mode, repeated species draw\n";
}
