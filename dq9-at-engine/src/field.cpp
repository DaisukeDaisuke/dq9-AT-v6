// Standalone C++20 prototype derived from the supplied v4 JPN source.
// Inputs: ROM resource bytes, protagonist trace and explicit hypothesis parameters.
// No emulator monster/node/AT trace is read here. No foreign simulation library.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <iomanip>
#include <sstream>
#include <memory>
#include "rom_geometry.hpp"
using namespace std;
struct V { double x,y,z; V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};} V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};} V operator*(double s)const{return{x*s,y*s,z*s};} };
rom_geometry::Q raw_q12(V p){return {llround(p.x*4096),llround(p.y*4096),llround(p.z*4096)};}
V world_q12(rom_geometry::Q p){return {p[0]/4096.,p[1]/4096.,p[2]/4096.};}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
double norm(V a){return sqrt(dot(a,a));}
double dist(V a,V b){return norm(a-b);}
bool box(V p,V c,double x,double up,double down,double z){auto d=p-c;return abs(d.x)<=x&&d.y<=up&&d.y>=-down&&abs(d.z)<=z;}
using Bytes=vector<unsigned char>;
Bytes read(string path){ifstream f(path,ios::binary);if(!f)throw runtime_error(path);return Bytes(istreambuf_iterator<char>(f),{});}
uint32_t u32(const Bytes& b,size_t p){if(p+4>b.size())throw runtime_error("truncated resource");return uint32_t(b[p])|(uint32_t(b[p+1])<<8)|(uint32_t(b[p+2])<<16)|(uint32_t(b[p+3])<<24);}
float f32(const Bytes& b,size_t p){auto v=u32(b,p);float x; static_assert(sizeof(x)==4); __builtin_memcpy(&x,&v,4);return x;}
struct Node {int id,attr,flags; V p; vector<int> adj;};
struct Group {int id,tod,attr,delay;vector<pair<int,int>> entries;};
struct Map {vector<Node> nodes;vector<Group> groups;};
Map read_graph(string path){
 auto b=read(path);Map m;size_t p=0;for(;p+8<=b.size();p+=4)if(u32(b,p)==0x01010068)break;
 if(p+8>b.size())throw runtime_error("node tag"); int n=u32(b,p+4);p+=8;
 map<int,int> ids;
 for(int i=0;i<n;i++,p+=28){if(u32(b,p)!=0xa5050064)throw runtime_error("node record");int id=u32(b,p+8);auto a=u32(b,p+12); ids[id]=i;m.nodes.push_back({id,int(a&255),int((a>>8)&255),{trunc(f32(b,p+16)),trunc(f32(b,p+20)),trunc(f32(b,p+24))},{}});}
 if(u32(b,p)!=0xff000069||u32(b,p+4)!=0x0101006a)throw runtime_error("edge header");int e=u32(b,p+8);p+=12;
 // ROM edge order is significant. Do not sort by node ID or by distance.
 for(int i=0;i<e;i++,p+=16){if(u32(b,p)!=0x15030065)throw runtime_error("edge record");int a=ids.at(u32(b,p+4)),c=ids.at(u32(b,p+8));m.nodes[a].adj.push_back(c);m.nodes[c].adj.push_back(a);}
 return m;
}
void read_groups(const Bytes& b,map<int,Map>& maps){
 int zone=-1; Group* g=nullptr;for(size_t p=16;p+4<=b.size();){uint32_t tag=u32(b,p);if(tag==0xffffffffu)break;int type=tag&65535, words=(tag>>16)&255;size_t end=p+4+words*4;if(end>b.size())throw runtime_error("encfld record");
  if(type==0x69){zone=u32(b,p+8)&65535;g=nullptr;}
  else if(type==0x68&&maps.count(zone)){maps[zone].groups.push_back({int(u32(b,p+4)),0,0,0,{}});g=&maps[zone].groups.back();}
  else if(type==0x66&&g){auto v=u32(b,p+4);g->tod=v&7;g->attr=(v>>13)&255;g->delay=7-((v>>21)&15);}
  else if(type==0x67&&g){auto v=u32(b,p+4);g->entries.push_back({v&4095,(v>>12)&7});}
  p=end;
 }
}
struct Row{int f,zone,map,yaw;V p;string keys;int spawn_ms=-1,move_ms=-1,recorded_node=-1;vector<V> party;int image_spawn_ms=-1,image_move_ms=-1;};
vector<Row> load_trace(string path){ifstream in(path);if(!in)throw runtime_error(path);vector<Row> r;string line;while(getline(in,line)){if(line.empty())continue;istringstream s(line);Row a{};int x,y,z;if(!(s>>a.f>>a.zone>>a.map>>a.yaw>>x>>y>>z>>a.keys))throw runtime_error("bad trace row");a.p={x/4096.,y/4096.,z/4096.};
 string kind;
 if(s>>kind){
  if(kind=="image_clock"){
   if(!(s>>a.image_spawn_ms>>a.image_move_ms))throw runtime_error("bad image clock");
   auto ok=[](int v){return v==0||v==33||v==50;};
   if(!ok(a.image_spawn_ms)||!ok(a.image_move_ms)||(a.image_spawn_ms&&a.image_move_ms))throw runtime_error("bad image clock hypothesis");
  }else{
   size_t used=0;a.spawn_ms=stoi(kind,&used);int count;
   if(used!=kind.size()||!(s>>a.move_ms>>a.recorded_node>>count)||count<0||count>4||a.spawn_ms<0||a.move_ms<0)throw runtime_error("bad recorded schedule");
   for(int i=0;i<count;i++){if(!(s>>x>>y>>z))throw runtime_error("bad party row");a.party.push_back({x/4096.,y/4096.,z/4096.});}
  }
  string extra;if(s>>extra)throw runtime_error("extra trace columns");
 }
 r.push_back(a);}return r;}
int field_spawn_ms(const Row& a,int active,int phase){
 return a.f<active?0:a.image_spawn_ms>=0?a.image_spawn_ms:a.f%2==phase?33:0;
}
int field_move_ms(const Row& a,int active,int phase){
 return a.f<active?0:a.image_move_ms>=0?a.image_move_ms:a.f%2!=phase?33:0;
}
int nearest(const Map& m,V p){int best=0;for(int i=1;i<(int)m.nodes.size();i++)if(dist(p,m.nodes[i].p)<dist(p,m.nodes[best].p))best=i;return best;}
// func_020339c8: last closer neighbor in ROM order, NOT the nearest neighbor.
int advance_node(const Map& m,int current,V p){if(current<0||current>=(int)m.nodes.size())return nearest(m,p);int best=current;double old=dist(p,m.nodes[current].p);for(int i:m.nodes[current].adj)if(dist(p,m.nodes[i].p)<old)best=i;return best;}
// Player class uses the 0x1200 flag path of func_020339c8, which calls
// func_02028524: integer Manhattan distance, first index wins ties.
int player_node(const Map& m,V p){p={floor(p.x),floor(p.y),floor(p.z)};int best=0;auto d=[&](int i){auto v=m.nodes[i].p-p;return abs(v.x)+abs(v.y)+abs(v.z);};for(int i=1;i<(int)m.nodes.size();i++)if(d(i)<d(best))best=i;return best;}
struct Actor{int node,species,group,born;V p; V facing{}; int state=0,clock=0,detect=0;
 int birth_node=-1,slot=-1,initial_id=0,previous=0,mode=1,flag17d=0,flag17b=0,flag17c=0,target=-1,species_y=0;
 uint64_t species_domain=0; // deferred positive-weight group rows
 int yaw_raw=-1,walk_goal=-1;
 int identity()const{return initial_id?initial_id:born;}
 int origin_node()const{return birth_node<0?node:birth_node;}
};
struct Behaviour{int detect,weak,strong;int speed=2,mode=1;bool strong_party=false;};
map<int,Behaviour> read_behaviour(const Bytes& b){map<int,Behaviour> r;for(size_t p=16;p+4<=b.size();){auto tag=u32(b,p);if(tag==0xffffffffu)break;int n=(tag>>16)&255;if((tag&65535)==0x65&&n>=7){auto w=u32(b,p+20);r[int(u32(b,p+8))]={int((w>>6)&7),int((w>>12)&7),int((w>>9)&7),int((w>>3)&7),int(w&7)};}p+=4+n*4;}return r;}
struct Choice {vector<int> candidates; int best=-1;};
// Geometry is a function of the protagonist path and ROM graph, not Z.
// Keep the ROM-order candidates and their directional scores. Occupancy
// is a separate, history-dependent guard, not a guessed empty-node mask.
// Q12 directional scores and own-node distance use the v4 rounding rules.
struct SpawnGeometry {vector<pair<int,double>> candidates;};
SpawnGeometry spawn_geometry(const Map& m,int here,V p,int yaw){
 SpawnGeometry g;
 if(here<0||here>=(int)m.nodes.size()||m.nodes[here].adj.empty())return g;
 vector<int> nodes=m.nodes[here].adj;
 auto q=raw_q12(p);
 if(rom_geometry::distance(raw_q12(m.nodes[here].p),q)>0x5000&&find(nodes.begin(),nodes.end(),here)==nodes.end())nodes.push_back(here);
 // ExtendedVectorMath.cpp: fix32sin/cos use the 4096-entry Q12 LUT.
 // This mathematical table is byte-equivalent to the supplied JPN ROM's
 // 8192 signed halfwords (independent extraction verified in validation).
 static const auto lut=[](){
  array<array<int,2>,4096> t{};
  for(int i=0;i<4096;++i){double a=i*acos(-1.)/2048.;t[i]={int(lround(4096*sin(a))),int(lround(4096*cos(a)))};}
  return t;
 }();
 int i=(uint16_t((int64_t(yaw)*65536)/0x6488)>>4);
 rom_geometry::Q facing{lut[i][0],0,lut[i][1]};
 for(int n:nodes){
  auto d=rom_geometry::normalize(rom_geometry::sub(raw_q12(m.nodes[n].p),q));
  g.candidates.push_back({n,rom_geometry::inner(facing,d)/4096.});
 }
 return g;
}
Choice select_node(const SpawnGeometry& g,const vector<Actor>& actors){
 Choice c;double best=0;
 for(auto [i,v]:g.candidates){
  if(any_of(actors.begin(),actors.end(),[&](const Actor& a){return a.node==i;}))continue;
  c.candidates.push_back(i);
  if(v>best){best=v;c.best=i;}
 }
 return c;
}
Choice select_node(const Map& m,int here,V p,int yaw,const vector<Actor>& actors){
 return select_node(spawn_geometry(m,here,p,yaw),actors);
}
// Projection and leader guard follow the v4 Q12 routines. Ground-height,
// alternate party positions, object flags and physics are separate state.
bool spawn_pos(const Map& m,int here,int to,V p,V& out){
 rom_geometry::Q q{};
 bool ok=rom_geometry::birth_position(raw_q12(m.nodes[here].p),raw_q12(m.nodes[to].p),raw_q12(p),here==to,q);
 out=world_q12(q);
 return ok&&!rom_geometry::party_blocks(q,raw_q12(p));
}
struct BranchRequest:runtime_error{using runtime_error::runtime_error;};
struct ImpossibleDraw{};
struct Need {int arg,y;bool scaled;string site;vector<int> equivalent;bool consumes=true;};
struct Random{uint32_t s=0;int y=0;bool symbolic=false;int f=0;ostream* log=nullptr;
 const vector<int>* tape=nullptr;size_t cursor=0;
 int resolve(int at,int n,const vector<int>& eq){if(!tape)throw runtime_error("resolve requires symbolic tape");if(cursor==tape->size())throw Need{n,at,true,"species_read",eq,false};return (*tape)[cursor++];}
 static int convert(int r,int n,bool scaled){return scaled?int(double(n)*((r-1)/32767.0)):r%n;}
 int draw(string site,int arg,bool scaled=false,const vector<int>& equivalent={}){if(tape){if(cursor==tape->size())throw Need{arg,y+1,scaled,site,equivalent};++y;return (*tape)[cursor++];}if(symbolic&&arg!=1)throw BranchRequest(site+" choices="+to_string(arg));s=s*0x41c64e6du+0x3039u;int r=symbolic?1:((s>>16)&32767);++y;if(log)*log<<f<<'\t'<<y<<'\t'<<site<<'\t'<<arg<<'\t'<<(symbolic?-1:r)<<'\n';return r;}int scale(string site,int n,const vector<int>& equivalent={}){return convert(draw(site,n,true,equivalent),n,true);}};
uint32_t jump(uint32_t s,int a){if(a<0)throw runtime_error("negative AT index");uint32_t m=0x41c64e6du,b=0x3039u;for(;a;a>>=1){if(a&1)s=m*s+b;b=m*b+b;m=m*m;}return s;}
// 02078998. The selected strength predicate belongs to a species hypothesis.
// -1 is the one branch that requests rand()%2; never draw in the classifier.
int reaction_class(const Behaviour& b){
 if(b.strong_party){
  switch(b.strong){case 0:return 12;case 1:return 6;case 2:return 7;case 3:return -1;}
 }else{
  switch(b.weak){case 0:return 5;case 1:return 4;case 2:return -1;}
 }
 return 99;
}
int resolve_reaction(const Behaviour& b,Random& rng){
 int v=reaction_class(b);
 return v==-1?6+rng.draw("reaction",2)%2:v;
}
// 02079040 -> 02028638 returns node ID (not index), strict Q12 minimum.
// The initial ID really is zero, even if node[0] has a different ID.
int return_node_id(const Map& m,V p){
 if(m.nodes.empty())return 0;
 auto q=raw_q12(p);
 int id=0,best=rom_geometry::distance(q,raw_q12(m.nodes[0].p));
 for(size_t i=1;i<m.nodes.size();++i){
  int d=rom_geometry::distance(q,raw_q12(m.nodes[i].p));
  if(d<best){id=m.nodes[i].id;best=d;}
 }
 return id;
}
// Local 02078e60 selection. Caller owns request timing and state-enter effects.
struct MoveChoice{int node;bool blocked=false;};
MoveChoice move_target(const Map& m,Actor& a,const vector<Actor>& actors,Random& rng){
 if(a.node<0||a.node>=int(m.nodes.size()))throw runtime_error("actor node");
 const auto& from=m.nodes[a.node];if(from.adj.empty())return {a.node};
 auto occupied=[&](int n,bool exclude_self){return any_of(actors.begin(),actors.end(),[&](const Actor& b){return (!exclude_self||&a!=&b)&&b.node==n;});};
 if(!(a.flag17d&0x40)){if(occupied(a.node,true))return {a.node,true};a.flag17d|=0x40;return {a.node};}
 auto g=find_if(m.groups.begin(),m.groups.end(),[&](const Group& g){return g.id==a.group;});
 vector<int> options;if(g!=m.groups.end())for(int n:from.adj)if((!m.nodes[n].attr||(m.nodes[n].attr&g->attr))&&!occupied(n,false))options.push_back(n);
 if(options.empty())return {a.node};
 return {options[rng.draw("actor_move",int(options.size()))%options.size()]};
}
struct Engine{int here=-1,timer=0,zone=0,tod=0;vector<Actor> actors;Random rng;int fallbacks=0;bool unsupported=false;ostream* ev=nullptr;ostream* attempts=nullptr;shared_ptr<const map<int,Behaviour>> behaviour;bool chase=false;bool snapshot_origin=false;bool defer_species=false;
 // Approximate *weak-party* reaction path, from 02076d5c/020790ac/
 // 02078998/020776a0/02077788. No wall collisions, turn rate, wandering,
 // party stats or terrain yet. This is an ablation, not an exact engine.
 void move_one(Actor& x,V p,int dt,const Map* m=nullptr){
  if(!chase||!behaviour)return;V d=p-x.p;double l=norm(d);
  Behaviour b{};
  if(x.species<0&&defer_species){
   if(!m)throw runtime_error("deferred species needs ROM map");
   auto g=find_if(m->groups.begin(),m->groups.end(),[&](const Group& g){return g.id==x.group;});
   if(g==m->groups.end())throw runtime_error("unknown species group");
   if(g->entries.size()>64||!x.species_domain)throw runtime_error("invalid species domain");
   // Partition by the result of the *next predicate*, not the species ID.
   // Retain the expression (group,Y) and its remaining domain for later reads.
   // This liveness rule applies to the current approximate move_one only.
   vector<int> classes,actions,weighted;set<int> possible;
   for(size_t i=0;i<g->entries.size();++i){
    auto [sp,wt]=g->entries[i];auto it=behaviour->find(sp);int action=-2;
    if(x.species_domain&(uint64_t(1)<<i)){
     if(it==behaviour->end())action=-1;
     else{
      auto q=it->second;action=0;
      if(x.state==1&&!x.flag17b&&x.detect+dt>=2000&&q.detect>=1&&q.detect<=4&&l>0&&l<(q.detect%2?3.5:7.5)&&(q.detect>=3||dot(d,x.facing)/l>0xb50/4096.))action=1;
      if(x.state==10&&x.clock+dt>225)action=100+reaction_class(q);
      if(x.state==1&&action==0&&x.clock+dt>4000&&!snapshot_origin)action=20+q.mode;
      if(x.state==2)action=10+q.speed;
     }
     possible.insert(action);
    }
    actions.push_back(action);classes.insert(classes.end(),wt,action);weighted.insert(weighted.end(),wt,int(i));
   }
   int action;
   if(possible.size()==1)action=*possible.begin();
   else {
    int r=rng.resolve(x.species_y,classes.size(),classes);
    int idx=Random::convert(r,classes.size(),true);
    action=actions.at(weighted.at(idx));
    if(action==-2)throw ImpossibleDraw{};
    uint64_t keep=0;
    for(size_t i=0;i<actions.size();++i)if(actions[i]==action)keep|=uint64_t(1)<<i;
    x.species_domain&=keep;
   }
   if(action==-1){unsupported=true;return;}
   // Any representative in the surviving domain has the same current action.
   for(size_t i=0;i<g->entries.size();++i)if(x.species_domain&(uint64_t(1)<<i)){b=behaviour->at(g->entries[i].first);break;}
  }
  if(x.species>=0||!defer_species){auto it=behaviour->find(x.species);if(it==behaviour->end()){unsupported=true;return;}b=it->second;}
  x.clock+=dt;if(x.state!=0)x.detect+=dt;
  auto change=[&](int s){if(x.state!=s){x.previous=x.state;x.state=s;x.clock=0;}};
  auto react=[&](){
   int s=resolve_reaction(b,rng);
   if(s!=4&&s!=5)unsupported=true;
   change(s);
  };
  if(m&&x.state==2){
   // Conditional ordinary movement branch, never a certificate for
   // unknown collision, animation, pause or ground rules.
   unsupported=true;
   auto target=find_if(m->nodes.begin(),m->nodes.end(),[&](const Node& n){return n.id==x.target;});
   if(target==m->nodes.end()||b.speed<0||b.speed>3)return;
   auto q=raw_q12(x.p),dest=raw_q12(target->p);
   if(x.yaw_raw<0)x.yaw_raw=rom_geometry::atan_yaw(raw_q12(x.facing));
   if(x.walk_goal<0)x.walk_goal=rom_geometry::atan_yaw(rom_geometry::sub(dest,q));
   static constexpr int speeds[]={0,0x9a,0xe6,0x1c2};
   int ticks=dt==33?2:dt==50?3:dt==16||dt==17?1:0;
   if(!ticks)return;
   q=rom_geometry::walking_step(q,x.yaw_raw,x.walk_goal,ticks,speeds[b.speed]);
   x.p=world_q12(q);x.facing=world_q12(rom_geometry::facing_q12(x.yaw_raw));
   auto delta=rom_geometry::sub(dest,q);delta[1]=0;
   x.walk_goal=rom_geometry::atan_yaw(delta);
   if(rom_geometry::length(delta)<0x1000){change(1);x.walk_goal=-1;}
   return;
  }
  if(x.state==0&&x.clock>1000){change(1);return;}
#ifdef DQ9_EXPERIMENTAL_FREE_CHASE
  // Diagnostic subcase only: one leader, free floor, ordinary weak-party
  // response. No wall/near-radius, alternate targets or stat branches.
  auto face_player=[&](){return rom_geometry::atan_yaw(raw_q12(p-x.p));};
  if(x.state==1&&!x.flag17b&&x.detect>=2000&&b.detect>=1&&b.detect<=4&&l>0&&l<(b.detect%2?3.5:7.5)&&(b.detect>=3||dot(d,x.facing)/l>0xb50/4096.)){
   unsupported=true; x.walk_goal=face_player();x.flag17c=0;change(10);return;
  }
  if(x.state==10||x.state==4){
   unsupported=true;
   int ticks=dt==33?2:dt==50?3:dt==16||dt==17?1:0;
   if(!ticks)return;
   if(x.yaw_raw<0)x.yaw_raw=rom_geometry::atan_yaw(raw_q12(x.facing));
   if(x.walk_goal<0)x.walk_goal=face_player();
   // 02076b58 -> 020332ac runs turn and displacement BEFORE dispatch.
   bool chase_step=x.state==4;
   x.p=world_q12(rom_geometry::walking_step(raw_q12(x.p),x.yaw_raw,x.walk_goal,
                      ticks,chase_step?0x1c2:0,chase_step?0x97:0x328));
   x.facing=world_q12(rom_geometry::facing_q12(x.yaw_raw));
   if(!chase_step){
    if(x.clock>225){
     react();
     if(x.state==4){x.flag17d|=0x40;x.walk_goal=face_player();}
    }
    return;
   }
   x.walk_goal=face_player();
   if(rom_geometry::distance(raw_q12(x.p),raw_q12(p))>0x7800){
    change(1);x.detect=0;x.flag17b=1;x.walk_goal=-1;
   }
   return;
  }
#else
  if(x.state==1&&!x.flag17b&&x.detect>=2000&&b.detect>=1&&b.detect<=4&&l>0&&l<(b.detect%2?3.5:7.5)&&(b.detect>=3||dot(d,x.facing)/l>0xb50/4096.)){change(10);return;}
  if(x.state==10&&x.clock>225){react();return;}
  if(x.state==4&&l>0){if(l>7.5){change(1);x.detect=0;return;}d.y=0;double len=norm(d);if(len>0){x.facing=d*(1/len);x.p=x.p+x.facing*(0x1c2/4096.*2);}return;}
#endif
  // The verified ordinary waiting request is shared with the symbolic engine.
  // State-enter/movement collision and other dispatch cases remain incomplete.
  if(m&&x.state==1&&x.clock>4000&&!x.flag17c&&!x.flag17b){
   int mode=snapshot_origin?x.mode:b.mode;
   if(mode==2){
    int old=x.target;bool first=!(x.flag17d&0x40);
    x.flag17d|=0x40;
    auto c=move_target(*m,x,actors,rng);x.node=c.node;x.target=m->nodes[c.node].id;
    if(first||old!=x.target)change(3);
    unsupported=true;return;
   }
   if(mode!=1&&mode!=3&&mode!=4&&mode!=5){unsupported=true;return;}
   MoveChoice c{x.node};
   if(x.previous==4||x.previous==5||x.previous==6){
    x.target=return_node_id(*m,x.p);
    auto it=find_if(m->nodes.begin(),m->nodes.end(),[&](const Node& n){return n.id==x.target;});
    if(it==m->nodes.end()){unsupported=true;return;}
    x.node=c.node=int(it-m->nodes.begin());
   }else{
    c=move_target(*m,x,actors,rng);x.node=c.node;x.target=m->nodes[c.node].id;
   }
   // 02076df4: the first request can enter state 2 even when
   // targetNodeId is unchanged. 02076fdc rejects only distance < 1.
   // A rejected enter keeps state/time; the first-request flag remains set.
   bool want_move=!c.blocked;
  if(want_move&&rom_geometry::distance(raw_q12(x.p),raw_q12(m->nodes[c.node].p))>=0x1000){x.flag17d|=0x40;change(2);x.walk_goal=rom_geometry::atan_yaw(rom_geometry::sub(raw_q12(m->nodes[c.node].p),raw_q12(x.p)));unsupported=true;}
  }else if(x.state==2||x.state==3||x.state==5||x.state==6){unsupported=true;}
 }
 void move(V p,int dt){for(auto& x:actors)move_one(x,p,dt);}
 void update_slots(const Map& m,const Row& row,int dt){
  stable_sort(actors.begin(),actors.end(),[](const Actor& a,const Actor& b){return a.slot<b.slot;});
  for(size_t i=0;i<actors.size();){auto& x=actors[i];move_one(x,row.p,dt,&m);
   bool near=row.party.empty()?box(x.p,row.p,25,25,25,25):any_of(row.party.begin(),row.party.end(),[&](V p){return box(x.p,p,25,25,25,25);});
   if(!near&&!(x.flag17d&14)&&x.state!=8&&x.state!=9)actors.erase(actors.begin()+i);else ++i;
  }
 }
 void spawn(const Map& m,const Row& a,int f,int dt,const SpawnGeometry* geometry=nullptr){timer+=dt;if(timer<1000||actors.size()>=12||m.groups.empty())return;
  int crowd=0;for(auto& x:actors)if(box(x.p,a.p,15,1.5,.5,15))crowd++;if(crowd>=3)return;
  // Single-player offline: next outer iteration has no unused leader (151-287).
  auto c=geometry?select_node(*geometry,actors):select_node(m,here,a.p,a.yaw,actors);int to=c.best;if(to<0){if(c.candidates.empty())return;fallbacks++;to=c.candidates[rng.draw("node_fallback",c.candidates.size())%c.candidates.size()];}
  V pos;bool valid=spawn_pos(m,here,to,a.p,pos);if(attempts){*attempts<<f<<'\t'<<here<<'\t'<<to<<'\t'<<(c.best<0?"random":"direction")<<'\t';for(int n:c.candidates)*attempts<<n<<',';*attempts<<'\t'<<pos.x<<'\t'<<pos.y<<'\t'<<pos.z<<'\t';}
  auto reason=[&](string s){if(attempts)*attempts<<s<<'\n';};
  if(!valid){reason("distance");return;}
  // 02073dfc also checks the other same-zone party members, not just
  // the protagonist. A supplied party list is a diagnostic hypothesis.
  for(auto member:a.party)if(rom_geometry::party_blocks(raw_q12(pos),raw_q12(member))){reason("party_distance");return;}
  for(auto& x:actors)if(box(x.p,pos,3,5,5,3)){reason("crowd_node="+to_string(x.node));return;}
  if(m.nodes[to].flags&2){reason("flags");return;}reason("group");
  vector<const Group*> eligible,all;for(auto& g:m.groups){if(g.tod==0&&tod==0)continue;if(g.tod==1&&tod!=0)continue;all.push_back(&g);if(!g.attr||(g.attr&m.nodes[to].attr))eligible.push_back(&g);}
  if(eligible.empty())eligible=all;if(eligible.empty())return;int gi=rng.scale("group",eligible.size());if(gi<0||gi>=(int)eligible.size()){unsupported=true;return;}auto& g=*eligible[gi];if(timer<g.delay*1000)return;
  int weight=0;vector<int> classes;for(auto e:g.entries){weight+=e.second;if(rng.tape)classes.insert(classes.end(),e.second,defer_species?0:e.first);}int pick=rng.scale("species",weight,classes),species=-1;for(auto e:g.entries){if(pick<e.second){species=e.first;break;}pick-=e.second;}
  if(species<0)return;pos.y=a.p.y;V facing=a.p-pos;double len=norm(facing);if(len>0)facing=facing*(1/len);
  int slot=0;while(any_of(actors.begin(),actors.end(),[&](const Actor& x){return x.slot==slot;}))++slot;
  Actor newborn{to,species,g.id,f,pos,facing};newborn.yaw_raw=rom_geometry::atan_yaw(raw_q12(a.p-pos));if(defer_species){
   if(g.entries.size()>64)throw runtime_error("species domain too large");
   newborn.species=-1;newborn.species_y=rng.y;
   for(size_t i=0;i<g.entries.size();++i)if(g.entries[i].second>0)newborn.species_domain|=uint64_t(1)<<i;
  }newborn.birth_node=to;newborn.slot=slot;newborn.target=m.nodes[to].id;actors.push_back(newborn);timer=0;if(ev)*ev<<f<<'\t'<<zone<<'\t'<<to<<'\t'<<species<<'\t'<<g.id<<'\t'<<rng.y<<'\t'<<pos.x<<'\t'<<pos.y<<'\t'<<pos.z<<'\t'<<(c.best<0?"random":"direction")<<'\n';
 }
};
int main(int argc,char** argv){try{
 if(argc!=11){cerr<<"usage: field resources player.tsv outprefix seed index initial_timer first_active tick_phase day_mode frozen|stop\n";return 2;}
 string dir=argv[1],prefix=argv[3];auto rows=load_trace(argv[2]);if(rows.empty())throw runtime_error("no trace");map<int,Map> maps;for(auto [z,s]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[z]=read_graph(dir+"/"+s);read_groups(read(dir+"/encfld.bin"),maps);
 uint32_t seed=stoul(argv[4]);int startidx=stoi(argv[5]),init=stoi(argv[6]),active=stoi(argv[7]),phase=stoi(argv[8]),tod=stoi(argv[9]);bool stop=string(argv[10])=="stop";
 ofstream out(prefix+".state.tsv"),ev(prefix+".spawn.tsv"),rng(prefix+".rng.tsv"),attempts(prefix+".attempt.tsv");out<<"frame\tzone\tplayer_node\ttimer\tY\toccupied\tunsupported\n";ev<<"frame\tzone\tnode\tspecies\tgroup\tY\tx\ty\tz\tchoice\n";rng<<"frame\tY\tsite\targ\traw\n";attempts<<"frame\tplayer_node\tselected\tchoice\tcandidates\tx\ty\tz\tresult\n";
 Engine e;e.rng.s=jump(seed,startidx);e.rng.symbolic=string(argv[10])=="symbolic";e.rng.log=&rng;e.ev=&ev;e.tod=tod;e.attempts=&attempts;e.chase=string(argv[10])=="chase";if(e.chase)e.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 int lastzone=-1;Row last=rows.front();bool first=true;
 for(auto& a:rows){if(a.zone!=lastzone){e.zone=a.zone;e.actors.clear();e.timer=first?init:0;e.here=maps.count(a.zone)?nearest(maps.at(a.zone),a.p):-1;lastzone=a.zone;}
  int sm=field_spawn_ms(a,active,phase),mm=field_move_ms(a,active,phase);
  if(maps.count(a.zone)&&sm){auto& m=maps.at(a.zone);if(!first&&last.zone==a.zone){e.rng.f=a.f-1;try{e.spawn(m,last,a.f,sm);}catch(const BranchRequest& b){cerr<<"branch frame="<<e.rng.f<<" Y="<<e.rng.y+1<<" "<<b.what()<<'\n';break;}}e.here=player_node(m,a.p);}
  // Stationary despawn approximation. Moving/chasing actors are not yet simulated.
  if(maps.count(a.zone)&&mm){e.rng.f=a.f;e.update_slots(maps.at(a.zone),a,mm);}
  // The model is intentionally incomplete after field monster behaviour starts.
  // Frozen extension is diagnostic only, never a sound exclusion criterion.
  for(auto& x:e.actors)if(a.f-x.born>=120)e.unsupported=true;
  out<<a.f<<'\t'<<e.zone<<'\t'<<e.here<<'\t'<<e.timer<<'\t'<<e.rng.y<<'\t';for(auto x:e.actors)out<<x.node<<':'<<x.species<<':'<<x.group<<',';out<<'\t'<<e.unsupported<<'\n';
  if(stop&&e.unsupported)break;first=false;last=a;
 }
 return 0;
 }catch(exception& e){cerr<<e.what()<<'\n';return 1;}}
