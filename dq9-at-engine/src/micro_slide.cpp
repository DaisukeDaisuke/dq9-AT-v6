// Observation-rooted backward association / symbolic random guards.
// Predecessor INDEX is built by symbolic forward transitions from empty entry,
// not by enumerating concrete Z. This is a bridge, not a general inverse kernel.
#define DQ9_ENGINE_LIBRARY
#include "engine.cpp"
#include <tuple>
using Bits=vector<uint64_t>;
bool nonempty(const Bits& b){return any_of(b.begin(),b.end(),[](auto x){return x!=0;});}
struct Shape{
 int arg;bool scaled;vector<int> equiv;
 bool operator<(const Shape& o)const{return tie(arg,scaled,equiv)<tie(o.arg,o.scaled,o.equiv);}
};
struct Classes{
 vector<int> raw_class,representative;
};
struct Guards{
 map<Shape,int> shapes;vector<Classes> classes;
 map<tuple<int,int,int>,int> ids;vector<tuple<int,int,int>> guards;
 int shape(const Need& n){
  Shape s{n.arg,n.scaled,n.equivalent};auto [it,fresh]=shapes.emplace(s,classes.size());
  if(!fresh)return it->second;
  if(n.arg<=0)throw runtime_error("invalid draw");
  Classes c;map<pair<int,int>,int> groups;
  for(int r=0;r<32768;r++){
   int v=Random::convert(r,n.arg,n.scaled);
   // Never collide a sentinel with a mapped species ID.
   bool eq=v>=0&&v<(int)n.equivalent.size();
   auto [g,newg]=groups.emplace(make_pair(int(eq),eq?n.equivalent[v]:v),groups.size());
   if(newg)c.representative.push_back(r);c.raw_class.push_back(g->second);
  }
  classes.push_back(move(c));return it->second;
 }
 int guard(int y,int s,int c){
  auto k=make_tuple(y,s,c);auto [it,fresh]=ids.emplace(k,guards.size());
  if(fresh)guards.push_back(k);return it->second;
 }
};
struct DrawEvent{int y,shape,cls;string site;};
struct Edge{int parent;vector<int> guards;vector<DrawEvent> draws;};
struct HistoryNode{Engine e;vector<Edge> incoming;};
struct Limit:runtime_error{using runtime_error::runtime_error;};
// Invert the local geometry and independent actor motion BEFORE building
// the predecessor index. The current field approximation moves each actor
// independently; this overapproximates possible births by ignoring occupancy,
// timer and other actors. Do not use it as a real-game hard exclusion.
struct BirthDomain{
 int first,last,latest=-1;string id;set<tuple<int,int,int>> allowed;
};
vector<BirthDomain> inverse_births(const vector<Row>& rows,const Map& m,
 const HistoryEvidence& obs,const Engine& initial,int active,int phase){
 // Snapshot actors have unknown births; never exclude them with empty-entry geometry.
 if(initial.snapshot_origin)return {};
 map<string,vector<pair<int,const TrackSample*>>> track;
 for(auto& [f,samples]:obs.frames)for(auto& t:samples)if(t.id.rfind("R_",0)==0)track[t.id].push_back({f,&t});
 vector<int> here(rows.size(),-1);int h=nearest(m,rows[0].p);
 for(size_t i=0;i<rows.size();i++){
  here[i]=h;auto& r=rows[i];if(field_spawn_ms(r,active,phase))h=player_node(m,r.p);
 }
 vector<BirthDomain> out;
 for(auto& [id,samples]:track){
  BirthDomain d{samples.front().first,samples.back().first,-1,id,{}};
  set<int> species;for(auto& o:samples.front().second->alternatives)species.insert(o.species);
  for(int f=max(2,active);f<=d.first;f++){
   if(!field_spawn_ms(rows[f-1],active,phase))continue;int src=here[f-1];auto& player=rows[f-2];
   if(src<0)continue;auto nodes=m.nodes[src].adj;nodes.push_back(src);
   sort(nodes.begin(),nodes.end());nodes.erase(unique(nodes.begin(),nodes.end()),nodes.end());
   for(int to:nodes){
    if(m.nodes[to].flags&2)continue;
    if(to==src&&find(m.nodes[src].adj.begin(),m.nodes[src].adj.end(),src)==m.nodes[src].adj.end()&&rom_geometry::distance(raw_q12(m.nodes[src].p),raw_q12(player.p))<=0x5000)continue;
    V pos;if(!spawn_pos(m,src,to,player.p,pos))continue;pos.y=player.p.y;
    V facing=player.p-pos;double len=norm(facing);if(len>0)facing=facing*(1/len);
    for(int sp:species){
     // Joint occupancy changes future routes. A single frozen actor is not
     // an admissible reachability bound. Only test position at its birth.
     Actor born{to,sp,0,f,pos,facing};
     if(f==d.first&&none_of(samples.front().second->alternatives.begin(),samples.front().second->alternatives.end(),
        [&](auto& o){return supports(o,born,rows[f-1]);}))continue;
     d.allowed.emplace(f,to,sp);d.latest=max(d.latest,f);
    }
   }
  }
  out.push_back(move(d));
 }
 return out;
}
struct Index{
 vector<vector<HistoryNode>> layers;Guards g;size_t states=1,edges=0,requests=0;size_t budget;
 const map<int,Map>& maps;const vector<Row>& rows;const HistoryEvidence& obs;
 int active,phase;vector<BirthDomain> domains;int building_frame=0;
 // Persistent mode must not destroy branches on the basis of today's observations.
 bool retain_graph=false;
 bool locally_possible(const Engine& e,const Row& r){
  for(auto& d:domains)if(r.f>=d.latest&&r.f<=d.last){
   if(none_of(e.actors.begin(),e.actors.end(),[&](const Actor& a){return d.allowed.count({a.born,a.origin_node(),a.species});}))return false;
  }
  if(auto c=obs.complete_counts.find(r.f);c!=obs.complete_counts.end()&&int(e.actors.size())!=c->second)return false;
  auto it=obs.frames.find(r.f);if(it==obs.frames.end())return true;
  for(auto& t:it->second)if(t.id.rfind("R_",0)==0){
   if(none_of(e.actors.begin(),e.actors.end(),[&](const Actor& a){
    return (a.born>1||a.initial_id<0)&&any_of(t.alternatives.begin(),t.alternatives.end(),[&](auto& o){return supports(o,a,r);});
   }))return false;
  }return true;
 }
 void build(Engine initial){
  domains=inverse_births(rows,maps.at(rows.front().zone),obs,initial,active,phase);
  const auto geometry=initial.snapshot_origin?vector<optional<SpawnGeometry>>(rows.size()):path_geometry(rows,maps,active,phase);
  layers.push_back({HistoryNode{move(initial),{}}});
  for(size_t i=0;i<rows.size();i++){
   vector<HistoryNode> next;unordered_map<string,int> ids;
   const auto& a=rows[i];const auto& last=rows[i?i-1:0];building_frame=a.f;
   for(int j=0;j<(int)layers.back().size();j++){
    const Engine& base=layers.back()[j].e;vector<int> tape,guards;vector<DrawEvent> draws;
    function<void()> branch=[&](){
     if(++requests>budget*32)throw Limit("symbolic request budget");
     Engine e=base;e.rng.tape=&tape;e.rng.cursor=0;
     try{
      advance(e,a,last,i==0,maps,0,active,phase,geometry[i]?&*geometry[i]:nullptr);e.rng.tape=nullptr;e.rng.cursor=0;
      // Necessary local observation test, independent of seed/Z. Full track
      // identity and distinctness are checked in the reverse traversal.
      if(!retain_graph&&!locally_possible(e,a))return;
      auto [it,fresh]=ids.emplace(key(e),next.size());
      if(fresh){if(++states>budget)throw Limit("symbolic state budget");next.push_back({move(e),{}});}
      if(++edges>budget*8)throw Limit("symbolic edge budget");
      next[it->second].incoming.push_back({j,guards,draws});
     }catch(const Need& n){
      int s=g.shape(n);auto reps=g.classes[s].representative;
      for(int c=0;c<(int)reps.size();c++){
       tape.push_back(reps[c]);draws.push_back({n.y,s,c,n.site});bool constrained=reps.size()>1;
       if(constrained)guards.push_back(g.guard(n.y,s,c));
       branch();if(constrained)guards.pop_back();tape.pop_back();draws.pop_back();
      }
     }
    };branch();
   }
   // Only observation layers need actor snapshots in the reverse traversal.
   if(!retain_graph&&(i==0||!obs.frames.count(last.f)))for(auto& n:layers.back())vector<Actor>().swap(n.e.actors);
   layers.push_back(move(next));
  }
 }
};
struct Context{
 int node,y;bool unsupported;vector<int> births;
 bool operator<(const Context& o)const{return tie(node,y,unsupported,births)<tie(o.node,o.y,o.unsupported,o.births);}
};
struct Slider{
 Index& graph;int lo,hi;uint32_t seed;size_t budget;
 vector<Bits> masks;Bits all;map<string,int> tracks;size_t contexts=0;
 Slider(Index& gr,int l,int h,uint32_t s,size_t b):graph(gr),lo(l),hi(h),seed(s),budget(b){
  all.assign((hi-lo+64)/64,~uint64_t(0));if((hi-lo+1)%64)all.back()=(uint64_t(1)<<((hi-lo+1)%64))-1;
  for(auto& [f,samples]:graph.obs.frames)for(auto& t:samples)if(t.id.rfind("R_",0)==0&&!tracks.count(t.id))tracks.emplace(t.id,tracks.size());
  int maxy=0;for(auto [y,s,c]:graph.g.guards)maxy=max(maxy,y);
  vector<int> raw(hi-lo+maxy+1);uint32_t x=jump(seed,lo);
  for(auto& r:raw){r=(x>>16)&32767;x=x*0x41c64e6du+0x3039u;}
  for(auto [y,s,c]:graph.g.guards){
   Bits bits(all.size());for(int z=lo;z<=hi;z++)if(graph.g.classes[s].raw_class[raw[z-lo+y]]==c)bits[(z-lo)/64]|=uint64_t(1)<<((z-lo)%64);
   masks.push_back(move(bits));
  }
 }
 void merge(map<Context,Bits>& dest,Context c,const Bits& b){
  if(!nonempty(b))return;
  auto [it,fresh]=dest.emplace(move(c),b);
  if(fresh){if(++contexts>budget*8)throw Limit("reverse context budget");}
  else for(size_t k=0;k<b.size();k++)it->second[k]|=b[k];
 }
 map<pair<int,bool>,Bits> solve(){
  map<Context,Bits> current;auto& last=graph.layers.back();
  for(int j=0;j<(int)last.size();j++)merge(current,{j,last[j].e.rng.y,last[j].e.unsupported,vector<int>(tracks.size(),0)},all);
  // Begin with terminal observations, move toward the empty root.
  for(size_t i=graph.rows.size();i>0;i--){
   map<Context,Bits> next;auto& row=graph.rows[i-1];auto it=graph.obs.frames.find(row.f);
   vector<const TrackSample*> samples;if(it!=graph.obs.frames.end())for(auto& t:it->second)if(tracks.count(t.id))samples.push_back(&t);
   for(auto& [ctx,bits]:current){
    auto& node=graph.layers[i].at(ctx.node);Context c=ctx;
    function<void(size_t)> associate=[&](size_t n){
     if(n<samples.size()){
      const auto& t=*samples[n];int k=tracks.at(t.id),old=c.births[k];
      for(auto& a:node.e.actors){
       int id=a.identity();if((a.born<=1&&a.initial_id>=0)||(old!=0&&old!=id))continue;
       if(old==0&&find(c.births.begin(),c.births.end(),id)!=c.births.end())continue;
       if(none_of(t.alternatives.begin(),t.alternatives.end(),[&](auto& o){return supports(o,a,row);}))continue;
       c.births[k]=id;associate(n+1);c.births[k]=old;
      }return;
     }
     for(auto& e:node.incoming){
      Bits b=bits;for(int g:e.guards)for(size_t w=0;w<b.size();w++)b[w]&=masks[g][w];
      c.node=e.parent;merge(next,c,b);
     }
    };associate(0);
   }
   current.swap(next);
  }
  map<pair<int,bool>,Bits> out;
  for(auto& [c,b]:current){
   if(c.node!=0||find(c.births.begin(),c.births.end(),0)!=c.births.end())throw runtime_error("incomplete root association");
   auto [it,fresh]=out.emplace(make_pair(c.y,c.unsupported),b);if(!fresh)for(size_t w=0;w<b.size();w++)it->second[w]|=b[w];
  }return out;
 }
};
#ifndef DQ9_MICRO_SLIDE_LIBRARY
int main(int argc,char** argv){try{
 if(argc!=9)throw runtime_error("micro_slide resources hypotheses.tsv tracks.tsv seed lo hi output.tsv state_budget");
 string dir=argv[1];auto obs=HistoryEvidence::load(argv[3]);if(obs.frames.empty())throw runtime_error("no observations");
 uint32_t seed=stoul(argv[4],nullptr,0);int lo=stoi(argv[5]),hi=stoi(argv[6]);size_t budget=stoull(argv[8]);
 if(lo<0||hi<lo||hi==INT_MAX||budget<1)throw runtime_error("bad range or budget");
 map<int,Map> maps;for(auto [id,file]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[id]=read_graph(dir+"/"+file);
 read_groups(read(dir+"/encfld.bin"),maps);auto behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 ifstream manifest(argv[2]);ofstream out(argv[7]);if(!manifest||!out)throw runtime_error("input/output");
 out<<"path\tZ\tY_model\tA_model\tstatus\n";
 string line,id,path,boundary,extra;int init,active,phase,tod,entry;
 int completed=0,limited=0;
 while(getline(manifest,line)){if(line.empty())continue;istringstream m(line);
  if(!(m>>id>>init>>active>>phase>>tod>>quoted(path)>>boundary>>entry)||m>>extra||init||entry||active<1||phase<0||phase>1||tod<0||tod>1||boundary!="entry_hypothesis")throw runtime_error("requires rebased empty entry hypothesis");
  auto rows=load_trace(path);if(rows.empty()||obs.frames.rbegin()->first>rows.back().f||!maps.count(rows.front().zone))throw runtime_error("bad epoch");
  for(size_t i=0;i<rows.size();i++)if(rows[i].f!=int(i)+1||rows[i].zone!=rows[0].zone)throw runtime_error("non-contiguous or multi-map epoch");
  Engine e;e.chase=true;e.tod=tod;e.behaviour=behaviour;
  Index index{{},{},1,0,0,budget,maps,rows,obs,active,phase,{},0};
  auto start=Clock::now();try{
   index.build(e); // no seed/AT argument
   auto built=Clock::now();Slider slide(index,lo,hi,seed,budget);auto result=slide.solve();size_t matches=0;
   for(auto& [y_status,b]:result)for(int z=lo;z<=hi;z++)if(b[(z-lo)/64]&(uint64_t(1)<<((z-lo)%64))){
    auto [y,u]=y_status;out<<id<<'\t'<<z<<'\t'<<y<<'\t'<<int64_t(z)+y<<'\t'<<(u?"unsupported":"approximate")<<'\n';matches++;
   }
   cerr<<id<<" complete states="<<index.states<<" edges="<<index.edges<<" guards="<<index.g.guards.size()<<" contexts="<<slide.contexts<<" fits="<<matches<<" index_s="<<chrono::duration<double>(built-start).count()<<" slide_s="<<chrono::duration<double>(Clock::now()-built).count()<<'\n';completed++;
  }catch(const Limit& e){cerr<<id<<" UNRESOLVED_LIMIT "<<e.what()<<" frame="<<index.building_frame<<" states="<<index.states<<" edges="<<index.edges<<'\n';limited++;}
  for(auto& d:index.domains)cerr<<id<<" inverse_births "<<d.id<<" alternatives="<<d.allowed.size()<<" latest="<<d.latest<<'\n';
 }
 cerr<<"completed="<<completed<<" limited="<<limited<<" (model fits only; no safe elimination)\n";
 return limited?3:0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}
#endif