// Position-history -> symbolic micro-slide Y. Compile before applying seed masks.
// Model-only experiment, not a certificate of ROM completeness.
#define DQ9_MICRO_SLIDE_LIBRARY
#include "micro_slide.cpp"
struct Draw {int y,shape,cls;bool consumes;string site;bool operator==(const Draw&)const=default;};
struct Transition {Engine state;vector<Draw> draws;};
string symkey(const Engine& e){
 string k=key(e);
 for(auto& a:e.actors){put(k,a.species<0?a.species_y:0);put(k,a.species<0?a.species_domain:uint64_t(0));}
 return k;
}
struct Compiler {
 Guards g;size_t calls=0;
 vector<Transition> compile(const Engine& base,const Row& a,const Row& last,bool first,
       const map<int,Map>& maps,int active,int phase,const SpawnGeometry* geo){
  vector<Transition> out;vector<int> tape;vector<Draw> draws;
  function<void()> walk=[&](){
   ++calls;Engine e=base;e.rng.tape=&tape;e.rng.cursor=0;
   try {
    advance(e,a,last,first,maps,0,active,phase,geo);
    e.rng.tape=nullptr;e.rng.cursor=0;out.push_back({move(e),draws});
   }catch(const Need& n){
    int s=g.shape(n);
    auto reps=g.classes[s].representative;
    for(int c=0;c<(int)reps.size();++c){
     tape.push_back(reps[c]);draws.push_back({n.y,s,c,n.consumes,n.site});
     walk();draws.pop_back();tape.pop_back();
    }
   }catch(const ImpossibleDraw&){}
  };walk();return out;
 }
};
struct Vertex {int f,y;bool unsupported;};
struct Arc {int u,v,f,y;vector<Draw> draws;int support;uint64_t paths=1;};
struct State {Engine e;int v;vector<int> support;};
struct Arrival {int u;vector<Draw> draws;vector<int> support;};
struct Pending {Engine e;vector<Arrival> in;};
struct Graph {
 Compiler compiler;vector<Vertex> vertices{{0,0,false}};vector<Arc> arcs;
 vector<int> terminals;size_t expanded=0, dormant=0, merges=0, peak=0;
 set<int> checkpoints;
 vector<string> node_rows;
 size_t path_count=1;
 // Preserve state context, not only the projected (frame,Y) vertex.
 // Species expressions retain the original draw and group-entry domain.
 void record_nodes(int id,int frame,const Engine& e){
  ostringstream out;out<<setprecision(17)<<id<<'\t'<<frame<<'\t'<<e.rng.y<<'\t'<<e.unsupported<<'\t';
  for(auto& a:e.actors)out<<a.identity()<<','<<a.node<<','<<a.origin_node()<<','<<a.p.x<<','<<a.p.z<<','<<a.species<<','<<a.group<<','<<a.species_y<<','<<a.species_domain<<';';
  node_rows.push_back(out.str());
 }
 int max_frame=0,target_frame=0;bool complete=false,seed_filtered=false;size_t max_states;
 void build(const Engine& initial,const vector<Row>& rows,const map<int,Map>& maps,
            int active,int phase,const vector<int>* raw,int lo,int hi){
  target_frame=rows.back().f;seed_filtered=raw!=nullptr;
  vector<State> states{{initial,0,{}}};
  if(raw){states[0].support.resize(hi-lo+1);iota(states[0].support.begin(),states[0].support.end(),lo);}
  auto geometry=path_geometry(rows,maps,active,phase);
  for(size_t i=0;i<rows.size();++i){
   auto& a=rows[i];auto& last=rows[i?i-1:0];
   vector<Pending> pending;unordered_map<string,int> keys;
   for(auto& b:states){
    auto ts=compiler.compile(b.e,a,last,i==0,maps,active,phase,geometry[i]?&*geometry[i]:nullptr);
    ++expanded;
    for(auto& t:ts){
     vector<int> support;
     if(raw)for(int z:b.support){
      bool ok=true;
      for(auto& q:t.draws)if(compiler.g.classes[q.shape].raw_class[raw->at(z-lo+q.y)]!=q.cls){ok=false;break;}
      if(ok)support.push_back(z);
     }
     if(raw&&support.empty()){
      ++dormant;
      arcs.push_back({b.v,-1,a.f,t.state.rng.y,move(t.draws),0});
      continue;
     }
     auto [it,fresh]=keys.emplace(symkey(t.state),pending.size());
     if(fresh)pending.push_back({move(t.state),{}});
     pending[it->second].in.push_back({b.v,move(t.draws),move(support)});
    }
   }
   if(pending.size()>max_states||vertices.size()>max_states*20){
    cerr<<"UNRESOLVED_LIMIT at "<<a.f<<" pending="<<pending.size()<<" vertices="<<vertices.size()<<"\n";
    return;
   }
   states.clear();
   for(auto& p:pending){
    bool checkpoint=checkpoints.count(a.f);
    bool boundary=checkpoint||i+1==rows.size()||p.in.size()>1||!p.in[0].draws.empty();
    int id=p.in[0].u;
    if(boundary){
     id=vertices.size();vertices.push_back({a.f,p.e.rng.y,p.e.unsupported});
     merges+=p.in.size()>1;
     for(auto& in:p.in)arcs.push_back({in.u,id,a.f,p.e.rng.y,move(in.draws),raw?int(in.support.size()):-1});
    }
    if(checkpoint)record_nodes(id,a.f,p.e);
    vector<int> support;
    if(raw)for(auto& in:p.in)support.insert(support.end(),in.support.begin(),in.support.end());
    states.push_back({move(p.e),id,move(support)});
   }
   peak=max(peak,states.size());max_frame=a.f;
   if(i+1==rows.size())for(auto& b:states)terminals.push_back(b.v);
  }
  complete=true;
 }
 // Re-evaluate the event DAG itself, not the state compiler or brute results.
 // Each skipped frame has zero RNG draws. A draw or merge ends an arc.
 vector<vector<int>> slide(const vector<int>& raw,int lo,int hi){
  if(!complete)throw runtime_error("incomplete graph");
  vector<vector<int>> reach(vertices.size());
  reach[0].resize(hi-lo+1);iota(reach[0].begin(),reach[0].end(),lo);
  vector<vector<int>> ys(max_frame+1,vector<int>(hi-lo+1,-1));
  for(auto& a:arcs){
   if(a.v<0)continue;
   auto& u=vertices[a.u];auto& v=vertices[a.v];
   for(int z:reach[a.u]){
    bool ok=true;
    for(auto& q:a.draws)if(compiler.g.classes[q.shape].raw_class[raw.at(z-lo+q.y)]!=q.cls){ok=false;break;}
    if(!ok)continue;
    reach[a.v].push_back(z);
    for(int f=u.f+1;f<=v.f;++f){
     int y=f==v.f?v.y:u.y;int& slot=ys[f][z-lo];
     if(slot!=-1)throw runtime_error("overlap at "+to_string(f));
     slot=y;
    }
   }
  }
  for(int f=1;f<=max_frame;f++)if(find(ys[f].begin(),ys[f].end(),-1)!=ys[f].end())throw runtime_error("missing support at "+to_string(f));
  return ys;
 }
 void save(string path)const{
  if(!checkpoints.empty()){
   ofstream nodes(path+".nodes.tsv");nodes<<"vertex\tframe\tY\tunsupported\tactors\n";
   for(auto& line:node_rows)nodes<<line<<'\n';
  }
  ofstream meta(path+".meta.tsv");meta<<"complete\tlast_frame\ttarget_frame\tseed_filtered";if(path_count>1)meta<<"\tpath_count";meta<<'\n'<<complete<<'\t'<<max_frame<<'\t'<<target_frame<<'\t'<<seed_filtered;if(path_count>1)meta<<'\t'<<path_count;meta<<'\n';
  ofstream out(path+".edges.tsv");out<<"parent\tchild\tend_frame\tend_Y\tsupport\trequests(y:shape:class:consumes:site)";if(path_count>1)out<<"\tpaths";out<<'\n';
  for(auto& a:arcs){out<<a.u<<'\t'<<a.v<<'\t'<<a.f<<'\t'<<a.y<<'\t'<<a.support<<'\t';for(auto& q:a.draws)out<<q.y<<':'<<q.shape<<':'<<q.cls<<':'<<q.consumes<<':'<<q.site<<',';if(path_count>1)out<<'\t'<<a.paths;out<<'\n';}
  ofstream vs(path+".vertices.tsv");vs<<"id\tframe\tY\tunsupported\n";for(size_t i=0;i<vertices.size();i++)vs<<i<<'\t'<<vertices[i].f<<'\t'<<vertices[i].y<<'\t'<<vertices[i].unsupported<<'\n';
  ofstream cs(path+".classes.tsv");cs<<"shape\tclass\traw_intervals\n";
  for(size_t i=0;i<compiler.g.classes.size();i++){auto& c=compiler.g.classes[i];for(size_t j=0;j<c.representative.size();j++){cs<<i<<'\t'<<j<<'\t';for(int r=0;r<32768;){if(c.raw_class[r]!=(int)j){++r;continue;}int b=r;while(r+1<32768&&c.raw_class[r+1]==(int)j)++r;cs<<b<<'-'<<r<<',';++r;}cs<<'\n';}}
 }
};
#ifndef DQ9_POSITION_Y_DAG_LIBRARY
int main(int argc,char** argv){try{
 set<int> checkpoints;
 if(argc>1&&string(argv[argc-1]).rfind("--nodes=",0)==0){
  istringstream in(string(argv[--argc]).substr(8));string item;
  while(getline(in,item,',')){size_t used=0;int f=stoi(item,&used);if(used!=item.size()||f<1)throw runtime_error("invalid checkpoint frame");checkpoints.insert(f);}
  if(checkpoints.empty())throw runtime_error("empty checkpoint list");
 }
 if(argc<12||argc>14)throw runtime_error("position_y_dag resources image-path.tsv out active phase tod limit_frames seed lo hi structural|lazy [state_budget] [audit_Z] [--nodes=300,660]");
 string dir=argv[1],out=argv[3];auto rows=load_trace(argv[2]);int active=stoi(argv[4]),phase=stoi(argv[5]),tod=stoi(argv[6]),limit=stoi(argv[7]),lo=stoi(argv[9]),hi=stoi(argv[10]);
 bool structural=string(argv[11])=="structural";if(!structural&&string(argv[11])!="lazy")throw runtime_error("bad mode");
 if(limit>0&&limit<(int)rows.size())rows.resize(limit);
 if(rows.empty()||lo<0||hi<lo)throw runtime_error("bad range");
 if(!checkpoints.empty()&&(!structural||*checkpoints.rbegin()>rows.back().f))throw runtime_error("node checkpoints require complete structural epoch");
 for(size_t i=0;i<rows.size();i++)if(rows[i].f!=int(i)+1||rows[i].zone!=rows[0].zone||rows[i].spawn_ms>=0||rows[i].move_ms>=0||rows[i].recorded_node>=0||!rows[i].party.empty())throw runtime_error("image-only contiguous epoch required");
 map<int,Map> maps;for(auto [z,s]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[z]=read_graph(dir+"/"+s);read_groups(read(dir+"/encfld.bin"),maps);
 Engine initial;initial.chase=true;initial.tod=tod;initial.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));initial.defer_species=true;
 auto start=Clock::now();Graph graph;graph.max_states=argc>=13?stoull(argv[12]):100000;graph.checkpoints=checkpoints;
 // Structural build does not even parse the seed until it finishes.
 vector<int> raw;uint32_t seed=0;
 auto load_random=[&](){seed=stoul(argv[8]);raw.resize(hi-lo+rows.size()*16+100);uint32_t s=jump(seed,lo);for(auto& r:raw){r=(s>>16)&32767;s=s*0x41c64e6du+0x3039u;}};
 if(!structural)load_random();
 graph.build(initial,rows,maps,active,phase,structural?nullptr:&raw,lo,hi);
 auto built=Clock::now();
 graph.save(out);
 if(!checkpoints.empty()){
  ofstream groups(out+".groups.tsv");groups<<"group\tentries(species:weight)\n";
  for(auto& g:maps.at(rows[0].zone).groups){groups<<g.id<<'\t';for(auto [sp,wt]:g.entries)groups<<sp<<':'<<wt<<',';groups<<'\n';}
 }
 cout<<"complete="<<graph.complete<<" last="<<graph.max_frame<<" vertices="<<graph.vertices.size()<<" edges="<<graph.arcs.size()<<" dormant="<<graph.dormant<<" merges="<<graph.merges<<" peak="<<graph.peak<<" compiled_updates="<<graph.expanded<<" compiler_calls="<<graph.compiler.calls<<" seconds="<<chrono::duration<double>(built-start).count()<<endl;
 if(!graph.complete)return 3;
 if(structural&&string(argv[8])=="-")return 0; // no RNG input at all
 if(structural)load_random();
 auto ys=graph.slide(raw,lo,hi);
 // Independent concrete traversal starts only after graph construction and replay.
 initial.defer_species=false;
 vector<Engine> brute(hi-lo+1,initial);
 for(int z=lo;z<=hi;z++)brute[z-lo].rng.s=jump(seed,z);
 ofstream ts(out+".y.tsv");ts<<"frame\tminY\tmaxY\tY_values\tcommon_delta\twatchY\twatchUnsupported\n";
 int watch=argc>=14?stoi(argv[13]):lo;
 if(watch<lo||watch>hi)throw runtime_error("audit Z outside range");
 int first_unsupported=-1;size_t checks=0;
 for(size_t i=0;i<rows.size();i++){
  auto& a=rows[i];set<int> vals,deltas;
  for(int z=lo;z<=hi;z++){
   auto& b=brute[z-lo];int before=b.rng.y;
   advance(b,a,rows[i?i-1:0],i==0,maps,0,active,phase);
   if(b.rng.y!=ys[i+1][z-lo])throw runtime_error("Y mismatch "+to_string(a.f)+" Z="+to_string(z));
   vals.insert(b.rng.y);deltas.insert(b.rng.y-before);++checks;
  }
  auto& b=brute[watch-lo];
  if(b.unsupported&&first_unsupported<0)first_unsupported=a.f;
  ts<<a.f<<'\t'<<*vals.begin()<<'\t'<<*vals.rbegin()<<'\t'<<vals.size()<<'\t';
  if(deltas.size()==1)ts<<*deltas.begin();else ts<<"split";
  ts<<'\t'<<b.rng.y<<'\t'<<b.unsupported<<'\n';
 }
 cout<<"independent_checks="<<checks<<" audit_Z="<<watch<<" watch_first_unsupported="<<first_unsupported<<" watch_finalY="<<brute[watch-lo].rng.y<<endl;
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}
#endif