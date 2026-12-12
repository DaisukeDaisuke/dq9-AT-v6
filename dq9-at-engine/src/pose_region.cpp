// Finite correlated pose-domain compiler. No seed or AT input.
// A finite domain is exact for the supplied trajectories, not a proof of
// coverage of the continuous image inverse. Keep unresolved remainder.
#define DQ9_POSITION_Y_DAG_LIBRARY
#include "position_y_dag.cpp"
#ifdef DQ9_POSE_SNAPSHOT_AUDIT
#include "snapshot.hpp"
#endif
struct PosePath {vector<Row> rows;int active,phase,tod;};
struct DomainState {Engine e;int vertex;uint64_t paths;};
struct DomainArrival {int parent;vector<Draw> draws;uint64_t paths;};
struct DomainPending {Engine e;uint64_t paths=0;vector<DomainArrival> in;};
struct PoseGraph {
 Graph g;
 vector<string> contexts;
 vector<string> poses;
 size_t peak=0;
 void build(const vector<PosePath>& paths,const map<int,Map>& maps,Engine root,size_t budget,bool local=false){
  if(paths.empty()||paths.size()>64)throw runtime_error("pose domain supports 1..64 finite trajectories");
  g.path_count=paths.size();g.target_frame=paths[0].rows.size();
  vector<DomainState> states{{root,0,paths.size()==64?~uint64_t(0):(uint64_t(1)<<paths.size())-1}};
  for(int f=1;f<=g.target_frame;f++){
   vector<DomainPending> pending;unordered_map<string,int> keys;
   for(auto& s:states){
    // Group only identical input rows and field schedule. A shared state
    // is not permission to switch pose trajectories at a later frame.
    map<string,pair<int,uint64_t>> inputs;
    for(size_t j=0;j<paths.size();j++)if(s.paths&(uint64_t(1)<<j)){
     auto& p=paths[j];auto& a=p.rows[f-1];auto& last=p.rows[max(0,f-2)];
     string k;put(k,a.zone);putv(k,a.p);put(k,a.yaw);putv(k,last.p);put(k,last.yaw);
     put(k,p.active);put(k,p.phase);put(k,p.tod);put(k,a.image_spawn_ms);put(k,a.image_move_ms);
     put(k,a.spawn_ms);put(k,a.move_ms);put(k,a.recorded_node);put(k,a.party.size());for(auto v:a.party)putv(k,v);
     auto& v=inputs[k];v.first=j;v.second|=uint64_t(1)<<j;
    }
    for(auto& [k,choice]:inputs){
     auto& p=paths[choice.first];auto& a=p.rows[f-1];auto& last=p.rows[max(0,f-2)];
     Engine e=s.e;e.tod=p.tod;
     vector<Transition> ts;
     if(local){
      vector<int> tape;vector<Draw> draws;
      function<void()> walk=[&](){
       Engine t=e;t.rng.tape=&tape;t.rng.cursor=0;
       try{t.spawn(maps.at(a.zone),a,f,33);t.rng.tape=nullptr;t.rng.cursor=0;ts.push_back({move(t),draws});}
       catch(const Need& n){int sh=g.compiler.g.shape(n);auto reps=g.compiler.g.classes[sh].representative;
        for(int c=0;c<(int)reps.size();c++){tape.push_back(reps[c]);draws.push_back({n.y,sh,c,n.consumes,n.site});walk();draws.pop_back();tape.pop_back();}}
       catch(const ImpossibleDraw&){}
      };walk();
     }else ts=g.compiler.compile(e,a,last,f==1,maps,p.active,p.phase,nullptr);
     ++g.expanded;
     for(auto& t:ts){
      auto [it,fresh]=keys.emplace(symkey(t.state),pending.size());
      if(fresh)pending.push_back({move(t.state),0,{}});
      auto& dst=pending[it->second];dst.paths|=choice.second;
      auto q=find_if(dst.in.begin(),dst.in.end(),[&](const DomainArrival& a){return a.parent==s.vertex&&a.draws==t.draws;});
      if(q==dst.in.end())dst.in.push_back({s.vertex,move(t.draws),choice.second});
      else q->paths|=choice.second;
     }
    }
   }
   if(pending.size()>budget||g.vertices.size()>budget*20){
    // Save the unresolved frontier, not an empty candidate set.
    for(auto& s:states)contexts.push_back(to_string(s.vertex)+"\t"+to_string(f-1)+"\t"+to_string(s.paths)+"\t"+to_string(s.e.here)+"\t"+to_string(s.e.timer)+"\tUNEXPANDED");
    return;
   }
   states.clear();
   for(auto& p:pending){
    int id=g.vertices.size();g.vertices.push_back({f,p.e.rng.y,p.e.unsupported});
    for(auto& in:p.in)g.arcs.push_back({in.parent,id,f,p.e.rng.y,move(in.draws),-1,in.paths});
    g.merges+=p.in.size()>1;
    g.record_nodes(id,f,p.e);
    contexts.push_back(to_string(id)+"\t"+to_string(f)+"\t"+to_string(p.paths)+"\t"+to_string(p.e.here)+"\t"+to_string(p.e.timer)+"\t"+(p.e.unsupported?"unsupported":"model"));
    states.push_back({move(p.e),id,p.paths});
   }
   peak=max(peak,states.size());g.max_frame=f;
  }
  for(auto& s:states)g.terminals.push_back(s.vertex);
  g.complete=true;
 }
 void save(const string& out,const vector<PosePath>& paths,const Map& m){
  g.checkpoints.insert(1);g.save(out);
  ofstream c(out+".contexts.tsv");c<<"vertex\tframe\tpaths\there\ttimer\tstatus\n";for(auto& l:contexts)c<<l<<'\n';
  ofstream ps(out+".poses.tsv");ps<<"path\tframe\tX\tH\tZpos\tyaw\tactive\tphase\ttod\n";
  for(size_t i=0;i<paths.size();i++)for(auto& a:paths[i].rows){auto q=raw_q12(a.p);ps<<i<<'\t'<<a.f<<'\t'<<q[0]<<'\t'<<q[1]<<'\t'<<q[2]<<'\t'<<a.yaw<<'\t'<<paths[i].active<<'\t'<<paths[i].phase<<'\t'<<paths[i].tod<<'\n';}
  ofstream groups(out+".groups.tsv");groups<<"group\tentries(species:weight)\n";
  for(auto& gr:m.groups){groups<<gr.id<<'\t';for(auto [sp,wt]:gr.entries)groups<<sp<<':'<<wt<<',';groups<<'\n';}
 }
};
int main(int argc,char** argv){try{
 string strong;
 if(argc==7&&string(argv[5])=="--strong-for"){
  strong=argv[6];argc=5;
  if(strong.empty()||strong.back()==',')throw runtime_error("empty species ID");
 }
 bool snapshot=false;
#ifdef DQ9_POSE_SNAPSHOT_AUDIT
 snapshot=argc==6;
#endif
 if(argc!=5&&argc!=12&&!snapshot)throw runtime_error("pose_region ROMDIR manifest.tsv OUT budget OR pose_region ROMDIR box OUT budget xlo xhi zlo zhi yawlo yawhi timer");
 string dir=argv[1],mode=argv[2],out=argv[3];size_t budget=stoull(argv[4]);
 if(!budget)throw runtime_error("zero state budget");
 int zone=20001;
 if(!snapshot && mode!="box"){
  ifstream manifest(mode);string first;
  if(!(manifest>>quoted(first)))throw runtime_error("missing path");
  auto rows=load_trace(first);
  if(rows.empty())throw runtime_error("empty first path");
  zone=rows.front().zone;
  if(zone!=20001 && zone!=20002)throw runtime_error("unsupported field");
 }
 map<int,Map> maps;
 maps[zone]=read_graph(dir+(zone==20001?"/F01P00.bin":"/F02P00.bin"));
 read_groups(read(dir+"/encfld.bin"),maps);
 auto behaviours=read_behaviour(read(dir+"/fld_mons_data.bin"));
 istringstream list(strong);string token;
 while(getline(list,token,',')){
  if(token.empty()||token.find_first_not_of("0123456789")!=string::npos)
   throw runtime_error("invalid species ID");
  behaviours.at(stoi(token)).strong_party=true;
 }
 Engine initial;initial.chase=true;initial.tod=1;initial.defer_species=true;
 initial.behaviour=make_shared<const map<int,Behaviour>>(move(behaviours));
 vector<PosePath> paths;
 bool local=mode=="box";
 if(local){
  if(argc!=12)throw runtime_error("box needs six bounds and timer");
  int xl=stoi(argv[5]),xh=stoi(argv[6]),zl=stoi(argv[7]),zh=stoi(argv[8]),al=stoi(argv[9]),ah=stoi(argv[10]),timer=stoi(argv[11]);
  if(xl>xh||zl>zh||al>ah||int64_t(xh)-xl>=64||int64_t(zh)-zl>=64||int64_t(ah)-al>=64||int64_t(xh-xl+1)*(zh-zl+1)*(ah-al+1)>64)throw runtime_error("UNRESOLVED_LIMIT: box exceeds exact finite budget");
  initial.zone=20001;initial.here=53;initial.timer=timer-33;
  for(int x=xl;x<=xh;x++)for(int z=zl;z<=zh;z++)for(int yaw=al;yaw<=ah;yaw++){
   Row a{};a.f=1;a.zone=20001;a.p=world_q12({x,819,z});a.yaw=yaw;
   if(player_node(maps.at(a.zone),a.p)!=53)throw runtime_error("local box is fixed holding-node fixture");
   paths.push_back({{a},1,1,1});
  }
 }else{
  if(argc!=5&&!snapshot)throw runtime_error("bad manifest arguments");
#ifdef DQ9_POSE_SNAPSHOT_AUDIT
  if(snapshot){initial=read_snapshot(argv[5],maps,20001,initial.behaviour);initial.defer_species=true;}
#endif
  ifstream in(mode);if(!in)throw runtime_error("manifest");string path;int active,phase,tod;
  while(in>>ws && !in.eof()){
   if(!(in>>quoted(path)>>active>>phase>>tod))throw runtime_error("malformed manifest");
   auto rows=load_trace(path);if(rows.empty()||active<1||phase<0||phase>1)throw runtime_error("invalid path");
   if(!paths.empty()&&rows.size()!=paths[0].rows.size())throw runtime_error("different epoch lengths");
   for(size_t i=0;i<rows.size();i++)if(rows[i].f!=int(i)+1||rows[i].zone!=zone||(!snapshot&&(rows[i].spawn_ms>=0||rows[i].move_ms>=0||rows[i].recorded_node>=0||!rows[i].party.empty())))throw runtime_error("single external field only");
   paths.push_back({move(rows),active,phase,tod});
  }
  if(in.bad())throw runtime_error("manifest read failed");
 }
 PoseGraph graph;graph.build(paths,maps,initial,budget,local);graph.save(out,paths,maps.at(zone));
 if(snapshot){ofstream audit(out+".diagnostic.txt");audit<<"Validation-only snapshot root and recorded exogenous path; not a production graph.\n";}
 cout<<"complete="<<graph.g.complete<<" paths="<<paths.size()<<" frames="<<graph.g.max_frame<<" vertices="<<graph.g.vertices.size()<<" edges="<<graph.g.arcs.size()<<" peak="<<graph.peak<<" compiled_updates="<<graph.g.expanded<<'\n';
 return graph.g.complete?0:3;
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}