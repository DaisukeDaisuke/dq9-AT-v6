// Seed-independent, observation-independent archive of the shared transition
// model. A bounded prefix is not a negative result. See persistent_view.py.
#define DQ9_MICRO_SLIDE_LIBRARY
#include "micro_slide.cpp"
#include "snapshot.hpp"

void archive_graph(ostream& out,const Index& idx,bool complete,const string& reason){
 out<<setprecision(17);
 out<<"META\t1\t"<<complete<<'\t'<<idx.rows.size()<<'\t'<<idx.layers.size()-1<<'\t'<<idx.active<<'\t'<<idx.phase<<'\t'<<reason<<'\n';
 for(size_t s=0;s<idx.g.classes.size();s++){
  out<<"CLASS\t"<<s<<'\t';for(int c:idx.g.classes[s].raw_class)out<<c<<',';out<<'\n';
 }
 for(auto& [shape,id]:idx.g.shapes){
  out<<"SHAPE\t"<<id<<'\t'<<shape.arg<<'\t'<<shape.scaled<<'\t';
  for(int x:shape.equiv)out<<x<<',';out<<'\n';
 }
 for(size_t g=0;g<idx.g.guards.size();g++){
  auto [y,s,c]=idx.g.guards[g];out<<"GUARD\t"<<g<<'\t'<<y<<'\t'<<s<<'\t'<<c<<'\n';
 }
 for(size_t i=0;i<idx.layers.size();i++){
  int frame=i?idx.rows[i-1].f:0;
  if(i){auto& r=idx.rows[i-1];auto p=r.p;out<<"ROW\t"<<i<<'\t'<<frame<<'\t'<<p.x<<'\t'<<p.y<<'\t'<<p.z<<'\n';
   out<<"SCHEDULE\t"<<i<<'\t'<<r.zone<<'\t'<<r.yaw<<'\t'<<r.spawn_ms<<'\t'<<r.move_ms<<'\t'<<r.recorded_node<<'\n';}
  for(size_t j=0;j<idx.layers[i].size();j++){
   auto& n=idx.layers[i][j];auto& e=n.e;
   out<<"NODE\t"<<i<<'\t'<<j<<'\t'<<e.rng.y<<'\t'<<e.unsupported<<'\t'<<e.zone<<'\t'<<e.here<<'\t'<<e.timer<<'\t'<<e.tod<<'\t'<<e.snapshot_origin<<'\n';
   for(auto& a:e.actors)
    out<<"ACTOR\t"<<i<<'\t'<<j<<'\t'<<a.identity()<<'\t'<<a.species<<'\t'<<a.p.x<<'\t'<<a.p.y<<'\t'<<a.p.z<<'\t'<<a.origin_node()<<'\t'<<a.node<<'\t'<<a.slot<<'\t'<<a.target<<'\t'<<a.group<<'\t'<<a.born<<'\t'<<a.state<<'\t'<<a.previous<<'\t'<<a.clock<<'\t'<<a.detect<<'\t'<<a.facing.x<<'\t'<<a.facing.y<<'\t'<<a.facing.z<<'\t'<<a.mode<<'\t'<<a.flag17d<<'\t'<<a.flag17b<<'\t'<<a.flag17c<<'\n';
   for(size_t k=0;k<n.incoming.size();k++){
    auto& ed=n.incoming[k];
    out<<"EDGE\t"<<i<<'\t'<<j<<'\t'<<k<<'\t'<<ed.parent<<'\t'<<e.rng.y-idx.layers[i-1][ed.parent].e.rng.y<<'\t';
    for(int g:ed.guards)out<<g<<',';out<<'\n';
    for(auto& d:ed.draws)out<<"DRAW\t"<<i<<'\t'<<j<<'\t'<<k<<'\t'<<d.y<<'\t'<<d.shape<<'\t'<<d.cls<<'\t'<<d.site<<'\n';
   }
  }
 }
 if(!out)throw runtime_error("archive write failure");
}
#ifndef DQ9_PERSISTENT_LIBRARY
int main(int argc,char** argv){try{
 if(argc!=8&&argc!=10)throw runtime_error("persistent_slide resources trace.tsv active phase tod archive.tsv state_budget [--validation-snapshot file]");
 bool snapshot=argc==10&&string(argv[8])=="--validation-snapshot";
 if(argc==10&&!snapshot)throw runtime_error("unknown option");
 string dir=argv[1];auto rows=load_trace(argv[2]);int active=stoi(argv[3]),phase=stoi(argv[4]),tod=stoi(argv[5]);size_t budget=stoull(argv[7]);
 if(rows.empty()||active<(snapshot?0:1)||phase<0||phase>1||tod<0||tod>1||!budget)throw runtime_error("invalid epoch");
 map<int,Map> maps;for(auto [id,file]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[id]=read_graph(dir+"/"+file);
 read_groups(read(dir+"/encfld.bin"),maps);
 for(size_t i=0;i<rows.size();i++)if(rows[i].f!=int(i)+1||rows[i].zone!=rows[0].zone||!maps.count(rows[i].zone))throw runtime_error("requires contiguous single-map virtual entry path");
 auto behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 Engine e{};e.chase=true;e.tod=tod;e.behaviour=behaviour;
 if(snapshot){e=read_snapshot(argv[9],maps,rows[0].zone,behaviour);if(e.tod!=tod)throw runtime_error("snapshot tod mismatch");}
 HistoryEvidence empty;
 Index idx{{},{},1,0,0,budget,maps,rows,empty,active,phase,{},0};idx.retain_graph=true;
 bool complete=true;string reason="complete";
 try{idx.build(e);}catch(const Limit& ex){complete=false;reason=ex.what();}
 ofstream out(argv[6]);if(!out)throw runtime_error("archive output");archive_graph(out,idx,complete,reason);
 cerr<<"layers="<<idx.layers.size()-1<<" states="<<idx.states<<" edges="<<idx.edges<<" "<<reason<<"\n";
 return complete?0:3;
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}
#endif