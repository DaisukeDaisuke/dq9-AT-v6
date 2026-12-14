// Validation only: no guest position correction is fed back.
#define DQ9_FRONTIER_LIBRARY
#include "../src/frontier.cpp"
#include "../src/snapshot.hpp"
int main(int argc,char** argv)try{
 if(argc!=5)throw runtime_error("snapshot_motion_trace ROMDIR SNAP SEED Z");
 string dir=argv[1],snap=argv[2];
 map<int,Map> maps;maps[20001]=read_graph(dir+"/F01P00.bin");read_groups(read(dir+"/encfld.bin"),maps);
 auto rows=load_trace(snap+"/trace.tsv");
 auto e=read_snapshot(snap+"/snapshot.tsv",maps,20001,make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin"))));
 e.rng.s=jump(stoul(argv[3]),stoi(argv[4]));
 cout<<"frame\tY\ttimer\tslot\tspecies\tnode\ttarget\tstate\tclock\tX\tH\tZpos\tyaw\tgoal\n";
 for(size_t i=0;i<rows.size();++i){
  auto& a=rows[i];advance(e,a,rows[i?i-1:0],i==0,maps,0,0,0);
  for(auto& b:e.actors){
   auto q=raw_q12(b.p);cout<<a.f<<'\t'<<e.rng.y<<'\t'<<e.timer<<'\t'<<b.slot<<'\t'<<b.species<<'\t'<<b.node<<'\t'<<b.target<<'\t'<<b.state<<'\t'<<b.clock<<'\t'<<q[0]<<'\t'<<q[1]<<'\t'<<q[2]<<'\t'<<b.yaw_raw<<'\t'<<b.walk_goal<<'\n';
  }
 }
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}