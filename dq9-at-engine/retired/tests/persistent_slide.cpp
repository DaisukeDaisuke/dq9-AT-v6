#define DQ9_PERSISTENT_LIBRARY
#include "../src/persistent_slide.cpp"
#include <cassert>
int main(int argc,char** argv){
 assert(argc==2);
 Map m;m.nodes={{0,0,0,{0,0,0},{1}},{1,0,0,{0,0,8},{0}}};
 m.groups={{1,2,0,1,{{1,1},{2,1}}}};
 map<int,Map> maps{{20001,m}};vector<Row> rows;
 for(int f=1;f<=80;f++)rows.push_back({f,20001,0,0,{0,0,0},""});
 Engine initial{};initial.chase=true;initial.behaviour=make_shared<const map<int,Behaviour>>(map<int,Behaviour>{{1,{0,0,0}},{2,{0,0,0}}});
 HistoryEvidence empty;
 Index idx{{},{},1,0,0,100000,maps,rows,empty,2,0,{},0};idx.retain_graph=true;idx.build(initial);
 string prefix=argv[1];ofstream graph(prefix+".tsv");archive_graph(graph,idx,true,"complete");
 // A partial archive must preserve the unresolved frontier even if all its
 // completed states are inconsistent with an observation.
 Index short_idx{{},{},1,0,0,3,maps,rows,empty,2,0,{},0};short_idx.retain_graph=true;
 bool limited=false;try{short_idx.build(initial);}catch(const Limit&){limited=true;}
 assert(limited);ofstream partial(prefix+".partial.tsv");archive_graph(partial,short_idx,false,"test limit");
 for(int variant=0;variant<5;variant++){
  HistoryEvidence obs;
  Observation a{1,1,"world_xz",0,8,.1},b{2,1,"world_xz",0,8,.1};
  if(variant>=1)obs.frames[70].push_back({"R_a",70,{a}});
  if(variant==2)obs.frames[80].push_back({"R_a",80,{a}});
  if(variant==3)obs.frames[80].push_back({"R_b",80,{a}});
  if(variant==4)obs.frames[80].push_back({"R_a",80,{b}});
  ofstream expected(prefix+"."+to_string(variant)+".expected");
  for(int z=0;z<5001;z++){
   Engine e=initial;e.rng.s=jump(194290,z);PastHistory hist;
   for(size_t i=0;i<rows.size();i++){advance(e,rows[i],rows[i?i-1:0],i==0,maps,0,2,0);hist.observe(obs,e,rows[i],e.unsupported);}
   if(hist.backward().fit)expected<<z<<'\t'<<e.rng.y<<'\n';
  }
 }
}