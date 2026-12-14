#define DQ9_MICRO_SLIDE_LIBRARY
#include "../src/micro_slide.cpp"
#include <cassert>
int main(){
 // Synthetic known local model, not a claim of real-game correctness.
 Map m;m.nodes={{0,0,0,{0,0,0},{1}},{1,0,0,{0,0,8},{0}}};
 m.groups={{1,2,0,1,{{1,1},{2,1}}}};
 map<int,Map> maps{{20001,m}};vector<Row> rows;
 for(int f=1;f<=80;f++)rows.push_back({f,20001,0,0,{0,0,0},""});
 Engine initial;initial.chase=true;initial.behaviour=make_shared<const map<int,Behaviour>>(map<int,Behaviour>{{1,{0,0,0}},{2,{0,0,0}}});
 HistoryEvidence obs;
 Observation o{1,1,"world_xz",0,8,.1};
 obs.frames[70].push_back({"R_a",70,{o}});obs.frames[80].push_back({"R_a",80,{o}});
 auto run=[&](const HistoryEvidence& h){
  Index idx{{},{},1,0,0,100000,maps,rows,h,2,0,{},0};idx.build(initial);
  Slider slider(idx,0,127,194290,100000);auto got=slider.solve();
  set<pair<int,int>> a,b;
  for(auto& [ys,bits]:got)for(int z=0;z<128;z++)if(bits[z/64]&(uint64_t(1)<<(z%64)))a.emplace(z,ys.first);
  for(int z=0;z<128;z++){
   Engine e=initial;e.rng.s=jump(194290,z);PastHistory hist;Row last=rows[0];bool first=true;
   for(auto& r:rows){advance(e,r,last,first,maps,0,2,0);hist.observe(h,e,r,e.unsupported);last=r;first=false;}
   if(hist.backward().joint=="model_match")b.emplace(z,e.rng.y);
  }
  assert(a==b);return a.size();
 };
 auto n=run(obs);assert(n>0&&n<128);
 // Two distinct tracks must not use the same birth.
 obs.frames[80].push_back({"R_b",80,{o}});assert(run(obs)==0);
 // Each raw class has a representative yielding the same scaled/mod class.
 Guards g;for(auto need:{Need{3,1,false,"mod",{}},Need{3,1,true,"weighted",{7,7,8}}}){
  int s=g.shape(need);auto& c=g.classes[s];
  auto val=[&](int r){int k=Random::convert(r,need.arg,need.scaled);return k>=0&&k<(int)need.equivalent.size()?make_pair(1,need.equivalent[k]):make_pair(0,k);};
  for(int r=0;r<32768;r++)assert(val(r)==val(c.representative[c.raw_class[r]]));
 }
 cout<<"micro_slide local equivalence / distinct tracks / raw guards OK\n";
}