// Concrete forward reference, deliberately independent of the reverse search.
// Each query line: query, track, frame, species, min_dx, max_dx.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"
#include <functional>
struct Hit {int query,track,frame,species; double lo,hi;};
int main(int argc,char** argv) try {
 if(argc!=7) throw runtime_error("track_reference ROMDIR manifest seed hi hits.tsv output");
 string dir=argv[1],file;
 ifstream manifest(argv[2]),hits(argv[5]);
 ofstream output(argv[6]);
 int hi=stoi(argv[4]),active,phase,tod;
 auto seed=stoul(argv[3]);
 if(!manifest||!hits||!output||hi<0)throw runtime_error("input");
 vector<vector<Hit>> by_frame;
 map<int,map<int,set<int>>> frames;
 Hit h;
 while(hits>>h.query>>h.track>>h.frame>>h.species>>h.lo>>h.hi){
  if(h.frame<1||h.track<0||h.track>=6||h.lo>h.hi)throw runtime_error("hit");
  if(int(by_frame.size())<=h.frame)by_frame.resize(h.frame+1);
  by_frame[h.frame].push_back(h);
  frames[h.query][h.track].insert(h.frame);
 }
 if(!hits.eof()||frames.empty())throw runtime_error("empty or malformed hits");
 map<int,Map> maps;
 maps[20001]=read_graph(dir+"/F01P00.bin");
 read_groups(read(dir+"/encfld.bin"),maps);
 auto behaviours=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 while(manifest>>quoted(file)>>active>>phase>>tod){
  auto path=load_trace(file);
  if(path.size()+1<by_frame.size())throw runtime_error("short path");
  auto geometry=path_geometry(path,maps,active,phase);
  for(int z=0;z<=hi;++z){
   Engine e;e.chase=true;e.tod=tod;e.behaviour=behaviours;e.rng.s=jump(seed,z);
   map<pair<int,int>,set<int>> eligible;
   for(size_t i=0;i<path.size();++i){
    const auto& a=path[i];
    advance(e,a,path[i?i-1:0],!i,maps,0,active,phase,geometry[i]?&*geometry[i]:nullptr);
    if(i+1>=by_frame.size())continue;
    for(auto q:by_frame[i+1]){
     auto& ids=eligible[{q.query,q.track}];
     bool first=q.frame==*frames.at(q.query).at(q.track).begin();
     set<int> keep;
     for(const auto& x:e.actors){
      double dx=x.p.x-a.p.x;
      if(x.species==q.species && dx>=q.lo && dx<=q.hi && (first||ids.count(x.identity())))
       keep.insert(x.identity());
     }
     ids.swap(keep);
    }
   }
   output<<e.rng.y;
   for(auto& [query,times]:frames){
    map<int,int> chosen;
    int best=0;
    function<void(int)> visit=[&](int t){
     best=max(best,int(chosen.size()));
     if(t==int(times.size()))return;
     visit(t+1);
     for(int id:eligible[{query,t}]){
      bool conflict=false;
      for(auto [other,birth]:chosen)if(birth==id)
       for(int f:times.at(t))if(times.at(other).count(f))conflict=true;
      if(!conflict){chosen[t]=id;visit(t+1);chosen.erase(t);}
     }
    };
    visit(0);
    output<<' '<<best;
   }
   output<<'\n';
  }
 }
 return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
