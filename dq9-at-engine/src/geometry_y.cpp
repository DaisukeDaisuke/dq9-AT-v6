// ROM + image-derived protagonist path only. No guest truth input.
// Audit geometry reuse and Y; never treat equal occupancy as equal state.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"

int main(int argc,char** argv){try{
 if(argc!=11){cerr<<"usage: geometry_y resources image-path.tsv output.tsv seed lo hi init active phase tod\n";return 2;}
 string dir=argv[1];auto rows=load_trace(argv[2]);
 uint32_t seed=stoul(argv[4]);int lo=stoi(argv[5]),hi=stoi(argv[6]),init=stoi(argv[7]),active=stoi(argv[8]),phase=stoi(argv[9]),tod=stoi(argv[10]);
 if(rows.empty()||lo<0||hi<lo||phase<0||phase>1||init!=0)throw runtime_error("invalid entry hypothesis");
 map<int,Map> maps;for(auto [z,s]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[z]=read_graph(dir+"/"+s);read_groups(read(dir+"/encfld.bin"),maps);
 Engine root;root.chase=true;root.tod=tod;root.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 vector<Engine> engines(hi-lo+1,root),baseline=engines;
 for(int z=lo;z<=hi;++z)engines[z-lo].rng.s=baseline[z-lo].rng.s=jump(seed,z);
 ofstream out(argv[3]),final(string(argv[3])+".final.tsv");
 out<<"frame\toccupancy_patterns\tmodal_count\tY_values\tminY\tmaxY\tcommon_delta\tunsupported\tgeometry_candidates\n";
 final<<"Z\tY\tA\tunsupported\n";
 Row last=rows.front();bool first=true;vector<int> prior(engines.size());
 const auto geometry=path_geometry(rows,maps,active,phase);
 for(size_t j=0;j<rows.size();++j){
  const auto& a=rows[j];
  if(a.spawn_ms>=0||a.move_ms>=0||a.recorded_node>=0||!a.party.empty())throw runtime_error("guest schedule is not an image path");
  if(!first&&a.zone!=last.zone)throw runtime_error("separate field lifetime hypotheses before audit");
  const SpawnGeometry* gp=geometry[j]?&*geometry[j]:nullptr;
  map<string,int> nodes;set<int> ys,deltas;int unsupported=0,modal=0;
  for(size_t i=0;i<engines.size();++i){
   auto& b=engines[i];auto& c=baseline[i];
   advance(b,a,last,first,maps,init,active,phase,gp);
   advance(c,a,last,first,maps,init,active,phase);
   if(key(b)!=key(c)||b.rng.s!=c.rng.s)throw runtime_error("geometry factoring changed history at frame "+to_string(a.f));
   modal=max(modal,++nodes[occ(b)]);ys.insert(b.rng.y);
   deltas.insert(b.rng.y-prior[i]);prior[i]=b.rng.y;unsupported+=b.unsupported;
  }
  out<<a.f<<'\t'<<nodes.size()<<'\t'<<modal<<'\t'<<ys.size()<<'\t'<<*ys.begin()<<'\t'<<*ys.rbegin()<<'\t';
  if(deltas.size()==1)out<<*deltas.begin();else out<<"split";
  out<<'\t'<<unsupported<<'\t'<<(gp?gp->candidates.size():0)<<'\n';
  first=false;last=a;
 }
 for(int z=lo;z<=hi;++z){const auto& b=engines[z-lo];final<<z<<'\t'<<b.rng.y<<'\t'<<z+b.rng.y<<'\t'<<b.unsupported<<'\n';}
 cout<<"model-only geometry equivalence: "<<rows.size()<<" frames x "<<engines.size()<<" candidates; no certified game coverage\n";
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}
