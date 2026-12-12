// Validation-only CLI. Same approximate field/Need/Index rules as production,
// but the first frame is a post-update snapshot, not a map-entry event.
#define DQ9_MICRO_SLIDE_LIBRARY
#include "../src/micro_slide.cpp"
int main(int argc,char** argv){try{
 if(argc!=11)throw runtime_error("snapshot_model resources snapshot trace tracks seed lo hi output budget watchZ");
 string dir=argv[1];auto rows=load_trace(argv[3]);auto obs=HistoryEvidence::load(argv[4]);
 int lo=stoi(argv[6]),hi=stoi(argv[7]),watched=stoi(argv[10]);size_t budget=stoull(argv[9]);uint32_t seed=stoul(argv[5]);
 if(rows.empty()||lo<0||hi<lo||watched<lo||watched>hi)throw runtime_error("bad range");
 for(size_t i=1;i<rows.size();i++)if(rows[i].f!=rows[i-1].f+1||rows[i].zone!=rows[0].zone)throw runtime_error("bad epoch");
 map<int,Map> maps;for(auto [id,file]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[id]=read_graph(dir+"/"+file);
 read_groups(read(dir+"/encfld.bin"),maps);
 Engine initial;initial.chase=true;initial.snapshot_origin=true;
 initial.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 ifstream in(argv[2]);int n;
 if(!(in>>initial.zone>>initial.here>>initial.timer>>initial.tod>>n)||n<0||n>12||initial.zone!=rows[0].zone)throw runtime_error("bad snapshot");
 set<int> slots;auto& m=maps.at(initial.zone);
 for(int i=0;i<n;i++){
  Actor a{};int x,y,z,yaw;
  if(!(in>>a.slot>>a.node>>a.species>>a.group>>x>>y>>z>>yaw>>a.state>>a.previous>>a.mode>>a.clock>>a.detect>>a.flag17d>>a.flag17b>>a.flag17c>>a.target)
    ||a.slot<0||a.slot>=12||a.node<0||a.node>=int(m.nodes.size())||!slots.insert(a.slot).second)throw runtime_error("bad snapshot actor");
  a.p={x/4096.,y/4096.,z/4096.};a.facing={sin(yaw/4096.),0,cos(yaw/4096.)};
  a.initial_id=-1-a.slot;a.birth_node=a.node; // origin node, NOT known birth
  initial.actors.push_back(a);
 }
 string extra;if(in>>extra)throw runtime_error("snapshot extra data");
 ofstream out(string(argv[8])+".fits.tsv"),trace(string(argv[8])+".watch.tsv");
 out<<"Z\tY\tA\tmodel_fit\tunsupported\n";trace<<"frame\tY\ttimer\tactors\n";
 set<pair<int,int>> concrete,symbolic;
 for(int z=lo;z<=hi;z++){
  Engine e=initial;e.rng.s=jump(seed,z);PastHistory h;
  for(size_t i=0;i<rows.size();i++){
   auto& r=rows[i];advance(e,r,rows[i?i-1:0],i==0,maps,0,0,0);
   h.observe(obs,e,r,e.unsupported);
   if(z==watched){trace<<r.f<<'\t'<<e.rng.y<<'\t'<<e.timer<<'\t';for(auto& a:e.actors)trace<<a.slot<<':'<<a.species<<':'<<a.node<<':'<<a.p.x<<':'<<a.p.y<<':'<<a.p.z<<':'<<a.state<<',';trace<<'\n';}
  }
  auto v=h.backward();out<<z<<'\t'<<e.rng.y<<'\t'<<z+e.rng.y<<'\t'<<v.fit<<'\t'<<e.unsupported<<'\n';
  if(v.fit)concrete.emplace(z,e.rng.y);
 }
 Index idx{{},{},1,0,0,budget,maps,rows,obs,0,0,{},0};
 try{
  idx.build(initial);Slider slide(idx,lo,hi,seed,budget);auto result=slide.solve();
  for(auto& [ys,bits]:result)for(int z=lo;z<=hi;z++)if(bits[(z-lo)/64]&(uint64_t(1)<<((z-lo)%64)))symbolic.emplace(z,ys.first);
  cout<<"concrete_fits="<<concrete.size()<<" reverse_fits="<<symbolic.size()<<" states="<<idx.states<<" equal="<<(concrete==symbolic)<<'\n';
  return concrete==symbolic?0:2;
 }catch(const Limit& e){cerr<<"UNRESOLVED_LIMIT "<<e.what()<<" frame="<<idx.building_frame<<"\n";return 3;}
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}