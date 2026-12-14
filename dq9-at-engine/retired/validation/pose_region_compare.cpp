// Independent concrete verification AFTER constructing the seedless graph.
#define DQ9_FRONTIER_LIBRARY
#include "../src/frontier.cpp"
int main(int argc,char** argv)try{
 if(argc!=7)throw runtime_error("usage: pose_region_compare ROMDIR manifest seed lo hi output.bin");
 string dir=argv[1];ifstream in(argv[2]);if(!in)throw runtime_error("manifest");
 uint32_t seed=stoul(argv[3]);int lo=stoi(argv[4]),hi=stoi(argv[5]);
 if(lo<0||hi<lo)throw runtime_error("range");
 map<int,Map> maps;maps[20001]=read_graph(dir+"/F01P00.bin");read_groups(read(dir+"/encfld.bin"),maps);
 Engine initial;initial.chase=true;initial.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 ofstream out(argv[6],ios::binary);string path;int active,phase,tod;size_t checks=0;
 while(in>>quoted(path)>>active>>phase>>tod){
  auto rows=load_trace(path);initial.tod=tod;
  vector<Engine> es(hi-lo+1,initial);
  for(int z=lo;z<=hi;z++)es[z-lo].rng.s=jump(seed,z);
  for(size_t i=0;i<rows.size();i++)for(auto& e:es){
   advance(e,rows[i],rows[i?i-1:0],i==0,maps,0,active,phase);
   uint32_t y=e.rng.y;out.write(reinterpret_cast<const char*>(&y),sizeof y);++checks;
  }
 }
 cout<<"concrete trajectory/frame/AT checks: "<<checks<<'\n';
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}