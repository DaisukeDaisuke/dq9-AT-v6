// Exhaustively replay a finite manifest. Binary order: path, frame, Z.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"

int main(int argc,char** argv) try {
 if(argc!=6&&argc!=7)throw runtime_error("all_y ROMDIR manifest seed hi output [strong_species_csv]");
 string dir=argv[1],name;
 ifstream manifest(argv[2]);ofstream out(argv[5],ios::binary);
 uint32_t seed=stoul(argv[3]);int hi=stoi(argv[4]);
 if(!manifest||!out||hi<0)throw runtime_error("bad input");
 map<int,Map> maps;
 maps[20001]=read_graph(dir+"/F01P00.bin");
 maps[20002]=read_graph(dir+"/F02P00.bin");
 read_groups(read(dir+"/encfld.bin"),maps);
 auto b=read_behaviour(read(dir+"/fld_mons_data.bin"));
 if(argc==7){
  istringstream ids(argv[6]);string id;
  while(getline(ids,id,','))b.at(stoi(id)).strong_party=true;
 }
 auto behaviour=make_shared<const map<int,Behaviour>>(move(b));
 int active,phase,tod,n=0;
 while(manifest>>quoted(name)>>active>>phase>>tod){
  auto rows=load_trace(name);
  if(rows.empty())throw runtime_error("empty path");
  vector<uint32_t> y(rows.size()*(hi+1));
  auto geometry=path_geometry(rows,maps,active,phase);
  for(int z=0;z<=hi;++z){
   Engine e;e.chase=true;e.tod=tod;e.behaviour=behaviour;e.rng.s=jump(seed,z);
   for(size_t i=0;i<rows.size();++i){
    advance(e,rows[i],rows[i?i-1:0],!i,maps,0,active,phase,geometry[i]?&*geometry[i]:nullptr);
    y[i*(hi+1)+z]=e.rng.y;
   }
  }
  out.write(reinterpret_cast<const char*>(y.data()),y.size()*sizeof(uint32_t));
  if(!out)throw runtime_error("output");
  ++n;
 }
 if(!n)throw runtime_error("empty manifest");
 return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
