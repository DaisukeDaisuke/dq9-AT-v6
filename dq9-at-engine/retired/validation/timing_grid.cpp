// Diagnostic fractional sampling of a supplied pose path. Never uses a target AT.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"
int main(int argc,char** argv)try{
 if(argc<6)throw runtime_error("timing_grid ROMDIR manifest seed phases Z...");
 string dir=argv[1],name;
 ifstream input(argv[2]);
 map<int,Map> maps;
 maps[20001]=read_graph(dir+"/F01P00.bin");
 read_groups(read(dir+"/encfld.bin"),maps);
 auto b=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 int active,phase,tod,index=0;
 int n=stoi(argv[4]);
 if(!input||n<1||n>4096)throw runtime_error("parameters");
 while(input>>quoted(name)>>active>>phase>>tod){
  auto rows=load_trace(name);
  for(int tick=0;tick<=n;tick++){
   auto r=rows;
   for(size_t i=1;i<r.size();i++){
    auto a=raw_q12(rows[i-1].p),v=raw_q12(rows[i].p);
    for(int j=0;j<3;j++)v[j]+=lround((a[j]-v[j])*double(tick)/n);
    r[i].p=world_q12(v);
    if(tick*2>=n)r[i].yaw=rows[i-1].yaw;
   }
   auto geometry=path_geometry(r,maps,active,phase);
   for(int j=5;j<argc;j++){
    Engine e;e.chase=true;e.tod=tod;e.behaviour=b;e.rng.s=jump(stoul(argv[3]),stoi(argv[j]));
    cout<<index<<' '<<tick<<' '<<argv[j];
    for(size_t i=0;i<r.size();i++){
     int old=e.rng.y;
     advance(e,r[i],r[i?i-1:0],!i,maps,0,active,phase,geometry[i]?&*geometry[i]:nullptr);
     if(old!=e.rng.y)cout<<' '<<i+1<<':'<<e.rng.y;
    }
    cout<<'\n';
   }
  }
  index++;
 }
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
