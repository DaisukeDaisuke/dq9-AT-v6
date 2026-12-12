// Local kernel and reverse sequence feasibility, not a complete field emulator.
#define main field_baseline_main
#include "field.cpp"
#undef main
#include <chrono>
int main(int argc,char**argv){
 if(argc!=3)return 2;
 map<int,Map> maps;maps[20001]=read_graph(string(argv[1])+"/F01P00.bin");read_groups(read(string(argv[1])+"/encfld.bin"),maps);auto&m=maps.at(20001);
 ifstream in(argv[2]);string mode;in>>mode;
 if(mode=="geometry"){
  string label;int yaw;double x,y,z;
  cout<<setprecision(12);
  while(in>>label>>x>>y>>z>>yaw){V p{x,y,z};int here=player_node(m,p);vector<Actor> actors;auto c=select_node(m,here,p,yaw,actors);V pos{};bool ok=c.best>=0&&spawn_pos(m,here,c.best,p,pos);cout<<label<<'\t'<<here<<'\t'<<c.best<<'\t'<<ok<<'\t'<<pos.x<<'\t'<<pos.y<<'\t'<<pos.z;
   if(ok){actors.push_back({c.best,0,0,0,pos});auto d=select_node(m,here,p,yaw,actors);V q{};bool v=d.best>=0&&spawn_pos(m,here,d.best,p,q);cout<<'\t'<<d.best<<'\t'<<v<<'\t'<<q.x<<'\t'<<q.y<<'\t'<<q.z<<'\t'<<(v&&box(pos,q,3,5,5,3));}cout<<'\n';
  }
 }else if(mode=="move"){
  string label;int index,actor,group,flag,n;uint32_t seed;
  while(in>>label>>seed>>index>>actor>>group>>flag>>n){set<int> occ;for(int i=0,k;i<n;i++){in>>k;occ.insert(k);}auto g=find_if(m.groups.begin(),m.groups.end(),[&](auto&x){return x.id==group;});if(g==m.groups.end())throw runtime_error("group");vector<int> options;
   if(flag&64)for(int k:m.nodes.at(actor).adj)if((m.nodes[k].attr==0||(m.nodes[k].attr&g->attr))&&!occ.count(k))options.push_back(k);
   int raw=(jump(seed,index+1)>>16)&32767;int target=options.empty()?actor:options[raw%options.size()];cout<<label<<'\t'<<target<<'\t'<<options.size()<<'\t'<<raw<<'\n';
  }
 }else if(mode=="reverse"){
  // One-dimensional ordered sequence: event i matches a raw draw at a_i.
  // Range gaps are calibration hypotheses, not inferred from dynamic RAM here.
  int zmax,group,n;uint32_t seed;in>>seed>>zmax>>group>>n;vector<int> species(n),lo(n),hi(n);int maxa=zmax;
  for(int i=0;i<n;i++){in>>species[i]>>lo[i]>>hi[i];maxa+=hi[i];}
  auto g=find_if(m.groups.begin(),m.groups.end(),[&](auto&x){return x.id==group;});if(g==m.groups.end())return 3;
  int weight=0;for(auto [s,w]:g->entries)weight+=w;
  vector<int> drawn(maxa+1);uint32_t x=seed;for(int a=1;a<=maxa;a++){x=x*0x41c64e6du+0x3039u;int r=(x>>16)&32767,p=int(double(weight)*(r-1)/32767.);drawn[a]=-1;for(auto [s,w]:g->entries){if(p<w){drawn[a]=s;break;}p-=w;}}
  vector<vector<char>> back(n,vector<char>(maxa+1)),forward=back;vector<int> prefix(maxa+2);auto makeprefix=[&](const vector<char>& b){prefix[0]=0;for(int a=0;a<=maxa;a++)prefix[a+1]=prefix[a]+b[a];};auto any=[&](int l,int h){l=max(l,0);h=min(h,maxa);return l<=h&&prefix[h+1]>prefix[l];};
  long long work=0;for(int i=n-1;i>=0;i--){if(i+1<n)makeprefix(back[i+1]);for(int a=1;a<=maxa;a++){work++;back[i][a]=drawn[a]==species[i]&&(i==n-1||any(a+lo[i+1],a+hi[i+1]));}}
  makeprefix(back[0]);vector<int> starts;for(int z=0;z<=zmax;z++)if(any(z+lo[0],z+hi[0]))starts.push_back(z);
  // Independent per-start forward DP used as a cross-check; count reachable current draws.
  vector<int> verified,ends;vector<char> allend(maxa+1);long long fwork=0;
  for(int z=0;z<=zmax;z++){vector<char> cur(maxa+1);cur[z]=1;int l=z,h=z;
   for(int i=0;i<n;i++){vector<char> next(maxa+1);int nl=l+lo[i],nh=h+hi[i];for(int a=nl;a<=nh;a++){fwork++;if(drawn[a]!=species[i])continue;for(int b=max(l,a-hi[i]);b<=min(h,a-lo[i]);b++)if(cur[b]){next[a]=1;break;}}cur.swap(next);l=nl;h=nh;}
   bool ok=false;for(int a=l;a<=h;a++)if(cur[a]){ok=true;allend[a]=1;}if(ok)verified.push_back(z);
  }
  if(starts!=verified)throw runtime_error("reverse vs forward mismatch");
  cout<<"start_count\t"<<starts.size()<<"\nend_draw_count\t"<<count(allend.begin(),allend.end(),1)<<"\nreverse_cells\t"<<work<<"\nforward_cells\t"<<fwork<<"\nstarts\t";for(int z:starts)cout<<z<<',';cout<<'\n';
 }else return 2;
}