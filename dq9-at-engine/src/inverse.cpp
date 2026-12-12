// Local inverse geometry and past-only symbolic birth graph. Uses the previous
// ROM parser / approximate geometry, never reads the evaluator's RAM logs.
#define main field_baseline_main
#include "field.cpp"
#undef main
#include <functional>
#include <chrono>
struct Obs{int species; V p;};
double xz(V a,V b){return hypot(a.x-b.x,a.z-b.z);}
vector<const Group*> groups(const Map&m,int node,int tod){vector<const Group*> a,b;for(auto&g:m.groups){if(g.tod==0&&tod==0)continue;if(g.tod==1&&tod!=0)continue;b.push_back(&g);if(!g.attr||(g.attr&m.nodes[node].attr))a.push_back(&g);}return a.empty()?b:a;}
int scale(int n,int r){return int(double(n)*(r-1)/32767.);}
int species(const Group&g,int r){int n=0;for(auto [s,w]:g.entries)n+=w;int v=scale(n,r);for(auto [s,w]:g.entries){if(v<w)return s;v-=w;}return -1;}
struct Birth{Actor actor;int y;};
struct Guard{int y,n,k;bool scaled;};
struct History{int timer=1140,y=0;vector<Birth> births;vector<Guard> guard;};
constexpr int calibrated_tod=1; // Same day/night input as the previous idle calibration (group 12).
int main(int argc,char**argv){try{
 if(argc<4)return 2;string dir=argv[1],mode=argv[2];map<int,Map> maps;maps[20001]=read_graph(dir+"/F01P00.bin");read_groups(read(dir+"/encfld.bin"),maps);auto&m=maps.at(20001);ifstream in(argv[3]);cout<<setprecision(10);
 if(mode=="geometry"){
  string label;double px,py,pz,ox,oz;int yaw;
  while(in>>label>>px>>py>>pz>>yaw>>ox>>oz){
   auto pred=[&](V p,V& out,int& first){int here=player_node(m,p);auto c=select_node(m,here,p,yaw,{});first=c.best;return first>=0&&spawn_pos(m,here,first,p,out);};
   V exact;int first;bool ok=pred({px,py,pz},exact,first);cout<<"truth\t"<<label<<'\t'<<first<<'\t'<<ok<<'\t'<<exact.x<<'\t'<<exact.z<<'\t'<<xz(exact,{ox,0,oz})<<'\n';
   for(double eps:{.02,.10,.50}){int total=0,match=0,second=0;double xmin=1e9,xmax=-1e9,zmin=1e9,zmax=-1e9;set<int> nodes;
    for(int ix=0;ix<=200;ix++)for(int iz=0;iz<=150;iz++){V p{-63+ix*.01,py,-5.5+iz*.01},out;int n;total++;if(!pred(p,out,n)||xz(out,{ox,0,oz})>eps)continue;match++;nodes.insert(n);xmin=min(xmin,p.x);xmax=max(xmax,p.x);zmin=min(zmin,p.z);zmax=max(zmax,p.z);int here=player_node(m,p);auto c=select_node(m,here,p,yaw,{{n,0,0,0,out}});V q;if(c.best>=0&&spawn_pos(m,here,c.best,p,q))second++;
    }cout<<"grid\t"<<label<<'\t'<<eps<<'\t'<<total<<'\t'<<match<<'\t'<<xmin<<'\t'<<xmax<<'\t'<<zmin<<'\t'<<zmax<<'\t'<<second<<'\t';for(int n:nodes)cout<<n<<',';cout<<'\n';
   }
  }
 }else if(mode=="birth"||mode=="rest"||mode=="positive"||mode=="restpositive"){
  bool rest=mode=="rest"||mode=="restpositive"; // Conditioned normal first walk to the birth node, before random move.
  bool positive=mode=="positive"||mode=="restpositive";
  if(argc!=5)return 2;auto rows=load_trace(argv[4]);vector<Obs> obs;Obs o;while(in>>o.species>>o.p.x>>o.p.y>>o.p.z)obs.push_back(o);vector<History> h(1);int end=78300;
  for(size_t i=1;i<rows.size()&&rows[i].f<=end;i++){auto&a=rows[i-1];if(rows[i].f%2)continue;vector<History> next;
   for(auto state:h){state.timer+=33;vector<Actor> actors;for(auto&b:state.births)actors.push_back(b.actor);int crowd=0;for(auto&x:actors)if(box(x.p,a.p,15,1.5,.5,15))crowd++;
    if(state.timer<1000||crowd>=3||actors.size()>=12){next.push_back(state);continue;}
    int here=player_node(m,a.p);auto c=select_node(m,here,a.p,a.yaw,actors);vector<int> opts=c.best>=0?vector<int>{c.best}:c.candidates;if(opts.empty()){next.push_back(state);continue;}
    for(int k=0;k<(int)opts.size();k++){auto s=state;int to=opts[k];if(c.best<0)s.guard.push_back({++s.y,(int)opts.size(),k,false});V p;bool ok=spawn_pos(m,here,to,a.p,p);if(ok)for(auto&x:actors)if(box(x.p,p,3,5,5,3))ok=false;
     if(!ok||(m.nodes[to].flags&2)){next.push_back(s);continue;}auto gs=groups(m,to,calibrated_tod);if(gs.empty()){next.push_back(s);continue;}if(gs.size()!=1)throw runtime_error("nontrivial group branching outside local scope");auto g=gs[0];s.guard.push_back({++s.y,1,0,true});if(s.timer<g->delay*1000){next.push_back(s);continue;}p.y=a.p.y;s.births.push_back({{to,-1,g->id,rows[i].f,p},++s.y});s.timer=0;next.push_back(s);
    }
   }h.swap(next);if(h.size()>100000)throw runtime_error("history limit");
  }
  cout<<"histories\t"<<h.size()<<'\n';for(auto&s:h){cout<<"history\t"<<s.y;for(auto&b:s.births)cout<<'\t'<<b.actor.node<<':'<<b.actor.born<<':'<<b.y;cout<<'\n';}
  vector<int> R(5000);uint32_t rng=194290;for(int i=1;i<(int)R.size();i++){rng=rng*0x41c64e6du+0x3039u;R[i]=(rng>>16)&32767;}
  auto group=[&](int id)->const Group&{return *find_if(m.groups.begin(),m.groups.end(),[&](auto&g){return g.id==id;});};
  auto spatial=[&](const Actor&a,const Obs&o){return rest?xz(m.nodes.at(a.node).p,o.p)<=1.1:xz(a.p,o.p)<=.02;};
  for(int mode=0;mode<3;mode++){
   set<int> survivors;int paths=0;vector<pair<const History*,vector<int>>> path;
   // Past terminal observation -> association -> exact earlier draw predicates.
   for(auto&s:h){if((!positive&&s.births.size()!=obs.size())||s.births.size()<obs.size())continue;vector<int> used(s.births.size()),assignment;function<void(int)> rec=[&](int i){if(i==(int)obs.size()){path.push_back({&s,assignment});return;}for(int j=0;j<(int)s.births.size();j++)if(!used[j]&&(mode==0||spatial(s.births[j].actor,obs[i]))){used[j]=1;assignment.push_back(j);rec(i+1);assignment.pop_back();used[j]=0;}};rec(0);}
   for(auto&[s,assignment]:path){paths++;for(int z=0;z<=2000;z++){bool ok=true;for(auto&g:s->guard){int r=R.at(z+g.y);if((g.scaled?scale(g.n,r):r%g.n)!=g.k){ok=false;break;}}if(!ok)continue;if(mode!=1)for(int j=0;j<(int)assignment.size();j++){auto&b=s->births[assignment[j]];if(species(group(b.actor.group),R.at(z+b.y))!=obs[j].species){ok=false;break;}}if(ok)survivors.insert(z);}}
   // Concrete execution of the existing independent per-AT model, same local
   // stationary calibration. Compare the entire candidate set, not just counts.
   set<int> forward,unsupported;for(int z=0;z<=2000;z++){Engine e;e.zone=20001;e.timer=1140;e.tod=calibrated_tod;e.rng.s=jump(194290,z);for(size_t i=1;i<rows.size()&&rows[i].f<=end;i++)if(rows[i].f%2==0){e.here=player_node(m,rows[i-1].p);e.spawn(m,rows[i-1],rows[i].f,33);}if(e.unsupported){unsupported.insert(z);continue;}if((!positive&&e.actors.size()!=obs.size())||e.actors.size()<obs.size())continue;vector<int> used(e.actors.size());function<bool(int)> rec=[&](int i){if(i==(int)obs.size())return true;for(int j=0;j<(int)e.actors.size();j++)if(!used[j]&&(mode==0||spatial(e.actors[j],obs[i]))&&(mode==1||e.actors[j].species==obs[i].species)){used[j]=1;if(rec(i+1))return true;used[j]=0;}return false;};if(rec(0))forward.insert(z);}
   // r=32767 can lead to a sentinel/nonexistent index; mark as unresolved.
   for(int z:unsupported)survivors.erase(z);
   cout<<"result\t"<<mode<<'\t'<<paths<<'\t'<<survivors.size()<<'\t'<<forward.size()<<'\t'<<(survivors==forward)<<'\t'<<unsupported.size()<<'\t';for(int z:survivors)cout<<z<<',';cout<<'\n';
  }
 }else if(mode=="move"){
  // Two observed points on a normal unobstructed moving leg, plus an earlier
  // observed near-node resting point. No internal node/group as input.
  string label;int sp;V p,q,r;while(in>>label>>sp>>p.x>>p.z>>q.x>>q.z>>r.x>>r.z){p.y=q.y=r.y=0;V u=r-q;double len=norm(u);if(len==0)continue;u=u*(1/len);int edges=0,withMulti=0;vector<char> allowed(32768);cout<<"move\t"<<label;
   for(int src=0;src<(int)m.nodes.size();src++){V a=m.nodes[src].p;a.y=0;if(xz(a,p)>1.1)continue;for(auto&g:m.groups){if(none_of(g.entries.begin(),g.entries.end(),[&](auto e){return e.first==sp&&e.second>0;}))continue;vector<int> adj;for(int n:m.nodes[src].adj)if(!m.nodes[n].attr||(m.nodes[n].attr&g.attr))adj.push_back(n);for(int dst:adj){V b=m.nodes[dst].p;b.y=0;V d=b-q;double along=dot(d,u);if(along<-.1||norm(d-u*along)>.6)continue;edges++;if(adj.size()>1)withMulti++;cout<<'\t'<<src<<':'<<dst<<':'<<g.id<<':'<<adj.size(); // unknown occupancy: enumerate subsets containing dst
     for(unsigned mask=1;mask<(1u<<adj.size());mask++){int n=0,k=-1;for(int i=0;i<(int)adj.size();i++)if(mask>>i&1){if(adj[i]==dst)k=n;n++;}if(k<0)continue;for(int v=k;v<32768;v+=n)allowed[v]=1;}
    }}}
   cout<<"\tcount="<<edges<<"\tmulti="<<withMulti<<"\traw="<<count(allowed.begin(),allowed.end(),1)<<'\n';
  }
 }else return 2;
}catch(exception&e){cerr<<e.what()<<'\n';return 1;}}