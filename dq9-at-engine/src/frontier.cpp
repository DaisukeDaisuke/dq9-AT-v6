// Candidate-partitioning experiment over the previous calibrated field model.
// It deliberately does not read reference actor positions or AT traces.
#define main field_original_main
#include "field.cpp"
#undef main
#include <chrono>
#include <unordered_map>
#include <numeric>
#include <climits>
#include <optional>
using Clock=chrono::steady_clock;
struct Batch {Engine e;vector<int> z;};
struct Stats {uint64_t steps=0,requests=0,splits=0,merges=0,children=0,shared=0;int first_frame=-1,first_y=-1,first_children=0;string first_site;};
template<class T>void put(string& k,T x){k.append(reinterpret_cast<const char*>(&x),sizeof x);}
void putv(string& k,V p){put(k,p.x);put(k,p.y);put(k,p.z);}
string key(const Engine& e,bool with_y=true){string k;put(k,e.here);put(k,e.timer);put(k,e.zone);put(k,e.tod);put(k,e.unsupported);put(k,e.snapshot_origin);if(with_y)put(k,e.rng.y);put(k,e.actors.size());for(auto& a:e.actors){put(k,a.node);put(k,a.species);put(k,a.group);put(k,a.born);putv(k,a.p);putv(k,a.facing);put(k,a.state);put(k,a.clock);put(k,a.detect);put(k,a.birth_node);put(k,a.slot);put(k,a.initial_id);put(k,a.previous);put(k,a.mode);put(k,a.flag17d);put(k,a.flag17b);put(k,a.flag17c);put(k,a.target);put(k,a.yaw_raw);put(k,a.walk_goal);}return k;}
string occ(const Engine& e){vector<int> v;for(auto& a:e.actors)v.push_back(a.node);sort(v.begin(),v.end());string s;for(int a:v)put(s,a);return s;}
// Compile the deterministic player-only part once per whole path hypothesis.
// Match advance's initial nearest node and subsequent player-node updates.
// Snapshot schedules are independent diagnostics and do not use this cache.
vector<optional<SpawnGeometry>> path_geometry(const vector<Row>& rows,const map<int,Map>& maps,int active,int phase){
 vector<optional<SpawnGeometry>> out(rows.size());int here=-1;
 for(size_t i=0;i<rows.size();++i){
  const auto& a=rows[i];const auto& last=rows[i?i-1:0];
  auto m=maps.find(a.zone);
  if(i==0||a.zone!=last.zone)here=m==maps.end()?-1:nearest(m->second,a.p);
  if(m==maps.end()||!field_spawn_ms(a,active,phase))continue;
  if(i&&a.zone==last.zone)out[i]=spawn_geometry(m->second,here,last.p,last.yaw);
  here=player_node(m->second,a.p);
 }
 return out;
}
void advance(Engine& e,const Row& a,const Row& last,bool first,const map<int,Map>& maps,int init,int active,int phase,const SpawnGeometry* geometry=nullptr){
 if(e.snapshot_origin){
  if(first){if(a.zone!=e.zone||e.rng.y)throw runtime_error("snapshot origin mismatch");return;}
  if(a.zone!=e.zone||a.spawn_ms<0||a.move_ms<0||!maps.count(a.zone))throw runtime_error("snapshot schedule or zone missing");
  const auto& m=maps.at(a.zone);e.rng.f=a.f;
  if(a.move_ms)e.update_slots(m,a,a.move_ms);
  if(a.spawn_ms){e.spawn(m,last,a.f,a.spawn_ms,geometry);e.here=a.recorded_node>=0?a.recorded_node:player_node(m,a.p);}
  for(auto& x:e.actors)if(x.born<=0||a.f-x.born>=120)e.unsupported=true;
  return;
 }
 if(first||a.zone!=last.zone){e.zone=a.zone;e.actors.clear();e.timer=first?init:0;e.here=maps.count(a.zone)?nearest(maps.at(a.zone),a.p):-1;}
 int sm=field_spawn_ms(a,active,phase),mm=field_move_ms(a,active,phase);
 if(maps.count(a.zone)&&sm){auto& m=maps.at(a.zone);if(!first&&last.zone==a.zone){e.rng.f=a.f-1;e.spawn(m,last,a.f,sm,geometry);}e.here=player_node(m,a.p);}
 if(maps.count(a.zone)&&mm){e.rng.f=a.f;e.update_slots(maps.at(a.zone),a,mm);}
 for(auto& x:e.actors)if(a.f-x.born>=120)e.unsupported=true;
}
struct Run {const vector<uint32_t>& rngs;const map<int,Map>& maps;const Row& a;const Row& last;bool first;int init,active,phase;Stats& st;vector<Batch>& out;vector<int>& offsets;bool field_only;
 void explore(const Engine& base,vector<int> z,vector<int>& tape){
   Engine e=base;e.rng.tape=&tape;e.rng.cursor=0;st.steps++;
   try{advance(e,a,last,first,maps,init,active,phase);e.rng.tape=nullptr;if(field_only){for(int x:z)offsets[x]+=e.rng.y;e.rng.y=0;}out.push_back({move(e),move(z)});return;}catch(const Need& n){
      st.requests++;map<int,pair<int,vector<int>>> buckets;
      for(int x:z){int r=(rngs.at(x+offsets[x]+n.y)>>16)&32767;int v=Random::convert(r,n.arg,n.scaled);if(!n.equivalent.empty()&&v>=0&&v<int(n.equivalent.size()))v=n.equivalent[v];auto& b=buckets[v];b.first=r;b.second.push_back(x);}
      if(buckets.size()>1){st.splits++;st.children+=buckets.size();if(st.first_frame<0){st.first_frame=a.f;st.first_y=n.y+offsets[z.front()];st.first_site=n.site;st.first_children=buckets.size();}}
      for(auto& [v,b]:buckets){tape.push_back(b.first);explore(base,move(b.second),tape);tape.pop_back();}
   }
 }
};
#ifndef DQ9_FRONTIER_LIBRARY
int main(int argc,char** argv){try{
 if(argc!=12&&argc!=13){cerr<<"usage: frontier resources trace output seed lo hi init active phase tod watchedAT [field-only]\n";return 2;}bool field_only=argc==13&&string(argv[12])=="field-only";
 string dir=argv[1];auto rows=load_trace(argv[2]);string out=argv[3];uint32_t seed=stoul(argv[4]);int lo=stoi(argv[5]),hi=stoi(argv[6]),init=stoi(argv[7]),active=stoi(argv[8]),phase=stoi(argv[9]),tod=stoi(argv[10]),watched=stoi(argv[11]);
 if(rows.empty()||lo<0||hi<lo||watched<lo||watched>hi)throw runtime_error("invalid inputs");
 map<int,Map> maps;for(auto [z,s]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[z]=read_graph(dir+"/"+s);read_groups(read(dir+"/encfld.bin"),maps);
 vector<uint32_t> rngs(hi+rows.size()*16+100);rngs[0]=seed;for(size_t i=1;i<rngs.size();i++)rngs[i]=rngs[i-1]*0x41c64e6du+0x3039u;
 Engine e;e.chase=true;e.tod=tod;e.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 int n=hi-lo+1;vector<Engine> brute(n,e);vector<int> z(n),offsets(hi+1);iota(z.begin(),z.end(),lo);for(int x:z)brute[x-lo].rng.s=rngs[x];
 vector<Batch> frontier;frontier.push_back({e,move(z)});Stats st;double tb=0,td=0;uint64_t logical=0;int peak=0;ofstream f(out+".tsv"),w(out+".watch.tsv"),pairfile(out+".witness.tsv");
 f<<"frame\tstates\tfield_states\toccupancy_states\tY_values\tminY\tmaxY\tsplits\tmerges\tsteps\n";w<<"frame\tY\toccupied\tunsupported\n";pairfile<<"frame\tAT1\tAT2\tY1\tY2\tstate1\tstate2\n";
 Row last=rows.front();bool first=true;int pa=-1,pb=-1,pf=-1,div=-1;uint64_t checks=0;vector<int> tape;auto describe=[](const Engine& e){ostringstream s;for(auto& a:e.actors)s<<a.node<<':'<<a.species<<':'<<a.state<<',';return s.str();};
 for(auto& a:rows){auto t=Clock::now();for(auto& b:brute)advance(b,a,last,first,maps,init,active,phase);tb+=chrono::duration<double>(Clock::now()-t).count();t=Clock::now();vector<Batch> next;Run r{rngs,maps,a,last,first,init,active,phase,st,next,offsets,field_only};logical+=frontier.size();
  for(auto& b:frontier){if(b.z.size()==1){auto x=b.z.front();b.e.rng.s=rngs.at(x+offsets[x]+b.e.rng.y);advance(b.e,a,last,first,maps,init,active,phase);if(field_only){offsets[x]+=b.e.rng.y;b.e.rng.y=0;}st.steps++;next.push_back(move(b));}else{st.shared+=b.z.size()-1;r.explore(b.e,move(b.z),tape);}}
  frontier.clear();unordered_map<string,size_t> idx;for(auto& b:next){auto k=key(b.e);auto [it,newkey]=idx.emplace(move(k),frontier.size());if(newkey)frontier.push_back(move(b));else{auto& dest=frontier[it->second].z;dest.insert(dest.end(),b.z.begin(),b.z.end());st.merges++;}}
  td+=chrono::duration<double>(Clock::now()-t).count();peak=max(peak,int(frontier.size()));set<int> ys;set<string> fields;map<string,int> oc;vector<int> seen(n);int miny=INT_MAX,maxy=INT_MIN;
  for(auto& b:frontier){auto k=key(b.e,false);for(int x:b.z){int y=b.e.rng.y+offsets[x];if(x<lo||x>hi||seen[x-lo]++||key(brute[x-lo],false)!=k||brute[x-lo].rng.y!=y)throw runtime_error("candidate equivalence failure frame="+to_string(a.f)+" AT="+to_string(x));checks++;ys.insert(y);miny=min(miny,y);maxy=max(maxy,y);}fields.insert(k);auto [it,ok]=oc.emplace(occ(b.e),b.z.front());int by=b.e.rng.y+offsets[b.z.front()];if(!ok&&pa<0&&brute[it->second-lo].rng.y==by&&key(brute[it->second-lo],false)!=k){pa=it->second;pb=b.z.front();pf=a.f;pairfile<<a.f<<'\t'<<pa<<'\t'<<pb<<'\t'<<brute[pa-lo].rng.y<<'\t'<<by<<'\t'<<describe(brute[pa-lo])<<'\t'<<describe(b.e)<<'\n';}}
  if(find(seen.begin(),seen.end(),0)!=seen.end())throw runtime_error("lost candidate");
  if(pa>=0&&div<0&&brute[pa-lo].rng.y!=brute[pb-lo].rng.y){div=a.f;pairfile<<a.f<<'\t'<<pa<<'\t'<<pb<<'\t'<<brute[pa-lo].rng.y<<'\t'<<brute[pb-lo].rng.y<<'\t'<<describe(brute[pa-lo])<<'\t'<<describe(brute[pb-lo])<<'\n';}
  f<<a.f<<'\t'<<frontier.size()<<'\t'<<fields.size()<<'\t'<<oc.size()<<'\t'<<ys.size()<<'\t'<<miny<<'\t'<<maxy<<'\t'<<st.splits<<'\t'<<st.merges<<'\t'<<st.steps<<'\n';auto& watch=brute[watched-lo];w<<a.f<<'\t'<<watch.rng.y<<'\t'<<describe(watch)<<'\t'<<watch.unsupported<<'\n';first=false;last=a;
 }
 ofstream final(out+".final.tsv");final<<"Z\tY\tA\tstate_id\toccupied\n";for(size_t i=0;i<frontier.size();i++){auto& b=frontier[i];for(int x:b.z){int y=b.e.rng.y+offsets[x];final<<x<<'\t'<<y<<'\t'<<x+y<<'\t'<<i<<'\t'<<describe(b.e)<<'\n';}}
 cout<<"candidates="<<n<<" frames="<<rows.size()<<" checks="<<checks<<" brute_steps="<<uint64_t(n)*rows.size()<<" frontier_steps="<<st.steps<<" logical="<<logical<<" peak="<<peak<<" final="<<frontier.size()<<" requests="<<st.requests<<" splits="<<st.splits<<" merges="<<st.merges<<" first_frame="<<st.first_frame<<" first_y="<<st.first_y<<" first_site="<<st.first_site<<" first_children="<<st.first_children<<" brute_seconds="<<tb<<" frontier_seconds="<<td<<" witness="<<pa<<","<<pb<<" witness_frame="<<pf<<" witness_Y_divergence="<<div<<'\n';
 }catch(exception& e){cerr<<e.what()<<'\n';return 1;}}
#endif