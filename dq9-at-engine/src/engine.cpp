// Joint reference solver: all path/Z/Y histories, no unsafe hard pruning.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"
#include <optional>
// Optional geometric evidence must be independently established; native
// screenshot detector currently emits species-only observations. World XZ
// and camera-invariant distance are never inferred from a raw bounding box.
struct Observation {int species;double weight;string kind="species";double x=0,z=0,eps=0;};
bool supports(const Observation& o,const Actor& a,const Row& player){
 if(a.species!=o.species)return false;
 if(o.kind=="species")return true;
 if(o.kind=="world_xz")return hypot(a.p.x-o.x,a.p.z-o.z)<=o.eps;
 if(o.kind=="distance3d")return abs(dist(a.p,player.p)-o.x)<=o.eps;
 return false;
}
#include "history.hpp"
#ifndef DQ9_ENGINE_LIBRARY
int main(int argc,char** argv){try{
 if(argc<8)throw runtime_error("engine resources hypotheses.tsv evidence.tsv seed lo hi output.tsv [trace.tsv] [--tracks tracks.tsv]");
 string trace_path,track_path;for(int i=8;i<argc;i++){if(string(argv[i])=="--tracks"&&i+1<argc)track_path=argv[++i];else if(trace_path.empty())trace_path=argv[i];else throw runtime_error("invalid engine options");}
 HistoryEvidence tracks;if(!track_path.empty())tracks=HistoryEvidence::load(track_path);
 string dir=argv[1]; uint32_t seed=stoul(argv[4],nullptr,0); int lo=stoi(argv[5]),hi=stoi(argv[6]);
 if(lo<0||hi<lo||hi==INT_MAX)throw runtime_error("invalid range");
 map<int,Map> maps;for(auto [z,s]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})maps[z]=read_graph(dir+"/"+s);read_groups(read(dir+"/encfld.bin"),maps);
 auto behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
 ifstream manifest(argv[2]),obs(argv[3]);if(!manifest||!obs)throw runtime_error("missing input");
 map<int,vector<Observation>> evidence;string line;while(getline(obs,line)){if(line.empty())continue;istringstream in(line);int f;Observation o;if(!(in>>f>>o.species>>o.weight)||!isfinite(o.weight)||o.weight<0||o.species<=0)throw runtime_error("bad evidence");if(in>>o.kind){if(o.kind=="world_xz"){if(!(in>>o.x>>o.z>>o.eps))throw runtime_error("bad world evidence");}else if(o.kind=="distance3d"){if(!(in>>o.x>>o.eps)||o.x<0)throw runtime_error("bad distance evidence");}else if(o.kind!="species")throw runtime_error("unknown evidence kind");if(!isfinite(o.x)||!isfinite(o.z)||!isfinite(o.eps)||o.eps<0)throw runtime_error("bad geometry");}evidence[f].push_back(o);}
 ofstream trace;if(!trace_path.empty()){if(lo!=hi)throw runtime_error("trace requires one Z");trace.open(trace_path);if(!trace)throw runtime_error("trace output failed");trace<<"path\tZ\tframe\tY_model\tstatus\tactors\n";}
 ofstream out(argv[7]);if(!out)throw runtime_error("output failed");out<<"path\tZ\tY_model\tA_model\tstate_model\tstatus\tscore\tmatched_frames\tobserved_frames\tactors\tzone\tplayer_node\ttimer\ttod\tframe\tstate_detail\tfirst_unsupported_frame\tframe_scores\tboundary\tentry_draws\ttrack_matches_model\ttrack_count\ttrack_joint\ttrack_history\n";
 string id,path,boundary;int init,active,phase,tod,entry_draws;auto start=jump(seed,lo);int paths=0;
 while(getline(manifest,line)){if(line.empty())continue;istringstream mline(line);string extra;
   if(!(mline>>id>>init>>active>>phase>>tod>>quoted(path)>>boundary>>entry_draws)||mline>>extra||boundary!="entry_hypothesis"||entry_draws<0||active<1)throw runtime_error("explicit entry hypothesis required; unknown initial occupancy cannot be set empty");
   auto rows=load_trace(path);if(rows.empty()||phase<0||phase>1||tod<0||tod>1||init!=0)throw runtime_error("entry clock must start at zero; mid-field calibration is not an entry boundary");
   if(rows.front().f!=1||!maps.count(rows.front().zone))throw runtime_error("invalid entry epoch");
   for(size_t i=1;i<rows.size();i++)if(rows[i].f!=rows[i-1].f+1||rows[i].zone!=rows.front().zone)throw runtime_error("non-contiguous or multi-map epoch");
   if(!tracks.frames.empty()&&tracks.frames.rbegin()->first>rows.back().f)throw runtime_error("track outside capture");paths++;
   const auto geometry=path_geometry(rows,maps,active,phase);
   uint32_t state=start;
   for(int z=lo;z<=hi;z++,state=state*0x41c64e6du+0x3039u){
     Engine e;e.rng.s=state;e.chase=true;e.tod=tod;e.behaviour=behaviour;Row last=rows.front();bool first=true,unsupported=false,entry_consumed=false;double score=0;int matches=0,count=0,first_unsupported=0;vector<pair<int,double>> frame_scores;PastHistory history;
     for(size_t i=0;i<rows.size();++i){auto& a=rows[i];if(a.f>=active&&!entry_consumed){e.rng.s=jump(e.rng.s,entry_draws);e.rng.y+=entry_draws;entry_consumed=true;}advance(e,a,last,first,maps,init,active,phase,geometry[i]?&*geometry[i]:nullptr);unsupported|=e.unsupported;
       if(unsupported&&!first_unsupported)first_unsupported=a.f;
       history.observe(tracks,e,a,unsupported);
       auto it=evidence.find(a.f);auto joint_score=conditional_score(tracks,e,a);if(joint_score||it!=evidence.end()){double best=joint_score.value_or(0);if(!joint_score)for(auto& o:it->second)if(any_of(e.actors.begin(),e.actors.end(),[&](const Actor& x){return supports(o,x,a);}))best=max(best,o.weight);score+=best;matches+=best>0;count++;frame_scores.emplace_back(a.f,best);}
       if(trace.is_open()){trace<<id<<'\t'<<z<<'\t'<<a.f<<'\t'<<e.rng.y<<'\t'<<(unsupported?"unsupported":"approximate")<<'\t';for(auto& x:e.actors)trace<<x.node<<':'<<x.species<<':'<<x.born<<':'<<x.p.x<<':'<<x.p.y<<':'<<x.p.z<<',';trace<<'\n';}
       first=false;last=a;
     }
     out<<id<<'\t'<<z<<'\t'<<e.rng.y<<'\t'<<int64_t(z)+e.rng.y<<'\t'<<e.rng.s<<'\t'<<(unsupported?"unsupported":"approximate")<<'\t'<<setprecision(17)<<score<<'\t'<<matches<<'\t'<<count<<'\t';for(auto& a:e.actors)out<<a.node<<':'<<a.species<<':'<<a.group<<':'<<a.born<<',';
     out<<'\t'<<e.zone<<'\t'<<e.here<<'\t'<<e.timer<<'\t'<<e.tod<<'\t'<<last.f<<'\t';for(auto& a:e.actors)out<<a.node<<':'<<a.species<<':'<<a.group<<':'<<a.born<<':'<<a.p.x<<':'<<a.p.y<<':'<<a.p.z<<':'<<a.facing.x<<':'<<a.facing.y<<':'<<a.facing.z<<':'<<a.state<<':'<<a.clock<<':'<<a.detect<<';';out<<'\t'<<first_unsupported<<'\t';for(auto [f,s]:frame_scores)out<<f<<':'<<s<<',';auto h=history.backward();out<<'\t'<<boundary<<'\t'<<entry_draws<<'\t'<<h.matched<<'\t'<<h.total<<'\t'<<h.joint<<'\t'<<h.detail<<'\n';
   }
 }if(!paths)throw runtime_error("no hypotheses");return 0;
 }catch(exception& e){cerr<<e.what()<<'\n';return 1;}}
#endif