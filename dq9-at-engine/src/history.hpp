// Reverse compatibility over complete *concrete model* histories from an
// explicitly hypothesized empty entry. Not a complete reverse field simulator.
// An actor is identified by its birth frame within a single entry epoch;
// Engine::spawn creates at most one actor per frame. No memory addresses.
#pragma once
#include <functional>
struct TrackSample {string id;int frame;vector<Observation> alternatives;};
struct HistoryEvidence {
 map<int,vector<TrackSample>> frames;
 map<int,int> complete_counts;
 static HistoryEvidence load(const string& path){
  HistoryEvidence h;ifstream in(path);if(!in)throw runtime_error("missing track evidence");
  map<pair<int,string>,vector<Observation>> rows;string line;
  while(getline(in,line)){if(line.empty())continue;istringstream s(line);string id;int f;Observation o;
   if(line.rfind("@complete ",0)==0){int n;string extra;if(!(s>>id>>f>>n)||f<1||n<0||s>>extra||!h.complete_counts.emplace(f,n).second)throw runtime_error("bad complete count");continue;}
   if(!(s>>id>>f>>o.species)||f<1||o.species<=0||id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=string::npos)throw runtime_error("bad track evidence");
   o.weight=1;if(s>>o.kind){if(o.kind=="world_xz"){if(!(s>>o.x>>o.z>>o.eps))throw runtime_error("bad world_xz");}else if(o.kind=="distance3d"){if(!(s>>o.x>>o.eps)||o.x<0)throw runtime_error("bad distance3d");}else if(o.kind!="species")throw runtime_error("unknown track evidence kind");
    string extra;if(s>>extra){if(extra.rfind("w=",0)!=0)throw runtime_error("bad track weight");size_t used=0;o.weight=stod(extra.substr(2),&used);if(used!=extra.size()-2||!isfinite(o.weight)||o.weight<0||s>>extra)throw runtime_error("bad track weight");}
    if(!isfinite(o.x)||!isfinite(o.z)||!isfinite(o.eps)||o.eps<0)throw runtime_error("bad track geometry");}
   rows[{f,id}].push_back(o);
  }
  for(auto& [k,v]:rows)h.frames[k.first].push_back({k.second,k.first,move(v)});
  return h;
 }
};
// Conditional detector groups: one observed group per simulated individual.
// Unmatched groups remain possible false positives; no hard exclusion.
optional<double> conditional_score(const HistoryEvidence& h,const Engine& e,const Row& p){
 auto it=h.frames.find(p.f);if(it==h.frames.end())return nullopt;
 vector<const TrackSample*> groups;for(auto& t:it->second)if(t.id.rfind("G_",0)==0)groups.push_back(&t);
 if(groups.empty())return nullopt;
 if(e.actors.size()>12)throw runtime_error("unexpected actor count");
 vector<double> dp(size_t(1)<<e.actors.size(),-1);dp[0]=0;
 for(auto t:groups){
  vector<double> w(e.actors.size(),-1);
  for(size_t j=0;j<e.actors.size();j++)for(auto& o:t->alternatives)if(supports(o,e.actors[j],p))w[j]=max(w[j],o.weight);
  auto next=dp;
  for(size_t m=0;m<dp.size();m++)if(dp[m]>=0)for(size_t j=0;j<w.size();j++)if(w[j]>=0&&!(m&(size_t(1)<<j))){
   auto k=m|(size_t(1)<<j);next[k]=max(next[k],dp[m]+w[j]);
  }
  dp.swap(next);
 }
 return *max_element(dp.begin(),dp.end());
}
struct HistoryResult {int matched=0,total=0;string detail;string joint="no_required_tracks";bool fit=true;};
struct PastHistory {
 struct Snapshot {int frame;set<int> births;bool unsupported;};
 map<string,vector<Snapshot>> samples;
 map<int,pair<int,int>> origin; // birth frame -> (draw Y, birth node)
 bool complete_mismatch=false,complete_unknown=false;
 void observe(const HistoryEvidence& evidence,const Engine& e,const Row& p,bool unsupported){
  if(auto c=evidence.complete_counts.find(p.f);c!=evidence.complete_counts.end()){complete_mismatch|=int(e.actors.size())!=c->second;complete_unknown|=unsupported;}
  if(evidence.frames.empty())return;
  for(auto& a:e.actors){if(a.initial_id<0&&e.snapshot_origin)origin.emplace(a.identity(),make_pair(0,a.origin_node()));else if(a.born==p.f&&a.born>1)origin.emplace(a.identity(),make_pair(e.rng.y,a.origin_node()));}
  auto it=evidence.frames.find(p.f);if(it==evidence.frames.end())return;
  for(auto& t:it->second){Snapshot s{p.f,{},unsupported};
   for(auto& a:e.actors)if(origin.count(a.identity())&&a.born<=p.f&&any_of(t.alternatives.begin(),t.alternatives.end(),[&](const Observation& o){return supports(o,a,p);}))s.births.insert(a.identity());
   samples[t.id].push_back(move(s));
  }
 }
 HistoryResult backward() const {
  HistoryResult r;vector<set<int>> required;bool uncertain=complete_unknown,missing=complete_mismatch;
  for(auto& [id,v]:samples){++r.total;set<int> possible=v.back().births;bool unknown=false;
   // A terminal association must survive every earlier observation of the
   // same individual, all the way to a birth in the entry-rooted history.
   for(auto it=v.rbegin();it!=v.rend();++it){set<int> next;set_intersection(possible.begin(),possible.end(),it->births.begin(),it->births.end(),inserter(next,next.end()));possible=move(next);unknown|=it->unsupported;}
   bool match=!possible.empty();r.matched+=match;
   r.detail+=id+":"+(unknown?"unresolved":match?"model_match":"model_mismatch")+":";
   for(int b:possible){auto [y,node]=origin.at(b);r.detail+=to_string(b)+"@"+to_string(y)+"@"+to_string(node)+",";}r.detail+=";";
   // R_ labels are explicit diagnostic distinct-identity assumptions. Native
   // detector groups are G_ (conditional, never simultaneous truth claims).
   if(id.rfind("R_",0)==0){required.push_back(move(possible));uncertain|=unknown;missing|=!match;}
  }
  if(!required.empty()||complete_unknown||complete_mismatch){
   sort(required.begin(),required.end(),[](const auto&a,const auto&b){return a.size()<b.size();});set<int> used;
   function<bool(size_t)> assign=[&](size_t i){if(i==required.size())return true;for(int b:required[i])if(used.insert(b).second){if(assign(i+1))return true;used.erase(b);}return false;};
   r.fit=!missing&&assign(0);r.joint=uncertain?"unresolved":r.fit?"model_match":"model_mismatch";
  }return r;
 }
};