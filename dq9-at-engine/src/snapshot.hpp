// Validation-only internal state loader. Never used as a production oracle.
#pragma once
Engine read_snapshot(const string& path,const map<int,Map>& maps,int zone,
                    shared_ptr<const map<int,Behaviour>> behaviour){
 Engine initial{};initial.chase=true;initial.snapshot_origin=true;initial.behaviour=move(behaviour);
 ifstream in(path);int n;
 if(!(in>>initial.zone>>initial.here>>initial.timer>>initial.tod>>n)||n<0||n>12||initial.zone!=zone)throw runtime_error("bad snapshot");
 set<int> slots;auto& m=maps.at(zone);
 for(int i=0;i<n;i++){
  Actor a{};int x,y,z,yaw;
  if(!(in>>a.slot>>a.node>>a.species>>a.group>>x>>y>>z>>yaw>>a.state>>a.previous>>a.mode>>a.clock>>a.detect>>a.flag17d>>a.flag17b>>a.flag17c>>a.target)
     ||a.slot<0||a.slot>=12||a.node<0||a.node>=int(m.nodes.size())||!slots.insert(a.slot).second)throw runtime_error("bad snapshot actor");
  a.p={x/4096.,y/4096.,z/4096.};a.facing={sin(yaw/4096.),0,cos(yaw/4096.)};
  a.yaw_raw=yaw;
  a.initial_id=-1-a.slot;a.birth_node=a.node; // origin, not a known birth
  initial.actors.push_back(a);
 }
 string extra;if(in>>extra)throw runtime_error("snapshot extra data");
 return initial;
}