// Synthetic reverse compatibility tests, not a DQ9 field accuracy claim.
#define DQ9_ENGINE_LIBRARY
#include "../src/engine.cpp"
#include <cassert>
int main(){
 HistoryEvidence h;Observation o{57,1};h.frames[4]={{"R_a",4,{o}}};h.frames[8]={{"R_a",8,{o}}};
 Engine e;Row p{};PastHistory history;
 Actor a{2,57,12,3,{0,0,0}},b{3,57,12,7,{1,0,0}};
 p.f=1;history.observe(h,e,p,false);
 e.actors={a};e.rng.y=9;p.f=3;history.observe(h,e,p,false);
 p.f=4;history.observe(h,e,p,false);
 e.actors={b};e.rng.y=20;p.f=7;history.observe(h,e,p,false);
 p.f=8;history.observe(h,e,p,false);
 assert(history.backward().joint=="model_mismatch"); // separate individuals cannot satisfy same track
 history.samples["R_a"].back().births.insert(3);
 auto r=history.backward();assert(r.joint=="model_match");assert(r.detail.find("3@9@2")!=string::npos);
 // A second explicitly distinct identity cannot reuse the only candidate.
 history.samples["R_b"]={{8,{3},false}};assert(history.backward().joint=="model_mismatch");
 history.samples["R_b"].back().births.insert(7);assert(history.backward().joint=="model_match");
 history.samples["R_a"].back().unsupported=true;assert(history.backward().joint=="unresolved");
 // Even with an actor present, an unrooted/injected identity has no birth.
 PastHistory unknown;e.actors={a};p.f=4;unknown.observe(h,e,p,false);
 assert(unknown.samples.at("R_a").front().births.empty());
 cout<<"PASS birth-origin / reverse identity / injective assignment / unknown history tests\n";
}