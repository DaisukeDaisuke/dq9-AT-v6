// Validation only. Use prepare_snapshot.py with its default world_xz output.
// Each frame is a complete unordered multiset, as in guest_identification.py.
// No slot identity, association across frames, or future Y enters the filter.
// Build with -std=c++20 -O2 -I dq9-at-engine/src.
#define DQ9_MICRO_SLIDE_LIBRARY
#include "micro_slide.cpp"
#include "snapshot.hpp"
#include <cfenv>

using Bin = tuple<int,int,int>;
using Signature = vector<Bin>;
static Bin bin(int species, double x, double z) {
    // Match Python round(raw / 8192), including ties to even.
    return {species, int(nearbyint(x / 2)), int(nearbyint(z / 2))};
}
static Signature observed(const HistoryEvidence& h, int f, bool coarse) {
    Signature s;
    if (auto it=h.frames.find(f); it!=h.frames.end()) {
        for (const auto& row:it->second) {
            if (row.alternatives.size()!=1) throw runtime_error("ambiguous truth");
            const auto& o=row.alternatives[0];
            if (coarse && o.kind!="world_xz") throw runtime_error("need default XZ tracks");
            s.push_back(bin(o.species,coarse?o.x:0,coarse?o.z:0));
        }
    }
    if (int(s.size())!=h.complete_counts.at(f)) throw runtime_error("incomplete truth");
    sort(s.begin(),s.end());
    return s;
}
int main(int argc,char** argv) try {
    if(argc!=6) throw runtime_error("usage: audit ROMDIR SNAPSHOT_DIR SEED LO HI");
    if(fesetround(FE_TONEAREST)) throw runtime_error("rounding mode");
    const string rom=argv[1], dir=argv[2];
    const auto seed=stoul(argv[3]);
    const int lo=stoi(argv[4]),hi=stoi(argv[5]);
    if(lo<0 || hi<lo || hi==INT_MAX) throw runtime_error("invalid Z range");
    const auto rows=load_trace(dir+"/trace.tsv");
    if(rows.empty()) throw runtime_error("empty trace");
    const auto obs=HistoryEvidence::load(dir+"/tracks.tsv");
    map<int,Map> maps;
    for(auto [id,file]:vector<pair<int,string>>{{20001,"F01P00.bin"},{20002,"F02P00.bin"},{20063,"F63P00.bin"}})
        maps[id]=read_graph(rom+"/"+file);
    read_groups(read(rom+"/encfld.bin"),maps);
    const Engine root=read_snapshot(dir+"/snapshot.tsv",maps,rows[0].zone,
        make_shared<const map<int,Behaviour>>(read_behaviour(read(rom+"/fld_mons_data.bin"))));
    vector<array<Signature,2>> truth;
    for(const auto& r:rows) truth.push_back({observed(obs,r.f,false),observed(obs,r.f,true)});
    // All numbers are model outputs. Offsets are zero based from the snapshot.
    cout<<"tod\tZ\tY_end\tA_end\tfirst_species_diff\tfirst_bin_diff\tfirst_unsupported\n";
    for(int z=lo;z<=hi;z++) {
        Engine e=root;
        e.rng.s=jump(seed,z);
        array<int,2> first{-1,-1};
        int unsupported=-1;
        for(size_t i=0;i<rows.size();i++) {
            advance(e,rows[i],rows[i?i-1:0],i==0,maps,0,0,0);
            if(e.unsupported && unsupported<0) unsupported=int(i);
            for(int k=0;k<2;k++) if(first[k]<0) {
                Signature s;
                for(const Actor& a:e.actors) s.push_back(bin(a.species,k?a.p.x:0,k?a.p.z:0));
                sort(s.begin(),s.end());
                if(s!=truth[i][k]) first[k]=int(i);
            }
        }
        cout<<root.tod<<'\t'<<z<<'\t'<<e.rng.y<<'\t'<<int64_t(z)+e.rng.y
            <<'\t'<<first[0]<<'\t'<<first[1]<<'\t'<<unsupported<<'\n';
    }
} catch(const exception& e) {cerr<<e.what()<<'\n';return 1;}