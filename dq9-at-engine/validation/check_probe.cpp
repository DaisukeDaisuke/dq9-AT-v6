// Compile with -std=c++20 -O3 -I path/to/dq9-at-engine/src
// Concrete reference for two fixed queries on the 732/820-frame F01 clip.
// Output order: one byte per (manifest path, Z), path-major. Bits 0 and 1
// mean positive node pair and manual Moomon tracks, respectively. At
// frame 820 bits 2 and 3 additionally ask for a right Slime or Moomon.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"

int main(int argc, char** argv) try {
    if (argc!=6) throw runtime_error("check_probe ROMDIR manifest.tsv seed hi out.bin");
    string dir=argv[1];
    ifstream manifest(argv[2]);
    const uint32_t seed=stoul(argv[3]);
    const int hi=stoi(argv[4]);
    ofstream out(argv[5],ios::binary);
    if(!manifest || !out || hi<0) throw runtime_error("invalid arguments");
    map<int,Map> maps;
    maps[20001]=read_graph(dir+"/F01P00.bin");
    read_groups(read(dir+"/encfld.bin"),maps);
    auto behaviours=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
    int n=0,positive=0,manual=0;
    string file; int active,phase,tod;
    while (manifest>>quoted(file)>>active>>phase>>tod) {
        auto path=load_trace(file);
        if(path.size()!=732 && path.size()!=820) throw runtime_error("wrong fixture");
        auto geometry=path_geometry(path,maps,active,phase);
        for(int z=0;z<=hi;++z) {
            Engine e; e.chase=true;e.tod=tod;e.behaviour=behaviours;e.rng.s=jump(seed,z);
            bool pair=true, visual=true, right1=false, right56=false;
            set<int> births;
            for(size_t i=0;i<path.size();++i) {
                const auto& a=path[i];
                advance(e,a,path[i?i-1:0],!i,maps,0,active,phase,geometry[i]?&*geometry[i]:nullptr);
                if(a.f==560 || a.f==732) {
                    int node=a.f==560?78:8;
                    pair &= any_of(e.actors.begin(),e.actors.end(),[&](const Actor& x){
                        return x.node==node && x.species==1;
                    });
                }
                if(a.f==820 && visual) {
                    for(const auto& left:e.actors) {
                        if(!births.count(left.identity()) || left.species!=56 || left.p.x>a.p.x) continue;
                        for(const auto& right:e.actors) {
                            if(left.identity()==right.identity() || right.p.x<a.p.x) continue;
                            right1 |= right.species==1;
                            right56 |= right.species==56;
                        }
                    }
                }
                if(a.f==570 || a.f==600 || a.f==630 || a.f==660 || a.f==720 || a.f==732) {
                    int side=(a.f==630 || a.f==660)?-1:1;
                    set<int> matched;
                    for(const auto& x:e.actors)
                        if(x.species==56 && side*(x.p.x-a.p.x)>=0 &&
                            (a.f==570 || a.f==720 || births.count(x.identity())))
                            matched.insert(x.identity());
                    births=move(matched);
                    visual &= !births.empty();
                }
            }
            out.put(char(int(pair) | (int(visual)<<1) | (int(right1)<<2) | (int(right56)<<3)));
            ++n; positive+=pair; manual+=visual;
        }
    }
    if(!n || !out) throw runtime_error("no results");
    cout<<n<<" histories, "<<positive<<" node pair, "<<manual<<" manual tracks\n";
} catch (const exception& e) {cerr<<e.what()<<'\n';return 1;}
