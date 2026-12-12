// a4d4e62 fixed-pose reference test for the new pose-domain compiler.
// Compile with -std=c++20 -O2 -I dq9-at-engine/src. Run with F01P00.bin encfld.bin.
// Local synthetic states only. No RNG seed, recording, emulator or truth file.
#define main dq9_field_reference_main
#include "field.cpp"
#undef main

static void check(bool ok, const char* msg) {
    if (!ok) throw runtime_error(msg);
}

int main(int argc, char** argv) try {
    check(argc==3, "expected F01P00.bin encfld.bin");
    map<int,Map> maps;
    maps[20001]=read_graph(argv[1]);
    read_groups(read(argv[2]),maps);
    const auto& m=maps.at(20001);
    check(m.nodes.size()==79 && m.nodes.at(53).id==38 && m.nodes.at(54).id==39,
          "unexpected F01 graph or index/ID conversion");
    for (int timer : {1023,4026}) for (int x : {-212975,-212974}) {
        Row a{};
        a.p=world_q12({x,819,16384});
        a.zone=20001;
        a.yaw=10217;
        int here=player_node(m,a.p);
        check(here==53,"membership");
        auto geo=spawn_geometry(m,here,a.p,a.yaw);
        vector<int> order;
        map<int,int> scores;
        for (auto [n,v] : geo.candidates) {
            order.push_back(n);
            scores[n]=int(v*4096);
        }
        check(order==vector<int>({0,54,3,4,53}),"candidate order");
        bool first=x==-212975;
        check(scores.at(54)==3224 && scores.at(53)==(first?3225:3224),"Q12 scores");
        int target=select_node(geo,{}).best;
        check(target==(first?53:54),"winner including tie");
        vector<int> tape;
        vector<string> sites;
        for (;;) {
            Engine e;
            e.zone=20001; e.here=here; e.tod=1; e.timer=timer-33;
            e.defer_species=true; e.rng.tape=&tape;
            try {
                e.spawn(m,a,1,33,&geo);
            } catch (const Need& n) {
                check(n.consumes && n.y==int(tape.size())+1,"draw index");
                if (tape.empty()) check(n.site=="group" && n.arg==1,"one-choice group");
                else check(tape.size()==1 && n.site=="species" && n.arg==(first?12:21),"species");
                sites.push_back(n.site);
                tape.push_back(0); // representative for single group and deferred species
                continue;
            }
            bool born=!first || timer>=4000;
            check(e.rng.y==(born?2:1) && int(sites.size())==e.rng.y,"draw count");
            check(e.timer==(born?0:timer) && e.actors.size()==size_t(born),"clock and birth");
            if (born) {
                const auto& b=e.actors.front();
                check(b.node==target && b.group==(first?15:12) &&
                      b.species==-1 && b.species_y==2 && b.species_domain,"deferred actor");
            }
            cout<<"X="<<x<<" t="<<timer<<" target="<<target<<" dY="<<e.rng.y
                <<" timer_after="<<e.timer<<" births="<<e.actors.size()<<"\n";
            break;
        }
    }
    cout<<"PASS: two different Y values, then equal Y with distinct contexts\n";
    return 0;
} catch (const exception& ex) { cerr<<ex.what()<<"\n"; return 1; }
