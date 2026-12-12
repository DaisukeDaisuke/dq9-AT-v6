// Diagnostic only. Build against the specified dq9-at-engine/src tree.
#define DQ9_FRONTIER_LIBRARY
#include "frontier.cpp"
int main(int argc,char** argv) try {
    if(argc!=3) throw runtime_error("check_field ROMDIR Z");
    string dir=argv[1];
    map<int,Map> maps;
    maps[20001]=read_graph(dir+"/F01P00.bin");
    read_groups(read(dir+"/encfld.bin"),maps);
    Engine e;
    e.chase=true;
    e.tod=1;
    e.behaviour=make_shared<const map<int,Behaviour>>(read_behaviour(read(dir+"/fld_mons_data.bin")));
    e.rng.s=jump(194290,stoi(argv[2]));
    ostringstream attempts, requests;
    e.attempts=&attempts;
    e.rng.log=&requests;
    Row a{}, last{};
    a.zone=20001;
    int x,y,z;
    while(cin>>a.f>>x>>y>>z>>a.yaw>>a.image_spawn_ms>>a.image_move_ms) {
        a.p=world_q12({x,y,z});
        if(a.f==450 && a.image_spawn_ms) {
            // Local sensitivity only. Never replace the actual path with this trial.
            for(int dx : {0,165,166,786}) {
                Engine trial=e;
                Row shifted=last;
                shifted.p.x+=dx/4096.;
                ostringstream why;
                trial.attempts=&why;
                trial.rng.log=nullptr;
                int crowd=0;
                cerr<<"dx="<<dx;
                for(auto& m:e.actors) {
                    if(box(m.p,shifted.p,15,1.5,.5,15))++crowd;
                    cerr<<" slot"<<m.slot<<"="<<raw_q12(m.p-shifted.p)[0];
                }
                advance(trial,a,shifted,false,maps,0,48,0);
                cerr<<" crowd="<<crowd<<" deltaY="<<trial.rng.y-e.rng.y<<" ";
                for(char c:why.str())cerr<<(c=='\n'||c=='\t'?' ':c);
                cerr<<'\n';
            }
        }
        advance(e,a,a.f==1?a:last,a.f==1,maps,0,48,0);
        cout<<a.f+98800<<'\t'<<e.rng.y<<'\t'<<e.timer<<'\t'<<e.here<<'\t'<<e.unsupported<<'\t';
        for(auto& m:e.actors)cout<<m.slot<<':'<<m.species<<',';
        cout<<'\t';
        auto notes=attempts.str();
        for(char c:notes)cout<<(c=='\n'||c=='\t'?' ':c);
        attempts.str("");
        cout<<'\t';
        for(char c:requests.str())cout<<(c=='\n'||c=='\t'?' ':c);
        requests.str("");
        cout<<'\t';
        for(auto& m:e.actors){
            auto q=raw_q12(m.p);
            cout<<m.slot<<':'<<q[0]<<':'<<q[1]<<':'<<q[2]<<':'<<m.state<<':'<<m.node<<',';
        }
        cout<<'\n';
        last=a;
    }
    return 0;
} catch(const exception& e) { cerr<<e.what()<<'\n';return 1; }
