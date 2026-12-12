// Standalone DSM playback and DQ9 JPN observational trace. GPL-2.0-or-later.
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <poll.h>
#include <unistd.h>
#include <zlib.h>
#include "NDSSystem.h"
#include "MMU.h"
#include "armcpu.h"
#include "movie.h"
#include "mc.h"
#include "emufile.h"
#include "saves.h"
#include "SPU.h"
#include "rasterize.h"
#include "utils/colorspacehandler/colorspacehandler.h"

volatile bool execute = true;
EMUFILE_MEMORY *savFile = new EMUFILE_MEMORY();
SoundInterface_struct *SNDCoreList[] = {&SNDDummy, NULL};
GPU3DInterface *core3DList[] = {&gpu3DNull, &gpu3DRasterize, NULL};
extern "C" unsigned cpu_features_get_core_amount(void) { return 1; }
// Optional wrapper call-stack tracing is disabled in this standalone runner.
extern "C" void wasmTraceControlFlowHook(int,int,int,u32) {}
static bool observeEncounters=false, stopOnEncounter=false, encounterSeen=false;
static std::ofstream encounterLog;
// Validation-only instruction boundary trace, not a guest memory modification.
u32 dq9_card_return_pc=0;
struct CardCall { u64 id; u32 lr,sp,mode; };
static std::vector<CardCall> cardCalls;
static u64 cardId=0;
extern "C" void dq9_card_instruction(u32 pc,u32 lr,u32 sp,u32 cpsr,u32 r0,u32 r1,u32 r2,u32 r3) {
 if(!std::getenv("DQ9_CARD_TRACE")) return;
 if(!cardCalls.empty() && pc==(cardCalls.back().lr&~1u) && sp==cardCalls.back().sp && (cpsr&0x3f)==cardCalls.back().mode) {
  std::fprintf(stderr,"CARDTRACE {\"event\":\"return\",\"id\":%llu,\"frame\":%d,\"pc\":%u,\"sp\":%u,\"r0\":%u}\n",(unsigned long long)cardCalls.back().id,currFrameCounter,pc,sp,r0);
  cardCalls.pop_back(); dq9_card_return_pc=cardCalls.empty()?0:cardCalls.back().lr&~1u;
 }
 if(pc==0x020d26b4) {
  cardCalls.push_back({++cardId,lr,sp,(cpsr&0x1f)|((lr&1u)?0x20u:0u)}); dq9_card_return_pc=lr&~1u;
  std::fprintf(stderr,"CARDTRACE {\"event\":\"entry\",\"id\":%llu,\"frame\":%d,\"pc\":%u,\"lr\":%u,\"sp\":%u,\"args\":[%u,%u,%u,%u]}\n",(unsigned long long)cardId,currFrameCounter,pc,lr,sp,r0,r1,r2,r3);
 }
}
extern "C" void wasmCallFunctionHook(int proc,u32 target,u32 lr) {
 if(observeEncounters&&proc==0&&target==0x0209cd4c)encounterSeen=true;
 if(observeEncounters&&proc==0&&target==0x0209cd4c&&encounterLog){
  encounterLog<<"{\"frame\":"<<currFrameCounter<<",\"target\":"<<target<<",\"lr\":"<<lr<<"}\n";encounterLog.flush();
 }
}
extern "C" void wasmEnterFunctionHook(int) {}
static constexpr u32 AT=0x020eee90, BT=0x02108d20, BH=BT+4;
struct Counter { u64 writes=0, draws=0, resets=0; };
static Counter at, bt;
static bool armed=false, seedEnabled=false, running=false, renderAll=true;
static bool previousSkipRequested=false;
static bool atSeeded=false,btSeeded=false,partialAfterSeed=false;
static u32 bootOriginal=0;static int bootFrame=-1;
static u32 seed=0; static int stopFrame=0, checkpointEvery=0; static std::string checkpointPrefix;
static std::ofstream trace, samples;
static std::map<u32,u64> atSites, btSites;
static int totalFrames=0, lastRendered=-1, lastSample=-1, sampleEvery=15;
static u32 read32(u32 a) { const u8 *p=MMU.MAIN_MEM+(a&0x3fffff); return (u32)p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24); }
// A restored checkpoint can already be inside the function. For the verified
// JPN prologue STMFD sp!,{r4-r6,lr}, recover the saved LR; never invent entry time.
static void cardTraceRestore() {
 if(!std::getenv("DQ9_CARD_TRACE")) return;
 cardCalls.clear(); dq9_card_return_pc=0;
 u32 pc=NDS_ARM9.instruct_adr, sp=NDS_ARM9.R[13];
 if(pc<=0x020d26b4 || pc>=0x020d27a4 || (NDS_ARM9.CPSR.val&0x20) || sp<0x02000000 || sp>0x023ffff0 || read32(0x020d26b4)!=0xe92d4070u) return;
 u32 lr=read32(sp+12);
 if(lr!=0x020d2824) return; // verified call site, not a general stack unwinder
 cardCalls.push_back({0,lr,sp+16,NDS_ARM9.CPSR.val&0x1f}); dq9_card_return_pc=lr;
 std::fprintf(stderr,"CARDTRACE {\"event\":\"initial\",\"id\":0,\"frame\":%d,\"pc\":%u,\"lr\":%u,\"sp\":%u}\n",currFrameCounter,pc,lr,sp+16);
}
static u16 read16(u32 a) { return (u16)(read32(a)&65535); }
static bool ram(u32 a, u32 n=4) {return a>=0x02000000 && a<=0x02400000-n;}
static std::string hex(u64 n) {std::ostringstream o;o<<"0x"<<std::hex<<n;return o.str();}
static void require(bool b,const char *message){if(!b)throw std::runtime_error(message);}
// Called on actual guest main RAM writes, before the store, without stopping
// the guest or changing its cycle accounting. Startup zeroing/copy stores
// are not seeds. Identify the paired nonzero JPN boot initializer by PC/LR;
// the first subsequent LCG store is independently checked.
extern "C" u32 dq9_movie_write(int cpu,u32 addr,u32 value) {
 if(!armed || (addr!=AT && addr!=BT && addr!=BH))return value;
 u32 old=read32(addr),pc=cpu==0?NDS_ARM9.instruct_adr:NDS_ARM7.instruct_adr,lr=cpu==0?NDS_ARM9.R[14]:NDS_ARM7.R[14];
 if(addr==BH){if(trace)trace<<"{\"frame\":"<<currFrameCounter<<",\"address\":"<<addr<<",\"old\":"<<old<<",\"original\":"<<value<<",\"written\":"<<value<<",\"pc\":"<<pc<<",\"lr\":"<<lr<<"}\n";return value;}
 Counter &c=addr==AT?at:bt;auto &sites=addr==AT?atSites:btSites;
 ++c.writes; u32 original=value; bool patched=false;
 if(cpu==0 && addr==AT && !atSeeded && pc==0x02003c68 && lr==0x0200f3d4 && original!=0){atSeeded=true;bootOriginal=original;bootFrame=currFrameCounter;patched=seedEnabled;}
 if(cpu==0 && addr==BT && !btSeeded && atSeeded && currFrameCounter==bootFrame && pc==0x020753c4 && lr==0x0200f3e4 && original==bootOriginal){btSeeded=true;patched=seedEnabled;}
 if(patched)value=seed;
 u32 expected=addr==AT?old*0x41c64e6du+0x3039u:old*0x6c078965u+0x269ec3u;
 bool initialized=addr==AT?atSeeded:btSeeded;
 bool initStore=initialized&&currFrameCounter==bootFrame&&((addr==AT&&pc==0x02003c68)||(addr==BT&&pc==0x020753c4));
 bool draw=initialized&&!initStore&&original==expected;
 if(draw){++c.draws;++sites[lr];}else if(initialized&&!initStore)++c.resets;
 if(trace){trace<<"{\"frame\":"<<currFrameCounter<<",\"address\":"<<addr<<",\"ordinal\":"<<c.writes<<",\"old\":"<<old<<",\"original\":"<<original<<",\"written\":"<<value<<",\"pc\":"<<pc<<",\"lr\":"<<lr<<",\"cpu\":"<<cpu<<",\"patched\":"<<(patched?"true":"false")<<",\"lcg\":"<<(draw?"true":"false");
  // These call sites were checked in the supplied JP ROM's decompressed RAM.
  // r4 is the refill controller, r5 the packed field-item record, r6 count.
  if(addr==AT&&cpu==0&&draw&&(lr==0x0208f7a4||lr==0x0208f7e4||lr==0x0208f814)){
   u32 r4=NDS_ARM9.R[4],r5=NDS_ARM9.R[5];if(ram(r4)&&ram(r5))trace<<",\"loot\":{\"index\":"<<(read32(r4)&255)<<",\"record\":"<<read32(r5)<<",\"r6\":"<<NDS_ARM9.R[6]<<",\"r7\":"<<NDS_ARM9.R[7]<<"}";
  }trace<<"}\n";}
 return value;
}
// Partial writes are separately logged. Do not silently count them as words.
extern "C" void dq9_movie_partial(int cpu,u32 addr,u32 value,int size){
 if(!armed)return;
 for(u32 a:{AT,BT,BH})if(addr<a+4&&addr+size>a){if(trace)trace<<"{\"frame\":"<<currFrameCounter<<",\"partial\":true,\"address\":"<<addr<<",\"value\":"<<value<<",\"size\":"<<size<<",\"cpu\":"<<cpu<<"}\n";if((a==AT&&atSeeded)||(a!=AT&&btSeeded)){partialAfterSeed=true;running=false;}}
}
static void status(std::ostream &o){o<<"{\"ok\":true,\"frame\":"<<currFrameCounter<<",\"total\":"<<totalFrames<<",\"running\":"<<(running?"true":"false")<<",\"at\":"<<read32(AT)<<",\"btLow\":"<<read32(BT)<<",\"btHigh\":"<<read32(BH)<<",\"atWrites\":"<<at.writes<<",\"atDraws\":"<<at.draws<<",\"atResets\":"<<at.resets<<",\"btWrites\":"<<bt.writes<<",\"btDraws\":"<<bt.draws<<",\"btResets\":"<<bt.resets<<",\"atInitialized\":"<<(atSeeded?"true":"false")<<",\"btInitialized\":"<<(btSeeded?"true":"false")<<",\"seedFrame\":"<<bootFrame<<",\"partialAfterSeed\":"<<(partialAfterSeed?"true":"false")<<",\"renderedFrame\":"<<lastRendered<<"}";}
static int signedChunk(u16 a,u16 b){return (int16_t)(u16)(a-b);}
static double relative(u32 p,u32 m){return signedChunk(read16(m+2),read16(p+2))*16.0+(int(read16(m))-int(read16(p)))/4096.0;}
// Literal enc_jp projection, including its positive multi-chunk Z branch.
// This is an anchor rectangle test, not a raster visibility/occlusion test.
static void encLuaScreen(double dx,double dz,int chunkZ,double &u,double &v){
 if(chunkZ>1)dz-=32;
 double sx=40,sz=11;
 if(dz<-12){sx=45;sz=20;}else if(dz<-9){sx=40;sz=17;}else if(dz<-4){sx=40;sz=17;}else if(dz<-2){sx=35;sz=14;}else if(dz<-1){sx=26;sz=10;}else if(dz<0){sx=26;sz=10;}else if(dz<2){sx=25;sz=16;}else if(dz<4){sx=20;sz=14;}else if(dz<5){sx=22;sz=12;}else if(dz<7){sx=20;sz=10;}else if(dz<9){sx=18;sz=10;}else if(dz<12){sx=16;sz=9;}else if(dz<16){sx=14;sz=8;}else if(dz<20){sx=18;sz=7;}else if(dz<32){sx=18;sz=6;}
 u=125-dx*sx;v=100-dz*sz;
}
static void actors(std::ostream &o){
 u32 p=0x022bbe48; u32 leaderIndex=read32(0x020f33d8+0x371c)&255;u32 leader=leaderIndex<0xe9?read32(0x020f33d8+leaderIndex*4+8):0;
 o<<"{\"frame\":"<<currFrameCounter<<",\"mapRaw\":"<<(ram(leader,0x116)?read16(leader+0x114):0)<<",\"leaderPtr\":"<<leader<<",\"playerRaw\":["<<read32(p)<<','<<read32(p+4)<<','<<read32(p+8)<<"],\"monsters\":[";
 bool first=true;for(int slot=0;slot<48;slot++){u32 a=read32(0x020f33d8+(slot+0x70)*4+8);if(!ram(a,0x16c)||(a&3))continue;u16 id=read16(a+0x16a),species=read16(a+2),flags=read16(a);if(!id||!species||species>0x384||!(flags&0x20))continue;
  double x=relative(p,a+0x44),z=relative(p+8,a+0x4c),y=relative(p+4,a+0x48);double dx=-x,dz=-z,sx=40,sz=11;
  if(dz<-12){sx=45;sz=20;}else if(dz<-4){sx=40;sz=17;}else if(dz<-2){sx=35;sz=14;}else if(dz<0){sx=26;sz=10;}else if(dz<2){sx=25;sz=16;}else if(dz<4){sx=20;sz=14;}else if(dz<5){sx=22;sz=12;}else if(dz<7){sx=20;sz=10;}else if(dz<9){sx=18;sz=10;}else if(dz<12){sx=16;sz=9;}else if(dz<16){sx=14;sz=8;}else if(dz<20){sx=18;sz=7;}else if(dz<32){sx=18;sz=6;}
  double u,v;encLuaScreen(dx,dz,signedChunk(read16(a+0x4e),read16(p+10)),u,v);
  if(!first)o<<',';first=false;o<<"{\"slot\":"<<slot<<",\"ptr\":"<<a<<",\"instance\":"<<id<<",\"species\":"<<species<<",\"flags\":"<<flags<<",\"wandering\":"<<((flags&2)?"true":"false")<<",\"spawnTable\":"<<read16(a+0x168)<<",\"xyzRaw\":["<<read32(a+0x44)<<','<<read32(a+0x48)<<','<<read32(a+0x4c)<<"],\"relativeXYZ\":["<<x<<','<<y<<','<<z<<"],\"approxScreen\":["<<125+x*sx<<','<<100+z*sz<<"],\"encLuaScreen\":["<<u<<','<<v<<"],\"encLuaVisible\":"<<((u>=0&&u<=240&&v>=0&&v<=180)?"true":"false")<<",\"distanceSquaredXZ\":"<<x*x+z*z<<"}";
 }o<<"]}";
}
static std::string moviePath,romPath;
static u32 movieCRC=0,romCRC=0;
static u32 crcFile(const std::string &p){std::ifstream f(p,std::ios::binary);require(bool(f),"input open failed");u32 c=0;char b[65536];while(f.read(b,sizeof(b))||f.gcount())c=crc32(c,(const Bytef*)b,f.gcount());return c;}
static void checkpoint(const std::string &p){
 require(!p.empty(),"checkpoint path required");require(savestate_save((p+".tmp").c_str()),"DST save failed");
 std::ofstream o(p+".meta.tmp");o<<"DQ9MOVIE2 "<<movieCRC<<' '<<romCRC<<' '<<currFrameCounter<<' '<<seedEnabled<<' '<<seed<<' '<<at.writes<<' '<<at.draws<<' '<<at.resets<<' '<<bt.writes<<' '<<bt.draws<<' '<<bt.resets<<' '<<atSeeded<<' '<<btSeeded<<' '<<bootOriginal<<' '<<bootFrame<<' '<<partialAfterSeed<<'\n';o.close();require(bool(o),"metadata write failed");require(rename((p+".tmp").c_str(),p.c_str())==0,"DST rename failed");require(rename((p+".meta.tmp").c_str(),(p+".meta").c_str())==0,"metadata rename failed");
}
static void restore(const std::string &p){
 std::ifstream f(p+".meta");std::string tag;u32 mc,rc,s;int frame;bool en;Counter a,b;
 bool ai,bi,partial;u32 original;int start;
 require(bool(f>>tag>>mc>>rc>>frame>>en>>s>>a.writes>>a.draws>>a.resets>>b.writes>>b.draws>>b.resets>>ai>>bi>>original>>start>>partial)&&tag=="DQ9MOVIE2"&&mc==movieCRC&&rc==romCRC&&en==seedEnabled&&s==seed,"checkpoint metadata mismatch");
 require(ai&&bi,"pre-initialization DST restore is unsupported; replay from frame zero");
 armed=false;require(savestate_load(p.c_str()),"DST load failed");require(currFrameCounter==frame,"movie frame mismatch after load");at=a;bt=b;atSeeded=ai;btSeeded=bi;bootOriginal=original;bootFrame=start;partialAfterSeed=partial;armed=true;lastRendered=-1;lastSample=-1;
}
static void screenshot(const std::string &p){
 require(lastRendered==currFrameCounter,"no rendered frame at this position; use step with rendering");std::ofstream f(p,std::ios::binary);require(bool(f),"screenshot open failed");f<<"P6\n256 384\n255\n";
 const u16 *src=(const u16*)GPU->GetDisplayInfo().masterNativeBuffer16;std::vector<u32> rgba(256*384);ColorspaceConvertBuffer555xTo8888Opaque<false,false,BESwapNone>(src,rgba.data(),rgba.size());for(u32 px:rgba){char b[3]={(char)px,(char)(px>>8),(char)(px>>16)};f.write(b,3);}require(bool(f),"screenshot write failed");
}
static void frame(bool render){
 if(currFrameCounter>=totalFrames){running=false;return;}
 if(!render)NDS_SkipNextFrame();
 else if(previousSkipRequested)NDS_OmitFrameSkip(2);
 previousSkipRequested=!render;
 NDS_beginProcessingInput();FCEUMOV_HandlePlayback();NDS_endProcessingInput();execute=true;NDS_exec<false>();
 if(render){require(!GPU->GetWillFrameSkip(),"requested rendered frame was skipped");lastRendered=currFrameCounter;}
 if(samples && currFrameCounter%sampleEvery==0 && currFrameCounter!=lastSample){lastSample=currFrameCounter;samples<<"{\"state\":";status(samples);samples<<",\"actors\":";actors(samples);samples<<"}\n";samples.flush();}
 if(checkpointEvery>0&&currFrameCounter%checkpointEvery==0)checkpoint(checkpointPrefix+"-"+std::to_string(currFrameCounter)+".dst");
 if(currFrameCounter>=stopFrame||currFrameCounter>=totalFrames||(stopOnEncounter&&encounterSeen))running=false;
}
static int protocol=-1;
static void reply(const std::string &s){std::string line=s+"\n";size_t i=0;while(i<line.size()){ssize_t n=write(protocol,line.data()+i,line.size()-i);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("protocol closed");i+=n;}}
static void replyStatus(){std::ostringstream o;status(o);reply(o.str());}
static bool command(const std::string &line){
 try{std::istringstream in(line);std::string cmd,p;in>>cmd;
  if(cmd=="quit"||cmd=="stop"){running=false;reply("{\"ok\":true,\"stopped\":true}");return false;}
  if(cmd=="pause"){running=false;replyStatus();}
  else if(cmd=="status")replyStatus();
  else if(cmd=="resume"||cmd=="run"){int end=totalFrames;if(cmd=="run")require(bool(in>>end)&&end>=currFrameCounter&&end<=totalFrames,"invalid target frame");stopFrame=end;running=currFrameCounter<end;replyStatus();}
  else if(cmd=="step"){
   int n=1;in>>std::ws;if(!in.eof())require(bool(in>>n),"invalid step count");
   require(n>0&&n<=600,"step limit 1..600");
   in>>std::ws;bool capture=!in.eof();
   if(capture){require(bool(in>>std::quoted(p))&&std::filesystem::is_directory(p),"capture directory must exist");in>>std::ws;require(in.eof(),"unexpected step argument");}
   running=false;
   for(int i=0;i<n&&currFrameCounter<totalFrames;i++){
    frame(capture||renderAll||i==n-1||currFrameCounter==totalFrames-1);
    if(capture){std::ostringstream name;name<<"frame-"<<std::setfill('0')<<std::setw(6)<<currFrameCounter<<".ppm";screenshot((std::filesystem::path(p)/name.str()).string());}
   }
   replyStatus();
  }
  else if(cmd=="memory"){std::string addr;u32 n;require(bool(in>>addr>>n)&&n<=65536,"invalid memory range");u32 a=std::stoul(addr,nullptr,0);require(ram(a,n),"main RAM only");std::ostringstream o;o<<"{\"ok\":true,\"frame\":"<<currFrameCounter<<",\"address\":"<<a<<",\"hex\":\""<<std::hex<<std::setfill('0');for(u32 i=0;i<n;i++)o<<std::setw(2)<<(unsigned)MMU.MAIN_MEM[(a+i)&0x3fffff];o<<"\"}";reply(o.str());}
  else if(cmd=="actors"){std::ostringstream o;actors(o);reply(o.str());}
  else if(cmd=="registers"){int cpu=9;in>>cpu;require(cpu==7||cpu==9,"cpu must be 7 or 9");auto &c=cpu==9?NDS_ARM9:NDS_ARM7;std::ostringstream o;o<<"{\"ok\":true,\"frame\":"<<currFrameCounter<<",\"cpu\":"<<cpu<<",\"pc\":"<<c.instruct_adr<<",\"cpsr\":"<<c.CPSR.val<<",\"regs\":[";for(int i=0;i<16;i++){if(i)o<<',';o<<c.R[i];}o<<"]}";reply(o.str());}
  else if(cmd=="save"){running=false;in>>std::quoted(p);checkpoint(p);replyStatus();}
  else if(cmd=="load"){running=false;in>>std::quoted(p);restore(p);replyStatus();}
  else if(cmd=="screenshot"){in>>std::quoted(p);screenshot(p);replyStatus();}
  else if(cmd=="render"){int x;require(bool(in>>x)&&(x==0||x==1),"render 0 or 1");renderAll=x;replyStatus();}
  else if(cmd=="at-shift"){u32 n;require(!running&&bool(in>>n),"at-shift requires paused replay and draw count");u32 old=read32(AT),v=old,a=0x41c64e6d,b=0x3039;for(u32 k=n;k;k>>=1){if(k&1)v=a*v+b;b=a*b+b;a=a*a;}for(int i=0;i<4;i++)MMU.MAIN_MEM[(AT+i)&0x3fffff]=(v>>(8*i))&255;require(read32(AT)==v,"AT write verification failed");std::ostringstream o;o<<"{\"ok\":true,\"address\":"<<AT<<",\"frame\":"<<currFrameCounter<<",\"old\":"<<old<<",\"written\":"<<v<<",\"shift\":"<<n<<",\"btLow\":"<<read32(BT)<<",\"btHigh\":"<<read32(BH)<<"}";reply(o.str());}
  else if(cmd=="sample-every"){int n;require(bool(in>>n)&&n>0,"invalid sample interval");sampleEvery=n;replyStatus();}
  else if(cmd=="stop-on-encounter"){stopOnEncounter=true;encounterSeen=false;replyStatus();}
  else if(cmd=="checkpoint-every"){require(bool(in>>checkpointEvery>>std::quoted(checkpointPrefix))&&checkpointEvery>=0,"invalid interval");replyStatus();}
  else throw std::runtime_error("unknown command");
 }catch(const std::exception &e){running=false;std::cerr<<e.what()<<'\n';reply("{\"ok\":false,\"error\":\"command failed; see stderr\"}");}return true;
}
int main(int argc,char **argv){
 try{
  require(argc>=3,"usage: dq9-movie ROM DSM [--seed VALUE] [--trace PATH] [--samples PATH] [--allow-crc-mismatch] [--restore DST]");romPath=argv[1];moviePath=argv[2];bool allow=false;std::string load;
  for(int i=3;i<argc;i++){std::string s=argv[i];if(s=="--allow-crc-mismatch")allow=true;else{require(i+1<argc,"missing option value");std::string v=argv[++i];if(s=="--seed"){seedEnabled=true;seed=std::stoul(v,nullptr,0);}else if(s=="--trace")trace.open(v,std::ios::trunc);else if(s=="--samples")samples.open(v,std::ios::trunc);else if(s=="--encounters")encounterLog.open(v,std::ios::trunc);else if(s=="--restore")load=v;else throw std::runtime_error("unknown option");}}
  protocol=dup(STDOUT_FILENO);require(protocol>=0,"dup failed");dup2(STDERR_FILENO,STDOUT_FILENO); // native logs never corrupt protocol
  romCRC=crcFile(romPath);movieCRC=crcFile(moviePath);std::ifstream m(moviePath);std::string line,declared;while(std::getline(m,line)&&!line.empty()&&line[0]!='|'){if(line.rfind("romChecksum ",0)==0)declared=line.substr(12);}
  if(!declared.empty()&&std::stoul(declared,nullptr,16)!=romCRC){std::cerr<<"DSM ROM checksum "<<declared<<" != supplied "<<hex(romCRC)<<'\n';require(allow,"ROM checksum mismatch (use explicit --allow-crc-mismatch for exploratory replay)");}
  NDS_Init();CommonSettings.num_cores=2;CommonSettings.backupSave=false;GPU->Change3DRendererByID(RENDERID_SOFTRASTERIZER);require(NDS_LoadROM(romPath.c_str())>0,"ROM load failed");
  // Native movie implementation applies recorded RTC, firmware and inputs.
  const char *err=FCEUI_LoadMovie(moviePath.c_str(),true,false,-1);if(err)throw std::runtime_error(err);totalFrames=currMovieData.getNumRecords();stopFrame=totalFrames;
  if(currMovieData.savestate){require(!seedEnabled,"--seed is a boot initializer override; use at-shift for DST movies");atSeeded=btSeeded=true;bootOriginal=read32(AT);bootFrame=-1;}
  armed=true;if(!load.empty()){restore(load);cardTraceRestore();}observeEncounters=true;
  replyStatus();std::string pending;bool open=true;while(open){pollfd fd={STDIN_FILENO,POLLIN,0};int n=poll(&fd,1,running?0:-1);if(n<0&&errno==EINTR)continue;require(n>=0,"poll failed");if(n>0&&(fd.revents&(POLLIN|POLLHUP))){char b[4096];ssize_t r=read(STDIN_FILENO,b,sizeof(b));if(r<=0)break;pending.append(b,r);size_t i;while((i=pending.find('\n'))!=std::string::npos){std::string l=pending.substr(0,i);pending.erase(0,i+1);if(!(open=command(l)))break;}}if(open&&running){frame(renderAll||currFrameCounter==stopFrame-1||currFrameCounter==totalFrames-1);if(!running){trace.flush();samples.flush();replyStatus();}}}
  trace.flush();samples.flush();NDS_DeInit();return 0;
 }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}