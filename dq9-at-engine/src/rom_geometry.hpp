#pragma once
// Integer math from v4 JPN's Vector3fix / NitroSDK routines.
// Domain: ordinary map coordinates, positive length divisors.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace rom_geometry {
using I = int64_t;
using U = uint64_t;
using Q = std::array<I,3>;
inline U isqrt(U n) {
 U x=static_cast<U>(std::sqrt(static_cast<long double>(n)));
 while(x && x>n/x) --x;
 while(x+1<=n/(x+1)) ++x;
 return x;
}
inline Q sub(Q a,Q b){for(int i=0;i<3;++i)a[i]-=b[i];return a;}
inline Q add(Q a,Q b){for(int i=0;i<3;++i)a[i]+=b[i];return a;}
inline I mul(I a,I b){return (a*b+0x800)>>12;}
inline Q scale(Q a,I b){for(auto& v:a)v=mul(v,b);return a;}
inline I inner(Q a,Q b){return (a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+0x800)>>12;}
inline U square(Q a){
 U n=0;
 for(I v:a){if(v<-(1LL<<29)||v>(1LL<<29))throw std::runtime_error("map coordinate outside Q12 geometry domain");n+=U(v*v);}
 return n;
}
// func_020c3030 / func_020c2eb8
inline I length(Q a){return (isqrt(square(a)<<2)+1)>>1;}
inline I distance(Q a,Q b){return length(sub(a,b));}
// func_020c2cf0 / func_020c2c5c
inline I div(I a,I b){
 if(a<0||a>0x7fffffff||b<=0)throw std::runtime_error("Q12 positive division domain");
 return (((U(a)<<32)/U(b))+0x80000)>>20;
}
// func_020c2c04 / func_020c2cc4
inline I sqrt_q12(I a){return a<=0?0:(isqrt(U(a)<<32)+0x200)>>10;}
// func_020c2f18
inline Q normalize(Q a){
 U sq=square(a);if(!sq)return {};
 I factor=I(((U(1)<<56)/sq)*isqrt(sq<<2));
 for(auto& v:a)v=(factor*v+(1LL<<44))>>45;
 return a;
}
// func_02031468
inline I distance_to_segment(Q a,Q b,Q p,Q& near){
 I l=distance(a,b),d=distance(a,p);
 if(!l||!d){near=p;return d;}
 Q dir=scale(sub(b,a),div(4096,l));
 Q to=scale(sub(p,a),div(4096,d));
 I c=inner(dir,to);
 if(c<=0){near=a;return d;}
 I projected=mul(d,c);
 if(l<projected){near=b;return distance(p,b);}
 near=add(a,scale(dir,projected));return distance(p,near);
}
// func_020733d8:418-444. The separate party guard is not a geometric
// projection: it is evaluated on the resulting point, even on the node.
inline bool birth_position(Q from,Q to,Q p,bool same,Q& out){
 out=to;
 if(!same&&distance(to,p)>0xa000){
  Q near{};I d=distance_to_segment(to,from,p,near);
  if(d>0){
   if(d>=0xa000)return false;
   I radius=mul(sqrt_q12(0x1000-div(mul(d,d),0x64000)),0xa000);
   if(radius>0x5000){
    Q dir=sub(to,near);I l=length(dir);
    out=add(near,scale(normalize(dir),std::min(l,radius)));
   }
  }
 }
 return true;
}
// func_02073dfc: strict less-than, Q12 rounded distance.
inline bool party_blocks(Q birth,Q member){return distance(birth,member)<0x3800;}
// v4 ExtendedVectorMath.cpp; the generated table entries were compared
// with all 129 atan entries and 8192 sin/cos halfwords in JPN ROM.
inline int angle_wrap(int a){a%=0x6488;return a<0?a+0x6488:a;}
inline int angle_diff(int a,int b){int d=b-a;if(d>0x3244)d-=0x6488;if(d<-0x3244)d+=0x6488;return d;}
inline int atan_yaw(Q d){
 d=normalize(d);
 I x=std::abs(d[0]),z=std::abs(d[2]);if(!x&&!z)return 0;
 static const auto lut=[](){std::array<int,129> a{};for(int i=0;i<=128;++i)a[i]=std::lround(std::atan(i/128.)*4096);return a;}();
 int ang=x==z?3217:x<z?lut[std::min<I>(128,div(x,z)>>5)]:6434-lut[std::min<I>(128,div(z,x)>>5)];
 if(d[2]<0)ang=0x3244-ang;
 if(d[0]<0)ang=-ang;
 return angle_wrap(ang);
}
inline Q facing_q12(int yaw){
 static const auto lut=[](){std::array<Q,4096> a{};for(int i=0;i<4096;++i){double t=i*std::acos(-1.)/2048.;a[i]={std::lround(4096*std::sin(t)),0,std::lround(4096*std::cos(t))};}return a;}();
 return lut[uint16_t((int64_t(yaw)*65536)/0x6488)>>4];
}
// 02033710 turn, 0203348c old speed and angular limit. Conditional
// free-horizontal branch; ground, walls and pause flags are not solved.
inline Q walking_step(Q p,int& yaw,int goal,int ticks,int speed,int turn=0x328){
 int d=angle_diff(yaw,goal);
 yaw=angle_wrap(yaw+std::clamp(d,-turn*ticks,turn*ticks));
 I limit=mul(speed,4096-div(std::abs(angle_diff(yaw,goal)),0x3244));
 return add(p,scale(facing_q12(yaw),std::min<I>(speed,limit)*ticks));
}
}
