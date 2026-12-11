// Host-assisted explicit im2col baseline. FP32 PIM arithmetic, FP16 stage rounding.
#include "libpimeval.h"
#include "fp16_round.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
double ms(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
void check(PimStatus s){if(s!=PIM_OK) throw runtime_error("PIM operation unsupported or failed");}
vector<float> read(const string& f,size_t n){vector<float> v(n);ifstream s(f,ios::binary);s.read((char*)v.data(),n*4);if(!s)throw runtime_error("bad input "+f);return v;}
void write(const string& f,const vector<float>& v){ofstream s(f,ios::binary);s.write((char*)v.data(),v.size()*4);}
int main(int argc,char**argv){try{
 if(argc!=7)throw runtime_error("usage: pim_block DATA_DIR CONFIG H W TILE CAPTURE");
 bool capture=stoi(argv[6]);string d=argv[1]; int h=stoi(argv[3]),w=stoi(argv[4]),tile=stoi(argv[5]),cin,n;
 ifstream spec(d+"/block.txt");int hh,ww;spec>>cin>>hh>>ww>>n;
 vector<int> cs(n+1);cs[0]=cin;for(int i=1;i<=n;i++)spec>>cs[i];
 if(!spec||hh!=h||ww!=w||tile<1)throw runtime_error("invalid block");
 vector<float>x=read(d+"/input.bin",cin*h*w);vector<vector<float>> weights;
 for(int l=0;l<n;l++)weights.push_back(read(d+"/weight_"+to_string(l)+".bin",cs[l+1]*cs[l]*9));
 check(pimCreateDeviceFromConfig(PIM_FUNCTIONAL,argv[2]));
 PimDeviceProperties p;check(pimGetDeviceProperties(&p));
 cout<<"DEVICE "<<p.deviceType<<" "<<p.simTarget<<" "<<p.numRanks<<" "<<p.numBankPerRank<<" "<<p.numSubarrayPerBank<<" "<<p.numRowPerSubarray<<" "<<p.numColPerSubarray<<"\n";
 double lower=0,host=0,ioMs=0;uint64_t h2d=0,d2h=0,hcalls=0,dcalls=0,peak=0,intermediate=0,scalarCalls=0,peakLive=0;auto wall=Clock::now();pimStartTimer();
 for(int l=0;l<n;l++){
 int k=cs[l]*9,coutn=cs[l+1],sp=h*w;vector<float> y(coutn*sp);
 for(int start=0;start<sp;){int len=min(tile,sp-start);vector<int> obj;
 // Allocate one lowered tile only; reuse it for all output channels.
 while(true){obj.clear();int first=pimAlloc(PIM_ALLOC_AUTO,len,PIM_FP32);if(first>=0)obj.push_back(first);
 if(first>=0)for(int j=1;j<k+2;j++){int id=pimAllocAssociated(first,PIM_FP32);if(id<0)break;obj.push_back(id);}
 if((int)obj.size()==k+2){
   break;
 }
 for(int id:obj){
   pimFree(id);
 }
 len/=2;
 if(!len){
   throw bad_alloc();
 }
 }
 auto t=Clock::now(); vector<float> col(size_t(k)*len,0);
 for(int c=0;c<cs[l];c++)for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int j=0;j<len;j++){
 int pos=start+j,r=pos/w+a-1,s=pos%w+b-1;
 if(r>=0&&r<h&&s>=0&&s<w)col[((c*3+a)*3+b)*len+j]=x[(c*h+r)*w+s];}
 lower+=ms(t);peak=max(peak,uint64_t(col.size()*4));
 uint64_t hostWeightBytes=0;for(const auto& wt:weights)hostWeightBytes+=wt.size()*4;
 peakLive=max(peakLive,hostWeightBytes+uint64_t(x.size()+y.size()+col.size()+len)*4);
 for(int j=0;j<k;j++){check(pimCopyHostToDevice(col.data()+j*len,obj[j]));h2d+=len*4;hcalls++;if(l)intermediate+=len*4;}
 vector<float> out(len);int acc=obj[k],tmp=obj[k+1];
 scalarCalls+=uint64_t(k)*coutn;
 for(int o=0;o<coutn;o++){
 check(pimBroadcastFP(acc,0));
 for(int j=0;j<k;j++){uint32_t bits;float val=weights[l][o*k+j];memcpy(&bits,&val,4);check(pimMulScalar(obj[j],tmp,bits));check(pimAdd(acc,tmp,acc));}
 check(pimCopyDeviceToHost(acc,out.data()));d2h+=len*4;dcalls++;intermediate+=len*4;
 t=Clock::now();for(int j=0;j<len;j++)y[o*sp+start+j]=blockbench::roundToFP16(max(0.f,out[j]));host+=ms(t);
 }
 for(int id:obj){
   check(pimFree(id));
 }
 start+=len;
 }
 x.swap(y);if(capture){auto ioStart=Clock::now();write(d+"/actual_"+to_string(l)+".bin",x);ioMs+=ms(ioStart);}
 }
 auto t=Clock::now();vector<float> pooled(cs.back()*(h/2)*(w/2));
 for(int c=0;c<cs.back();c++)for(int r=0;r<h/2;r++)for(int s=0;s<w/2;s++){
 float v=0;for(int a=0;a<2;a++)for(int b=0;b<2;b++)v=max(v,x[(c*h+2*r+a)*w+2*s+b]);pooled[(c*(h/2)+r)*(w/2)+s]=v;}
 double poolMs=ms(t);host+=poolMs;pimEndTimer();double wallms=ms(wall)-ioMs;if(capture)write(d+"/actual_output.bin",pooled);
 cout<<"BLOCK_METRICS "<<lower<<" "<<host<<" "<<wallms<<" "<<h2d<<" "<<d2h<<" "<<hcalls<<" "<<dcalls<<" "<<peak<<" "<<intermediate<<" "<<poolMs<<" "<<scalarCalls<<" "<<peakLive<<"\n";
 pimShowStats();check(pimDeleteDevice());
 }catch(const bad_alloc&){cerr<<"OOM\n";return 3;}catch(const exception&e){cerr<<e.what()<<"\n";return 2;}}
