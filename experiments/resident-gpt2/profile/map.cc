#include "src/protocols/aby3/Plan.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
using namespace gpu_mpc::plan;
PartyPlan load(const char *path) {
  std::ifstream f(path,std::ios::binary);
  return readParty(f,std::filesystem::file_size(path));
}
std::string signature(const Command &c,const Program &p) {
  std::ostringstream s;
  s<<int(c.op)<<'/'<<c.grid<<'/'<<c.threads<<'/'<<c.bytes;
  for(auto &a:c.args) {
    if(a.buffer!=UINT64_MAX)s<<'r'<<int(p.buffers.at(a.buffer).kind);
    else {s<<'i';for(auto v:a.value)s<<'.'<<int(v);}
  }
  return s.str();
}
int main(){
  auto tagged=load("tag/P2.mplan"),base=load("../raw/P2.mplan");
  std::ifstream names("labels.txt");std::ofstream out("bounds.txt");
  size_t index=0,marker=0;std::string label;
  std::map<std::string,int> diff;
  auto check=[&](){for(auto &item:diff)if(item.second)throw std::runtime_error("range mismatch at "+std::to_string(index));diff.clear();};
  out<<"1 prg\n3 resident_copies\n";
  for(auto &c:tagged.program.commands){
    U v=0;
    if(c.op==Op::Fill && c.args.at(2).value.size()==8)std::memcpy(&v,c.args.at(2).value.data(),8);
    if(v==9000000000+marker){
      check();if(!(names>>label))return 2;
      out<<index<<" "<<label<<"\n";++marker;continue;
    }
    ++diff[signature(c,tagged.program)];--diff[signature(base.program.commands.at(index++),base.program)];
  }
  check();if(index!=base.program.commands.size() || names>>label)return 3;
  out<<index<<" end\n";std::cout<<index<<" verified commands and "<<marker<<" intervals\n";
}
