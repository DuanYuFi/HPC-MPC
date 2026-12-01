from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('  void bindCommands(std::ostream *metrics) {', '''  std::map<size_t, std::string> boundaries;
  std::vector<std::pair<std::string,cudaEvent_t>> events;
  void boundary(size_t index) {
    auto it=boundaries.find(index);
    if(it==boundaries.end()) return;
    cudaEvent_t event;
    cudaGraphNode_t node;
    checkCuda(cudaEventCreate(&event), "create stage event");
    checkCuda(cudaGraphAddEventRecordNode(&node, handles.graph, &nodes.back(), 1, event), "mark stage");
    nodes.back()=node;
    events.emplace_back(it->second,event);
  }
  void bindCommands(std::ostream *metrics) {
    if (party.rank==1) {
      std::ifstream labels("/plan/bounds.txt");
      size_t index; std::string name;
      while(labels >> index >> name) boundaries[index]=name;
      if (boundaries.empty()) throw std::runtime_error("missing stage map");
    }''')
replace('          sendMasks(e);','          boundary(i);\n          sendMasks(e);')
replace('      if (c.op == Op::Copy &&','      boundary(i);\n      if (c.op == Op::Copy &&')
replace('    if (metrics)\n      for (unsigned peer','    boundary(commands.size());\n    if(events.size()!=boundaries.size()) throw std::runtime_error("stage boundary lost during fusion");\n    if (metrics)\n      for (unsigned peer')
replace('  void collect(Bytes &result) const {','''  void reportStages(size_t batchIndex, std::ofstream &out) const {
    for(size_t i=1;i<events.size();++i) {
      float ms;
      checkCuda(cudaEventElapsedTime(&ms, events[i-1].second,events[i].second), "read stage duration");
      out<<batchIndex<<" "<<events[i-1].first<<" "<<ms<<"\\n";
    }
  }
  void collect(Bytes &result) const {''')
replace('  RandomBlocks random;','  std::ofstream stages;\n  if(rank==1) stages.open("/results/stages.tsv");\n  RandomBlocks random;')
replace('    U end = now();','    U end = now();\n    if(stages.is_open()) session.reportStages(i,stages);')
Path('ProfileWorker.cu').write_text(s)
