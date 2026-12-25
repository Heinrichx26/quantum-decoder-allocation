#include "windows.cpp"
#include "dispatch.hpp"
#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

struct ExternalWorker: Workbench {
    using Workbench::Workbench;
    std::unique_ptr<pm::Mwpm> direct_graph,correlated_graph;
    std::vector<uint64_t> events;
    std::vector<int64_t> edges;

    void install(const stim::DetectorErrorModel& model) {
        direct_graph=std::make_unique<pm::Mwpm>(pm::detector_error_model_to_mwpm(model,pm::NUM_DISTINCT_WEIGHTS,false,false));
        correlated_graph=std::make_unique<pm::Mwpm>(pm::detector_error_model_to_mwpm(model,pm::NUM_DISTINCT_WEIGHTS,true,true));
        if (model.count_observables()!=1 || model.count_detectors()!=core.detectors) throw std::logic_error("geometry");
        events.reserve(core.detectors);
    }

    template<class Publish,class Pending>
    void decide(const uint8_t* record,int mode,double* row,Publish publish,Pending pending) {
        if (mode>=3) {
            process(record,mode==3?2:1,row,publish,pending);
            return;
        }
        events.clear();
        for (int index=0;index<(core.detectors+7)/8;++index) {
            for (unsigned word=record[index];word;word&=word-1) {
                int node=index*8+std::countr_zero(word);
                if (node<core.detectors) events.push_back(node);
            }
        }
        auto& state=mode?*correlated_graph:*direct_graph;
        if (mode!=2) {
            auto decision=pm::decode_detection_events_for_up_to_64_observables(state,events,mode==1);
            publish(decision.obs_mask,mode);
            return;
        }
        edges.clear();
        pm::decode_detection_events_to_edges(state,events,edges);
        auto& nodes=state.search_flooder.graph.nodes;
        int bit=0;
        for (size_t pos=0;pos<edges.size();pos+=2) {
            auto& node=nodes[edges[pos]];
            auto next=edges[pos+1];
            auto index=next<0?0:node.index_of_neighbor(&nodes[next]);
            bit^=node.neighbor_observable_indices[index].size()&1;
        }
        publish(bit,0);
        if (pending(0)) {
            row[4]=5;
            return;
        }
        state.flooder.graph.reweight_for_edges(edges);
        state.search_flooder.graph.reweight_for_edges(edges);
        publish(pm::decode_detection_events_for_up_to_64_observables(state,events,false).obs_mask,1);
        state.flooder.graph.undo_reweights();
        state.search_flooder.graph.undo_reweights();
    }
};

extern "C" __declspec(dllexport) int external(int detectors,int edges,int faults,int jobs,int stride,int workers,int trials,
    double period,const int* offsets,const int* rows,const unsigned char* obs,const double* weights,const int* project,
    const int* colors,const double* prior,const double* saving,const int* const* models,const uint8_t* records,
    const int* modes,double* traces,const char* text) {
    try {
        stim::DetectorErrorModel model{text};
        std::vector<std::unique_ptr<ExternalWorker>> pool;
        for (int slot=0;slot<workers;++slot) {
            pool.push_back(std::make_unique<ExternalWorker>(detectors,edges,faults,offsets,rows,obs,weights,project,colors,prior,saving,models));
            pool.back()->initialize(faults);
            pool.back()->install(model);
        }
        return dispatch(pool,jobs,stride,trials,period,records,modes,traces);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
