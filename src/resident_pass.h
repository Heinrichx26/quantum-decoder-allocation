#pragma once
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <vector>
#include <utility>
#include "pymatching/sparse_blossom/matcher/mwpm.h"
#include "likelihood.h"

using namespace pm;
using Clock = std::chrono::steady_clock;

void solve(Mwpm& engine, const int* begin, const int* end) {
    auto& state = engine.flooder;
    state.queue.cur_time = 0;
    for (auto det=begin; det!=end; ++det) engine.create_detection_event(&state.graph.nodes[*det]);
    for (;;) {
        auto notification=state.run_until_next_mwpm_notification();
        if (notification.event_type==NO_EVENT) break;
        engine.process_event(notification);
    }
    if (engine.node_arena.allocated.size()!=engine.node_arena.available.size()) throw std::runtime_error("unmatched");
}

struct ResidentPass {
    const int *observable,*offsets,*linked,*updated;
    bool scores;
    Likelihood objective;
    Mwpm first,second;
    std::vector<std::vector<int>> ids;
    std::vector<std::vector<weight_int*>> weights;
    std::vector<std::pair<weight_int*,weight_int>> changes;
    std::vector<int> touched,selected;
    std::vector<uint8_t> active;

    ResidentPass(int size,int edges,const int* left,const int* right,const int* obs,const int* initial,
            const int* prior,const int* starts,const int* links,const int* changeset,const int* colors,
            const double* single,const double* saving,bool scoring):
        observable(obs),offsets(starts),linked(links),updated(changeset),scores(scoring),
        objective(edges,offsets,linked,colors,single,saving),ids(size),weights(edges),active(edges,0) {
        MatchingGraph plain(size,1), conditional(size,1);
        SearchGraph paths(size);
        for (int edge=0;edge<edges;++edge) {
            std::vector<size_t> logical;
            if(observable[edge]) logical.push_back(0);
            if(right[edge]<0) {
                plain.add_boundary_edge(left[edge],initial[edge],logical);
                paths.add_boundary_edge(left[edge],initial[edge],logical);
                conditional.add_boundary_edge(left[edge],prior[edge],logical);
            } else {
                plain.add_edge(left[edge],right[edge],initial[edge],logical);
                paths.add_edge(left[edge],right[edge],initial[edge],logical);
                conditional.add_edge(left[edge],right[edge],prior[edge],logical);
            }
        }
        SearchGraph second_paths(scores?size:0);
        if (scores) for (int edge=0;edge<edges;++edge) {
            if(right[edge]<0) second_paths.add_boundary_edge(left[edge],prior[edge],{});
            else second_paths.add_edge(left[edge],right[edge],prior[edge],{});
        }
        first=Mwpm{GraphFlooder(std::move(plain)),SearchFlooder(std::move(paths))};
        second=Mwpm{GraphFlooder(std::move(conditional)),SearchFlooder(std::move(second_paths))};
        auto& search=first.search_flooder.graph.nodes;
        auto& targets=second.flooder.graph.nodes;
        for (int row=0; row<size; ++row) ids[row].resize(search[row].neighbors.size(),-1);
        for (int edge=0;edge<edges;++edge) {
            auto bind=[&](int src,int dst) {
                ids[src][search[src].index_of_neighbor(dst<0?nullptr:&search[dst])]=edge;
                auto idx=targets[src].index_of_neighbor(dst<0?nullptr:&targets[dst]);
                weights[edge].push_back(&targets[src].neighbor_weights[idx]);
                if (scores) {
                    auto& paths2=second.search_flooder.graph.nodes;
                    auto path_index=paths2[src].index_of_neighbor(dst<0?nullptr:&paths2[dst]);
                    if (path_index!=idx) throw std::runtime_error("adjacency mismatch");
                    weights[edge].push_back(&paths2[src].neighbor_weights[path_index]);
                }
            };
            bind(left[edge],right[edge]);
            if (right[edge]>=0) bind(right[edge],left[edge]);
        }
    }

    uint8_t predict(const int* begin,const int* end,double* score,int* events,int* lengths,int width) {
        auto& nodes=first.flooder.graph.nodes;
        auto& search=first.search_flooder.graph.nodes;
        auto& targets=second.flooder.graph.nodes;
        solve(first,begin,end);
        auto& matches=first.flooder.match_edges;
        matches.clear();
        for(auto det=begin;det!=end;++det) {
            auto& node=nodes[*det];
            if (node.region_that_arrived) first.shatter_blossom_and_extract_match_edges(node.region_that_arrived_top,matches);
        }
        touched.clear();
        for (const auto& link:matches) {
            auto src=link.loc_from-nodes.data();
            auto dst=link.loc_to?link.loc_to-nodes.data():SIZE_MAX;
            first.search_flooder.iter_edges_on_shortest_path_from_middle(src,dst,[&](const SearchGraphEdge& step){
                int id=ids[step.detector_node-search.data()][step.neighbor_index];
                if (id<0) throw std::runtime_error("missing edge");
                active[id]^=1;
                touched.push_back(id);
            });
        }
        changes.clear();
        for (auto id:touched) {
            if (!active[id]) continue;
            active[id]=0;
            for (int item=offsets[id];item<offsets[id+1];++item) {
                for(auto ptr:weights[linked[item]]) if (*ptr>updated[item]) {
                    changes.emplace_back(ptr,*ptr);
                    *ptr=updated[item];
                }
            }
        }
        solve(second,begin,end);
        MatchingResult total;
        if (scores) second.flooder.match_edges.clear();
        for (auto det=begin;det!=end;++det) {
            auto& node=targets[*det];
            if (!node.region_that_arrived) continue;
            if (scores) second.shatter_blossom_and_extract_match_edges(node.region_that_arrived_top,second.flooder.match_edges);
            else total+=second.shatter_blossom_and_extract_matches(node.region_that_arrived_top);
        }
        uint8_t answer=total.obs_mask;
        if (scores) {
            touched.clear();
            auto& extra=second.search_flooder;
            for (const auto& link:second.flooder.match_edges) {
                auto src=link.loc_from-targets.data();
                auto dst=link.loc_to?link.loc_to-targets.data():SIZE_MAX;
                extra.iter_edges_on_shortest_path_from_middle(src,dst,[&](const SearchGraphEdge& step){
                    int id=ids[step.detector_node-extra.graph.nodes.data()][step.neighbor_index];
                    if (id<0) throw std::runtime_error("missing edge");
                    active[id]^=1;
                    touched.push_back(id);
                });
            }
            selected.clear();
            for (auto edge:touched) if (active[edge]) {
                active[edge]=0;
                answer^=observable[edge];
                selected.push_back(edge);
            }
            if (events && selected.size()>width) throw std::runtime_error("insufficient capacity");
            *score=objective.evaluate(selected,events,lengths);
        }
        for(auto change=changes.rbegin();change!=changes.rend();++change) *change->first=change->second;
        return answer;
    }
};
