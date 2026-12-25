#pragma once
#include "resident_pass.h"
#include "path_table.h"

struct WindowPass {
    PathTable table;
    ResidentPass engine;
    const int *project;
    std::vector<int> plain,adjusted,scratch;
    int plain_bit=0,answer=0;
    int first_weight=0;
    bool overflow=false;

    WindowPass(int detectors,int edges,const int* const* params,const int* colors,const double* single,const double* saving,
               const int* mapping,bool short_table=false):table(detectors,edges,params,colors,short_table?14:20,short_table?512:4096),
               engine(detectors,edges,params[0],params[1],params[2],params[3],params[4],params[5],params[6],params[7],
               colors,single,saving,true),project(mapping) {}

    int extract(Mwpm& state,const int* begin,const int* end,std::vector<int>& output,bool first) {
        auto& nodes=state.flooder.graph.nodes;
        auto& paths=state.search_flooder.graph.nodes;
        auto& matches=state.flooder.match_edges;
        matches.clear();
        solve(state,begin,end);
        for (auto det=begin;det!=end;++det) {
            auto& node=nodes[*det];
            if (node.region_that_arrived) state.shatter_blossom_and_extract_match_edges(node.region_that_arrived_top,matches);
        }
        engine.touched.clear();
        for (const auto& link:matches) {
            auto src=link.loc_from-nodes.data();
            auto dst=link.loc_to?link.loc_to-nodes.data():SIZE_MAX;
            state.search_flooder.iter_edges_on_shortest_path_from_middle(src,dst,[&](const SearchGraphEdge& step){
                int id=engine.ids[step.detector_node-paths.data()][step.neighbor_index];
                if (id<0) throw std::logic_error("path");
                engine.active[id]^=1;
                engine.touched.push_back(id);
            });
        }
        int bit=0;
        output.clear();
        for (int id:engine.touched) if (engine.active[id]) {
            bit^=engine.observable[id];
            output.push_back(first?id:project[id]);
            engine.active[id]=0;
        }
        return bit;
    }

    template<class Send>
    void primary(const int* begin,const int* end,Send send,bool compiled=true,bool dual=false) {
        table.reset(begin,end);
        bool sent=false;
        if (compiled) {
            plain_bit=dual?table.sectors():table.select(0);
            if (!table.overflow) {
                send(plain_bit,0);
                sent=true;
            }
            if (!table.overflow) table.select(1);
        }
        overflow=table.overflow;
        if (!compiled || overflow) {
            plain_bit=extract(engine.first,begin,end,table.edges,true);
            if (!sent) send(plain_bit,0);
            first_weight=-1;
        } else first_weight=table.weight;
        condition();
        answer=extract(engine.second,begin,end,adjusted,false);
        restore();
        send(answer,1);
    }

    void condition() {
        plain.clear();
        engine.changes.clear();
        for (int edge:table.edges) {
            plain.push_back(project[edge]);
            for (int pos=engine.offsets[edge];pos<engine.offsets[edge+1];++pos) {
                for (auto ptr:engine.weights[engine.linked[pos]]) if (*ptr>engine.updated[pos]) {
                    engine.changes.emplace_back(ptr,*ptr);
                    *ptr=engine.updated[pos];
                }
            }
        }
    }
    void restore() {
        for (auto change=engine.changes.rbegin();change!=engine.changes.rend();++change) *change->first=change->second;
    }
    template<class Publish,class Defer>
    bool split(const int* begin,const int* end,Publish publish,Defer defer) {
        table.reset(begin,end);
        overflow=false;
        for (int color=0;color<2;++color) {
            table.overflow=false;
            int decision=table.select(color);
            if (table.overflow) {
                overflow=true;
                const auto& active=table.active[color];
                decision=extract(engine.first,active.data(),active.data()+active.size(),scratch,true);
                table.edges.insert(table.edges.end(),scratch.begin(),scratch.end());
            }
            if (!color) {
                plain_bit=decision;
                publish(decision,0);
                if (defer()) return false;
            }
        }
        condition();
        const auto& targets=table.active[0];
        adjusted.clear();
        answer=targets.empty()?0:extract(engine.second,targets.data(),targets.data()+targets.size(),adjusted,false);
        publish(answer,1);
        return true;
    }
    void complete() {
        const auto& targets=table.active[1];
        if (targets.empty()) return;
        int bit=extract(engine.second,targets.data(),targets.data()+targets.size(),scratch,false);
        if (bit) throw std::logic_error("auxiliary parity");
        adjusted.insert(adjusted.end(),scratch.begin(),scratch.end());
    }
};
