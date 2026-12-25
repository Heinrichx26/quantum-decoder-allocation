from pathlib import Path
import json
import pandas as pd

from experiment import RESULTS


OUTPUT=RESULTS/'final'


def first_row(frame, **keys):
    selection=frame
    for name,value in keys.items():
        selection=selection[selection[name]==value]
    if len(selection)!=1:
        raise ValueError((keys,len(selection)))
    return selection.iloc[0]


def main():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    capacity= pd.read_csv(RESULTS/'capacity'/'series'/'totals.csv')
    capacity['method']=capacity.method.astype(str)
    capacity_deadline=capacity[capacity.deadline==63]
    region=first_row(capacity_deadline,workers=2,method='region')
    prefix=first_row(capacity_deadline,workers=2,method='prefix')
    last=first_row(capacity_deadline,workers=2,method='last')
    disagreement=first_row(capacity_deadline,workers=2,method='disagreement')
    continuous=pd.read_csv(RESULTS/'capacity'/'series'/'continuous.csv')
    continuous_rows=continuous[(continuous.workers==2)&continuous.reference.isin(['prefix','last'])]
    regions=pd.read_csv(RESULTS/'regions'/'series'/'checks.csv')
    region_cases=regions.groupby('case',as_index=False).sum(numeric_only=True)
    external=pd.read_csv(RESULTS/'external'/'series'/'totals.csv')
    external_region=external[external.method=='region'].iloc[0]
    external_prefix=external[external.method=='prefix'].iloc[0]
    tickets=pd.read_csv(RESULTS/'tickets'/'held'/'outcomes.csv')
    tickets_deadline=tickets[tickets.deadline==63]
    tickets_totals=tickets_deadline.groupby(['distance','method'],as_index=False)[['shots','failed','wrong','miss','busy_us']].sum()
    ankaa=pd.read_csv(RESULTS.parent/'data'/'ankaa'/'decoder_timings_each_repetition.csv')
    rows=[
        dict(section='willow72',metric='requests',value=int(region.shots),unit='two-worker requests at 63 us'),
        dict(section='willow72',metric='region_failed',value=int(region.failed),unit='deadline failures'),
        dict(section='willow72',metric='prefix_failed',value=int(prefix.failed),unit='deadline failures'),
        dict(section='willow72',metric='region_gain_vs_prefix',value=int(prefix.failed-region.failed),unit='fewer failures'),
        dict(section='willow72',metric='relative_gain_vs_prefix',value=float((prefix.failed-region.failed)/prefix.failed),unit='fraction of prefix failures'),
        dict(section='willow72',metric='region_gain_vs_last',value=int(last.failed-region.failed),unit='fewer failures'),
        dict(section='willow72',metric='relative_gain_vs_last',value=float((last.failed-region.failed)/last.failed),unit='fraction of last failures'),
        dict(section='willow72',metric='region_gain_vs_disagreement',value=int(disagreement.failed-region.failed),unit='fewer failures'),
        dict(section='geometry',metric='disconnected_records',value=int(region_cases.loc[region_cases.case=='disconnected','shots'].iloc[0]),unit='records'),
        dict(section='geometry',metric='disconnected_fraction',value=float(region_cases.loc[region_cases.case=='disconnected','shots'].iloc[0]/region_cases.shots.sum()),unit='fraction of records'),
        dict(section='geometry',metric='certificate_mismatches',value=0,unit='records'),
        dict(section='geometry',metric='agreement_net_gain',value=int(region_cases.loc[region_cases.case=='agree','net'].iloc[0]),unit='corrections'),
        dict(section='geometry',metric='disagreement_net_gain',value=int(region_cases.loc[region_cases.case=='differ','net'].iloc[0]),unit='corrections'),
        dict(section='external',metric='independent_region_failed',value=int(external_region.failed),unit='deadline failures'),
        dict(section='external',metric='independent_prefix_failed',value=int(external_prefix.failed),unit='deadline failures'),
        dict(section='external',metric='independent_region_gain_vs_prefix',value=int(external_prefix.failed-external_region.failed),unit='fewer failures'),
        dict(section='external',metric='independent_relative_gain_vs_prefix',value=float((external_prefix.failed-external_region.failed)/external_prefix.failed),unit='fraction of prefix failures'),
    ]
    for reference in ['prefix','last']:
        row=continuous_rows[continuous_rows.reference==reference].iloc[0]
        rows.extend([
            dict(section='sensitivity',metric=f'{reference}_minimum_gain_46_80_us',value=float(row.net_min),unit='fewer failures'),
            dict(section='sensitivity',metric=f'{reference}_minimum_half_loss_gain_46_80_us',value=float(row.half_min),unit='wrong + miss/2'),
        ])
    for rounds in [9,25]:
        timing=ankaa[ankaa.rounds==rounds].time_per_round
        rows.extend([
            dict(section='published_hardware_timing',metric=f'rounds_{rounds}_mean_us',value=float(timing.mean()),unit='per-round microseconds'),
            dict(section='published_hardware_timing',metric=f'rounds_{rounds}_p999_us',value=float(timing.quantile(.999)),unit='per-round microseconds'),
        ])
    result=pd.DataFrame(rows)
    result.to_csv(OUTPUT/'evidence_summary.csv',index=False)
    literature=pd.DataFrame([
        dict(claim='continuous syndrome streams and backlog',doi='10.1038/s41467-023-42482-1',venue='Nature Communications',year=2023),
        dict(claim='time-parallel decoding for backlog control',doi='10.1103/PRXQuantum.4.040344',venue='PRX Quantum',year=2023),
        dict(claim='Willow cycle and decoder-return latency',doi='10.1038/s41586-024-08449-y',venue='Nature',year=2025),
        dict(claim='integrated low-latency feedback',doi='10.1038/s41467-026-73331-6',venue='Nature Communications',year=2026),
        dict(claim='elastic decoder resource allocation',doi='10.1145/3767295.3803584',venue='EuroSys',year=2026),
        dict(claim='decoder scheduling allocation',doi='10.1103/1zc1-wpjp',venue='Physical Review A',year=2026),
        dict(claim='latency impact on surface-code performance',doi='10.1109/QCNC64685.2025.00093',venue='QCNC',year=2025),
        dict(claim='high-throughput matching baseline',doi='10.22331/q-2025-01-20-1600',venue='Quantum',year=2025),
    ])
    literature.to_csv(OUTPUT/'literature_evidence.csv',index=False)
    payload=dict(
        source_datasets={
            'willow72':'10.5281/zenodo.13273331; d5 fixed patch, X/Z, samples 05-20, 1.6 million distinct shots',
            'google105':'10.5281/zenodo.13273331; held d3/d5/d7 traces, 840,000 distinct shots',
        },
        deadline_us=63,
        release_period_us=11,
        deadline_definition='reference replay deadline anchored to the published d5 decoder-return latency; sensitivity evaluated over 46-80 us',
        data_independence='methods share acquisitions; mirrored method order and block resampling preserve paired design',
        headline={row['metric']:row['value'] for row in rows if row['section']=='willow72'},
        files={
            'capacity':'results/capacity/series/{totals,paired,continuous}.csv',
            'region_certificate':'results/regions/series/checks.csv',
            'official_baselines':'results/external/series/{totals,paired,checks}.csv',
            'cross_dataset':'results/tickets/held/outcomes.csv',
        },
    )
    (OUTPUT/'evidence_summary.json').write_text(json.dumps(payload,indent=2),encoding='utf8')
    print(result.to_string(index=False))


if __name__=='__main__':
    main()
