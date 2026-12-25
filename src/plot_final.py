from argparse import ArgumentParser
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import RESULTS


FIGURES=RESULTS.parent/'article'/'figures'
COLORS={'region':'#1b6ca8','prefix':'#333333','last':'#b23a48','always':'#7a5aa6','disagreement':'#d17c0f'}
LABELS={'region':'Connectivity admission','prefix':'Prefix admission','last':'Last-answer publication','always':'Unconditional refinement','disagreement':'Disagreement-only refinement'}


def style_axis(axis):
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.grid(axis='y',color='#d9dde2',linewidth=0.55)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=8)


def deadline_policy(stage):
    frame=pd.read_csv(RESULTS/'capacity'/stage/'totals.csv')
    frame=frame[(frame.workers==2)&frame.method.isin(COLORS)]
    pivot=frame.pivot(index='deadline',columns='method',values='failed').sort_index()
    finite=pivot.index[np.isfinite(pivot.index)]
    figure,axis=plt.subplots(figsize=(6.7,3.35),constrained_layout=True)
    baseline=pivot.loc[63.,'region']
    for method in ['region','prefix','last','disagreement','always']:
        values=pivot.loc[finite,method]/baseline*100
        axis.plot(finite,values,color=COLORS[method],label=LABELS[method],linewidth=2.0,
                  marker='o' if method in ('region','prefix') else None,markersize=3.2)
    axis.axvline(63,color='#777777',linestyle=(0,(3,2)),linewidth=1.0)
    axis.text(63.7,axis.get_ylim()[1]*0.95,'reference deadline',color='#555555',fontsize=8,va='top')
    axis.set_xlabel('Consumer deadline $D$ (microseconds)',fontsize=8.5)
    axis.set_ylabel('Failures (% of connectivity at $D=63$ microseconds)',fontsize=8.5)
    axis.legend(frameon=False,ncol=2,fontsize=7.5,loc='upper right')
    style_axis(axis)
    figure.savefig(FIGURES/'deadline_policy.pdf',metadata={'Title':'Deadline-policy comparison'})
    figure.savefig(FIGURES/'deadline_policy.svg')
    figure.savefig(FIGURES/'deadline_policy.png',dpi=300)
    plt.close(figure)


def certificate(stage):
    frame=pd.read_csv(RESULTS/'regions'/stage/'checks.csv')
    grouped=frame.groupby('case',as_index=True).sum(numeric_only=True)
    total=grouped.shots.sum()
    labels=['Disconnected\ncertificate','Connected\nagreement','Connected\ndisagreement']
    cases=['disconnected','agree','differ']
    fractions=[100*grouped.loc[item,'shots']/total for item in cases]
    gains=[0,grouped.loc['agree','net'],grouped.loc['differ','net']]
    figure,axes=plt.subplots(1,2,figsize=(6.7,2.95),constrained_layout=True)
    axes[0].bar(labels,fractions,color=['#1b6ca8','#8ab6d6','#d17c0f'],width=0.62)
    axes[0].set_ylabel('Records (%)')
    axes[0].set_ylim(0,100)
    axes[0].set_title('Certificate outcomes',loc='left',fontsize=10,fontweight='bold')
    for position,value in enumerate(fractions):axes[0].text(position,value+2,f'{value:.2f}%',ha='center',fontsize=8)
    axes[1].bar(labels[1:],gains[1:],color=['#8ab6d6','#d17c0f'],width=0.62)
    axes[1].axhline(0,color='#444444',linewidth=0.8)
    axes[1].set_ylabel('Net corrected decisions')
    axes[1].set_title('Connected-region contribution',loc='left',fontsize=10,fontweight='bold')
    for position,value in enumerate(gains[1:]):axes[1].text(position,value+max(gains[1:])*0.035,f'{value:,}',ha='center',fontsize=8)
    for axis in axes:style_axis(axis);axis.tick_params(axis='x',labelsize=8)
    figure.savefig(FIGURES/'certificate_decomposition.pdf',metadata={'Title':'Connectivity-certificate decomposition'})
    figure.savefig(FIGURES/'certificate_decomposition.svg')
    figure.savefig(FIGURES/'certificate_decomposition.png',dpi=300)
    plt.close(figure)


def main(stage):
    FIGURES.mkdir(exist_ok=True,parents=True)
    deadline_policy(stage)
    certificate(stage)
    print(FIGURES/'deadline_policy.pdf')
    print(FIGURES/'certificate_decomposition.pdf')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    main(parser.parse_args().stage)
