from argparse import ArgumentParser

from plot_feedback import HOME, BLUE, ORANGE, GREY, frame, configure_matplotlib, plt, pd, write_all


def draw(phase):
    configure_matplotlib()
    source = pd.read_csv(HOME/('link_'+phase)/'sensitivity.csv').query('experiment=="sweep"')
    assert source.groupby('collection').size().eq(3 if phase=='smoke' else 41).all()
    assert source.changed_coverage.eq(0).all()
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.02, 2.05))
    label = r'Exclusive service per packet ($\mu$s)'
    frame(left, '(a) Benefit of waiting', label, 'Errors avoided per 1,000')
    frame(right, '(b) Minimum missing fraction', label, 'Requests missing a bit (%)')
    for axis in (left, right):
        axis.set_xlim(1.49,2.51)
        axis.set_xticks([1.5,1.75,2,2.25,2.5],['1.5','1.75','2','2.25','2.5'])
        axis.axvline(2,ls=':',lw=.7,color=GREY,zorder=0)
    for collection, color, style, marker in [(1,BLUE,'-','o'),(2,ORANGE,'--','s')]:
        rows = source[source.collection==collection].sort_values('service')
        axis_data = [rows.gain,100*rows.miss/rows.requests]
        left.fill_between(rows.service, rows.lower, rows.upper, color=color, alpha=.13, lw=0)
        for axis, values in zip((left,right),axis_data):
            axis.plot(rows.service,values,ls=style,lw=1.2,marker=marker,markevery=[int(len(values)//2)],
                      ms=3.6,mew=.75,mfc='white',color=color,label=f'Set {collection}')
    left.set_ylim(-.1,4.1)
    left.set_yticks([0,1,2,3,4])
    right.set_ylim(0,22)
    right.set_yticks([0,5,10,15,20])
    for axis in [left,right]:
        axis.legend(loc='upper left',bbox_to_anchor=(.015,.99),handlelength=2,frameon=False)
    figure.subplots_adjust(left=.069,right=.988,bottom=.214,top=.86,wspace=.29)
    if phase=='series':
        write_all(figure,'link_service','Correctness and coverage on a shared feedback link')
    else:
        figure.canvas.draw()
        plt.close(figure)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    draw(parser.parse_args().phase)
