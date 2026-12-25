from plot_feedback import HOME, BLUE, ORANGE, GREY, frame, configure_matplotlib, plt, np, pd, write_all


CONTROLS = ['prefix','plain','queue','fixed','conditional','one','guard']


def plot_cost():
    data = pd.read_csv(HOME/'walk_series'/'summary.csv')
    figure, axes = plt.subplots(1,2,figsize=(3.44,1.66))
    prices = np.linspace(0.,1.,501)
    for axis, budget, tag in zip(axes,[11,22],['(a)','(b)']):
        frame(axis, tag+rf'  {budget} $\mu$s',r'Miss cost $\lambda$','Gain per 1,000' if budget==11 else '')
        axis.axhline(0.,color=GREY,lw=.68)
        for number, color, style in [(1,BLUE,'-'),(2,ORANGE,'--')]:
            group = data[(data.collection==number)&(data.budget==budget)].set_index('method')
            reference = group.loc[CONTROLS]
            loss = reference.wrong.to_numpy()[:,None]+prices*reference.miss.to_numpy()[:,None]
            proposed = group.loc['expanded']
            gain = 1000*(loss.min(axis=0)-proposed.wrong-prices*proposed.miss)/proposed.shots
            axis.plot(prices,gain,label='Set '+str(number),color=color,ls=style,lw=1.15)
            crossing = np.interp(0.,gain,prices)
            axis.scatter([crossing],[0.],s=13,facecolor='white',edgecolor=color,lw=.9,zorder=4)
        axis.set_xlim(0,1)
        axis.set_xticks([0,.5,1],['0','0.5','1'])
    axes[0].set_yticks([-20,0,20,40,60])
    axes[0].legend(loc='upper left', frameon=False, borderaxespad=.05, handlelength=1.5, handletextpad=.4)
    axes[1].set_yticks([-8,-4,0,4])
    figure.subplots_adjust(left=.17, bottom=.26, top=.85, right=.98, wspace=.37)
    write_all(figure,'feedback_walk','Gain in weighted decisions over matching')


if __name__ == '__main__':
    configure_matplotlib()
    plot_cost()
