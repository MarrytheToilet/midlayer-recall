"""Subject-component uncertainty and explicit distribution summaries for review tests."""
import numpy as np
from scipy.stats import t as student_t


def component_labels(pairs):
    parent={}
    def root(k):
        parent.setdefault(k,k)
        if parent[k]!=k:parent[k]=root(parent[k])
        return parent[k]
    def identifier(row):return 'answer:'+row['group_id'] if row.get('dataset','').endswith('trivia_qa') else 'subject:'+str(row['subj_id'])
    for pair in pairs:
        a,b=[root(identifier(pair[s])) for s in ('left','right')];parent[b]=a
    names=[root(identifier(p['left'])) for p in pairs];unique={v:i for i,v in enumerate(sorted(set(names)))}
    return np.repeat([unique[k] for k in names],2)


class ComponentStatistics:
    def __init__(self,pairs,draws=2000,seed=20261102):
        self.labels=component_labels(pairs);self.components=int(self.labels.max()+1);self.N=len(self.labels)
        self.weights=np.random.default_rng(seed).multinomial(self.components,np.ones(self.components)/self.components,size=draws)

    def summarize(self,values):
        v=np.asarray([np.nan if x is None else x for x in values],dtype=float);assert len(v)==self.N
        mask=np.isfinite(v);groups=self.labels[mask];x=v[mask]
        if not len(x):return None
        sums=np.bincount(groups,weights=x,minlength=self.components);counts=np.bincount(groups,minlength=self.components)
        den=self.weights@counts;draws=(self.weights@sums)/np.maximum(den,1);draws=draws[den>0]
        mean=float(x.mean());present=counts>0;G=int(present.sum());residual=sums-mean*counts
        se=np.sqrt(G/max(G-1,1)*np.sum(residual[present]**2)/len(x)**2)
        p=float(2*student_t.sf(abs(mean/se),G-1)) if se>0 and G>1 else (1. if mean==0 else None)
        return {'n':len(x),'pairs':int(len(np.unique(np.flatnonzero(mask)//2))),'components':G,'mean':mean,'median':float(np.median(x)),
            'positive_fraction':float(np.mean(x>0)),'ci95':np.quantile(draws,[.025,.975]).tolist(),'cluster_se':float(se),'cluster_t_p_two_sided':p,'bootstrap_draws':len(draws)}

    def tail(self,values):
        x=np.asarray(values,dtype=float);x=x[np.isfinite(x)];n=len(x);rank=np.sort(x)[::-1];positive=np.maximum(rank,0);total=positive.sum();trim=int(.1*n)
        return {'mean':float(x.mean()),'median':float(np.median(x)),'positive_fraction':float((x>0).mean()),
            'trimmed_mean_10pct':float(np.sort(x)[trim:n-trim].mean()) if n>2*trim else None,
            'without_top_5pct_mean':float(rank[int(np.ceil(.05*n)):].mean()),'without_top_10pct_mean':float(rank[int(np.ceil(.1*n)):].mean()),
            'top_5pct_positive_mass':float(positive[:int(np.ceil(.05*n))].sum()/total) if total else None,
            'top_10pct_positive_mass':float(positive[:int(np.ceil(.1*n))].sum()/total) if total else None,
            'cumulative_positive_mass':(np.cumsum(positive)/total).tolist() if total else [],'descending_effects':rank.tolist()}

    def crossed_contrast(self,matrix,pairs,matched=False):
        matrix=np.asarray(matrix,float);N,P=matrix.shape;assert N==self.N and P==N//2
        mask=np.ones((N,P),bool);mask[np.arange(N),np.arange(N)//2]=False
        if matched:
            keys=[(p['relation'],p['contexts'][0]['cue_token_id']) for p in pairs]
            mask&=np.array([[keys[i//2]==keys[j] for j in range(P)] for i in range(N)])
        native=matrix[np.arange(N),np.arange(N)//2];eligible=mask.sum(-1)>0
        row_other=np.divide(np.where(mask,matrix,0).sum(-1),mask.sum(-1),out=np.full(N,np.nan),where=eligible)
        raw=self.summarize(native-row_other)
        if raw is None:return None
        row_weights=self.weights[:,self.labels].T;axis_weights=self.weights[:,self.labels[::2]].T
        den=mask@axis_weights;other=np.divide(np.where(mask,matrix,0)@axis_weights,den,out=np.full((N,len(self.weights)),np.nan),where=den>0)
        valid=np.isfinite(other)&eligible[:,None];w=row_weights*valid;norm=w.sum(0);samples=np.nansum((native[:,None]-other)*w,axis=0)/np.maximum(norm,1)
        samples=samples[norm>0];raw['ci95']=np.quantile(samples,[.025,.975]).tolist();raw['bootstrap']='Joint state/axis component resampling; the same component draw preserves their assignment.'
        return raw


def holm(pvalues):
    values=np.asarray(pvalues,float);order=np.argsort(values);adjusted=np.empty_like(values);running=0
    for rank,index in enumerate(order):running=max(running,(len(values)-rank)*values[index]);adjusted[index]=min(running,1.)
    return adjusted.tolist()
