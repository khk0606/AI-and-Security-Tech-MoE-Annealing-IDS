"""Class-covered four-way SOURCE-host splits; not full endpoint/network splits."""
import numpy as np
import pandas as pd


NAMES=('train','gate','rank','test')

def source_host_splits(data,y,host_column,seed=42,fold=0):
    if host_column not in data:raise ValueError(f'Missing host metadata: {host_column}')
    if data[host_column].isna().any():raise ValueError('Missing host identifiers are not allowed')
    if not 0<=fold<4:raise ValueError('Host fold must be 0..3')
    hosts=data[host_column].astype(str).to_numpy()
    if np.any(np.char.str_len(hosts.astype(str))==0):raise ValueError('Empty host identifiers')
    y=np.asarray(y)
    if y.shape!=(len(data),) or set(np.unique(y))!={0,1}:raise ValueError('Both binary labels required')
    stats=pd.DataFrame({'host':hosts,'y':y}).groupby('host',sort=True).y.agg(['count','sum'])
    stats['normal']=stats['count']-stats['sum']
    if int((stats['sum']>0).sum())<4 or int((stats.normal>0).sum())<4:
        raise ValueError('Four-way source-host split needs at least four attack-bearing and four normal-bearing hosts; no fallback to row split')
    rng=np.random.default_rng(seed)
    tie={h:float(rng.random()) for h in stats.index}
    positive=sorted(stats.index[stats['sum']>0],key=lambda h:(-int(stats.loc[h,'sum']),tie[h]))
    parts=[[] for _ in range(4)];attack=np.zeros(4,dtype=np.int64);normal=np.zeros(4,dtype=np.int64);size=np.zeros(4,dtype=np.int64)
    for h in positive:
        dest=min(range(4),key=lambda i:(attack[i],size[i],i))
        parts[dest].append(h);attack[dest]+=int(stats.loc[h,'sum']);normal[dest]+=int(stats.loc[h,'normal']);size[dest]+=int(stats.loc[h,'count'])
    remaining=sorted(stats.index[stats['sum']==0],key=lambda h:(-int(stats.loc[h,'count']),tie[h]))
    for h in remaining:
        empty=[i for i in range(4) if normal[i]==0]
        dest=min(empty or list(range(4)),key=lambda i:(size[i],i))
        parts[dest].append(h);normal[dest]+=int(stats.loc[h,'normal']);size[dest]+=int(stats.loc[h,'count'])
    if np.any(attack==0) or np.any(normal==0):raise ValueError('Cannot obtain both classes in all four source-host partitions')
    indices={};host_lists={}
    for i,name in enumerate(NAMES):
        chosen=parts[(i+fold)%4]
        indices[name]=np.flatnonzero(np.isin(hosts,chosen))
        host_lists[name]=list(chosen)
    return indices,dict(strategy='source-host disjoint, class-covered four-way role rotation',
        host_column=host_column,fold=int(fold),hosts=host_lists,
        counts={n:{'rows':len(idx),'attack':int(y[idx].sum()),'normal':int((y[idx]==0).sum())} for n,idx in indices.items()},
        limitations=['Destination hosts may be shared; not a fully disjoint network test.',
                    'Ratios depend on host sizes; 60/10/10/20 row proportions are not imposed.',
                    'No seed or fold is chosen from test model performance.'])


def assert_source_host_disjoint(data,splits,host_column):
    if host_column not in data or data[host_column].isna().any():raise ValueError('Missing host metadata')
    hosts=data[host_column].astype(str).to_numpy();seen=set()
    for name in NAMES:
        current=set(hosts[splits[name]])
        if seen&current:raise ValueError('Source hosts overlap between partitions')
        seen|=current


def identity_hash_frame(X,data,config):
    """Projected identical values across distinct hosts are distinct actual rows."""
    if config.split_strategy!='source_host':return X
    if config.host_column not in data:raise ValueError('Missing host metadata')
    result=X.copy();name='__source_host_identity__'
    while name in result:name+='_'
    result[name]=data[config.host_column].astype(str).to_numpy()
    return result
