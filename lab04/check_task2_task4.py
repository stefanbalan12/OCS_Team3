import numpy as np, pandas as pd
from lab4_experiments import run, VARIANTS
order = list(VARIANTS)
mine = pd.read_csv('l4_table3.csv').groupby(['alg', 'func']).error.median().unstack().loc[order]
lib, _ = run(['lib:' + v for v in order], out='l4_check_lib.csv')
lib = lib.groupby(['alg', 'func']).error.median().unstack()
lib.index = [i[4:] for i in lib.index]
print('my_rga median:\n', mine.to_string(float_format=lambda v: f'{v:.3g}'))
print('rga.py median:\n', lib.loc[order].to_string(float_format=lambda v: f'{v:.3g}'))
print('ratio my/lib:\n', (mine / lib.loc[order]).to_string(float_format=lambda v: f'{v:.2f}'))
