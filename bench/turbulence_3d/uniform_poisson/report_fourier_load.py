"""Plot the measured 177³ Gaussian diagnostics from their validated GPU records."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent/'results'
def read(folder):
    return json.loads((folder/'BSPF'/'177-gaussian.json').read_text())

loads=root/'load_substitution'
records=[read(loads/name) for name in ('native','reference_faces_q22','reference_volume_q22','reference_both_q22')]
for r in records[1:]:
    assert r['reference_refinement_relative_change']<1e-10
dense=read(root/'fourier_metric'/'dense')
fft=read(root/'fourier_metric'/'structured')
assert fft['relative_pressure_difference']<1e-10 and not fft['fp64_fallback']
fig,(accuracy,time)=plt.subplots(1,2,figsize=(9.4,3.65))
accuracy.barh(['Native','Reference faces','Reference volume','Both reference'],
              [r['nodal_relative_rms'] for r in records],color=['#5f6972','#5f6972','#0072b2','#0072b2'])
accuracy.invert_yaxis()
accuracy.set_xscale('log')
accuracy.axvline(1e-8,color='black',linestyle=':',linewidth=1)
accuracy.set(xlim=(1e-9,4e-7),xlabel='Relative RMS pressure error',title='Load substitutions')
x=np.arange(2)
for offset,label,values,color in [
        (-.19,'Dense',[np.median(fft['dense_apply_samples_s']),dense['wall_median_s']],'#5f6972'),
        (.19,'Fourier prototype',[np.median(fft['structured_apply_samples_s']),fft['wall_median_s']],'#0072b2')]:
    bars=time.bar(x+offset,values,.38,label=label,color=color)
    time.bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
time.set_xticks(x,labels=['Full operator','Warm solve'])
time.set(ylabel='Seconds on one A100',title='Native-load timings',ylim=(0,max(fft['wall_median_s'],max(fft['structured_apply_samples_s']))*1.25))
time.legend(frameon=False,fontsize=9)
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(loads/f'gaussian_177.{ext}',dpi=180)
