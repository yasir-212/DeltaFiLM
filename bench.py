import sys, time; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(1)
from dfv2 import models as M
x=torch.rand(256,4,51); c=torch.rand(256,3)
for name,kw in [('deltafilm',dict(cdim=3)),('cnn',dict(channels=(16,32),embed=32)),('mlp',{})]:
    m=M.build(name,**kw); opt=torch.optim.AdamW(m.parameters())
    for i in range(3): l=m(x,c).sum(); opt.zero_grad(); l.backward(); opt.step()
    t=time.time()
    for i in range(20): l=m(x,c).sum(); opt.zero_grad(); l.backward(); opt.step()
    print(name, f'{(time.time()-t)/20*1000:.1f} ms/step')
# profile deltafilm
m=M.build('deltafilm',cdim=3)
with torch.profiler.profile() as prof:
    for i in range(5): l=m(x,c).sum(); l.backward()
print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=8))
