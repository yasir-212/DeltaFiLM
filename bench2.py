import sys, time; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(int(sys.argv[1]))
from dfv2 import models as M
x=torch.rand(256,4,51); c=torch.rand(256,3)
m=M.build('deltafilm',cdim=3); opt=torch.optim.AdamW(m.parameters())
for i in range(3): l=m(x,c).sum(); opt.zero_grad(); l.backward(); opt.step()
t=time.time()
for i in range(30): l=m(x,c).sum(); opt.zero_grad(); l.backward(); opt.step()
print(sys.argv[1],'threads', f'{(time.time()-t)/30*1000:.1f} ms/step')
