# VA against the companion paper's capability index z, six judges that have an index.
# Numbers transcribed from Paper 3 tab:judge-sweep and Paper 2's executor table.
import numpy as np
from scipy.optimize import curve_fit
z  = np.array([0.28, 1.56, 1.93, 2.00, 2.04, 2.13])   # Mistral-7B, Llama-8B, Phi-4, Qwen14B, Gemma-2-9B, Llama-70B (index is for Llama-3.3-70B)
d = {'math VA':[.700,.705,.708,.708,.708,.711], 'SO VA':[.748,.757,.766,.766,.765,.772],
     'math A':[.626,.659,.672,.680,.678,.686], 'SO A':[.675,.722,.726,.736,.738,.745]}
rec = {'math VA':.723,'SO VA':.779,'math A':.696,'SO A':.753}
def aicc(rss,n,k): return n*np.log(rss/n)+2*k+2*k*(k+1)/max(n-k-1,1e-9)
for name,y in d.items():
    y=np.array(y); n=len(y)
    b,a=np.polyfit(z,y,1); rl=((y-(a+b*z))**2).sum()
    out=f"{name}: line slope {b:+.4f}/unit z, AICc {aicc(rl,n,2):.1f}; record judge {rec[name]:.3f} = line at z {(rec[name]-a)/b:.2f}; line at z=4.78 -> {a+b*4.78:.3f}"
    try:
        f=lambda zz,L,k,z0: L/(1+np.exp(-k*(zz-z0)))
        p,_=curve_fit(f,z,y,p0=[y.max()+.01,1.0,-3.0],bounds=([y.max()-.05,0.01,-20],[1.2,20,5]),maxfev=20000)
        rs=((y-f(z,*p))**2).sum()
        out+=f" | logistic L={p[0]:.3f} k={p[1]:.2f} z0={p[2]:.2f} AICc {aicc(rs,n,3):.1f}"
    except Exception as e: out+=f" | logistic failed {e}"
    print(out)
