/* SPD normal equations for truncated backward differences of order 0..3.
   band[i,lag] stores row i, column i-lag of the lower triangle. */
#include <math.h>
#include <stdint.h>
static const double d[4][4]={{1,0,0,0},{1,-1,0,0},{1,-2,1,0},{1,-3,3,-1}};
static int lo(int x){return x>0?x:0;}
static double weight(const double *w,int order,double u){return order ? w[order+1] : (1-u)*w[0]+u*w[1];}
static int factor(int n,double *a){
    for(int i=0;i<n;i++) for(int j=lo(i-3);j<=i;j++){
        double v=a[4*i+i-j];
        for(int k=lo(i-3);k<j;k++) v-=a[4*i+i-k]*a[4*j+j-k];
        if(i==j && (!(v>0)||!isfinite(v))) return 1;
        a[4*i+i-j]=i==j?sqrt(v):v/a[4*j];
    }
    return 0;
}
static void solve(int n,const double *a,double *b){
    for(int i=0;i<n;i++) for(int ax=0;ax<2;ax++){
        double v=b[2*i+ax];
        for(int k=lo(i-3);k<i;k++) v-=a[4*i+i-k]*b[2*k+ax];
        b[2*i+ax]=v/a[4*i];
    }
    for(int i=n-1;i>=0;i--) for(int ax=0;ax<2;ax++){
        double v=b[2*i+ax];
        for(int k=i+1;k<n && k<=i+3;k++) v-=a[4*k+k-i]*b[2*k+ax];
        b[2*i+ax]=v/a[4*i];
    }
}
int forward(int batch,int cap,const int64_t *length,const double *targets,const double *end,const double *weights,double *bands,double *path){
    for(int s=0;s<batch;s++){
        int n=length[s]; if(n<1||n>cap) return 1;
        const double *w=weights+6*s,*y=targets+8*cap*s;
        for(int k=0;k<6;k++) if(!(w[k]>0)||!isfinite(w[k])) return 2;
        double *a=bands+4*cap*s,*x=path+2*cap*s;
        for(int t=0;t<n;t++) for(int m=0;m<4;m++){
            double wt=weight(w,m,(t+1.)/n);
            for(int l=0;l<=m && l<=t;l++){
                int i=t-l; double c=wt*d[m][l];
                for(int q=l;q<=m && q<=t;q++) a[4*i+q-l]+=c*d[m][q];
                for(int ax=0;ax<2;ax++) x[2*i+ax]+=c*y[8*t+2*m+ax];
            }
        }
        a[4*(n-1)]+=w[5];
        for(int ax=0;ax<2;ax++) x[2*(n-1)+ax]+=w[5]*end[2*s+ax];
        if(factor(n,a)) return 3;
        solve(n,a,x);
    }
    return 0;
}
void backward(int batch,int cap,const int64_t *length,const double *targets,const double *end,const double *weights,const double *bands,const double *path,double *adj,double *dtarg,double *dend,double *dw){
    for(int s=0;s<batch;s++){
        int n=length[s]; const double *x=path+2*cap*s,*y=targets+8*cap*s,*w=weights+6*s;
        double *z=adj+2*cap*s,*dy=dtarg+8*cap*s,*g=dw+6*s;
        solve(n,bands+4*cap*s,z);
        for(int t=0;t<n;t++) for(int m=0;m<4;m++){
            double u=(t+1.)/n,wt=weight(w,m,u),wg=0.;
            for(int ax=0;ax<2;ax++){
                double dz=0.,error=y[8*t+2*m+ax];
                for(int l=0;l<=m && l<=t;l++){
                    dz+=d[m][l]*z[2*(t-l)+ax]; error-=d[m][l]*x[2*(t-l)+ax];
                }
                dy[8*t+2*m+ax]=wt*dz; wg+=error*dz;
            }
            if(m) g[m+1]+=wg;
            else {g[0]+=(1-u)*wg;g[1]+=u*wg;}
        }
        for(int ax=0;ax<2;ax++){
            double dz=z[2*(n-1)+ax]; dend[2*s+ax]=w[5]*dz;
            g[5]+=dz*(end[2*s+ax]-x[2*(n-1)+ax]);
        }
    }
}
