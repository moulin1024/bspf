// One physical point per thread. Sum the full gradient before taking its trace product.
extern "C" __global__ void vortices(const double *X,const double *eddies,
                                     int n,int count,double *out) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n) return;
    double u[3]={}, G[3][3]={};
    for(int j=0;j<count;++j) {
        const double *e=eddies+8*j;
        double r[3], r2=0;
        for(int i=0;i<3;++i){r[i]=(X[3*idx+i]-e[i])/e[3]; r2+=r[i]*r[i];}
        const double v=e[7]*exp(-0.5*r2);
        for(int i=0;i<3;++i) {
            int k=(i+1)%3,l=(i+2)%3;
            double t=e[4+k]*r[l]-e[4+l]*r[k];
            u[i]+=v*t;
            G[i][k]-=v/e[3]*e[4+l];
            G[i][l]+=v/e[3]*e[4+k];
            for(int a=0;a<3;++a) G[i][a]-=v/e[3]*t*r[a];
        }
    }
    double load=0,div=0;
    for(int i=0;i<3;++i) {
        double conv=0;
        for(int j=0;j<3;++j){load+=G[i][j]*G[j][i];conv+=G[i][j]*u[j];}
        div+=G[i][i];out[8*idx+i]=u[i];out[8*idx+4+i]=conv;
    }
    out[8*idx+3]=load;out[8*idx+7]=div;
}
