// For FP32-only GPUs: keep a high and residual float for each scalar.
// Rotations/trig are decoded on the CPU. Never reduce a scene matrix to one float.
#pragma OPENCL FP_CONTRACT OFF
typedef float2 pair;
inline pair literal(float x) { return (pair)(x, 0.f); }
inline pair renorm(float h, float l) {
    float s = h+l;
    return (pair)(s, l-(s-h));
}
inline pair add2(pair a, pair b) {
    float s=a.x+b.x, v=s-a.x;
    return renorm(s, ((a.x-(s-v))+(b.x-v)) + (a.y+b.y));
}
inline pair mul2(pair a, pair b) {
    float p=a.x*b.x;
    return renorm(p, fma(a.x,b.x,-p) + (a.x*b.y+a.y*b.x));
}
inline pair unit_factor(pair m) {
    pair r = literal(rsqrt(m.x)), one = literal(1.f);
    for (int i=0; i<2; ++i) {
        pair error = add2(one, -mul2(m, mul2(r,r)));
        r = add2(r, mul2(r*.5f,error));
    }
    return r;
}
inline pair dot3(pair a0,pair b0,pair a1,pair b1,pair a2,pair b2) {
    return add2(add2(mul2(a0,b0),mul2(a1,b1)),mul2(a2,b2));
}
inline void unit3(pair *v) {
    pair norm = dot3(v[0],v[0], v[1],v[1], v[2],v[2]);
    if (norm.x < 1.e-24f) {
        v[0]=v[1]=literal(0.f); v[2]=literal(1.f);
    } else {
        pair r=unit_factor(norm);
        for (int k=0; k<3; ++k) v[k]=mul2(v[k],r);
    }
}

kernel void attachment(global const pair *rows, constant pair *p, global pair *output) {
    size_t i=get_global_id(0);
    global const pair *d=rows+i*18;
    global pair *out=output+i*12;
    pair a[3][3], b[3][3]; // columns first
    for (int j=0; j<3; ++j) {
        for (int k=0; k<3; ++k)
            a[j][k]=dot3(d[4+3*k],p[j],d[5+3*k],p[3+j],d[6+3*k],p[6+j]);
        unit3(a[j]);
        for (int k=0; k<3; ++k) a[j][k]=mul2(a[j][k],d[3]);
    }
    for (int j=0; j<3; ++j) {
        pair v[3];
        for (int k=0; k<3; ++k)
            v[k]=dot3(a[0][k],p[9+j],a[1][k],p[12+j],a[2][k],p[15+j]);
        pair axial=mul2(add2(literal(1.f),-d[16]), dot3(d[13],v[0],d[14],v[1],d[15],v[2]));
        for (int k=0; k<3; ++k) {
            int l=(k+1)%3, m=(k+2)%3;
            pair crossk=add2(mul2(d[13+l],v[m]),-mul2(d[13+m],v[l]));
            b[j][k]=dot3(d[16],v[k],d[17],crossk,d[13+k],axial);
            out[4*k+j]=b[j][k];
        }
    }
    pair vertical[3]={b[2][0],b[2][1],b[2][2]};
    if (p[22].x != 0.f) unit3(vertical);
    for (int k=0; k<3; ++k) {
        pair origin=add2(d[k],-dot3(p[18],b[0][k],p[19],b[1][k],p[20],b[2][k]));
        if (!k) origin=add2(origin,p[21]);
        out[4*k+3]=add2(origin,mul2(vertical[k],p[22]));
    }
}
