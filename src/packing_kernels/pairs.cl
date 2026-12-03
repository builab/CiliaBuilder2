// One work item per pair. Transform A into B's local frame to avoid large
// world coordinates. Return zero for contacts requiring double precision.
#ifdef CB_METAL
#include <metal_stdlib>
using namespace metal;
#define F4(p) float4(p,1.f)
kernel void contact(device const float4 *atoms [[buffer(0)]],
                    device const float4 *unused [[buffer(1)]],
                    device const float4 *poses [[buffer(2)]],
                    device int *result [[buffer(3)]], constant uint &count [[buffer(4)]],
                    uint k [[thread_position_in_grid]]) {
#else
#define F4(p) ((float4)(p,1.f))
kernel void contact(__global const float4 *atoms, __global const float4 *unused,
                    __global const float4 *poses, __global int *result, uint count) {
    uint k = get_global_id(0);
#endif
    if (k >= count) return;
    float4 a=poses[4*k], b=poses[4*k+1], c=poses[4*k+2], ranges=poses[4*k+3];
    if (atoms[(int)ranges.x].w < 0.f) {
        float hi=-1e30f, lo=-1e30f, scale=1.f+fabs(c.x)+fabs(c.y);
        for (int i=(int)ranges.x; i<(int)ranges.y; ++i) {
            float3 v=atoms[i].xyz;
            hi=max(hi,dot(a.xyz,v));
            scale=max(scale,length(v));
        }
        for (int j=(int)ranges.z; j<(int)ranges.w; ++j) {
            float3 v=atoms[j].xyz;
            lo=max(lo,dot(b.xyz,v));
            scale=max(scale,length(v));
        }
        float gap=c.x-hi-lo-c.y;
        result[k]=fabs(gap)<=8e-6f*scale ? 0 : (gap>0.f ? 1 : -1);
        return;
    }
    int state=1;
    for (int i=(int)ranges.x; i<(int)ranges.y; ++i) {
        float4 s=atoms[i], q=F4(s.xyz);
        float3 p;
        p.x=dot(a,q); p.y=dot(b,q); p.z=dot(c,q);
        for (int j=(int)ranges.z; j<(int)ranges.w; ++j) {
            float4 t=atoms[j];
            float3 v=p-t.xyz;
            float r=s.w+t.w+.001f*min(s.w,t.w);
            float eps=4e-6f*(1.f+length(s.xyz)+length(t.xyz)+r);
            float low=max(0.f,r-eps), high=r+eps, d=dot(v,v);
            if (d<low*low) { result[k]=-1; return; }
            if (!(d>high*high)) state=0;
        }
    }
    result[k]=state;
}
