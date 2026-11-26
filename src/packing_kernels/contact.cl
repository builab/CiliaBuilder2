// Shared Metal/OpenCL geometry. The CPU handles near contacts and ambiguous rays.
#ifdef CB_METAL
#include <metal_stdlib>
using namespace metal;
#define V3(x,y,z) float3(x,y,z)
#define GLOBAL device
#define KERNEL_ARGS device const Node *nodes [[buffer(0)]], device const float4 *verts [[buffer(1)]], device const float4 *points [[buffer(2)]], device int *result [[buffer(3)]], constant Params &args [[buffer(4)]], uint k [[thread_position_in_grid]]
#define BEGIN
#else
#define V3(x,y,z) ((float3)(x,y,z))
#define GLOBAL __global
#define KERNEL_ARGS __global const Node *nodes, __global const float4 *verts, __global const float4 *points, __global int *result, Params args
#define BEGIN uint k = get_global_id(0);
#pragma OPENCL FP_CONTRACT OFF
#endif

typedef struct { float4 lo, hi; int4 indices; } Node;
typedef struct { float clearance; unsigned int count, parity; } Params;

inline float edge2(float3 d, float3 e) {
    float3 q = d - clamp(dot(d,e)/max(dot(e,e),1e-25f),0.f,1.f)*e;
    return dot(q,q);
}

kernel void contact(KERNEL_ARGS) {
    BEGIN
    if (k >= args.count) return;
    float3 p = points[k].xyz;
    int root = (int)points[k].w, node = root;
    float tol = nodes[root].lo.w, r = args.clearance + tol;
    float margin = 8.f*tol + .0001f;
    float lower = max(0.f,r-margin), upper = r+margin;
    lower *= lower; upper *= upper;
    int state = 1;
    while (node >= 0) {
        Node b = nodes[node];
        float3 outside = max(max(b.lo.xyz-p,p-b.hi.xyz),0.f);
        if (dot(outside,outside) > upper) { node = b.indices.z; continue; }
        if (!b.indices.y) { ++node; continue; }
        for (int j=b.indices.x; j<b.indices.x+b.indices.y; ++j) {
            float3 a=verts[3*j].xyz, c=verts[3*j+1].xyz, e=verts[3*j+2].xyz;
            float3 x=c-a, y=e-a, v=p-a, n=cross(x,y);
            float nn=dot(n,n), ds=dot(v,n);
            if (nn < 1e-10f*dot(x,x)*dot(y,y)) { state=0; continue; }
            if (ds*ds > upper*nn) continue;
            float d=min(edge2(v,x),min(edge2(p-c,e-c),edge2(p-e,-y)));
            if (dot(cross(x,v),n)>=0.f && dot(cross(e-c,p-c),n)>=0.f && dot(cross(-y,p-e),n)>=0.f)
                d=min(d,ds*ds/nn);
            if (d<lower) { result[k]=-1; return; }
            if (d<=upper) state=0;
        }
        node=b.indices.z;
    }
    if (!state) { result[k]=0; return; }
    if (any(p<nodes[root].lo.xyz) || any(p>nodes[root].hi.xyz)) { result[k]=1; return; }
    if (!args.parity) { result[k]=2; return; }
    node=root;
    unsigned int hits=0;
    float3 dir=V3(1.f,.37139067f,.69473891f);
    while (node>=0) {
        Node b=nodes[node];
        float3 l=(b.lo.xyz-p)/dir, h=(b.hi.xyz-p)/dir;
        float3 lo=min(l,h), hi=max(l,h);
        if (min(hi.x,min(hi.y,hi.z))+margin < max(0.f,max(lo.x,max(lo.y,lo.z)))) {
            node=b.indices.z; continue;
        }
        if (!b.indices.y) { ++node; continue; }
        for (int j=b.indices.x; j<b.indices.x+b.indices.y; ++j) {
            float3 a=verts[3*j].xyz, x=verts[3*j+1].xyz-a, y=verts[3*j+2].xyz-a;
            float3 h0=cross(dir,y); float det=dot(x,h0);
            if (fabs(det)<=2e-6f*length(x)*length(y)) { result[k]=0; return; }
            float3 q=p-a, qh=cross(q,x);
            float u=dot(q,h0)/det, v=dot(dir,qh)/det, w=1.f-u-v;
            if (min(u,min(v,w)) < -.0002f) continue;
            float t=dot(y,qh)/det;
            if (t < -margin) continue;
            if (t <= margin || min(u,min(v,w)) < .0002f) { result[k]=0; return; }
            ++hits;
        }
        node=b.indices.z;
    }
    result[k]=(hits & 1) ? -1 : 1;
}
