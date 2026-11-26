// One work item per STAR transform. Production outputs match Places' FP64 storage.
#ifdef CB_BENCH_FLOAT
typedef float real;
typedef float3 vec;
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
typedef double3 vec;
#endif
#pragma OPENCL FP_CONTRACT OFF

inline vec unit_axis(vec a) {
    real n = sqrt(dot(a, a));
    return n < (real)1e-12 ? (vec)(0,0,1) : a/n;
}

kernel void attachment(global const real *rows, constant real *p, global real *out) {
    size_t i = get_global_id(0);
    global const real *d = rows + 18*i;
    out += 12*i;
    vec x = (vec)(d[4],d[7],d[10]), y = (vec)(d[5],d[8],d[11]), z = (vec)(d[6],d[9],d[12]);
    vec a[3], b[3];
    for (int j=0; j<3; ++j)
        a[j] = d[3] * unit_axis(x*p[j] + y*p[j+3] + z*p[j+6]);
    vec axis = vload3(0, d+13);
    for (int j=0; j<3; ++j) {
        vec v = a[0]*p[9+j] + a[1]*p[12+j] + a[2]*p[15+j];
        b[j] = d[16]*v + d[17]*cross(axis,v) + ((real)1-d[16])*axis*dot(axis,v);
        out[j] = b[j].x; out[4+j] = b[j].y; out[8+j] = b[j].z;
    }
    vec origin = vload3(0,d) - (p[18]*b[0] + p[19]*b[1] + p[20]*b[2]);
    origin.x += p[21];
    if (p[22] != 0) origin += unit_axis(b[2])*p[22];
    out[3] = origin.x; out[7] = origin.y; out[11] = origin.z;
}
