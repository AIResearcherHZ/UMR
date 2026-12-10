/* Fixed-base specialization of solve_frame_body_segment_qp.  A rigid set of
 * surface slots has exact first/second moments: grouping by body leaves J'r
 * and J'J unchanged and avoids an S-by-nv Jacobian at every frame. */
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

static inline double dot(const double *a, const double *b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
static inline void matvec(double *v, const double *a, const double *x) {
  for (int i=0; i<3; ++i) v[i] = dot(a+3*i, x);
}
static inline void mul(double *c, const double *a, const double *b) {
  for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
    c[3*i+j] = a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j];
}
static inline void mulT(double *c, const double *a, const double *b) {
  for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) c[3*i+j] = dot(a+3*i, b+3*j);
}

/* For each target body return [sum(w*goal), sum(w*goal*u' + v*normal*n')]
 * where u is the centered local point, n the local normal, w/v their costs.
 * Each group consists of surface correspondences on one source/target pair. */
void g1_goals(const mjModel *m, mjData *d, int frames, const double *q,
              int reference, const double *axes, double scale, int bodies,
              int groups, const int *ids, const double *stats,
              const double *constant, double *out) {
  for (int f=0; f<frames; ++f, q+=m->nq, out+=bodies*12) {
    memcpy(d->qpos, q, m->nq*sizeof(double));
    mj_kinematics(m, d);
    double basis[9];
    mulT(basis, axes, d->xmat+9*reference);
    memcpy(out, constant, bodies*12*sizeof(double));
    for (int k=0; k<groups; ++k) {
      int s = ids[2*k];
      double *goal = out+12*ids[2*k+1];
      const double *a = stats+16*k;  /* weight, sum(src), sum(u), cross moment */
      double rot[9], delta[3], pos[3], src[3], corr[9];
      mul(rot, basis, d->xmat+9*s);
      for (int i=0; i<3; ++i) delta[i] = scale*(d->xpos[3*s+i]-d->xpos[3*reference+i]);
      matvec(pos, basis, delta);
      matvec(src, rot, a+1);
      mul(corr, rot, a+7);
      for (int i=0; i<3; ++i) {
        goal[i] += a[0]*pos[i] + src[i];
        for (int j=0; j<3; ++j) goal[3+3*i+j] += pos[i]*a[4+j] + corr[3*i+j];
      }
    }
  }
}

/* Receive sufficient statistics from either the G1 surface correspondence or
 * observed moving slots. Fixed-base scalar hinges have qpos == tangent DOFs. */
int surface_solve(const mjModel *m, mjData *d, int bodies, const int *bid,
                  const double *body, const double *goals, int frames, int start,
                  const double *initial, double *output, const double *settings, int locked) {
  const int n = m->nv;
  const double smooth=settings[0], accel=settings[1], damping=settings[2], box=settings[3];
  int chain[bodies][n], size[bodies];
  for (int b=0; b<bodies; ++b) {
    size[b]=0;
    for (int id=bid[b]; id>0; id=m->body_parentid[id])
      for (int j=m->body_jntadr[id]; j<m->body_jntadr[id]+m->body_jntnum[id]; ++j)
        if (j!=locked) chain[b][size[b]++]=j;
  }
  double H[n*n], g[n], dq[n], chol[n*(n+7)], lo[n], hi[n];
  int index[n];
  for (int f=start; f<start+frames; ++f, goals+=12*bodies) {
    double *q=output+f*n;
    const double *prev=f ? q-n : initial;
    memcpy(q, prev, n*sizeof(double));
    int iterations = (int)settings[f ? 5 : 4];
    for (int it=0; it<iterations; ++it) {
      memcpy(d->qpos, q, n*sizeof(double));
      mj_kinematics(m, d);
      memset(H, 0, sizeof(H));
      memset(dq, 0, sizeof(dq));
      for (int j=0; j<n; ++j) {
        H[j*n+j]=damping + (f ? smooth : 0) + (f>1 ? accel : 0);
        g[j]=f ? smooth*(q[j]-prev[j]) : 0;
        if (f>1) g[j]+=accel*(q[j]-2*prev[j]+prev[j-n]);
        lo[j]=-box; hi[j]=box;
        if (m->jnt_limited[j]) {
          lo[j]=fmax(lo[j], m->jnt_range[2*j]-q[j]);
          hi[j]=fmin(hi[j], m->jnt_range[2*j+1]-q[j]);
        }
      }
      for (int b=0; b<bodies; ++b) {
        if (!size[b]) continue;
        const double *a=body+b*13, *goal=goals+b*12;
        const double w=a[0], *rot=d->xmat+9*bid[b];
        double center[3], lin[3], ang[3], metric[9], tmp[9], B[9];
        matvec(center, rot, a+1);
        for (int j=0; j<3; ++j) {
          center[j]+=d->xpos[3*bid[b]+j];
          lin[j]=w*center[j]-goal[j];
        }
        /* R * sum(u goal' + n normal'): skew part gives angular gradient. */
        mulT(B, rot, goal+3);
        ang[0]=B[7]-B[5]; ang[1]=B[2]-B[6]; ang[2]=B[3]-B[1];
        /* Local tr(S) I - S is the rotational Gauss-Newton block. */
        mul(tmp, rot, a+4);
        mulT(metric, tmp, rot);
        double J[n][3];
        for (int i=0; i<size[b]; ++i) {
          int j=chain[b][i];
          const double *axis=d->xaxis+3*j;
          double rel[3], weighted[3];
          for (int l=0; l<3; ++l) rel[l]=center[l]-d->xanchor[3*j+l];
          mju_cross(J[i], axis, rel);
          matvec(weighted, metric, axis);
          g[j]+=dot(J[i], lin)+dot(axis, ang);
          for (int k=0; k<=i; ++k) {
            /* Ancestor traversal is distal-to-proximal; lower triangle only. */
            int l=chain[b][k];
            H[l*n+j]+=w*dot(J[i], J[k])+dot(weighted, d->xaxis+3*l);
          }
        }
      }
      if (mju_boxQP(dq, chol, index, H, g, n, lo, hi)<0) return f;
      double maxstep=0;
      for (int j=0; j<n; ++j) {
        q[j]+=dq[j];
        if (m->jnt_limited[j]) q[j]=fmax(m->jnt_range[2*j], fmin(q[j], m->jnt_range[2*j+1]));
        maxstep=fmax(maxstep, fabs(dq[j]));
      }
      if (maxstep<1e-5) break;
    }
  }
  return -1;
}

/* Compose the independent relative hinge trajectory on the solved waist-frame
 * motion. Frame zero has no incoming velocity; subsequent frames do. */
void compose_yaw(int frames, double *q, int nq, int joint, const double *yaw,
                 double lo, double hi, double maxstep) {
  double prev=0;
  for (int f=0; f<frames; ++f, q+=nq, ++yaw) {
    double angle=fmax(lo, fmin(hi, *yaw));
    q[joint]=prev=f ? fmax(prev-maxstep, fmin(prev+maxstep, angle)) : angle;
  }
}
