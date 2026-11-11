#ifndef GR_COMMON_H
#define GR_COMMON_H

#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NHBIN 140
#define RMAX 1.4f /* nm */

typedef struct {
  int nf;
  int n1; /* RNA atoms per frame */
  int n2; /* ions per frame */
  int ncat;
  float *box; /* ax, bx, by, cx, cy, cz for each frame */
  int *cat;
  float *r1; /* coordinates in frame, atom, xyz order */
  float *r2;
} Frames;

#ifdef __CUDACC__
#define GR_FUNC __host__ __device__ inline
#else
#define GR_FUNC static inline
#endif

GR_FUNC float PairDist(const float *ri, const float *rj, const float *h) {
  float dx = ri[0]-rj[0];
  float dy = ri[1]-rj[1];
  float dz = ri[2]-rj[2];
  float s = rintf(dz/h[5]); /* reduce along c, then b, then a */
  dx -= s*h[3];
  dy -= s*h[4];
  dz -= s*h[5];
  s = rintf(dy/h[2]);
  dx -= s*h[1];
  dy -= s*h[2];
  s = rintf(dx/h[0]);
  dx -= s*h[0];
  return sqrtf(dx*dx+dy*dy+dz*dz);
}

static double wall_seconds(void) {
  struct timespec ts;
  timespec_get(&ts,TIME_UTC);
  return (double)ts.tv_sec+1.0e-9*(double)ts.tv_nsec;
}

static void fail(const char *message, const char *detail) {
  fprintf(stderr,"Error: %s %s\n",message,detail);
  exit(1);
}

static Frames read_frames(const char *path) {
  Frames fr;
  char magic[8];
  int head[4];
  size_t nf;
  FILE *fp = fopen(path,"rb");
  if (!fp) fail("cannot open",path);
  if (fread(magic,1,8,fp) != 8 || memcmp(magic,"RNAGR001",8) != 0) fail("not a frames file:",path);
  if (fread(head,sizeof(int),4,fp) != 4) fail("truncated header in",path);
  fr.nf = head[0]; fr.n1 = head[1]; fr.n2 = head[2]; fr.ncat = head[3];
  if (fr.nf < 1 || fr.n1 < 1 || fr.n2 < 1 || fr.ncat < 1) fail("bad header in",path);
  nf = (size_t)fr.nf;
  fr.box = (float*)malloc(sizeof(float)*6*nf);
  fr.cat = (int*)malloc(sizeof(int)*nf);
  fr.r1  = (float*)malloc(sizeof(float)*3*nf*fr.n1);
  fr.r2  = (float*)malloc(sizeof(float)*3*nf*fr.n2);
  if (!fr.box || !fr.cat || !fr.r1 || !fr.r2) fail("out of memory reading",path);
  if (fread(fr.box,sizeof(float),6*nf,fp) != 6*nf ||
      fread(fr.cat,sizeof(int),nf,fp) != nf ||
      fread(fr.r1,sizeof(float),3*nf*fr.n1,fp) != 3*nf*fr.n1 ||
      fread(fr.r2,sizeof(float),3*nf*fr.n2,fp) != 3*nf*fr.n2) fail("truncated data in",path);
  fclose(fp);
  return fr;
}

static void check_frames(const Frames *fr) {
  int f;
  for (f=0; f<fr->nf; f++) {
    const float *h = &fr->box[6*f];
    float hmin = h[0];
    if (h[2] < hmin) hmin = h[2];
    if (h[5] < hmin) hmin = h[5];
    if (RMAX > 0.5f*hmin) fail("RMAX exceeds half the smallest box height;","lower RMAX in gr_common.h");
    if (fr->cat[f] < 0 || fr->cat[f] >= fr->ncat) fail("frame category out of range","");
  }
}

static void write_gr(const char *prefix, const Frames *fr, const double *nhis) {
  const double drh = (double)RMAX/NHBIN;
  const double pi = 3.14159265358979323846;
  char name[1024];
  double *sum_inv_vol = (double*)calloc(fr->ncat,sizeof(double));
  int *nframe = (int*)calloc(fr->ncat,sizeof(int));
  FILE *fh, *fg;
  int f, c, ih;

  for (f=0; f<fr->nf; f++) {
    const float *h = &fr->box[6*f];
    sum_inv_vol[fr->cat[f]] += 1.0/((double)h[0]*h[2]*h[5]); /* each frame has its own box volume */
    nframe[fr->cat[f]]++;
  }
  snprintf(name,sizeof(name),"%s_hist.txt",prefix);
  fh = fopen(name,"w");
  snprintf(name,sizeof(name),"%s_gr.txt",prefix);
  fg = fopen(name,"w");
  if (!fh || !fg) fail("cannot write output files with prefix",prefix);
  fprintf(fh,"# pair counts; columns: r_nm, then one column per category\n");
  fprintf(fg,"# g(r); columns: r_nm, then one column per category\n");
  fprintf(fh,"# frames per category:");
  fprintf(fg,"# frames per category:");
  for (c=0; c<fr->ncat; c++) { fprintf(fh," %d",nframe[c]); fprintf(fg," %d",nframe[c]); }
  fprintf(fh,"\n"); fprintf(fg,"\n");
  for (ih=0; ih<NHBIN; ih++) {
    double rlo = ih*drh, rhi = (ih+1)*drh;
    double shell = 4.0*pi/3.0*(rhi*rhi*rhi-rlo*rlo*rlo);
    fprintf(fh,"%.4f",0.5*(rlo+rhi));
    fprintf(fg,"%.4f",0.5*(rlo+rhi));
    for (c=0; c<fr->ncat; c++) {
      double ideal = (double)fr->n1*fr->n2*shell*sum_inv_vol[c];
      fprintf(fh," %.0f",nhis[c*NHBIN+ih]);
      fprintf(fg," %.6e",ideal > 0.0 ? nhis[c*NHBIN+ih]/ideal : 0.0);
    }
    fprintf(fh,"\n"); fprintf(fg,"\n");
  }
  fclose(fh); fclose(fg);
  free(sum_inv_vol); free(nframe);
}

#endif
