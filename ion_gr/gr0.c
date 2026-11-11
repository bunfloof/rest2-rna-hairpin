/* Serial pair histogram based on pdf0.c */
#include "gr_common.h"

int main(int argc, char **argv) {
  Frames fr;
  double *nhis; /* one set of bins per category */
  float drh = RMAX/NHBIN;
  double t0, t1;
  int f, i, j;

  if (argc != 3) fail("usage: gr0 <frames.bin>","<output prefix>");
  fr = read_frames(argv[1]);
  check_frames(&fr);
  printf("Frames = %d, group 1 = %d atoms, group 2 = %d atoms, categories = %d\n",
         fr.nf,fr.n1,fr.n2,fr.ncat);
  nhis = (double*)calloc((size_t)fr.ncat*NHBIN,sizeof(double));

  if (!nhis) fail("out of memory allocating","histogram");
  t0 = wall_seconds();
  for (f=0; f<fr.nf; f++) {
    const float *h = &fr.box[6*f];
    double *his = &nhis[fr.cat[f]*NHBIN];
    for (i=0; i<fr.n1; i++) {
      const float *ri = &fr.r1[3*((size_t)f*fr.n1+i)];
      for (j=0; j<fr.n2; j++) {
        float rij = PairDist(ri,&fr.r2[3*((size_t)f*fr.n2+j)],h);
        int ih = (int)(rij/drh);
        if (ih < NHBIN) his[ih] += 1.0;
      }
    }
  }
  t1 = wall_seconds();
  printf("Execution time (s) = %le\n",t1-t0);

  write_gr(argv[2],&fr,nhis);
  free(nhis);
  free(fr.box);
  free(fr.cat);
  free(fr.r1);
  free(fr.r2);
  return 0;
}
