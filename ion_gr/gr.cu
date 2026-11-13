/* CUDA pair histogram based on pdf.cu */
#include "gr_common.h"

#define NFBATCH 16384 /* frames per launch */

#define CHECK(call) { cudaError_t err = (call); \
  if (err != cudaSuccess) fail("CUDA:",cudaGetErrorString(err)); }

__constant__ int DNF;
__constant__ int DN1;
__constant__ int DN2;
__constant__ float DDRH;

__global__ void gpu_histogram_kernel(float *r1, float *r2, float *box, int *cat,
                                     unsigned int *nhis) {
  int np = DN1*DN2; // pairs per frame

  int fBlockBegin = (DNF/gridDim.x)*blockIdx.x;
  int fBlockEnd   = (DNF/gridDim.x)*(blockIdx.x+1);
  if (blockIdx.x == gridDim.x-1) fBlockEnd = DNF;
  int pBlockBegin = (np/gridDim.y)*blockIdx.y;
  int pBlockEnd   = (np/gridDim.y)*(blockIdx.y+1);
  if (blockIdx.y == gridDim.y-1) pBlockEnd = np;

  for (int f=fBlockBegin+threadIdx.x; f<fBlockEnd; f+=blockDim.x) {
    for (int p=pBlockBegin+threadIdx.y; p<pBlockEnd; p+=blockDim.y) {
      int i = p/DN2;
      int j = p%DN2;
      float rij = PairDist(&r1[3*(f*DN1+i)],&r2[3*(f*DN2+j)],&box[6*f]);
      int ih = (int)(rij/DDRH);
      if (ih < NHBIN) atomicAdd(&nhis[cat[f]*NHBIN+ih],1u);
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 3) fail("usage: gr <frames.bin>","<output prefix>");
  Frames fr = read_frames(argv[1]);
  check_frames(&fr);
  printf("Frames = %d, group 1 = %d atoms, group 2 = %d atoms, categories = %d\n",
         fr.nf,fr.n1,fr.n2,fr.ncat);

  int nhsize = fr.ncat*NHBIN;
  float drh = RMAX/NHBIN;
  int nfmax = fr.nf < NFBATCH ? fr.nf : NFBATCH;
  double *nhis = (double*)calloc(nhsize,sizeof(double));
  unsigned int *nhis_batch = (unsigned int*)malloc(sizeof(unsigned int)*nhsize);
  if (!nhis || !nhis_batch) fail("out of memory allocating","histograms");
  if ((double)nfmax*fr.n1*fr.n2 > 4.0e9) fail("too many pairs per batch;","lower NFBATCH in gr.cu"); // keep each 32-bit bin within range

  double t0 = wall_seconds();
  float *dev_r1, *dev_r2, *dev_box;
  int *dev_cat;
  unsigned int *dev_nhis;
  CHECK(cudaMalloc((void**)&dev_r1,sizeof(float)*3*nfmax*fr.n1));
  CHECK(cudaMalloc((void**)&dev_r2,sizeof(float)*3*nfmax*fr.n2));
  CHECK(cudaMalloc((void**)&dev_box,sizeof(float)*6*nfmax));
  CHECK(cudaMalloc((void**)&dev_cat,sizeof(int)*nfmax));
  CHECK(cudaMalloc((void**)&dev_nhis,sizeof(unsigned int)*nhsize));
  CHECK(cudaMemcpyToSymbol(DN1,&fr.n1,sizeof(int),0,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpyToSymbol(DN2,&fr.n2,sizeof(int),0,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpyToSymbol(DDRH,&drh,sizeof(float),0,cudaMemcpyHostToDevice));

  dim3 numBlocks(128,8,1);
  dim3 threads_per_block(16,16,1);

  double t1 = wall_seconds();
  for (int f0=0; f0<fr.nf; f0+=NFBATCH) {
    int nfb = fr.nf-f0 < NFBATCH ? fr.nf-f0 : NFBATCH;
    CHECK(cudaMemcpy(dev_r1,fr.r1+(size_t)3*f0*fr.n1,sizeof(float)*3*nfb*fr.n1,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dev_r2,fr.r2+(size_t)3*f0*fr.n2,sizeof(float)*3*nfb*fr.n2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dev_box,fr.box+(size_t)6*f0,sizeof(float)*6*nfb,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dev_cat,fr.cat+f0,sizeof(int)*nfb,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(DNF,&nfb,sizeof(int),0,cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dev_nhis,0,sizeof(unsigned int)*nhsize));

    gpu_histogram_kernel<<<numBlocks,threads_per_block>>>(dev_r1,dev_r2,dev_box,dev_cat,dev_nhis);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(nhis_batch,dev_nhis,sizeof(unsigned int)*nhsize,cudaMemcpyDeviceToHost));
    for (int k=0; k<nhsize; k++) nhis[k] += nhis_batch[k];
  }
  double t2 = wall_seconds();
  printf("GPU setup time (s) = %le\n",t1-t0);
  printf("Execution time (s) = %le\n",t2-t1);

  cudaFree(dev_r1);
  cudaFree(dev_r2);
  cudaFree(dev_box);
  cudaFree(dev_cat);
  cudaFree(dev_nhis);

  write_gr(argv[2],&fr,nhis);
  free(nhis_batch);
  free(nhis);
  free(fr.box);
  free(fr.cat);
  free(fr.r1);
  free(fr.r2);
  return 0;
}
