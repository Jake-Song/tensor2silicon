// GPU 커널 최적화 기법 데모 실행기.
//
//   ./build/kernel_opts list
//   ./build/kernel_opts all
//   ./build/kernel_opts 06 07 --size 2048          (M=N=K=2048)
//   ./build/kernel_opts persistent --m 4096 --n 4096 --k 256
//
// 각 데모는 기법을 적용하기 전/후 커널을 같은 입력으로 실행해 정확도와 시간을 비교한다.

#include <cstring>
#include <string>
#include <vector>

#include "kernels/11_tma.cuh"

struct Demo {
  const char *id;
  const char *name;
  void (*fn)(const Options &);
};

static const Demo kDemos[] = {
    {"01", "coalescing", coalescing::demo},
    {"02", "smem_tiling", smem_tiling::demo},
    {"03", "register", register_tiling::demo},
    {"04", "ilp", ilp::demo},
    {"05", "occupancy", occupancy::demo},
    {"06", "tensor_core", tensor_core::demo},
    {"07", "double_buffer", double_buffering::demo},
    {"08", "async_copy", async_copy::demo},
    {"09", "warp_spec", warp_specialization::demo},
    {"10", "persistent", persistent::demo},
    {"11", "tma", tma::demo},
};

static void usage() {
  printf("usage: kernel_opts [list | all | <id|name>...] [--size S] [--m M] [--n N] [--k K]\n");
  for (const auto &d : kDemos) printf("  %s  %s\n", d.id, d.name);
}

int main(int argc, char **argv) {
  Options opt;
  std::vector<std::string> picks;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&] {
      if (i + 1 >= argc) {
        usage();
        exit(1);
      }
      return atoi(argv[++i]);
    };
    if (a == "--size") opt.M = opt.N = opt.K = next();
    else if (a == "--m") opt.M = next();
    else if (a == "--n") opt.N = next();
    else if (a == "--k") opt.K = next();
    else if (a == "-h" || a == "--help" || a == "list") { usage(); return 0; }
    else picks.push_back(a);
  }
  if (picks.empty()) picks.push_back("all");

  const auto &prop = device_prop();
  printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount);

  for (const auto &pick : picks) {
    bool found = false;
    for (const auto &d : kDemos) {
      if (pick == "all" || pick == d.id || pick == d.name) {
        d.fn(opt);
        found = true;
      }
    }
    if (!found) {
      printf("알 수 없는 데모: %s\n", pick.c_str());
      usage();
      return 1;
    }
  }
  return 0;
}
