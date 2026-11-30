#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct Image {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

struct Region {
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
  std::string type;
};

struct TileResult {
  float mean = 0.0f;
  float background = 0.0f;
  float score = 0.0f;
  int flagged = 0;
};

struct Options {
  fs::path input = "data";
  fs::path output = "proof";
  fs::path ground_truth;
  std::string mode = "both";
  int tile_size = 16;
  int context_radius = 6;
  int batch_size = 2;
  int streams = 2;
  int iterations = 1;
  float threshold = 24.0f;
  bool benchmark = false;
  bool iterations_were_set = false;
  bool ground_truth_was_set = false;
};

struct WorkItem {
  fs::path path;
  Image image;
  std::vector<Region> regions;
  std::vector<TileResult> cpu_results;
  std::vector<TileResult> gpu_results;
  double cpu_ms = 0.0;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
  double gpu_event_ms = 0.0;
  float max_score_error = 0.0f;
  int flag_mismatches = 0;
};

struct Counts {
  int64_t tp = 0;
  int64_t fp = 0;
  int64_t fn = 0;
  int64_t tn = 0;
};

struct Evaluation {
  Counts pixels;
  Counts tiles;
  int regions = 0;
  int detected_regions = 0;
};

struct GpuTimes {
  float h2d = 0.0f;
  float kernel = 0.0f;
  float d2h = 0.0f;
  float total = 0.0f;
};

void check_cuda(cudaError_t result, const char* action) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
  }
}

// The upper middle value is used when the neighborhood has an even size.
__host__ __device__ float select_median(float* values, int count) {
  if (count <= 0) {
    return 0.0f;
  }
  const int target = count / 2;
  int left = 0;
  int right = count - 1;
  while (left < right) {
    const float pivot = values[(left + right) / 2];
    int low = left;
    int high = right;
    while (low <= high) {
      while (values[low] < pivot) {
        ++low;
      }
      while (values[high] > pivot) {
        --high;
      }
      if (low <= high) {
        const float temp = values[low];
        values[low] = values[high];
        values[high] = temp;
        ++low;
        --high;
      }
    }
    if (target <= high) {
      right = high;
    } else if (target >= low) {
      left = low;
    } else {
      return values[target];
    }
  }
  return values[target];
}

int parse_integer(const std::string& value, const std::string& name) {
  size_t used = 0;
  long long parsed = 0;
  try {
    parsed = std::stoll(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("Invalid integer for " + name + ": " + value);
  }
  if (used != value.size() || parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Invalid integer for " + name + ": " + value);
  }
  return static_cast<int>(parsed);
}

float parse_float(const std::string& value, const std::string& name) {
  size_t used = 0;
  float parsed = 0.0f;
  try {
    parsed = std::stof(value, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("Invalid number for " + name + ": " + value);
  }
  if (used != value.size() || !std::isfinite(parsed)) {
    throw std::runtime_error("Invalid number for " + name + ": " + value);
  }
  return parsed;
}

void print_help() {
  std::cout
      << "Scan Integrity Radar\n"
      << "Usage: scan_integrity [options]\n"
      << "  --input PATH          PGM file or folder, default data\n"
      << "  --output FOLDER       Result folder, default proof\n"
      << "  --ground-truth FILE   CSV labels, found beside input by default\n"
      << "  --mode both|cpu|gpu   Processing mode, default both\n"
      << "  --tile PIXELS         Tile width and height, default 16\n"
      << "  --context-radius N    Median context radius from 1 to 64,\n"
      << "                        default 6\n"
      << "  --threshold VALUE     Brightness difference, default 24\n"
      << "  --batch-size N        Images per group, default 2\n"
      << "  --streams N           Concurrent CUDA streams, default 2\n"
      << "  --benchmark           Run five measured iterations\n"
      << "  --iterations N        Number of measured iterations\n"
      << "  --help                Show this message\n";
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--help" || argument == "-h") {
      print_help();
      std::exit(0);
    }
    if (argument == "--benchmark") {
      options.benchmark = true;
      continue;
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("Missing value after " + argument);
    }
    const std::string value = argv[++i];
    if (argument == "--input") {
      options.input = value;
    } else if (argument == "--output") {
      options.output = value;
    } else if (argument == "--ground-truth") {
      options.ground_truth = value;
      options.ground_truth_was_set = true;
    } else if (argument == "--mode") {
      options.mode = value;
    } else if (argument == "--tile") {
      options.tile_size = parse_integer(value, argument);
    } else if (argument == "--context-radius") {
      options.context_radius = parse_integer(value, argument);
    } else if (argument == "--threshold") {
      options.threshold = parse_float(value, argument);
    } else if (argument == "--batch-size") {
      options.batch_size = parse_integer(value, argument);
    } else if (argument == "--streams") {
      options.streams = parse_integer(value, argument);
    } else if (argument == "--iterations") {
      options.iterations = parse_integer(value, argument);
      options.iterations_were_set = true;
      options.benchmark = true;
    } else {
      throw std::runtime_error("Unknown option " + argument);
    }
  }
  if (options.benchmark && !options.iterations_were_set) {
    options.iterations = 5;
  }
  if (options.mode != "both" && options.mode != "cpu" &&
      options.mode != "gpu") {
    throw std::runtime_error("Mode must be both, cpu, or gpu");
  }
  if (options.tile_size < 1 || options.tile_size > 4096) {
    throw std::runtime_error("Tile size must be between 1 and 4096");
  }
  if (options.context_radius < 1 || options.context_radius > 64) {
    throw std::runtime_error("Context radius must be between 1 and 64");
  }
  if (options.batch_size < 1 || options.batch_size > 1024) {
    throw std::runtime_error("Batch size must be between 1 and 1024");
  }
  if (options.streams < 1 || options.streams > 32) {
    throw std::runtime_error("Stream count must be between 1 and 32");
  }
  if (options.iterations < 1 || options.iterations > 1000) {
    throw std::runtime_error("Iteration count must be between 1 and 1000");
  }
  if (options.threshold < 0.0f || options.threshold > 255.0f) {
    throw std::runtime_error("Threshold must be between 0 and 255");
  }
  return options;
}

void skip_comment(std::istream& input) {
  int character = 0;
  while ((character = input.get()) != EOF && character != '\n' && character != '\r') {
  }
  if (character == '\r' && input.peek() == '\n') {
    input.get();
  }
}

std::string read_pgm_token(std::istream& input) {
  int character = 0;
  while (true) {
    character = input.get();
    if (character == EOF) {
      throw std::runtime_error("Unexpected end of PGM header");
    }
    if (character == '#') {
      skip_comment(input);
    } else if (std::isspace(static_cast<unsigned char>(character))) {
      continue;
    } else {
      break;
    }
  }

  std::string token;
  while (character != EOF &&
         !std::isspace(static_cast<unsigned char>(character))) {
    token.push_back(static_cast<char>(character));
    character = input.get();
  }
  if (character == EOF) {
    throw std::runtime_error("PGM header has no raster separator");
  }
  if (character == '\r' && input.peek() == '\n') {
    input.get();
  }
  return token;
}

int parse_header_integer(const std::string& token, const std::string& field) {
  size_t used = 0;
  long long value = 0;
  try {
    value = std::stoll(token, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("Invalid PGM " + field + ": " + token);
  }
  if (used != token.size() || value < 1 ||
      value > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Invalid PGM " + field + ": " + token);
  }
  return static_cast<int>(value);
}

Image read_pgm(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open input image " + path.string());
  }
  if (read_pgm_token(file) != "P5") {
    throw std::runtime_error(path.string() + " is not a binary PGM P5 image");
  }

  Image image;
  image.width = parse_header_integer(read_pgm_token(file), "width");
  image.height = parse_header_integer(read_pgm_token(file), "height");
  const int maximum = parse_header_integer(read_pgm_token(file), "maximum value");
  if (maximum > 65535) {
    throw std::runtime_error("PGM maximum value must be at most 65535");
  }

  const uint64_t pixel_count =
      static_cast<uint64_t>(image.width) * image.height;
  const uint64_t bytes_per_pixel = maximum < 256 ? 1 : 2;
  const uint64_t raster_bytes = pixel_count * bytes_per_pixel;
  const std::streampos raster_start = file.tellg();
  if (raster_start < 0) {
    throw std::runtime_error("Could not locate PGM raster");
  }
  std::error_code file_error;
  const uint64_t file_bytes = fs::file_size(path, file_error);
  const uint64_t raster_offset = static_cast<uint64_t>(raster_start);
  if (file_error || raster_offset > file_bytes ||
      file_bytes - raster_offset != raster_bytes) {
    throw std::runtime_error("PGM raster size does not match its header in " + path.string());
  }
  if (raster_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
      pixel_count > std::numeric_limits<size_t>::max()) {
    throw std::runtime_error("PGM image is too large to load");
  }

  std::vector<unsigned char> raster(static_cast<size_t>(raster_bytes));
  file.read(reinterpret_cast<char*>(raster.data()), static_cast<std::streamsize>(raster.size()));
  if (file.gcount() != static_cast<std::streamsize>(raster.size())) {
    throw std::runtime_error("PGM raster is truncated in " + path.string());
  }

  image.pixels.resize(static_cast<size_t>(pixel_count));
  for (size_t i = 0; i < image.pixels.size(); ++i) {
    uint32_t sample = raster[i];
    if (bytes_per_pixel == 2) {
      sample = (static_cast<uint32_t>(raster[i * 2]) << 8) | raster[i * 2 + 1];
    }
    if (sample > static_cast<uint32_t>(maximum)) {
      throw std::runtime_error("PGM pixel exceeds the declared maximum in " + path.string());
    }
    image.pixels[i] = static_cast<unsigned char>(
        (sample * 255u + static_cast<uint32_t>(maximum / 2)) /
        static_cast<uint32_t>(maximum));
  }
  return image;
}

void finish_output(std::ofstream& output, const fs::path& path) {
  output.flush();
  if (!output) {
    throw std::runtime_error("Could not finish writing " + path.string());
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Could not close " + path.string());
  }
}

void write_pgm(const fs::path& path, int width, int height, const std::vector<unsigned char>& pixels) {
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not write " + path.string());
  }
  file << "P5\n" << width << " " << height << "\n255\n";
  file.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
  finish_output(file, path);
}

std::vector<fs::path> find_images(const fs::path& input) {
  std::vector<fs::path> paths;
  if (fs::is_regular_file(input)) {
    paths.push_back(input);
  } else if (fs::is_directory(input)) {
    for (const auto& entry : fs::directory_iterator(input)) {
      if (!entry.is_regular_file()) {
        continue;
      }
      std::string extension = entry.path().extension().string();
      std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char value) {return static_cast<char>(std::tolower(value));});
      if (extension == ".pgm") {
        paths.push_back(entry.path());
      }
    }
  } else {
    throw std::runtime_error("Input path does not exist: " + input.string());
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    throw std::runtime_error("No PGM images found at " + input.string());
  }
  return paths;
}

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) {
    fields.push_back(field);
  }
  return fields;
}

std::unordered_map<std::string, std::vector<Region>> read_ground_truth(
    const fs::path& path, const std::vector<fs::path>& image_paths) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Could not open ground truth " + path.string());
  }
  std::string line;
  if (!std::getline(file, line)) {
    throw std::runtime_error("Ground truth CSV has an unexpected header");
  }
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  if (line != "image,defect_x,defect_y,defect_width,defect_height,"
             "defect_type") {
    throw std::runtime_error("Ground truth CSV has an unexpected header");
  }
  std::unordered_map<std::string, std::vector<Region>> labels;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv_line(line);
    if (fields.size() != 6) {
      throw std::runtime_error("Ground truth row must have six fields");
    }
    Region region;
    region.x = parse_integer(fields[1], "defect_x");
    region.y = parse_integer(fields[2], "defect_y");
    region.width = parse_integer(fields[3], "defect_width");
    region.height = parse_integer(fields[4], "defect_height");
    region.type = fields[5];
    if (region.type != "bright patch" && region.type != "dark patch") {
      throw std::runtime_error(
          "Ground truth type must be bright patch or dark patch");
    }
    labels[fields[0]].push_back(region);
  }
  if (!file.eof()) {
    throw std::runtime_error("Could not read ground truth CSV");
  }

  for (const fs::path& image_path : image_paths) {
    const std::string name = image_path.filename().string();
    const auto found = labels.find(name);
    if (found == labels.end()) {
      throw std::runtime_error("Ground truth has no row for " + name);
    }
    const Image image = read_pgm(image_path);
    for (const Region& region : found->second) {
      if (region.x < 0 || region.y < 0 || region.width < 1 ||
          region.height < 1 ||
          region.x > image.width - region.width ||
          region.y > image.height - region.height) {
        throw std::runtime_error("Ground truth region is outside " + name);
      }
    }
  }
  return labels;
}

int tile_columns(int width, int tile_size) {
  return width / tile_size + (width % tile_size != 0);
}

int tile_rows(int height, int tile_size) {
  return height / tile_size + (height % tile_size != 0);
}

__host__ __device__ bool offset_index(int center, int offset, int size, int* result) {
  if (offset < 0) {
    if (center < -offset) {
      return false;
    }
  } else if (center > size - 1 - offset) {
    return false;
  }
  *result = center + offset;
  return true;
}

std::vector<TileResult> analyze_cpu(const Image& image, int tile_size, int context_radius, float threshold) {
  const int columns = tile_columns(image.width, tile_size);
  const int rows = tile_rows(image.height, tile_size);
  const int count = columns * rows;
  std::vector<TileResult> results(count);
  for (int ty = 0; ty < rows; ++ty) {
    for (int tx = 0; tx < columns; ++tx) {
      float sum = 0.0f;
      int pixel_count = 0;
      const int y_start = ty * tile_size;
      const int x_start = tx * tile_size;
      const int y_end = y_start + std::min(tile_size, image.height - y_start);
      const int x_end = x_start + std::min(tile_size, image.width - x_start);
      for (int y = y_start; y < y_end; ++y) {
        for (int x = x_start; x < x_end; ++x) {
          sum += image.pixels[static_cast<size_t>(y) * image.width + x];
          ++pixel_count;
        }
      }
      results[ty * columns + tx].mean = sum / pixel_count;
    }
  }

  const int max_neighbors = 16;
  const int middle = context_radius / 2;
  const int coordinates[5] = {-context_radius, -middle, 0, middle, context_radius};
  std::vector<float> nearby(max_neighbors);
  for (int ty = 0; ty < rows; ++ty) {
    for (int tx = 0; tx < columns; ++tx) {
      int used = 0;
      for (int i = 0; i < 5; ++i) {
        if (i > 0 && coordinates[i] == coordinates[i - 1]) continue;
        for (int side : {-context_radius, context_radius}) {
          int nx = 0;
          int ny = 0;
          if (offset_index(tx, side, columns, &nx) &&
              offset_index(ty, coordinates[i], rows, &ny)) {
            nearby[used++] = results[ny * columns + nx].mean;
          }
        }
      }
      for (int i = 1; i < 4; ++i) {
        if (coordinates[i] == coordinates[i - 1]) continue;
        for (int side : {-context_radius, context_radius}) {
          int nx = 0;
          int ny = 0;
          if (offset_index(tx, coordinates[i], columns, &nx) &&
              offset_index(ty, side, rows, &ny)) {
            nearby[used++] = results[ny * columns + nx].mean;
          }
        }
      }
      const float background = used == 0
          ? results[ty * columns + tx].mean
          : select_median(nearby.data(), used);
      TileResult& result = results[ty * columns + tx];
      result.background = background;
      result.score = std::fabs(result.mean - background);
      result.flagged = result.score >= threshold ? 1 : 0;
    }
  }
  return results;
}

__global__ void tile_means(const unsigned char* image, float* means, int width, int height, int tile_size, int columns, int rows) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = columns * rows;
  if (id >= count) {
    return;
  }
  const int tx = id % columns;
  const int ty = id / columns;
  const int x_start = tx * tile_size;
  const int y_start = ty * tile_size;
  const int x_end = x_start + min(tile_size, width - x_start);
  const int y_end = y_start + min(tile_size, height - y_start);
  float sum = 0.0f;
  int pixel_count = 0;
  for (int y = y_start; y < y_end; ++y) {
    for (int x = x_start; x < x_end; ++x) {
      sum += image[static_cast<size_t>(y) * width + x];
      ++pixel_count;
    }
  }
  means[id] = sum / pixel_count;
}

__global__ void score_tiles(const float* means, TileResult* results, int columns, int rows, int context_radius, float threshold) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = columns * rows;
  if (id >= count) {
    return;
  }
  const int tx = id % columns;
  const int ty = id / columns;
  float nearby[16];
  int used = 0;
  const int middle = context_radius / 2;
  const int coordinates[5] = {-context_radius, -middle, 0, middle, context_radius};
  for (int i = 0; i < 5; ++i) {
    if (i > 0 && coordinates[i] == coordinates[i - 1]) continue;
    for (int side_index = 0; side_index < 2; ++side_index) {
      const int side = side_index == 0 ? -context_radius : context_radius;
      int nx = 0;
      int ny = 0;
      if (offset_index(tx, side, columns, &nx) &&
          offset_index(ty, coordinates[i], rows, &ny)) {
        nearby[used++] = means[ny * columns + nx];
      }
    }
  }
  for (int i = 1; i < 4; ++i) {
    if (coordinates[i] == coordinates[i - 1]) continue;
    for (int side_index = 0; side_index < 2; ++side_index) {
      const int side = side_index == 0 ? -context_radius : context_radius;
      int nx = 0;
      int ny = 0;
      if (offset_index(tx, coordinates[i], columns, &nx) &&
          offset_index(ty, side, rows, &ny)) {
        nearby[used++] = means[ny * columns + nx];
      }
    }
  }
  const float background = used == 0 ? means[id] : select_median(nearby, used);
  const float score = fabsf(means[id] - background);
  results[id].mean = means[id];
  results[id].background = background;
  results[id].score = score;
  results[id].flagged = score >= threshold ? 1 : 0;
}

class GpuSlot {
 public:
  GpuSlot() = default;
  GpuSlot(const GpuSlot&) = delete;
  GpuSlot& operator=(const GpuSlot&) = delete;

  ~GpuSlot() { cleanup(); }

  void allocate(size_t image_bytes, size_t tile_count) {
    check_cuda(cudaStreamCreate(&stream_), "Create CUDA stream");
    check_cuda(cudaEventCreate(&start_), "Create start event");
    check_cuda(cudaEventCreate(&h2d_done_), "Create input event");
    check_cuda(cudaEventCreate(&kernel_done_), "Create kernel event");
    check_cuda(cudaEventCreate(&done_), "Create finish event");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_image_), image_bytes), "Allocate image memory");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_means_), tile_count * sizeof(float)), "Allocate tile means");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_results_), tile_count * sizeof(TileResult)), "Allocate tile results");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&host_image_), image_bytes, cudaHostAllocDefault),"Allocate pinned input memory");
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&host_results_), tile_count * sizeof(TileResult), cudaHostAllocDefault), "Allocate pinned result memory");
  }

  void release() {
    if (device_image_ != nullptr) {
      check_cuda(cudaFree(device_image_), "Free image memory");
      device_image_ = nullptr;
    }
    if (device_means_ != nullptr) {
      check_cuda(cudaFree(device_means_), "Free tile means");
      device_means_ = nullptr;
    }
    if (device_results_ != nullptr) {
      check_cuda(cudaFree(device_results_), "Free tile results");
      device_results_ = nullptr;
    }
    if (host_image_ != nullptr) {
      check_cuda(cudaFreeHost(host_image_), "Free pinned input memory");
      host_image_ = nullptr;
    }
    if (host_results_ != nullptr) {
      check_cuda(cudaFreeHost(host_results_), "Free pinned result memory");
      host_results_ = nullptr;
    }
    if (start_ != nullptr) {
      check_cuda(cudaEventDestroy(start_), "Destroy start event");
      start_ = nullptr;
    }
    if (h2d_done_ != nullptr) {
      check_cuda(cudaEventDestroy(h2d_done_), "Destroy input event");
      h2d_done_ = nullptr;
    }
    if (kernel_done_ != nullptr) {
      check_cuda(cudaEventDestroy(kernel_done_), "Destroy kernel event");
      kernel_done_ = nullptr;
    }
    if (done_ != nullptr) {
      check_cuda(cudaEventDestroy(done_), "Destroy finish event");
      done_ = nullptr;
    }
    if (stream_ != nullptr) {
      check_cuda(cudaStreamDestroy(stream_), "Destroy CUDA stream");
      stream_ = nullptr;
    }
  }

  cudaStream_t stream() const { return stream_; }
  cudaEvent_t start_event() const { return start_; }
  cudaEvent_t h2d_event() const { return h2d_done_; }
  cudaEvent_t kernel_event() const { return kernel_done_; }
  cudaEvent_t done_event() const { return done_; }
  unsigned char* host_image() const { return host_image_; }
  TileResult* host_results() const { return host_results_; }
  unsigned char* device_image() const { return device_image_; }
  float* device_means() const { return device_means_; }
  TileResult* device_results() const { return device_results_; }

 private:
  void cleanup() {
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    if (device_image_ != nullptr) cudaFree(device_image_);
    if (device_means_ != nullptr) cudaFree(device_means_);
    if (device_results_ != nullptr) cudaFree(device_results_);
    if (host_image_ != nullptr) cudaFreeHost(host_image_);
    if (host_results_ != nullptr) cudaFreeHost(host_results_);
    if (start_ != nullptr) cudaEventDestroy(start_);
    if (h2d_done_ != nullptr) cudaEventDestroy(h2d_done_);
    if (kernel_done_ != nullptr) cudaEventDestroy(kernel_done_);
    if (done_ != nullptr) cudaEventDestroy(done_);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t h2d_done_ = nullptr;
  cudaEvent_t kernel_done_ = nullptr;
  cudaEvent_t done_ = nullptr;
  unsigned char* host_image_ = nullptr;
  TileResult* host_results_ = nullptr;
  unsigned char* device_image_ = nullptr;
  float* device_means_ = nullptr;
  TileResult* device_results_ = nullptr;
};

void enqueue_gpu_iteration(const Image& image, int tile_size, int context_radius, float threshold, GpuSlot& slot) {
  const int columns = tile_columns(image.width, tile_size);
  const int rows = tile_rows(image.height, tile_size);
  const int count = columns * rows;
  const size_t image_bytes = image.pixels.size();
  std::memcpy(slot.host_image(), image.pixels.data(), image_bytes);
  check_cuda(cudaEventRecord(slot.start_event(), slot.stream()),
             "Record start event");
  check_cuda(cudaMemcpyAsync(slot.device_image(), slot.host_image(), image_bytes, cudaMemcpyHostToDevice, slot.stream()),
             "Copy image to GPU");
  check_cuda(cudaEventRecord(slot.h2d_event(), slot.stream()),
             "Record input event");
  const int blocks = count / 128 + (count % 128 != 0);
  tile_means<<<blocks, 128, 0, slot.stream()>>>(
      slot.device_image(), slot.device_means(), image.width, image.height,
      tile_size, columns, rows);
  check_cuda(cudaGetLastError(), "Launch tile mean kernel");
  score_tiles<<<blocks, 128, 0, slot.stream()>>>(
      slot.device_means(), slot.device_results(), columns, rows,
      context_radius, threshold);
  check_cuda(cudaGetLastError(), "Launch anomaly score kernel");
  check_cuda(cudaEventRecord(slot.kernel_event(), slot.stream()),
             "Record kernel event");
  check_cuda(cudaMemcpyAsync(slot.host_results(), slot.device_results(), count * sizeof(TileResult), cudaMemcpyDeviceToHost, slot.stream()), "Copy tile results from GPU");
  check_cuda(cudaEventRecord(slot.done_event(), slot.stream()),
             "Record finish event");
}

GpuTimes complete_gpu_iteration(GpuSlot& slot) {
  check_cuda(cudaStreamSynchronize(slot.stream()), "Wait for CUDA stream");

  GpuTimes times;
  check_cuda(cudaEventElapsedTime(&times.h2d, slot.start_event(), slot.h2d_event()),
             "Measure input transfer");
  check_cuda(cudaEventElapsedTime(&times.kernel, slot.h2d_event(), slot.kernel_event()),
             "Measure kernels");
  check_cuda(cudaEventElapsedTime(&times.d2h, slot.kernel_event(), slot.done_event()),
             "Measure result transfer");
  check_cuda(cudaEventElapsedTime(&times.total, slot.start_event(), slot.done_event()),
             "Measure CUDA pipeline");
  return times;
}

void run_cpu(std::vector<WorkItem>& items, const Options& options, double* batch_mean_ms) {
  if (options.benchmark) {
    for (WorkItem& item : items) {
      analyze_cpu(item.image, options.tile_size, options.context_radius, options.threshold);
    }
  }
  double batch_total = 0.0;
  for (int iteration = 0; iteration < options.iterations; ++iteration) {
    const auto start = std::chrono::steady_clock::now();
    for (WorkItem& item : items) {
      const auto item_start = std::chrono::steady_clock::now();
      item.cpu_results = analyze_cpu(item.image, options.tile_size, options.context_radius, options.threshold);
      const auto item_end = std::chrono::steady_clock::now();
      item.cpu_ms += std::chrono::duration<double, std::milli>(
          item_end - item_start).count();
    }
    const auto end = std::chrono::steady_clock::now();
    batch_total += std::chrono::duration<double, std::milli>(
        end - start).count();
  }
  for (WorkItem& item : items) item.cpu_ms /= options.iterations;
  *batch_mean_ms = batch_total / options.iterations;
}

double run_gpu(std::vector<WorkItem>& items, const Options& options) {
  double total_batch_wall_ms = 0.0;
  for (size_t group_start = 0; group_start < items.size();
       group_start += options.batch_size) {
    const size_t group_end = std::min(items.size(), group_start + options.batch_size);
    for (size_t wave_start = group_start; wave_start < group_end;
         wave_start += options.streams) {
      const size_t wave_end = std::min(group_end, wave_start + options.streams);
      std::vector<std::unique_ptr<GpuSlot>> slots;
      slots.reserve(wave_end - wave_start);
      for (size_t i = wave_start; i < wave_end; ++i) {
        const int columns = tile_columns(items[i].image.width, options.tile_size);
        const int rows = tile_rows(items[i].image.height, options.tile_size);
        const size_t count = static_cast<size_t>(columns) * rows;
        auto slot = std::make_unique<GpuSlot>();
        slot->allocate(items[i].image.pixels.size(), count);
        slots.push_back(std::move(slot));
      }

      if (options.benchmark) {
        for (size_t i = wave_start; i < wave_end; ++i) {
          enqueue_gpu_iteration(items[i].image, options.tile_size, options.context_radius, options.threshold, *slots[i - wave_start]);
        }
        for (size_t i = wave_start; i < wave_end; ++i) {
          complete_gpu_iteration(*slots[i - wave_start]);
        }
      }

      double wave_total_ms = 0.0;
      for (int iteration = 0; iteration < options.iterations; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<GpuTimes> iteration_times(wave_end - wave_start);
        for (size_t i = wave_start; i < wave_end; ++i) {
          enqueue_gpu_iteration(items[i].image, options.tile_size, options.context_radius, options.threshold, *slots[i - wave_start]);
        }
        for (size_t i = wave_start; i < wave_end; ++i) {
          iteration_times[i - wave_start] =
              complete_gpu_iteration(*slots[i - wave_start]);
        }
        const auto end = std::chrono::steady_clock::now();
        wave_total_ms += std::chrono::duration<double, std::milli>(
            end - start).count();
        for (size_t i = wave_start; i < wave_end; ++i) {
          WorkItem& item = items[i];
          const GpuTimes& times = iteration_times[i - wave_start];
          item.h2d_ms += times.h2d;
          item.kernel_ms += times.kernel;
          item.d2h_ms += times.d2h;
          item.gpu_event_ms += times.total;
          const int columns = tile_columns(item.image.width, options.tile_size);
          const int rows = tile_rows(item.image.height, options.tile_size);
          const size_t count = static_cast<size_t>(columns) * rows;
          TileResult* host_results = slots[i - wave_start]->host_results();
          item.gpu_results.assign(host_results, host_results + count);
        }
      }
      total_batch_wall_ms += wave_total_ms / options.iterations;
      for (std::unique_ptr<GpuSlot>& slot : slots) slot->release();
    }
  }

  for (WorkItem& item : items) {
    item.h2d_ms /= options.iterations;
    item.kernel_ms /= options.iterations;
    item.d2h_ms /= options.iterations;
    item.gpu_event_ms /= options.iterations;
  }
  return total_batch_wall_ms;
}

void compare_cpu_gpu(std::vector<WorkItem>& items) {
  for (WorkItem& item : items) {
    if (item.cpu_results.empty() || item.gpu_results.empty()) continue;
    if (item.cpu_results.size() != item.gpu_results.size()) {
      throw std::runtime_error("CPU and GPU result sizes do not match");
    }
    for (size_t i = 0; i < item.cpu_results.size(); ++i) {
      item.max_score_error = std::max(item.max_score_error,
          std::fabs(item.cpu_results[i].score - item.gpu_results[i].score));
      if (item.cpu_results[i].flagged != item.gpu_results[i].flagged) {
        ++item.flag_mismatches;
      }
    }
  }
}

void make_heatmap(const WorkItem& item, const Options& options, const std::vector<TileResult>& results) {
  const int columns = tile_columns(item.image.width, options.tile_size);
  const int rows = tile_rows(item.image.height, options.tile_size);
  std::vector<unsigned char> pixels(item.image.pixels.size(), 0);
  for (int ty = 0; ty < rows; ++ty) {
    for (int tx = 0; tx < columns; ++tx) {
      const TileResult& result = results[ty * columns + tx];
      const unsigned char shade = result.flagged ? 255 :
          static_cast<unsigned char>(std::min(180.0f, result.score * 4.0f));
      const int y_start = ty * options.tile_size;
      const int x_start = tx * options.tile_size;
      const int y_end = y_start + std::min(options.tile_size,
                                           item.image.height - y_start);
      const int x_end = x_start + std::min(options.tile_size,
                                           item.image.width - x_start);
      for (int y = y_start; y < y_end; ++y) {
        for (int x = x_start; x < x_end; ++x) {
          pixels[static_cast<size_t>(y) * item.image.width + x] = shade;
        }
      }
    }
  }
  write_pgm(options.output / (item.path.stem().string() + "_heatmap.pgm"), item.image.width, item.image.height, pixels);
}

Evaluation evaluate_image(const WorkItem& item, int tile_size, const std::vector<TileResult>& results) {
  const int columns = tile_columns(item.image.width, tile_size);
  const int rows = tile_rows(item.image.height, tile_size);
  std::vector<unsigned char> truth(item.image.pixels.size(), 0);
  for (const Region& region : item.regions) {
    for (int y = region.y; y < region.y + region.height; ++y) {
      const size_t row_start = static_cast<size_t>(y) * item.image.width;
      std::fill(truth.begin() + row_start + region.x, truth.begin() + row_start + region.x + region.width, 1);
    }
  }

  Evaluation evaluation;
  for (int y = 0; y < item.image.height; ++y) {
    for (int x = 0; x < item.image.width; ++x) {
      const size_t pixel = static_cast<size_t>(y) * item.image.width + x;
      const bool actual = truth[pixel] != 0;
      const int tile_id = (y / tile_size) * columns + x / tile_size;
      const bool predicted = results[tile_id].flagged != 0;
      if (actual && predicted) ++evaluation.pixels.tp;
      else if (!actual && predicted) ++evaluation.pixels.fp;
      else if (actual && !predicted) ++evaluation.pixels.fn;
      else ++evaluation.pixels.tn;
    }
  }

  for (int ty = 0; ty < rows; ++ty) {
    for (int tx = 0; tx < columns; ++tx) {
      bool actual = false;
      const int y_start = ty * tile_size;
      const int x_start = tx * tile_size;
      const int y_end = y_start +
          std::min(tile_size, item.image.height - y_start);
      const int x_end = x_start +
          std::min(tile_size, item.image.width - x_start);
      for (int y = y_start; y < y_end && !actual; ++y) {
        for (int x = x_start; x < x_end; ++x) {
          if (truth[static_cast<size_t>(y) * item.image.width + x] != 0) {
            actual = true;
            break;
          }
        }
      }
      const bool predicted = results[ty * columns + tx].flagged != 0;
      if (actual && predicted) ++evaluation.tiles.tp;
      else if (!actual && predicted) ++evaluation.tiles.fp;
      else if (actual && !predicted) ++evaluation.tiles.fn;
      else ++evaluation.tiles.tn;
    }
  }

  evaluation.regions = static_cast<int>(item.regions.size());
  for (const Region& region : item.regions) {
    bool detected = false;
    const int first_x = region.x / tile_size;
    const int last_x = (region.x + region.width - 1) / tile_size;
    const int first_y = region.y / tile_size;
    const int last_y = (region.y + region.height - 1) / tile_size;
    for (int ty = first_y; ty <= last_y && !detected; ++ty) {
      for (int tx = first_x; tx <= last_x; ++tx) {
        if (results[ty * columns + tx].flagged != 0) {
          detected = true;
          break;
        }
      }
    }
    if (detected) ++evaluation.detected_regions;
  }
  return evaluation;
}

double metric_precision(const Counts& counts) {
  const int64_t total = counts.tp + counts.fp;
  return total == 0 ? 0.0 : static_cast<double>(counts.tp) / total;
}

double metric_recall(const Counts& counts) {
  const int64_t total = counts.tp + counts.fn;
  return total == 0 ? 0.0 : static_cast<double>(counts.tp) / total;
}

double metric_f1(const Counts& counts) {
  const double precision = metric_precision(counts);
  const double recall = metric_recall(counts);
  return precision + recall == 0.0 ? 0.0 :
      2.0 * precision * recall / (precision + recall);
}

std::string csv_escape(const std::string& value) {
  if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
  std::string escaped = "\"";
  for (char character : value) {
    if (character == '"') escaped.push_back('"');
    escaped.push_back(character);
  }
  escaped.push_back('"');
  return escaped;
}

void write_outputs(std::vector<WorkItem>& items, const Options& options,
                   double cpu_batch_ms, double gpu_batch_ms,
                   const std::vector<Evaluation>& evaluations) {
  fs::create_directories(options.output);
  if (!fs::is_directory(options.output)) {
    throw std::runtime_error("Output path is not a folder: " + options.output.string());
  }
  const bool use_gpu = options.mode != "cpu";
  const bool use_cpu = options.mode != "gpu";
  std::ofstream details(options.output / "tile_scores.csv");
  if (!details) {
    throw std::runtime_error("Could not open tile_scores.csv for writing");
  }
  details << "image,tile_x,tile_y,mean,background,score,flagged\n";
  details << std::setprecision(9);
  for (const WorkItem& item : items) {
    const std::vector<TileResult>& results =
        use_gpu ? item.gpu_results : item.cpu_results;
    const int columns = tile_columns(item.image.width, options.tile_size);
    for (size_t id = 0; id < results.size(); ++id) {
      const TileResult& result = results[id];
      details << csv_escape(item.path.filename().string()) << ','
              << id % columns << ',' << id / columns << ',' << result.mean
              << ','
              << result.background << ','
              << result.score << ',' << result.flagged << '\n';
    }
    make_heatmap(item, options, results);
  }
  finish_output(details, options.output / "tile_scores.csv");

  const fs::path benchmark_path = options.output / "benchmark.csv";
  std::ofstream benchmark(benchmark_path);
  if (!benchmark) {
    throw std::runtime_error("Could not open benchmark.csv for writing");
  }
  benchmark << "image,width,height,tile_count,flagged_tiles,cpu_mean_ms,"
            << "gpu_h2d_ms,"
            << "gpu_kernel_ms,gpu_d2h_ms,gpu_total_event_ms,max_score_error,"
            << "flag_mismatches\n";
  for (const WorkItem& item : items) {
    const std::vector<TileResult>& results =
        use_gpu ? item.gpu_results : item.cpu_results;
    int flagged = 0;
    for (const TileResult& result : results) flagged += result.flagged;
    benchmark << csv_escape(item.path.filename().string()) << ','
              << item.image.width << ',' << item.image.height << ','
              << results.size() << ',' << flagged << ',';
    if (use_cpu) benchmark << std::fixed << std::setprecision(4) << item.cpu_ms;
    benchmark << ',';
    if (use_gpu) {
      benchmark << std::fixed << std::setprecision(4) << item.h2d_ms << ','
                << item.kernel_ms << ',' << item.d2h_ms << ','
                << item.gpu_event_ms;
    } else {
      benchmark << ",,,";
    }
    benchmark << ',';
    if (use_cpu && use_gpu) benchmark << item.max_score_error;
    benchmark << ',';
    if (use_cpu && use_gpu) benchmark << item.flag_mismatches;
    benchmark << '\n';
  }
  finish_output(benchmark, benchmark_path);

  if (!evaluations.empty()) {
    const fs::path evaluation_path = options.output / "evaluation.csv";
    std::ofstream evaluation_file(evaluation_path);
    if (!evaluation_file) {
      throw std::runtime_error("Could not open evaluation.csv for writing");
    }
    evaluation_file << "image,pixel_tp,pixel_fp,pixel_fn,pixel_tn,"
                    << "pixel_precision,"
                    << "pixel_recall,pixel_f1,tile_tp,tile_fp,tile_fn,tile_tn,"
                    << "tile_precision,tile_recall,tile_f1,regions,"
                    << "regions_detected,"
                    << "region_detection_rate\n";
    Evaluation total;
    for (size_t i = 0; i < evaluations.size(); ++i) {
      const Evaluation& value = evaluations[i];
      total.pixels.tp += value.pixels.tp;
      total.pixels.fp += value.pixels.fp;
      total.pixels.fn += value.pixels.fn;
      total.pixels.tn += value.pixels.tn;
      total.tiles.tp += value.tiles.tp;
      total.tiles.fp += value.tiles.fp;
      total.tiles.fn += value.tiles.fn;
      total.tiles.tn += value.tiles.tn;
      total.regions += value.regions;
      total.detected_regions += value.detected_regions;
      const double region_rate = value.regions == 0 ? 0.0 :
          static_cast<double>(value.detected_regions) / value.regions;
      evaluation_file << csv_escape(items[i].path.filename().string()) << ','
                      << value.pixels.tp << ',' << value.pixels.fp << ','
                      << value.pixels.fn << ',' << value.pixels.tn << ','
                      << metric_precision(value.pixels) << ','
                      << metric_recall(value.pixels) << ','
                      << metric_f1(value.pixels) << ','
                      << value.tiles.tp << ',' << value.tiles.fp << ','
                      << value.tiles.fn << ',' << value.tiles.tn << ','
                      << metric_precision(value.tiles) << ','
                      << metric_recall(value.tiles) << ','
                      << metric_f1(value.tiles) << ','
                      << value.regions << ',' << value.detected_regions << ','
                      << region_rate << '\n';
    }
    const double total_region_rate = total.regions == 0 ? 0.0 :
        static_cast<double>(total.detected_regions) / total.regions;
    evaluation_file << "TOTAL," << total.pixels.tp << ','
                    << total.pixels.fp << ','
                    << total.pixels.fn << ',' << total.pixels.tn << ','
                    << metric_precision(total.pixels) << ','
                    << metric_recall(total.pixels) << ','
                    << metric_f1(total.pixels) << ','
                    << total.tiles.tp << ',' << total.tiles.fp << ','
                    << total.tiles.fn << ',' << total.tiles.tn << ','
                    << metric_precision(total.tiles) << ','
                    << metric_recall(total.tiles) << ','
                    << metric_f1(total.tiles) << ','
                    << total.regions << ',' << total.detected_regions << ','
                    << total_region_rate << '\n';
    finish_output(evaluation_file, evaluation_path);
  }

  const fs::path summary_path = options.output / "summary.csv";
  std::ofstream summary(summary_path);
  if (!summary) {
    throw std::runtime_error("Could not open summary.csv for writing");
  }
  summary << "metric,value\n"
          << "mode," << options.mode << '\n'
          << "images_processed," << items.size() << '\n'
          << "iterations," << options.iterations << '\n'
          << "batch_size," << options.batch_size << '\n'
          << "streams," << options.streams << '\n'
          << "tile_size," << options.tile_size << '\n'
          << "context_radius," << options.context_radius << '\n'
          << "threshold," << options.threshold << '\n';
  if (use_cpu) {
    summary << "cpu_dataset_compute_mean_ms," << std::fixed
            << std::setprecision(4) << cpu_batch_ms << '\n';
  }
  if (use_gpu) {
    const uint64_t pixels = [&items]() {
      uint64_t count = 0;
      for (const WorkItem& item : items) {
        count += static_cast<uint64_t>(item.image.width) * item.image.height;
      }
      return count;
    }();
    const double throughput = gpu_batch_ms <= 0.0 ? 0.0 :
        (pixels / 1000000.0) / (gpu_batch_ms / 1000.0);
    summary << "gpu_dataset_pipeline_mean_ms," << std::fixed
            << std::setprecision(4)
            << gpu_batch_ms << '\n'
            << "gpu_throughput_megapixels_per_second," << throughput << '\n';
    if (use_cpu && gpu_batch_ms > 0.0) {
      summary << "cpu_compute_over_gpu_pipeline_ratio,"
              << cpu_batch_ms / gpu_batch_ms << '\n';
    }
  }
  int mismatch_total = 0;
  float maximum_error = 0.0f;
  if (use_cpu && use_gpu) {
    for (const WorkItem& item : items) {
      mismatch_total += item.flag_mismatches;
      maximum_error = std::max(maximum_error, item.max_score_error);
    }
    summary << "maximum_cpu_gpu_score_difference," << maximum_error << '\n'
            << "cpu_gpu_flag_mismatches," << mismatch_total << '\n';
  }
  finish_output(summary, summary_path);
}

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    const std::vector<fs::path> paths = find_images(options.input);
    std::vector<WorkItem> items(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
      items[i].path = paths[i];
      items[i].image = read_pgm(paths[i]);
    }

    fs::path ground_truth_path = options.ground_truth;
    if (!options.ground_truth_was_set) {
      const fs::path folder = fs::is_directory(options.input)
          ? options.input : options.input.parent_path();
      const fs::path candidate = folder / "ground_truth.csv";
      if (fs::exists(candidate)) ground_truth_path = candidate;
    }
    bool have_ground_truth = !ground_truth_path.empty();
    if (have_ground_truth) {
      const auto labels = read_ground_truth(ground_truth_path, paths);
      for (WorkItem& item : items) {
        item.regions = labels.at(item.path.filename().string());
      }
    }

    const int max_image_width = std::max_element(items.begin(), items.end(),
        [](const WorkItem& a, const WorkItem& b) {
          return a.image.width < b.image.width;
        })->image.width;
    const int max_image_height = std::max_element(items.begin(), items.end(),
        [](const WorkItem& a, const WorkItem& b) {
          return a.image.height < b.image.height;
        })->image.height;
    const uint64_t max_tiles = static_cast<uint64_t>(
        tile_columns(max_image_width, options.tile_size)) *
        tile_rows(max_image_height, options.tile_size);
    if (max_tiles > std::numeric_limits<int>::max()) {
      throw std::runtime_error("Tile count is too large for the CUDA grid");
    }

    std::cout << "Found " << items.size() << " images\n";
    std::cout << "Mode: " << options.mode << ", tile size: "
              << options.tile_size
              << ", context radius: " << options.context_radius
              << ", threshold: " << options.threshold << '\n';
    std::cout << "Ground truth: "
              << (have_ground_truth ? ground_truth_path.string()
                                    : "not available")
              << '\n';

    double cpu_batch_ms = 0.0;
    if (options.mode != "gpu") run_cpu(items, options, &cpu_batch_ms);
    double gpu_batch_ms = 0.0;
    if (options.mode != "cpu") gpu_batch_ms = run_gpu(items, options);
    if (options.mode == "both") compare_cpu_gpu(items);

    std::vector<Evaluation> evaluations;
    if (have_ground_truth) {
      evaluations.reserve(items.size());
      for (size_t i = 0; i < items.size(); ++i) {
        const std::vector<TileResult>& results = options.mode == "gpu"
            ? items[i].gpu_results : items[i].cpu_results;
        evaluations.push_back(evaluate_image(items[i], options.tile_size, results));
      }
    }
    write_outputs(items, options, cpu_batch_ms, gpu_batch_ms, evaluations);

    for (size_t i = 0; i < items.size(); ++i) {
      const std::vector<TileResult>& results = options.mode == "gpu"
          ? items[i].gpu_results : items[i].cpu_results;
      const int flagged = static_cast<int>(std::count_if(
          results.begin(), results.end(), [](const TileResult& result) {
            return result.flagged != 0;
          }));
      std::cout << "Processed " << items[i].path.filename().string()
                << " with " << flagged << " flagged tiles";
      if (have_ground_truth) {
        std::cout << ", pixel recall " << std::fixed << std::setprecision(3)
                  << metric_recall(evaluations[i].pixels)
                  << ", tile recall " << metric_recall(evaluations[i].tiles);
      }
      if (options.mode == "both") {
        std::cout << ", CPU and GPU flag mismatches "
                  << items[i].flag_mismatches;
      }
      std::cout << '\n';
    }
    std::cout << "Results saved in " << options.output << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
