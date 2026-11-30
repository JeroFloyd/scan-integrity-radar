# Scan Integrity Radar

## Project purpose

Scan Integrity Radar checks grayscale page scans for local bright or dark
changes. A large scan collection can be hard to review by eye, so the program
marks unusual areas in a heatmap and saves the score for every tile.

The project uses CUDA kernels for the main calculation and a CPU version as a
reference. It also has a repeatable image generator with known defect regions.
The samples are made by this project and are not downloaded images.

## How it works

The program reads one PGM image or all PGM images in a folder. It divides each
image into square tiles and calculates the average brightness of each tile.
Partial tiles at the right and bottom edges use the pixels that are present.

For each tile, the program samples up to sixteen tile means around the outer
edge of a square context. The context radius is measured in tiles. The median
of those samples is the local background. The tile score is the absolute
difference between its mean and that background. A tile is flagged when its
score reaches the threshold. The same calculation detects bright and dark
changes.

At image edges, samples outside the image are skipped. The median uses the
remaining samples. A one tile image has no surrounding samples, so its score is
zero. A large defect can still affect the background estimate if it covers
most of the perimeter samples. The radius can be changed for the expected
defect size.

The first CUDA kernel assigns one thread to each tile and calculates its mean.
The second kernel assigns one thread to each tile and estimates its background
from the perimeter samples. It selects the upper middle value when the sample
count is even. The CPU code uses the same sample positions, selection rule,
float operations, and loop order.

## Inputs and sample labels

The program accepts binary grayscale PGM files with the P5 format. Maximum
pixel values from 1 to 65535 are accepted. The reader converts the input to
eight bit brightness for processing. It handles comments and line endings in
the header, including CRLF. Each file must contain exactly one complete image.

`src/make_samples.py` creates eight 512 by 512 pages by default. Four contain a
bright patch and four contain a dark patch. Their pixel data and coordinates
are repeatable. The generator writes `data/ground_truth.csv` with the exact
rectangle and its correct type. Even numbered pages contain bright patches.

You can make a smaller set for a separate test folder:

```sh
python3 src/make_samples.py --output /tmp/scan_samples --width 128 --height 192
```

The generator accepts one to eight pages and dimensions of at least 128
pixels. When the dimensions are not 512 by 512, patches are placed across the
image, including its edges.

## CPU and CUDA modes

The default mode is `both`. It runs the CPU reference and the CUDA code,
compares the tile scores and flags, and uses the CUDA result for the heatmap.
The CPU mode is useful on a machine that can build CUDA code but cannot access
an NVIDIA driver. GPU mode skips the CPU reference.

Each image in a wave gets its own CUDA stream and its own device buffers. The
program queues input copies, both kernels, and result copies for every image
before it waits for the streams. Pinned host buffers keep the asynchronous
copies valid while the streams are running. The batch size groups images and
the stream count sets how many images can run in one wave.

The stream, event, device buffer, and pinned buffer are owned by a small RAII
class. CUDA calls that allocate memory, launch kernels, copy data, record
events, and wait for work are checked. A failure stops the run with an error
message.

## Build and run

See `INSTALL` for requirements and installation details. From this folder, run:

```sh
make
python3 src/make_samples.py --output data
./run.sh
```

The default run uses both CPU and CUDA, five measured iterations, two streams,
tile size 16, context radius 6, and threshold 24. The benchmark run also does
one warm up iteration. Use `--iterations N` to choose the number of measured
iterations.

The main options are:

```sh
./run.sh --input data --output proof --mode both \
  --tile 16 --context-radius 6 --threshold 24 \
  --batch-size 2 --streams 2 --benchmark
```

`--input` can be a PGM file or a folder. If `ground_truth.csv` is beside the
input, the program reads it automatically. Use `--ground-truth FILE` to choose
a label file directly. Run `./bin/scan_integrity --help` to see all options.

To run the CPU reference without a CUDA driver:

```sh
./run.sh --mode cpu --output proof/cpu_only --iterations 3
```

## Output files

The chosen result creates one grayscale PGM heatmap per input image.
White tiles were flagged. Darker gray tiles have lower scores.

`tile_scores.csv` has one row per tile with its mean, background, score, and
flag.

`evaluation.csv` is written when ground truth is available. Pixel counts treat
every pixel inside a flagged tile as predicted positive. Tile counts call a
tile positive when any ground truth pixel overlaps it. Region detection rate
counts a defect region as detected when at least one flagged tile overlaps
that region. This rate does not mean that the whole region was found.

`benchmark.csv` has per image CPU time and CUDA event times for input copy,
kernels, result copy, and the full CUDA event range. Empty CUDA fields mean
that the program ran in CPU mode. It also records the maximum CPU and CUDA
score difference and flag mismatch count when both modes ran.

`summary.csv` reports the mean CPU analysis time for all images, the mean GPU
pipeline wall time for all waves, and GPU throughput when a GPU run succeeds.
The GPU pipeline wall time includes copying input into pinned memory, queuing
work, transfers, kernels, and waiting for streams. It excludes file reading,
device memory allocation, and writing the result files. Per image CUDA event
times can overlap, so they do not add up to the dataset wall time.

`run.log` records the command output. The run script places it in the selected
output folder. These generated files are not ignored by Git and can be added
to the public project repository.

## Verified results and limits

The current recorded run in `proof/cpu_only` is a CPU only run. It processed
all eight sample pages. Tile sizes 8, 16, and 32 were tested separately. For the
default tile size and threshold, the eight page CPU run found 108 of 144 tiles
that overlap a defect, with zero false positive tiles. Tile precision was
1.000, recall was 0.750, and F1 was 0.857. At pixel level, precision was
0.986, recall was 0.832, and F1 was 0.903. Pixel false positives can occur
outside a defect rectangle when a flagged tile only partly overlaps that
rectangle.

The GPU source compiled with CUDA Toolkit 12.4.131 for compute capability 8.9.
This environment could not access an NVIDIA driver, so CUDA execution,
CPU and GPU numerical agreement, and GPU timing remain unverified here. No GPU
speedup is claimed. Run the default command on the RTX 4050 to create actual
CUDA results in `proof`.

These scores describe only the generated pages. They do not show accuracy on
real archival scans. Text, page content, stains, gradual lighting changes, or
a defect covering most of the sampled perimeter can affect the result. A
future version could test real scans, tune context size by page scale, or add
a content mask.

## Lessons from the implementation

The original eight tile neighborhood could use the defect itself as its
background when a patch covered several tiles. A larger perimeter gives the
estimate more normal context. Testing also showed why pixel and tile metrics
need separate definitions. A partially overlapping tile can count as a tile
hit while still marking normal pixels outside the defect.

## Short project description

Scan Integrity Radar uses CUDA to find local brightness changes in grayscale
page scans. It compares tile means with a median from the surrounding context
and writes heatmaps, tile scores, and evaluation results. A CPU reference and
repeatable labeled pages make it possible to check the calculation.

## Project organization

`bin/` holds the executable after building.

`data/` holds the eight sample pages and their labels.

`lib/` is available for extra libraries. This version uses the CUDA Toolkit and
standard C++ libraries only.

`src/` holds the CUDA program and page generator.

`proof/` holds actual run outputs and logs.

`Makefile`, `run.sh`, `INSTALL`, and `PRESENTATION.md` describe how to build,
run, and present the project.

The folder layout follows the [course project template](https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate).
