import argparse
import csv
import random
from pathlib import Path


def draw_line(pixels, width, height, x0, y0, x1, y1, shade, thickness=1):
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for step in range(steps + 1):
        x = round(x0 + (x1 - x0) * step / steps)
        y = round(y0 + (y1 - y0) * step / steps)
        for dy in range(-thickness, thickness + 1):
            for dx in range(-thickness, thickness + 1):
                px = x + dx
                py = y + dy
                if 0 <= px < width and 0 <= py < height:
                    pixels[py * width + px] = shade


def save_pgm(path, width, height, pixels):
    with path.open("wb") as output:
        output.write(f"P5\n{width} {height}\n255\n".encode())
        output.write(bytes(pixels))


def make_page(number, width, height):
    random.seed(3000 + number)
    pixels = [random.randint(226, 234) for _ in range(width * height)]
    if width == 512 and height == 512:
        left_margin = 76
        right_margin = 80
        first_row = 80
        row_gap = 48
        minimum_line = 24
        maximum_line = 88
    else:
        left_margin = max(8, round(width * 0.15))
        right_margin = max(8, round(width * 0.15))
        first_row = round(height * 0.16)
        row_gap = max(8, round(height * 0.094))
        minimum_line = 12
        maximum_line = max(12, width // 6)
    line_limit = max(left_margin, width - right_margin)
    for row in range(7):
        y = first_row + row * row_gap
        x = left_margin
        while x < line_limit:
            length = random.randint(minimum_line, maximum_line)
            draw_line(pixels, width, height, x, y, min(x + length, line_limit), y,
                      random.randint(65, 95), 0)
            x += length + random.randint(15, 38)

    defect_width = min(64, width // 4)
    defect_height = min(64, height // 4)
    if width == 512 and height == 512:
        defect_x = 112 + (number % 4) * 64
        defect_y = 112 + (number // 4) * 72
    else:
        x_positions = [round(i * (width - defect_width) / 3) for i in range(4)]
        y_positions = [round(i * (height - defect_height)) for i in range(2)]
        defect_x = x_positions[number % 4]
        defect_y = y_positions[number // 4]
    for y in range(defect_y, min(defect_y + defect_height, height)):
        for x in range(defect_x, min(defect_x + defect_width, width)):
            index = y * width + x
            if number % 2 == 0:
                pixels[index] = min(255, pixels[index] + 45)
            else:
                pixels[index] = max(0, pixels[index] - 45)
    return pixels, defect_x, defect_y, defect_width, defect_height


def main():
    parser = argparse.ArgumentParser(description="Create repeatable grayscale test pages")
    parser.add_argument("--output", default="data")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    args = parser.parse_args()
    if args.count < 1 or args.count > 8 or args.width < 128 or args.height < 128:
        raise SystemExit("Count must be from 1 to 8 and each dimension must be at least 128")
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    labels_path = folder / "ground_truth.csv"
    with labels_path.open("w", newline="") as label_file:
        writer = csv.writer(label_file)
        writer.writerow(["image", "defect_x", "defect_y", "defect_width", "defect_height", "defect_type"])
        for number in range(args.count):
            name = f"page_{number + 1:02d}.pgm"
            pixels, x, y, defect_width, defect_height = make_page(number, args.width, args.height)
            save_pgm(folder / name, args.width, args.height, pixels)
            defect_type = "bright patch" if number % 2 == 0 else "dark patch"
            writer.writerow([name, x, y, defect_width, defect_height, defect_type])
    print(f"Created {args.count} pages and their labels in {folder}")


if __name__ == "__main__":
    main()
