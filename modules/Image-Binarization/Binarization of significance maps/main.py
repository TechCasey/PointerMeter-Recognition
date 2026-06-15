from PIL import Image, ImageFilter
import os

def process_image(image_path):
    img = Image.open(image_path)
    gray_img = img.convert("L")
    threshold = 128
    binarized_img = gray_img.point(lambda p: 0 if p < threshold else 255)
    smoothed_img = binarized_img.filter(ImageFilter.SMOOTH_MORE)
    return smoothed_img

if __name__ == "__main__":
    input_folder = "your_dataset"
    output_folder = "your_dataset_result"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = [f for f in os.listdir(input_folder) if f.endswith(".png")]

    for image_file in image_files:
        input_image_path = os.path.join(input_folder, image_file)
        output_image = process_image(input_image_path)
        output_image_path = os.path.join(output_folder, image_file)
        output_image.save(output_image_path)

        print(f"Processed and saved: {output_image_path}")
