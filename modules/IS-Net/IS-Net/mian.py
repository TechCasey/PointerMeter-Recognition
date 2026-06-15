import os
import numpy as np
from skimage import io
from glob import glob
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize
from models import ISNetDIS

if __name__ == "__main__":
    #############################      表盘显著性提取      ##################################
    dataset_path = "../demo_datasets/your_dataset"  # Your dataset path
    model_path = "../saved_models/IS-Net/isnet-general-use.pth"  # the model path
    result_path = "../demo_datasets/your_dataset_result"  # The folder path that you want to save the results
    input_size = [1024, 1024]
    net = ISNetDIS()
    if torch.cuda.is_available():
        device = torch.device('cuda')
        net.load_state_dict(torch.load(model_path))
        net = net.to(device)
    else:
        device = torch.device('cpu')
        net.load_state_dict(torch.load(model_path, map_location="cpu"))
    net.eval()
    im_list = glob(os.path.join(dataset_path, "*.jpg")) + glob(os.path.join(dataset_path, "*.JPG")) + glob(os.path.join(dataset_path, "*.jpeg")) + glob(os.path.join(dataset_path, "*.JPEG")) + glob(os.path.join(dataset_path, "*.png")) + glob(os.path.join(dataset_path, "*.PNG")) + glob(os.path.join(dataset_path, "*.bmp")) + glob(os.path.join(dataset_path, "*.BMP")) + glob(os.path.join(dataset_path, "*.tiff")) + glob(os.path.join(dataset_path, "*.TIFF"))
    with torch.no_grad():
        for i, im_path in tqdm(enumerate(im_list), total=len(im_list)):
            print("im_path: ", im_path)
            im = io.imread(im_path)
            if len(im.shape) < 3:
                im = im[:, :, np.newaxis]
            im_shp = im.shape[0:2]
            im_tensor = torch.tensor(im, dtype=torch.float32).permute(2, 0, 1)
            im_tensor = F.interpolate(torch.unsqueeze(im_tensor, 0), size=input_size, mode="bilinear").type(torch.uint8)
            image = torch.divide(im_tensor, 255.0)
            image = normalize(image, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0])

            image = image.to(device)
            result = net(image)
            result = torch.squeeze(F.interpolate(result[0][0], size=im_shp, mode='bilinear'), 0)
            ma = torch.max(result)
            mi = torch.min(result)
            result = (result - mi) / (ma - mi)
            im_name = os.path.splitext(os.path.basename(im_path))[0]
            io.imsave(os.path.join(result_path, im_name + ".png"), (result * 255).permute(1, 2, 0).cpu().data.numpy().astype(np.uint8))


    #########################    显著性区域提取（未加入显著性图锐化）     ##########################################
    extract_folder = "../demo_datasets/your_dataset_extract"  # New folder for extracted images
    # Gray level threshold (integer between 0 and 255)
    gray_threshold = 150
    # Check if input paths exist
    if not os.path.exists(result_path):
        print(f"Error: result_path {result_path} does not exist")
        exit()
    if not os.path.exists(dataset_path):
        print(f"Error: dataset_path {dataset_path} does not exist")
        exit()
    # Create the extract folder if it doesn't exist
    if not os.path.exists(extract_folder):
        os.makedirs(extract_folder)

    # Get all file names (excluding paths) from both folders
    result_path_files = set([filename.split(".")[0] for filename in os.listdir(result_path)])
    dataset_path_files = set([filename.split(".")[0] for filename in os.listdir(dataset_path)])
    # Get common file names between the two folders
    common_files = result_path_files.intersection(dataset_path_files)
    for filename in common_files:
        # Load images
        try:
            im1 = Image.open(os.path.join(result_path, f"{filename}.png")).convert('L')
        except Exception as e:
            try:
                im1 = Image.open(os.path.join(result_path, f"{filename}.jpg")).convert('L')
            except Exception as e:
                print(f"Error: {e}")
                continue
        try:
            im2 = Image.open(os.path.join(dataset_path, f"{filename}.png"))
        except Exception as e:
            try:
                im2 = Image.open(os.path.join(dataset_path, f"{filename}.jpg"))
            except Exception as e:
                print(f"Error: {e}")
                continue
        # Check if the image sizes are the same, otherwise skip
        if im1.size != im2.size:
            print(f"Error: {filename}.png and {filename}.jpg have different sizes")
            continue
        # Get pixel data
        pixels1 = im1.load()
        pixels2 = im2.load()
        # Traverse all pixels
        for i in range(im1.size[0]):
            for j in range(im1.size[1]):
                # If the pixel is black or gray, set the corresponding pixel in im2 to white
                if pixels1[i, j] <= gray_threshold:
                    pixels2[i, j] = (255, 255, 255)
        # Save the modified image with the original filename in the extract folder
        result_filename = f"{filename}.jpg"  # Changed the result filename
        extract_path = os.path.join(extract_folder, result_filename)
        im2.save(extract_path)
        print(f"Saved {result_filename} in {extract_folder}")

