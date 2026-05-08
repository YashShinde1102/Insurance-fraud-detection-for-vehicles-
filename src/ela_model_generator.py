import os 
import numpy as np 
from PIL import Image 
import io 
from tqdm import tqdm 


def generate_ela(image_path,quality=90):
    original=Image.open(image_path).convert('RGB')

    temp_path = "temp_ela.jpg"
    original.save(temp_path, format='JPEG', quality=quality)
    compressed = Image.open(temp_path).convert('RGB')

    #diff between original and compressed 
    ela_array=np.abs(
        np.array(original,dtype=np.float32)-
        np.array(compressed,dtype=np.float32)
    )

    #normalize 0-255
    if ela_array.max()!=0:
        ela_array=(ela_array/ela_array.max())*255

    if os.path.exists(temp_path):
        os.remove(temp_path)

    return Image.fromarray(ela_array.astype(np.uint8))    

    


def process_folder(input_folder,output_folder,label):
    os.makedirs(output_folder,exist_ok=True)

    valid_extensions=('.jpg','.jpeg','.png','.tif','.bmp')
    images=[f for f in os.listdir(input_folder)
            if f.lower().endswith(valid_extensions)]
    
    print(f"processing{label} images :{len(images)} found")

    for filename in tqdm(images):
        input_path=os.path.join(input_folder,filename)
        output_path=os.path.join(output_folder,filename.rsplit('.',1)[0]+'.png')

        try:
            img = Image.open(input_path)
            img.save(input_path, format='JPEG')  # force resave as proper JPEG
            ela_image = generate_ela(input_path)
            ela_image.save(output_path)

        except Exception as e:
            print(f"Skipping{filename}:{e}")


if __name__ =="__main__":
    #authentic images
    process_folder(
        input_folder=r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Au",
        output_folder=r"D:\Insurance_fraud_detection\data\processed\ela_maps\authentic",
        label="Authentic"
    )

    #tampered images 
    process_folder(
        input_folder=r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Tp",
        output_folder=r"D:\Insurance_fraud_detection\data\processed\ela_maps\tampered",
        label="Tampered"
    )

    print("ELA generation complete")